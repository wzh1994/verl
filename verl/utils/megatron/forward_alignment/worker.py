# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Install batch-stable kernels on one vLLM text worker."""

from functools import partial
from importlib import import_module

import torch

from .bindings import Bindings


def _linear(layer, x, bias=None):
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, layer.weight, bias)


def decode_linear(layer, x, bias=None, *, shapes):
    """Use a small row tile and an unsplit, ordered reduction over K."""
    weight = layer.weight
    config = shapes.get(weight.shape)
    if (
        bias is not None
        or x.ndim != 2
        or not 1 <= len(x) <= 4
        or config is None
        or x.size(1) != weight.size(1)
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or x.device != weight.device
        or not x.is_cuda
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return _linear(layer, x, bias)

    # setup_worker checks the vLLM version and SM capability before dispatch.
    from vllm.model_executor.determinism.batch_invariant import matmul_kernel_persistent, num_compute_units

    rows, width = x.shape
    columns = weight.size(0)
    transposed = weight.t()
    output = x.new_empty((rows, columns))
    if isinstance(config, int):
        tile_n, tile_k, warps, stages = config, 64, 4, 3
        sms = num_compute_units(x.device.index)
    else:
        # Launch every column tile independently for bandwidth-limited projections.
        tile_n, tile_k, warps = config[:3]
        stages = config[3] if len(config) == 4 else 3
        sms = (columns + tile_n - 1) // tile_n
    grid = (min(sms, (columns + tile_n - 1) // tile_n),)
    dims = (rows, columns, width)
    strides = (*x.stride(), *transposed.stride(), *output.stride(), 1)
    tile = dict(
        BLOCK_SIZE_M=16, BLOCK_SIZE_N=tile_n, BLOCK_SIZE_K=tile_k, GROUP_SIZE_M=8, num_stages=stages, num_warps=warps
    )
    flags = dict(NUM_SMS=sms, A_LARGE=False, B_LARGE=False, C_LARGE=False, HAS_BIAS=False)
    matmul_kernel_persistent[grid](x, transposed, output, None, *dims, *strides, **flags, **tile)
    return output


def _prefill_boundaries():
    """Keep prefill tiles independent of other documents' prefix-cache hits."""
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    metadata = get_forward_context().attn_metadata
    if metadata:
        for item in metadata.values():
            if isinstance(item, DeepseekSparseSWAMetadata) and item.num_prefills:
                end = item.num_decodes + item.num_prefills
                first = max(1, item.num_decodes)
                return item.query_start_loc_cpu[first:end].tolist()
    return []


def _moe_tiles(count, boundaries):
    begin = 0
    for end in (*boundaries, count):
        for start in range(begin, end, 128):
            yield slice(start, min(start + 128, end))
        begin = end


def _bounded_gate(forward):
    # Humming already keeps expert reductions batch-invariant. Only the router
    # projection needs the per-document tile schedule of the actor.
    def run(x):
        boundaries = _prefill_boundaries()
        if not boundaries and len(x) <= 128:
            return forward(x)
        pieces = []
        for span in _moe_tiles(len(x), boundaries):
            logits, bias = forward(x[span])
            if bias is not None:
                raise ValueError("Chunked MoE routing requires a bias-free gate")
            pieces.append(logits)
        return torch.cat(pieces), None

    return run


def _bounded_moe(forward):
    # Match the actor's per-document tiles and keep decode batched.
    def run(hidden_states, input_ids=None, mega_gate_metadata=None):
        boundaries = _prefill_boundaries()
        if not boundaries and hidden_states.size(0) <= 128:
            return forward(hidden_states, input_ids, mega_gate_metadata)
        if mega_gate_metadata is not None:
            raise ValueError("Chunked MoE requires the single-rank fused router")
        pieces = []
        for span in _moe_tiles(len(hidden_states), boundaries):
            ids = input_ids[span] if input_ids is not None else None
            pieces.append(forward(hidden_states[span], ids))
        return torch.cat(pieces)

    return run


def _bounded_fp8_moe(forward):
    # Keep Triton's 128-row schedule for decode and partial prefill. Limit each
    # launch to the validated two-sequence prefill size to bound temporary buffers.
    def run(hidden_states, already_sequence_parallel=False):
        pieces = []
        for piece in hidden_states.split(4608):
            count = piece.size(0)
            padding = -count % 128 if count else 128
            if padding:
                piece = torch.nn.functional.pad(piece, (0, 0, 0, padding))
            pieces.append(forward(piece, already_sequence_parallel)[:count])
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

    return run


def bind_linears(model, bindings, linear=_linear, head_linear=None):
    """Use the same unquantized projection on worker and policy-side inference modules."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, UnquantizedEmbeddingMethod
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4MoE
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock

    for layer in model.modules():
        # Specialized unquantized methods can bypass the base implementation's GEMM hook.
        if (isinstance(layer, LinearBase) and isinstance(layer.quant_method, UnquantizedLinearMethod)) or (
            isinstance(layer, ParallelLMHead) and isinstance(layer.quant_method, UnquantizedEmbeddingMethod)
        ):
            method = head_linear if head_linear is not None and isinstance(layer, ParallelLMHead) else linear
            bindings.replace(layer.quant_method, "apply", method)
        if isinstance(layer, DeepseekV4MoE):
            from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingIndexedExperts

            method = layer.experts.routed_experts.quant_method
            kernel = getattr(method, "moe_kernel", None)
            if isinstance(getattr(kernel, "fused_experts", None), HummingIndexedExperts):
                bindings.replace(layer.gate, "forward", _bounded_gate(layer.gate.forward))
            else:
                bindings.replace(layer, "forward", _bounded_moe(layer.forward))
        if isinstance(layer, Qwen4ExpSparseMoeBlock) and isinstance(
            layer.experts.routed_experts.quant_method, Fp8MoEMethod
        ):
            bindings.replace(layer, "forward", _bounded_fp8_moe(layer.forward))


def setup_worker(model, model_type, *, runner=None):
    """Return the handle that owns the overrides, rolling back incomplete installations."""
    if model_type not in ("qwen4_exp", "deepseek_v41"):
        raise ValueError(f"Unsupported forward alignment model: {model_type}")
    bindings = Bindings()
    try:
        adapter = import_module(f".{model_type}_worker", __package__)
        head_linear = None
        if model_type == "deepseek_v41" or runner is not None:
            import vllm
            from vllm.platforms import current_platform

            if vllm.__version__.split("+")[0] == "0.35.0" and current_platform.is_device_capability(90):
                if model_type == "deepseek_v41":
                    head_linear = partial(decode_linear, shapes={(129280, 5120): (128, 128, 4, 4)})
                if runner is not None:
                    from .sampling import bind_sampler

                    bind_sampler(runner, bindings)
        linear = getattr(adapter, "decode_linear", _linear)
        if hasattr(adapter, "worker_linear"):
            linear = adapter.worker_linear()
        bind_linears(model, bindings, linear, head_linear)
        specific = adapter.setup_worker(model)
        if specific is not None:
            bindings.callback(specific.close)
    except BaseException:
        bindings.close()
        raise
    return bindings
