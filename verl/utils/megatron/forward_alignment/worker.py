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

from importlib import import_module

import torch

from .bindings import Bindings


def _linear(layer, x, bias=None):
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, layer.weight, bias)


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


def _bounded_moe(forward):
    # Match the actor's per-document tiles and keep decode batched.
    def run(hidden_states, input_ids=None, mega_gate_metadata=None):
        boundaries = _prefill_boundaries()
        if not boundaries and hidden_states.size(0) <= 128:
            return forward(hidden_states, input_ids, mega_gate_metadata)
        if mega_gate_metadata is not None:
            raise ValueError("Chunked MoE requires the single-rank fused router")
        pieces = []
        begin = 0
        for end in (*boundaries, hidden_states.size(0)):
            for start in range(begin, end, 128):
                span = slice(start, min(start + 128, end))
                ids = input_ids[span] if input_ids is not None else None
                pieces.append(forward(hidden_states[span], ids))
            begin = end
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


def bind_linears(model, bindings, linear=_linear):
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
            bindings.replace(layer.quant_method, "apply", linear)
        if isinstance(layer, DeepseekV4MoE):
            bindings.replace(layer, "forward", _bounded_moe(layer.forward))
        if isinstance(layer, Qwen4ExpSparseMoeBlock) and isinstance(
            layer.experts.routed_experts.quant_method, Fp8MoEMethod
        ):
            bindings.replace(layer, "forward", _bounded_fp8_moe(layer.forward))


def setup_worker(model, model_type):
    """Return the handle that owns the overrides, rolling back incomplete installations."""
    if model_type not in ("qwen4_exp", "deepseek_v41"):
        raise ValueError(f"Unsupported forward alignment model: {model_type}")
    bindings = Bindings()
    try:
        adapter = import_module(f".{model_type}_worker", __package__)
        bind_linears(model, bindings, getattr(adapter, "decode_linear", _linear))
        specific = adapter.setup_worker(model)
        if specific is not None:
            bindings.callback(specific.close)
    except BaseException:
        bindings.close()
        raise
    return bindings
