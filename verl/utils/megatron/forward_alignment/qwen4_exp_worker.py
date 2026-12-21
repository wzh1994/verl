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
"""Per-model vLLM 0.35 overrides for Qwen4-Exp on SM90."""

from functools import partial, wraps

import torch

from verl.utils.distributed.device import get_torch_device

from .bindings import Bindings
from .qwen4_exp import _gdn_norm, _prefill_rows, _StableSelection
from .worker import decode_linear as _decode_linear

# Per-shape tuning for short SM90 projections keeps an ordered K reduction.
_DECODE_SHAPES = {
    (320, 10240): (16, 512, 2),
    (336, 10240): (16, 512, 2),
    (1280, 2560): 128,
    (2560, 640): 128,
    (2560, 6144): (64, 256, 2),
    (10240, 320): 128,
    (12800, 2560): 128,
    (13952, 2560): 128,
    (16384, 2560): 128,
    (248320, 2560): (128, 128, 4),
}
decode_linear = partial(_decode_linear, shapes=_DECODE_SHAPES)


def worker_linear():
    """Keep compiled launchers local to this worker's bindings, never retaining tensor storage."""
    from vllm.model_executor.determinism.batch_invariant import matmul_kernel_persistent, num_compute_units

    device = get_torch_device()
    launches = {}

    def project(layer, x, bias=None):
        weight = layer.weight
        if (
            bias is not None
            or x.ndim != 2
            or not 1 <= len(x) <= 4608
            or weight.shape not in _DECODE_SHAPES
            or (len(x) <= 4 and weight.shape != (248320, 2560))
            or x.dtype != torch.bfloat16
            or weight.dtype != x.dtype
            or not x.is_cuda
            or x.device != weight.device
            or x.device.index != device.current_device()
            or x.size(1) != weight.size(1)
            or not x.is_contiguous()
            or not weight.is_contiguous()
            or x.data_ptr() % 16
            or weight.data_ptr() % 16
        ):
            return decode_linear(layer, x, bias)

        rows, width = x.shape
        columns = weight.size(0)
        key = x.device, rows, columns, width
        output = x.new_empty((rows, columns))
        cached = launches.get(key)
        if cached is not None:
            launch, args = cached
            launch(x, weight, output, None, *args)
            return output

        # vLLM 0.35 SM90 BF16 prefill tiles, or the output head's ordered decode tile.
        if rows <= 4:
            tile_n, tile_k, warps = _DECODE_SHAPES[weight.shape]
            tile_m = 16
            sms = (columns + tile_n - 1) // tile_n
        else:
            tile_m, tile_n, tile_k, warps = 128, 128, 64, 8
            sms = num_compute_units(x.device.index)
        tiles = ((rows + tile_m - 1) // tile_m) * ((columns + tile_n - 1) // tile_n)
        blocks = min(sms, tiles)
        # The kernel sees the transposed weight through strides. Every supported
        # shape fits 32-bit offsets, including the vocabulary projection.
        strides = (width, 1, 1, width, columns, 1, 1)
        tile = (tile_m, tile_n, tile_k, 8, sms)
        args = (rows, columns, width, *strides, *tile, False, False, False, False)
        kernel = matmul_kernel_persistent[(blocks,)](x, weight, output, None, *args, num_warps=warps, num_stages=3)
        if len(launches) >= 256:
            launches.clear()
        launches[key] = kernel[(blocks, 1, 1)], args
        return output

    return project


def _stable_indexer(forward):
    @wraps(forward)
    def select(*args, **kwargs):
        with _StableSelection():
            return forward(*args, **kwargs)

    return select


def _stable_attention(layer):
    attend = layer.impl.attend

    @wraps(attend)
    def run(owner, query, cache, selected, table, docs, prefill, output, gate, valid_counts=None):
        if prefill and len(query) and valid_counts is None:
            query, selected, docs, gate = _prefill_rows(layer.num_kv_heads, query, selected, docs, gate)
        result = output if len(output) == len(query) else output.new_empty(query.shape)
        attend(owner, query, cache, selected, table, docs, prefill, result, gate, valid_counts)
        if result is not output:
            output.copy_(result[: len(output)])

    return run


def _combine_and_mix(module, hidden_states, prev_block_output, prev_injection):
    # Fused combine + norm reduces channels in a different order from mix().
    return module.mix(module.combine(hidden_states, prev_block_output, prev_injection))


def _norm(module, x, z):
    return _gdn_norm(module.weight, module.eps, module.activation, x, z)


def _split_mixed_gdn(layer):
    # vLLM normally changes both convolution and recurrence kernels when
    # decodes share a batch with prefills. Preserve each pure phase path.
    from dataclasses import replace

    from vllm.forward_context import get_forward_context, override_forward_context

    native = layer._forward_core

    @wraps(native)
    def run(mixed_qkv, b, a, core_attn_out):
        context = get_forward_context()
        metadata = context.attn_metadata
        item = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
        if item is None or not item.num_decodes or not item.num_prefills:
            return native(mixed_qkv, b, a, core_attn_out)
        if item.num_spec_decodes:
            raise ValueError("Speculative decoding is unsupported in Qwen4-Exp alignment")
        n = item.num_decode_tokens
        decode = replace(item, num_actual_tokens=n)
        layer._forward_core_decode_non_spec(mixed_qkv[:n], b[:n], a[:n], core_attn_out[:n], decode)
        checkpoint = item.checkpoint
        if checkpoint is not None:
            # The checkpoint slots follow prefill requests even in mixed batches.
            checkpoint = replace(
                checkpoint,
                checkpoint_offsets=checkpoint.checkpoint_offsets[item.num_decodes :],
                state_indices=checkpoint.state_indices[item.num_decodes :],
            )
        prefill = replace(
            item,
            num_actual_tokens=item.num_prefill_tokens,
            num_decodes=0,
            num_decode_tokens=0,
            non_spec_state_indices_tensor=item.prefill_state_indices,
            non_spec_query_start_loc=item.prefill_query_start_loc,
            has_initial_state=item.prefill_has_initial_state,
            checkpoint=checkpoint,
        )
        local = replace(context, attn_metadata={**metadata, layer.prefix: prefill})
        with override_forward_context(local):
            native(mixed_qkv[n:], b[n:], a[n:], core_attn_out[n:])

    return run


def setup_worker(model):
    """Return a handle to restore this worker's original dispatch."""
    import vllm
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
    from vllm.models.qwen4_exp.nvidia.qsa_indexer import QSAIndexer
    from vllm.platforms import current_platform

    if vllm.__version__.split("+")[0] != "0.35.0" or not current_platform.is_device_capability(90):
        raise RuntimeError("Qwen4-Exp alignment requires vLLM 0.35.0 on SM90")
    with Bindings() as undo:
        for module in model.modules():
            if isinstance(module, QwenGatedDeltaNetAttention):
                if not module.enable_packed_recurrent_decode or module.gdn_prefill_backend != "triton":
                    raise ValueError("Qwen4-Exp alignment needs Triton GDN prefill and packed recurrence")
                undo.replace(module, "_forward_core", _split_mixed_gdn(module))
                undo.replace(module.norm, "forward", partial(_norm, module.norm))
            if isinstance(module, QSAIndexer):
                undo.replace(module, "forward", _stable_indexer(module.forward))
            if isinstance(module, Qwen4ExpQSAAttention):
                undo.replace(module.impl, "attend", _stable_attention(module))
            if isinstance(module, GatedResidual):
                undo.replace(module, "combine_and_mix", partial(_combine_and_mix, module))
                # Use identical GEMMs for single-token decode and long prefill.
                for flag in ("_use_hc_down_silu", "_use_hc_up_gate_mix_small_m", "_use_hc_up_gate_mix_triton"):
                    if getattr(module, flag, False):
                        undo.replace(module, flag, False)
        return undo.pop_all()
