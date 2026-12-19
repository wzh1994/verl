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
"""Bind DeepSeek V4.1 worker kernels and restore crop-specific Engram identities."""

import json

import torch

from .bindings import Bindings


def pad_rows(x):
    if len(x) >= 64:
        return x
    return torch.cat((x, x.new_zeros((64 - len(x), *x.shape[1:]))))


def _project(project, x):
    # Marlin splits the K reduction differently across rows of a 128-row
    # tile. Keep the 64-row schedule for every row, even after a page hit.
    pieces = [project(pad_rows(piece))[: len(piece)] for piece in x.split(64)]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


def _marlin_projection(original):
    def apply(layer, x, bias=None):
        return _project(lambda rows: original(layer, rows, bias), x)

    return apply


def _marlin_moe(original):
    def forward(hidden_states, input_ids=None):
        # Marlin's reduction schedule depends on the set of occupied experts.
        # Separate the live decode rows so another request cannot change it.
        if not 1 < len(hidden_states) <= 4:
            return original(hidden_states, input_ids)
        rows = []
        for i in range(len(hidden_states)):
            ids = input_ids[i : i + 1] if input_ids is not None else None
            rows.append(original(hidden_states[i : i + 1], ids))
        return torch.cat(rows)

    return forward


def bind_projections(model, bindings):
    """Match the GEMM schedules across cold prefill, cache hits and teacher forcing."""
    from functools import partial

    from vllm.model_executor.kernels.linear.mxfp8.humming import HummingMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingIndexedExperts
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
    from vllm.models.deepseek_v4.compressor import DeepseekV4CompressorKVScoreLinear
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4MoE
    from vllm.utils.humming import get_heuristics_config

    dense = routed = 0
    for layer in model.modules():
        if isinstance(layer, DeepseekV4CompressorKVScoreLinear):
            # The FP32 accumulator bypasses the generic unquantized method.
            bindings.replace(layer, "forward", partial(_project, layer.forward))
        if isinstance(layer, DeepseekV4MoE):
            quant = layer.experts.routed_experts.quant_method
            if isinstance(quant.moe_kernel.fused_experts, MarlinExperts):
                bindings.replace(layer, "_forward_fused_moe", _marlin_moe(layer._forward_fused_moe))
        method = getattr(layer, "quant_method", None)
        kernel = getattr(method, "kernel", None)
        if isinstance(kernel, MarlinMxfp8LinearKernel):
            bindings.replace(kernel, "apply_weights", _marlin_projection(kernel.apply_weights))
        if isinstance(kernel, HummingMxfp8LinearKernel):
            options = json.loads(kernel.compute_config)
            options["use_batch_invariant"] = True
            bindings.replace(kernel, "compute_config", json.dumps(options))
            dense += 1

        moe = getattr(method, "moe_kernel", None)
        experts = getattr(moe, "fused_experts", None)
        if not isinstance(experts, HummingIndexedExperts):
            continue
        # Both projections cache a schedule and its serialized form. Rebuild
        # both so a cached stream-K reduction cannot override the new setting.
        options = dict(experts.compute_config, use_batch_invariant=True)
        bindings.replace(experts, "compute_config", options)
        bindings.replace(experts, "compute_config_str", json.dumps(options))
        for key in ("w13", "w2"):
            tuning = get_heuristics_config(
                layer_config=experts.humming_configs[key],
                use_f16_accum=options["use_f16_accum"],
                use_batch_invariant=True,
                gemm_type=experts.humming_gemm_type(),
            )
            bindings.replace(experts, f"{key}_tuning_config", tuning)
            bindings.replace(experts, f"{key}_tuning_config_str", json.dumps(tuning))
        routed += 1
    return dense, routed


class _StableSelection(torch.overrides.TorchFunctionMode):
    """Use real vLLM index scores with document-relative, stable tie breaking."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        # Enter the Python body of the registered op so the override applies
        # only to the final selection. Hopper has distinct source and consumer ops.
        if func in (torch.ops.vllm.dsv41_hopper_sparse_attn_indexer, torch.ops.vllm.sparse_attn_indexer):
            from vllm.model_executor.layers.sparse_attn_indexer import sparse_attn_indexer
            from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.indexer import (
                dsv41_hopper_sparse_attn_indexer,
            )

            indexer = (
                sparse_attn_indexer if func is torch.ops.vllm.sparse_attn_indexer else dsv41_hopper_sparse_attn_indexer
            )
            with self:
                return indexer(*args, **{**(kwargs or {}), "topk_backend": "per_row"})
        if func is torch.ops._C.top_k_per_row_prefill:
            scores, start, end, output, _, _, _, k = args
        elif func is torch.ops._C.top_k_per_row_decode:
            scores, _, end, output, _, _, _, k = args
            end = end.flatten()
            start = torch.zeros_like(end)
        elif func in (torch.ops._C.cooperative_topk, torch.ops._C.persistent_topk):
            scores, end, output, _, k, _ = args
            end = end.flatten()
            start = torch.zeros_like(end)
        else:
            return func(*args, **(kwargs or {}))

        columns = torch.arange(scores.size(1), device=scores.device)
        visible = (columns >= start[:, None]) & (columns < end[:, None])
        valid = scores.masked_fill(~visible, -torch.inf)
        order = valid.argsort(dim=1, descending=True, stable=True)
        width = min(k, scores.size(1))
        count = (end - start)[:, None]
        selected = torch.where(count > k, order[:, :width] - start[:, None], columns[:width])
        output.fill_(-1)
        output[:, :width].copy_(torch.where(columns[:width] < count, selected, -1))


def bind_indexer(attention, bindings):
    op = attention.indexer.indexer_op
    original = op.forward
    if op.candidate_write:
        # Short requests bypass the indexer entirely. Discard any slots
        # left by a preceding request before the source can be bypassed.
        def clear_candidates(module, args):
            op.candidate_blocks[: args[0].size(0)].fill_(-1)

        bindings.callback(attention.register_forward_pre_hook(clear_candidates).remove)

    def forward(*args, **kwargs):
        with _StableSelection():
            result = original(*args, **kwargs)
        if op.candidate_write:
            # The consumer indexes compact slots. Put the candidate blocks
            # in increasing physical order, retaining trailing -1 padding.
            blocks = op.candidate_blocks[: args[0].size(0)]
            sentinel = torch.iinfo(blocks.dtype).max
            ordered = blocks.masked_fill(blocks < 0, sentinel).sort(dim=-1).values
            blocks.copy_(ordered.masked_fill_(ordered == sentinel, -1))
        return result

    bindings.replace(op, "forward", forward)


def _expand_before_engram(layer, args):
    # The 2-D embedding shortcut assumes block zero has no Engram. Expose the
    # residual streams to the normal injection path when a crop moves it there.
    from vllm.models.deepseek_v41.nvidia.ops.mhc import hc_expand

    if args[0].ndim == 2:
        return (hc_expand(args[0], layer.hc_mult), *args[1:])


def _bind_mhc(layers, undo):
    # SM90 selects a different mix below 49 rows. Keep the residual on
    # the same path for cold and cached prompts. Only mHC sees padding.
    def pad(module, args, output):
        return pad_rows(output)

    def attention(module, args):
        positions, x, *rest = args
        return positions, x[: len(positions)], *rest

    def experts(module, args):
        x, ids, *rest = args
        return x[: len(ids)], ids, *rest

    def finish(module, args, outputs):
        count = len(args[1])
        return tuple(t[:count] if t is not None else None for t in outputs)

    undo.callback(layers[0].engram.register_forward_hook(pad).remove)
    for layer in layers:
        # Overlap uses the unpadded position count and may wait for a
        # stream that the padded mHC path never enters during graph capture.
        undo.replace(layer, "mhc_stream", None)
        undo.callback(layer.attn.register_forward_pre_hook(attention).remove)
        undo.callback(layer.attn.register_forward_hook(pad).remove)
        undo.callback(layer.ffn.register_forward_pre_hook(experts).remove)
        undo.callback(layer.ffn.register_forward_hook(pad).remove)
    undo.callback(layers[-1].register_forward_hook(finish).remove)


def graph_resources(model, precision):
    """Identify private vLLM 0.35 SM90 tensors read by a captured text decoder."""
    from vllm.model_executor.kernels.linear.mxfp8.emulation import EmulationMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.humming import HummingMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingIndexedExperts
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.models.deepseek_v41.nvidia.quantization import DeferringMarlinExperts, MarlinMxfp4MoEMethod
    from vllm.platforms import current_platform

    mixed = precision == "mixed"
    if precision not in ("bf16", "mixed") or not current_platform.is_device_capability(90):
        raise ValueError("Unverified DeepSeek graph configuration")
    linear = HummingMxfp8LinearKernel if mixed else MarlinMxfp8LinearKernel
    experts = HummingIndexedExperts if mixed else DeferringMarlinExperts
    fields = ("w1_scale", "w2_scale", "g1_alphas", "g2_alphas") if mixed else ("w1_scale", "w2_scale")
    kernels, scales, locks = {}, {}, []
    for name, layer in model.named_modules():
        method = getattr(layer, "quant_method", None)
        if method is None or type(method) in (UnquantizedEmbeddingMethod, UnquantizedLinearMethod):
            continue
        if type(method) is ModelOptLinearMethod:
            kernel = method.kernel
            if type(kernel) not in (linear, EmulationMxfp8LinearKernel):
                raise ValueError("Unknown MXFP8 kernel")
            kernels[name] = type(kernel)
            if type(kernel) is HummingMxfp8LinearKernel:
                locks.append(kernel.locks.detach())
        elif type(method) is MarlinMxfp4MoEMethod:
            fused = method.moe_kernel.fused_experts
            quant = method.moe_quant_config
            if type(fused) is not experts or quant is not fused.quant_config:
                raise ValueError("Unknown MXFP4 expert configuration")
            if mixed:
                locks.append(fused.locks.detach())
            elif quant.g1_alphas is not None or quant.g2_alphas is not None:
                raise ValueError("Unexpected Marlin expert multiplier")
            for field in fields:
                scales[name, field] = getattr(quant, field).detach()
        else:
            raise ValueError("Unknown DeepSeek quantization method")
    if len(kernels) != 27 or len(scales) != 4 * len(fields) or len(locks) != (27 if mixed else 0):
        raise ValueError("Unknown DeepSeek decoder layout")
    return kernels, scales, locks


def setup_worker(model):
    """Restore the checkpoint hash in place. Close the returned stack to unbind."""
    language_model = getattr(model, "language_model", model)
    config = getattr(language_model, "config", None)
    if getattr(config, "model_type", None) != "deepseek_v41":
        return
    original = getattr(config, "original_layer_ids", None)
    layers = tuple(getattr(config, "engram_layer_ids", ()) or ())
    if not original or not layers:
        return
    source_layers = tuple(original[layer] for layer in layers)
    if layers == source_layers:
        return

    import vllm
    from packaging.version import Version

    if Version(vllm.__version__).release != (0, 35, 0):
        raise RuntimeError("DeepSeek V4.1 Engram layer remapping requires vLLM 0.35.0")
    from vllm.models.deepseek_v41.common.engram import compute_hash_multipliers

    state = language_model.model.engram_hash
    expected = compute_hash_multipliers(
        source_layers, config.engram_max_ngram_size, config.engram_compressed_vocab_size
    )
    if state is None or state.multipliers.shape != expected.shape or state.multipliers.dtype != expected.dtype:
        raise ValueError("DeepSeek V4.1 Engram worker layout disagrees with the checkpoint")
    binding = getattr(state, "_verl_engram_binding", None)
    if binding is not None:
        state.multipliers.copy_(expected)
        return binding
    with Bindings() as undo:
        bind_projections(language_model.model, undo)
        undo.callback(state.multipliers.copy_, state.multipliers.clone())
        state.multipliers.copy_(expected)
        if 0 in layers:
            hook = language_model.model.layers[0].register_forward_pre_hook(_expand_before_engram)
            undo.callback(hook.remove)
            _bind_mhc(language_model.model.layers, undo)
        for layer in language_model.model.layers:
            indexer = layer.attn.indexer
            if indexer is not None:
                bind_indexer(layer.attn, undo)
        undo.callback(delattr, state, "_verl_engram_binding")
        state._verl_engram_binding = undo.pop_all()
    return state._verl_engram_binding
