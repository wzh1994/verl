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
from contextlib import ExitStack
from itertools import pairwise

import torch

from verl.utils.distributed.device import get_torch_device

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


def _attention_layout(x):
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    if is_forward_context_available():
        for metadata in (get_forward_context().attn_metadata or {}).values():
            if isinstance(metadata, DeepseekSparseSWAMetadata):
                if metadata.num_decode_tokens + metadata.num_prefill_tokens == len(x):
                    return metadata
                break
    return None


def _marlin_projection(original, *, capture=False):
    def project(layer, x, bias=None, *, defer=False):
        if ".ffn.shared_experts." in layer.prefix:
            # The enclosing MoE already dispatches one document tile at a time.
            return original(layer, x, bias)
        if ".engram." in layer.prefix:
            # Teacher forcing passes one prompt at a time, with decode
            # requests grouped together. Mirror it for physical mixed steps.
            layout = _attention_layout(x)
            boundaries = []
            if layout is not None and layout.num_prefills:
                stop = layout.num_decodes + layout.num_prefills
                boundaries = layout.query_start_loc_cpu[max(1, layout.num_decodes) : stop].tolist()
            chunks = []
            offset = 0
            for stop in (*boundaries, len(x)):
                values = x[offset:stop]
                tail = len(values) % 128
                # Join all projections once. A short suffix uses the
                # decode schedule and must stay outside the padded tiles.
                end = len(values) - (tail if tail <= 4 else 0)
                if end:
                    for piece in values[:end].split(64):
                        chunks.append(original(layer, pad_rows(piece), bias)[: len(piece)])
                if end < len(values):
                    chunks.append(original(layer, values[end:], bias))
                offset = stop
            if defer and len(chunks) > 1:
                return chunks
            return chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        layout = _attention_layout(x) if ".attn." in layer.prefix else None
        if layout is None:
            return _project(lambda rows: original(layer, rows, bias), x)

        # Cache hits always skip complete 128-token tiles. Keep each prompt's
        # final tile on the same schedule even when another request is decoding.
        decode = layout.num_decode_tokens
        if decode == len(x):
            return original(layer, x, bias)
        parts = [original(layer, x[:decode], bias)] if decode else []
        end = layout.num_decodes + layout.num_prefills
        offsets = layout.query_start_loc_cpu[layout.num_decodes : end + 1].tolist()
        for begin, stop in pairwise(offsets):
            for tile in x[begin:stop].split(128):
                rows = len(tile)
                if rows % 64:
                    tile = torch.nn.functional.pad(tile, (0, 0, 0, -rows % 64))
                parts.append(original(layer, tile, bias)[:rows])
        if defer and len(parts) > 1:
            return parts
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    if not capture:
        return project
    cache = _PrefillGraphs()

    def apply(layer, x, bias=None):
        if bias is not None or ".ffn." in layer.prefix:
            return project(layer, x, bias)
        # Concatenating the captured tiles also gives the caller private storage.
        result = cache.run(lambda values: project(layer, values, defer=True), x)
        return torch.cat(result) if isinstance(result, list) else result

    return apply


def _short_tiles(x, shared):
    if not shared:
        layout = _attention_layout(x)
        if layout is not None and layout.num_decode_tokens:
            yield 0, layout.num_decode_tokens
        return

    from .worker import _prefill_boundaries

    # Worker and actor may see a prompt suffix alone after a prefix hit.
    # Match its short projection even when it follows full prompt tiles.
    start = 0
    for stop in (*_prefill_boundaries(), len(x)):
        tail = (stop - start) % 128
        if 0 < tail <= 4:
            yield stop - tail, stop
        start = stop


def _humming_projection(kernel, options, shared):
    from vllm.model_executor.layers.quantization.utils.humming.linear import get_live_param
    from vllm.platforms import current_platform
    from vllm.utils.humming import get_heuristics_config, humming_forward

    original = kernel.apply_weights
    config = kernel.layer_config
    # Fix the CTA shape for every decode row. Warp-local K splits then
    # reduce in a fixed order without a stream-K race across CTAs.
    decode_options = dict(options, use_batch_invariant=False)
    tuning = dict(get_heuristics_config(layer_config=config, shape_m=4, **decode_options), use_stream_k=False)
    if (
        current_platform.is_device_capability(90)
        and config.shape_n <= 8192
        and not (config.shape_n % 64 or config.shape_k % 128)
    ):
        # Supply more CTAs for narrow MXFP8 projections while keeping all
        # partial sums for a given output in the same block.
        tuning.update(
            block_shape=(8, 64, 128),
            warp_shape=(8, 32, 32),
            mma_type="mma",
            num_ctas_per_sm=1,
            num_stages=4,
            use_warp_spec=False,
            use_tma=False,
        )

    def project(layer, x, bias):
        mode = config.input_quant_mode
        return humming_forward(
            config,
            inputs=x,
            weight=layer.weight,
            weight_scale=get_live_param(layer, "weight_scale"),
            zero_point=get_live_param(layer, "zero_point"),
            bias=get_live_param(layer, "zero_bias" if bias is None else "bias"),
            weight_scale_2=get_live_param(layer, "weight_scale_2"),
            input_scale=get_live_param(layer, "input_scale") if mode.should_quantize else None,
            input_scale_2=get_live_param(layer, "input_scale_2") if mode.has_secondary_scale else None,
            hadamard_block_size=layer.weight_schema.hadamard_block_size,
            locks=kernel.locks,
            compute_config=decode_options,
            tuning_config=tuning,
        )

    def apply(layer, x, bias=None):
        parts = []
        offset = 0
        for begin, end in _short_tiles(x, shared):
            if begin > offset:
                parts.append(original(layer, x[offset:begin], bias))
            parts.append(project(layer, x[begin:end], bias))
            offset = end
        if not parts:
            return original(layer, x, bias)
        if offset < len(x):
            parts.append(original(layer, x[offset:], bias))
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    return apply


def _capture_prefill(original, x, input_ids=None, *, pool=None):
    """Capture a complete projection or FFN locally to this worker binding."""
    inputs = (x,) if input_ids is None else (x, input_ids)
    # Warm this shape on vLLM's stream, which owns the Marlin locks.
    first = original(*inputs)
    buffers = tuple(torch.empty_like(value) for value in inputs)
    graph = get_torch_device().CUDAGraph()
    with ExitStack() as capture:
        if input_ids is not None:
            # Give the MoE router's split-K GEMM a workspace in this graph's
            # pool. Evicting another graph can free the eager cuBLAS workspace
            # and leave replay writing partial sums into a live mHC residual.
            torch._C._cuda_clearCublasWorkspaces()
            capture.callback(torch._C._cuda_clearCublasWorkspaces)
        graph.capture_begin(pool=pool, capture_error_mode="thread_local")
        capture.callback(graph.capture_end)
        result = original(*buffers)

    def run(*inputs):
        for buffer, value in zip(buffers, inputs, strict=True):
            buffer.copy_(value)
        graph.replay()
        return result if isinstance(result, list) else result.clone()

    return first, graph, run


class _PrefillGraphs:
    """Bounded worker-only cache. Rebuild after each decoder recapture."""

    def __init__(self):
        self.graphs = {}
        self.stale = False

    def run(self, original, x, *args):
        device = get_torch_device()
        if device.is_current_stream_capturing():
            # CUDA forbids destroying a graph inside an enclosing capture.
            self.stale = True
            return original(x, *args)
        if self.stale:
            self.graphs.clear()
            self.stale = False
        layout = _attention_layout(x) if 4 < len(x) <= 2048 else None
        if layout is None or not layout.num_prefills:
            return original(x, *args)
        stop = layout.num_decodes + layout.num_prefills + 1
        lengths = tuple(layout.query_start_loc_cpu[:stop].tolist())
        inputs = (x, *args)
        key = (
            device.current_stream().__cuda_stream__()[1],
            tuple((value.shape, value.dtype) for value in inputs),
            layout.num_decodes,
            lengths,
        )
        if key not in self.graphs:
            pool = None
            if len(self.graphs) == 3:
                oldest = next(iter(self.graphs))
                # Drop the replay buffers but keep the retired graph's pool
                # alive until its replacement takes ownership on the same stream.
                retired = self.graphs.pop(oldest)[0]
                if oldest[0] == key[0]:
                    pool = retired.pool()
            result, graph, replay = _capture_prefill(original, *inputs, pool=pool)
            self.graphs[key] = graph, replay
            return result
        return self.graphs[key][1](*inputs)


def _marlin_moe(original):
    cache = _PrefillGraphs()

    def forward(hidden_states, input_ids=None, mega_gate_metadata=None):
        if input_ids is None or mega_gate_metadata is not None:
            return original(hidden_states, input_ids, mega_gate_metadata)
        return cache.run(original, hidden_states, input_ids)

    return forward


def _decode_sparse(layer, q, kv_cache, swa_metadata, attn_metadata, swa_only, output):
    """Keep vLLM's sparse MLA decode reduction independent of the CUDA graph bucket."""
    from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.sparse_mla import KEYS, sparse_mla

    rows = swa_metadata.num_decode_tokens
    window = swa_metadata.decode_swa_indices.view(rows, -1)
    width = window.size(1)
    selected = lengths = None
    if not swa_only:
        selected, lengths = compute_global_topk_indices_and_lens(
            layer.topk_indices_buffer[:rows],
            swa_metadata.token_to_req_indices,
            attn_metadata.block_table[: swa_metadata.num_decodes],
            attn_metadata.block_size // layer.compress_ratio,
            swa_metadata.is_valid_token[:rows],
        )
        width += selected.size(1)

    # vLLM fills a wave of CTAs across the batch. Adding a padding row can
    # combine adjacent key chunks and change the softmax merge for every row.
    heads = layer.n_local_heads
    sparse_mla(
        q[:, :heads],
        layer.swa_cache_layer.kv_cache,
        window,
        swa_metadata.decode_swa_lens,
        kv_cache,
        selected,
        lengths,
        layer.attn_sink[:heads],
        layer.scale,
        None,
        None,
        output[:, :heads],
        splits=(width + KEYS - 1) // KEYS,
        v4_records=True,
    )


def bind_projections(model, bindings):
    """Match the GEMM schedules across cold prefill, cache hits and teacher forcing."""
    from functools import partial

    from vllm.model_executor.kernels.linear.mxfp8.humming import HummingMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingIndexedExperts
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
    from vllm.models.deepseek_v4.compressor import DeepseekV4CompressorKVScoreLinear
    from vllm.models.deepseek_v41.nvidia.model import DeepseekV4MoE
    from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.attention import DeepseekV41HopperAttention
    from vllm.utils.humming import get_heuristics_config

    dense = routed = 0
    for layer in model.modules():
        if isinstance(layer, DeepseekV41HopperAttention):
            bindings.replace(layer, "_forward_decode", partial(_decode_sparse, layer))
        if isinstance(layer, DeepseekV4CompressorKVScoreLinear):
            # The FP32 accumulator bypasses the generic unquantized method.
            bindings.replace(layer, "forward", partial(_project, layer.forward))
        if isinstance(layer, DeepseekV4MoE):
            quant = layer.experts.routed_experts.quant_method
            experts = quant.moe_kernel.fused_experts
            if isinstance(experts, MarlinExperts):
                from .deepseek_v41_marlin import grouped_experts

                bindings.replace(experts, "apply", grouped_experts(experts.apply))
                if hasattr(model, "engram_hash"):
                    bindings.replace(layer, "forward", _marlin_moe(layer.forward))
        method = getattr(layer, "quant_method", None)
        if method is not None and isinstance(
            model.layers[0].ffn.experts.routed_experts.quant_method.moe_kernel.fused_experts, MarlinExperts
        ):
            from .deepseek_v41_marlin import bind_small_linear

            bind_small_linear(layer, method, bindings)
        kernel = getattr(method, "kernel", None)
        if isinstance(kernel, MarlinMxfp8LinearKernel):
            projection = _marlin_projection(kernel.apply_weights, capture=hasattr(model, "engram_hash"))
            bindings.replace(kernel, "apply_weights", projection)
        if isinstance(kernel, HummingMxfp8LinearKernel):
            options = json.loads(kernel.compute_config)
            options["use_batch_invariant"] = True
            bindings.replace(kernel, "compute_config", json.dumps(options))
            shared = ".ffn.shared_experts." in layer.prefix
            if shared or ".attn." in layer.prefix:
                bindings.replace(kernel, "apply_weights", _humming_projection(kernel, options, shared))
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

    def __init__(self, max_length, capacity=0):
        super().__init__()
        self.max_length = max_length
        self.capacity = capacity
        self.ordered_rows = 0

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
        # With all blocks included, the producer only needs physical IDs
        # and the -inf mask. Keep their order for the compact consumer.
        if func is torch.Tensor.topk and self.capacity and len(args) == 2 and kwargs == {"dim": -1}:
            scores, k = args
            if (
                scores.ndim == 2
                and k == scores.shape[1]
                and 0 < k <= min(256, self.capacity)
                and scores.is_cuda
                and scores.dtype == torch.float32
                and scores.is_contiguous()
            ):
                from .deepseek_v41_index import compact

                self.ordered_rows += len(scores)
                return compact(scores)
        if func is torch.ops._C.top_k_per_row_prefill:
            scores, start, end, output, _, _, _, k = args
        elif func is torch.ops._C.top_k_per_row_decode:
            scores, _, end, output, _, _, _, k = args
            end = end.flatten()
        elif func in (torch.ops._C.cooperative_topk, torch.ops._C.persistent_topk):
            scores, end, output, _, k, _ = args
            end = end.flatten()
        else:
            return func(*args, **(kwargs or {}))

        # Decode rows always start at zero. Their scratch width can be much
        # larger than the maximum number of live keys in any document.
        if func is not torch.ops._C.top_k_per_row_prefill:
            scores = scores[:, : self.max_length]
            if scores.is_cuda:
                from .deepseek_v41_index import decode

                if decode(scores, end, output, k):
                    return
            start = torch.zeros_like(end)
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
        capacity = op.candidate_blocks.size(1) if op.candidate_write else 0
        with _StableSelection(op.max_model_len, capacity) as selection:
            result = original(*args, **kwargs)
        if op.candidate_write and selection.ordered_rows != args[0].size(0):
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
        if (
            1 <= len(output) <= 4
            and output.is_cuda
            and output.is_contiguous()
            and get_torch_device().is_current_stream_capturing()
        ):
            from .deepseek_v41_mhc import pad_decode

            return pad_decode(output)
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
        # Padded residuals exceed the SM90 small-row limit. Use the
        # matching TileLang pre-mix also for the first Engram layer so
        # every FULL-graph wait has a producer on the coefficient stream.
        undo.replace(layer, "ampere_mhc", False)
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
