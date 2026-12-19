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

"""Bind DeepSeek V4.1 operator forwards while retaining the training VJPs."""

from dataclasses import replace
from itertools import accumulate

import torch

from .deepseek_v41_kernels import Runtime
from .replay import replay


def _publish(attention, pages, x, batch, state):
    """Expose the producer's compressed pages to the original CSA2 training graph."""
    from vllm import _custom_ops
    from vllm.models.deepseek_v41.common.ops import dequantize_and_gather_k_cache

    rows, length = x.shape[:2]
    compressed = x.new_zeros(rows, length, attention.head_dim)
    table, block_size = pages.by_name[attention.compressed_cache_prefix]
    lengths = torch.tensor(batch.lengths, device=x.device, dtype=torch.int32)
    dequantize_and_gather_k_cache(
        compressed, attention.kv_cache, lengths, None, table[:rows], block_size=block_size, offset=0
    )

    index = attention.indexer.k_cache
    table, block_size = pages.by_name[index.prefix]
    cu = torch.tensor(tuple(accumulate(batch.lengths, initial=0)), device=x.device, dtype=torch.int32)
    keys = torch.empty(sum(batch.lengths), 128, device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(keys.size(0), 4, device=x.device, dtype=torch.uint8)
    _custom_ops.cp_gather_indexer_k_quant_cache(
        index.kv_cache.view(-1, block_size, 132), keys, scales, table[:rows], cu
    )
    state.index_keys = torch.nn.utils.rnn.pad_sequence(
        (keys.float() * scales.view(torch.float32)).to(x.dtype).split(batch.lengths), batch_first=True
    )
    state.compress_ratio = 1
    return compressed


def _fixed_indexer(x, query_latent, kv_latent, freqs, group_freqs, state, offset):
    """The indexer is frozen. Replay gradients with exactly the forward selection."""
    return state.topk_indices, None


def _attention(module, block, runtime):
    original = module.forward
    role = module.role
    if role.compress_ratio not in (0, 1):
        raise NotImplementedError("DeepSeek V4.1 operator replay supports SWA and ratio-one CSA2")
    if role.is_index_source:
        indexer = module.core_attention.indexer
        if any(p.requires_grad for p in indexer.parameters()):
            raise ValueError("DeepSeek V4.1 inference alignment requires a frozen indexer")
        runtime.bindings.replace(indexer, "forward", _fixed_indexer)

    def forward(x, state):
        layout = state.layout
        length = x.size(1)
        shared = role.compress_ratio and not role.is_kv_source
        inputs = (x, state.compressed_kv) if shared else (x,)
        # Keep only the input layout and immutable discrete choices for backward.
        choice = replace(state, compressed_kv=None)

        def fast(normalized, *kv):
            bank = runtime.kernels
            batch = runtime.bindings.batch
            attention = bank.layers[block].attn
            tokens = layout.sequence(normalized).flatten(0, 1)
            result = torch.zeros_like(tokens)
            if role.is_index_source:
                selected = bank.topk.new_full((tokens.size(0), 1, bank.topk.size(-1)), -1)
            elif role.compress_ratio:
                selected = layout.sequence(state.topk_indices).squeeze(1)
                selected = torch.where(selected >= 0, selected - length, -1).int()
            if role.is_candidate_source:
                candidates = bank.candidates.new_full((tokens.size(0), 1, bank.candidates.size(-1)), -1)
            if role.uses_candidates:
                candidates = layout.sequence(state.candidates).squeeze(1)
            for phase in runtime.phases:
                ids = phase.indices
                positions, context = bank.pages.context(phase)
                if role.compress_ratio and not role.is_index_source:
                    bank.topk[: ids.numel()].copy_(selected.index_select(0, ids))
                if role.uses_candidates:
                    bank.candidates[: ids.numel()].copy_(candidates.index_select(0, ids))
                with context:
                    output = attention(positions, tokens.index_select(0, ids), None)
                result.index_copy_(0, ids, output)
                if role.is_index_source:
                    selected[:, 0].index_copy_(0, ids, bank.topk[: ids.numel()])
                if role.is_candidate_source:
                    candidates[:, 0].index_copy_(0, ids, bank.candidates[: ids.numel()])
            if role.is_candidate_source:
                state.candidates = layout.documents(candidates)
            if role.is_index_source:
                local = layout.documents(selected).long()
                state.topk_indices = torch.where(local >= 0, local + length, -1)
                choice.topk_indices = state.topk_indices
            y = layout.documents(result[:, None])
            if role.is_kv_source:
                return y, _publish(attention, bank.pages, normalized, batch, state)
            return y

        def native(normalized, *kv):
            local = replace(choice, compressed_kv=kv[0] if shared else None)
            y = original(normalized, local)
            return (y, local.compressed_kv) if role.is_kv_source else y

        result = replay(fast, native, *inputs, parameters=(p for p in module.parameters() if p.requires_grad))
        if role.is_kv_source:
            result, state.compressed_kv = result
        return result

    runtime.bindings.replace(module, "forward", forward)


def _phased(runtime, run, *inputs):
    """Gather each prefill/decode boundary and restore its packed token order."""
    outputs = []
    for phase in runtime.phases:
        rows = phase.indices
        values = run(*(x.index_select(0, rows).squeeze(1) for x in inputs))
        if not outputs:
            outputs = [v.new_zeros(len(inputs[0]), *v.shape[1:]) for v in values]
        for dest, value in zip(outputs, values, strict=True):
            dest.index_copy_(0, rows, value)
    return tuple(output.unsqueeze(1) for output in outputs)


def _engram(module, block, runtime):
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import ops

    original = module.forward
    params = tuple(p for p in module.parameters() if p.requires_grad)
    sizes = module.primes.flatten()
    offsets = sizes.cumsum(0) - sizes

    def forward(streams, input_ids, layout):
        # Hash each document separately, then convert table-local rows to
        # the concatenated address space used by the worker.
        mapped = module.token_map[input_ids]
        rows = ops.ngram_hash_rows(mapped, module.multipliers, module.primes, module.pad_id)
        addresses = layout.sequence(rows + offsets).int()

        def inject(x, ids):
            layer = runtime.kernels.layers[block].engram
            layer.prepare_embeddings(ids)
            y = layer(x.view(len(x), module.n, -1), ids)
            return (y.flatten(1),)

        def fast(x):
            return _phased(runtime, inject, x, addresses)[0]

        return replay(fast, lambda x: original(x, input_ids, layout), streams, parameters=params)

    runtime.bindings.replace(module, "forward", forward)


def _output(module, runtime):
    from vllm import _custom_ops
    from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton

    original = module.forward

    def collapse(x, pre):
        hidden = hc_collapse_triton(x.view(len(x), module.n, -1), pre)
        # The actor has no worker IR dispatch context. Select the same
        # CUDA implementation that vLLM uses for this BF16 head.
        output = torch.empty_like(hidden)
        _custom_ops.rms_norm(output, hidden, module.weight, module.eps)
        return (output,)

    def fast(x, pre):
        return _phased(runtime, collapse, x, pre)[0]

    def forward(streams, pre_mix):
        return replay(fast, original, streams, pre_mix, parameters=(module.weight,))

    runtime.bindings.replace(module, "forward", forward)


def _hyper(layer, norm, shifted, runtime):
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import kernels, ops
    from vllm.model_executor.kernels.mhc.tilelang import mhc_post_tilelang
    from vllm.models.deepseek_v41.nvidia.ops.mhc import _ampere_mhc, mhc_pre_delayed_ampere
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc import mhc_post_collapse

    hc = layer.hyper_connection
    n = hc.n
    impl = kernels if hc.fused else ops
    normalize = norm.forward
    params = (*hc.parameters(), *norm.parameters())

    def collapse(x, pre):
        scales = torch.cat((hc.alpha_pre, hc.alpha_post, hc.alpha_res))
        post, comb, hidden, following = mhc_pre_delayed_ampere(
            x.view(len(x), n, -1),
            hc.mapping_proj.weight,
            scales,
            hc.bias,
            hc.norm_eps,
            hc.eps,
            hc.eps,
            2.0,
            hc.sinkhorn_iterations,
            pre_mix=pre,
            norm_weight=norm.weight,
            norm_eps=hc.norm_eps,
        )
        return hidden, following, post.squeeze(-1), comb

    def native_pre(x, pre):
        following, post, comb = impl.hyper_connection_mixes(
            x,
            hc.mapping_proj(),
            hc.bias,
            hc.alpha_pre,
            hc.alpha_post,
            hc.alpha_res,
            n,
            hc.norm_eps,
            hc.eps,
            hc.sinkhorn_iterations,
        )
        hidden = normalize(impl.aggregate_streams(x, pre, n))
        return hidden, following, post, comb

    def mix(y, x, post, comb):
        residual = x.view(len(x), n, -1)
        # Between sublayers the worker fuses the stream update with the
        # next collapse. The final update always uses the standalone kernel.
        if shifted and _ampere_mhc(residual, norm.weight):
            mixed, _, _ = mhc_post_collapse(y, residual, post, comb, None, norm.weight, hc.norm_eps)
        else:
            mixed = mhc_post_tilelang(y, residual, post.unsqueeze(-1), comb)
        return (mixed.flatten(1),)

    def fast_pre(x, pre):
        return _phased(runtime, collapse, x, pre)

    def fast_post(*inputs):
        return _phased(runtime, mix, *inputs)[0]

    def native_post(y, x, post, comb):
        return impl.mix_streams(y, x, post, comb, n)

    def update(*inputs):
        return replay(fast_post, native_post, *inputs)

    def forward(streams, pre_mix, branch, recompute=None):
        hidden, following, post, comb = replay(fast_pre, native_pre, streams, pre_mix, parameters=params)
        inputs = branch(hidden), streams, post, comb
        if recompute is not None and not recompute.is_block_end:
            return recompute.checkpoint(update, *inputs), following
        return update(*inputs), following

    # Normalization participates in the same VJP as stream collapse.
    runtime.bindings.replace(norm, "forward", lambda x: x)
    runtime.bindings.replace(hc, "forward", forward)


def bind(model, bindings):
    """Install one independent set of kernels per local policy instance."""
    from vllm.models.deepseek_v41.nvidia.ops.mhc import prepare_ampere_mhc, use_ampere_mhc

    runtime = Runtime(model, bindings)
    if use_ampere_mhc():
        prepare_ampere_mhc(model.config.hidden_size)
    layers = model.decoder.layers
    for i, layer in enumerate(layers):
        inner = layer.inner_layer
        if i % 2 == 0:
            if layer.engram is not None:
                _engram(layer.engram, i // 2, runtime)
            _attention(inner.self_attention, i // 2, runtime)
            norm = inner.input_layernorm
        else:
            norm = inner.pre_mlp_layernorm
        shifted = i + 1 < len(layers) and getattr(layers[i + 1], "engram", None) is None
        _hyper(layer, norm, shifted, runtime)
    _output(model.decoder.final_norm, runtime)
