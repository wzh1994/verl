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


def bind(model, bindings):
    """Install one independent set of kernels per local policy instance."""
    runtime = Runtime(model, bindings)
    for block, layer in enumerate(model.decoder.layers[::2]):
        _attention(layer.inner_layer.self_attention, block, runtime)
