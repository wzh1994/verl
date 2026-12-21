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
"""Qwen4-Exp text-policy operators for single-rank vLLM alignment."""

from itertools import accumulate

import torch


def _linear(x, weight):
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    return linear_batch_invariant(x, weight)


def _gdn_projections(module, x):
    # MCore stores Q,K,V,Z (and B,A) within each key-head group. vLLM
    # consumes one contiguous range for each projection across all groups.
    heads = module.num_key_heads
    key_width = module.key_head_dim
    value_width = module.v_dim // heads
    qkv_widths = (key_width, key_width, value_width)
    projected = _linear(x, module.in_proj_qkvz.weight).unflatten(-1, (heads, -1))
    q, k, v, z = projected.split((*qkv_widths, value_width), dim=-1)
    qkv = torch.cat([t.flatten(1) for t in (q, k, v)], dim=-1)
    gates = _linear(x, module.in_proj_ba.weight).unflatten(-1, (heads, -1))
    b, a = (t.flatten(1).contiguous() for t in gates.chunk(2, dim=-1))
    grouped = module.conv1d.weight.squeeze(1).unflatten(0, (heads, -1))
    conv = torch.cat([t.flatten(0, 1) for t in grouped.split(qkv_widths, dim=1)])
    return qkv, z.reshape(-1, module.value_head_dim), b, a, conv


class _GDNState:
    """Per-request convolution and recurrent slots, with slot zero reserved by vLLM."""

    def __init__(self, module, conv, count):
        self.module = module
        self.kernel = conv
        self.log_decay = module.A_log.float()
        self.conv = conv.new_zeros(count + 1, conv.size(1) - 1, conv.size(0)).transpose(1, 2)
        self.ssm = self.log_decay.new_zeros(
            count + 1, module.num_value_heads, module.value_head_dim, module.key_head_dim
        )
        self.slots = torch.arange(1, count + 1, dtype=torch.int32, device=conv.device)

    def prefill(self, qkv, b, a, lengths, *, continuing=False):
        from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import gdn_prefill_conv
        from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule

        cu = torch.tensor(list(accumulate(lengths, initial=0)), device=qkv.device, dtype=torch.int32)
        tensors = gdn_prefill_conv(
            qkv,
            self.kernel,
            self.conv,
            query_start_loc=cu,
            cache_indices=self.slots,
            has_initial_state=torch.full_like(self.slots, continuing, dtype=torch.bool),
            a=a,
            b=b,
            A_log=self.log_decay,
            dt_bias=self.module.dt_bias,
            num_k_heads=self.module.num_key_heads,
            head_dim=self.module.key_head_dim,
        )
        output, state = chunk_gated_delta_rule(
            *(t.unsqueeze(0) for t in tensors),
            initial_state=self.ssm[1:],
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=False,
        )
        self.ssm[1:].copy_(state)
        return output.squeeze(0)

    def decode(self, qkv, b, a, slots):
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
        from vllm.third_party.flash_linear_attention.ops import fused_recurrent_gated_delta_rule_packed_decode

        mixed = causal_conv1d_update(qkv, self.conv, self.kernel, activation="silu", conv_state_indices=slots)
        out = mixed.new_empty(mixed.size(0), 1, self.module.num_value_heads, self.module.value_head_dim)
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed,
            a=a,
            b=b,
            A_log=self.log_decay,
            dt_bias=self.module.dt_bias,
            scale=self.module.key_head_dim**-0.5,
            initial_state=self.ssm,
            out=out,
            ssm_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
        )
        return out.squeeze(1)


def _gdn_norm(weight, eps, activation, x, z):
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import layer_norm_fwd_kernel

    width = x.shape[-1]
    inputs = x.reshape(-1, width)
    gate = z.reshape_as(inputs)
    output = torch.empty_like(inputs)
    # Pin the prefill reduction tile. The default changes rows_per_block for
    # short decodes, which can change a BF16 bit before the output projection.
    rows = len(inputs)
    layer_norm_fwd_kernel[((rows + 3) // 4, 1)](
        inputs,
        output,
        weight,
        None,
        gate,
        None,
        inputs.new_empty(rows, dtype=torch.float32),
        inputs.stride(0),
        output.stride(0),
        gate.stride(0),
        width,
        rows,
        width,
        eps,
        BLOCK_N=width,
        ROWS_PER_BLOCK=4,
        NORM_BEFORE_GATE=True,
        IS_RMS_NORM=True,
        ACTIVATION=activation,
        num_warps=1,
    )
    return output.reshape_as(x)


def _phases(batch, device):
    """Teacher-forced THD rows and their active recurrent slots, excluding padding."""
    prompts = batch.prompt_lengths
    offsets = list(accumulate(batch.padded_lengths, initial=0))[:-1]
    spans = [torch.arange(start, start + n, device=device) for start, n in zip(offsets, prompts, strict=True)]
    yield torch.cat(spans), None
    remaining = [n - p for n, p in zip(batch.lengths, prompts, strict=True)]
    for step in range(max(remaining)):
        active = [i for i, n in enumerate(remaining) if step < n]
        rows = [offsets[i] + prompts[i] + step for i in active]
        yield torch.tensor(rows, device=device), active


def _gdn(module, hidden, batch):
    x = hidden.squeeze(1)
    qkv, z, b, a, kernel = _gdn_projections(module, x)
    state = _GDNState(module, kernel, len(batch.prompt_lengths))
    output = x.new_zeros(len(x), module.num_value_heads, module.value_head_dim)
    phases = _phases(batch, x.device)
    rows, _ = next(phases)
    output[rows] = state.prefill(qkv[rows], b[rows], a[rows], batch.prompt_lengths)
    for rows, active in phases:
        output[rows] = state.decode(qkv[rows], b[rows], a[rows], state.slots[active])
    gated = _gdn_norm(
        module.out_norm.weight, module.config.layernorm_epsilon, module.config.output_gate_type, output, z
    )
    return _linear(gated.reshape(len(x), -1), module.out_proj.weight).unsqueeze(1)


def _bind_gdn(module, bindings):
    from .replay import replay

    native = module.forward

    def forward(hidden_states, **kwargs):
        batch = bindings.batch
        out = replay(
            lambda x: _gdn(module, x, batch),
            lambda x: native(hidden_states=x, **kwargs)[0],
            hidden_states,
            parameters=tuple(p for p in module.parameters() if p.requires_grad),
        )
        return out, None

    bindings.replace(module, "forward", forward)


def _qsa_prepare(module, x, lengths, cos_sin):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare

    cfg = module.config
    dim, groups = cfg.kv_channels, cfg.num_query_groups
    ratio = cfg.indexer_compress_ratio
    projected = _linear(x, module.linear_qkv.weight).unflatten(-1, (groups, -1))
    parts = projected.split((projected.size(-1) - 2 * dim, dim, dim), dim=-1)
    qkv = torch.cat([p.flatten(1) for p in parts], dim=-1)
    indexer = module.indexer
    index_dim, heads = cfg.indexer_head_dim, cfg.indexer_n_heads
    index_q, index_k = _linear(x, indexer.index_qk_proj.weight).split((heads * index_dim, index_dim), dim=-1)

    # A private page table lives for this invocation. The teacher knows every
    # token, so all completed groups can be pooled in one causal traversal.
    page = 128
    pages = (max(lengths) + page - 1) // page
    total = len(lengths) * pages
    table = torch.arange(total, dtype=torch.int32, device=x.device).view(len(lengths), pages)
    cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32, device=x.device)
    pos = torch.cat([torch.arange(n, device=x.device) for n in lengths])
    docs = torch.arange(len(lengths), device=x.device)
    doc = docs.repeat_interleave(cu.diff(), output_size=len(x))
    slots = doc * (page * pages) + pos
    completed = (pos + 1) % ratio == 0
    compressed_slots = torch.where(completed, slots // ratio, -1)
    # vLLM reserves one work item even for a document shorter than a group.
    work = [(i, block) for i, n in enumerate(lengths) for block in range(max(1, n // ratio))]
    index_query = x.new_empty(len(x), heads, index_dim)
    compressed = x.new_zeros(total, page // ratio, 1, index_dim)
    kv = x.new_empty(total, page, groups, 2 * dim)
    query, gate = qsa_prepare(
        index_q,
        index_k,
        pos,
        cos_sin,
        indexer.q_layernorm.weight,
        indexer.k_layernorm.weight,
        cfg.layernorm_epsilon,
        index_query,
        x.new_zeros(len(lengths), ratio, index_dim),
        torch.where(pos + ratio >= cu.diff()[doc], doc * ratio + pos % ratio, -1),
        docs.int()[:, None],
        cu,
        pos.int(),
        compressed,
        compressed_slots,
        torch.tensor(work, dtype=torch.int32, device=x.device),
        compress_ratio=ratio,
        mrope_section=None,
        rope_pos_offset=None,
        main_qkv=qkv,
        main_q_norm_weight=module.q_layernorm.weight,
        main_k_norm_weight=module.k_layernorm.weight,
        main_eps=cfg.layernorm_epsilon,
        main_kv_cache=kv,
        main_slot_mapping=slots,
        main_k_scale=1.0,
        main_v_scale=1.0,
    )
    return query, gate, kv, index_query, compressed, table, pos.int(), doc.int()


class _StableSelection(torch.overrides.TorchFunctionMode):
    """Make vLLM's SM90 top-k deterministic inside one QSA indexer call."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func not in (torch.ops._C.persistent_topk, torch.ops._C.cooperative_topk):
            return func(*args, **(kwargs or {}))
        logits, visible, blocks, _, k, width = args
        if (
            k == 512
            and width <= 1024
            and logits.is_cuda
            and logits.dtype == torch.float32
            and logits.stride(1) == blocks.stride(1) == 1
        ):
            from .qwen4_exp_selection import select

            return select(logits, visible, blocks)
        columns = torch.arange(k, device=logits.device, dtype=blocks.dtype)
        ranked = columns
        # Keep chronological order until a block must be discarded. Causal
        # tails are expanded independently by vLLM and never enter the sort.
        if width > k:
            ids = torch.arange(width, device=logits.device)
            valid_scores = logits.masked_fill(ids >= visible[:, None], -torch.inf)
            order = torch.argsort(valid_scores, dim=1, descending=True, stable=True)
            ranked = torch.where(visible[:, None] > k, order[:, :k], columns)
        blocks.copy_(torch.where(columns < visible[:, None], ranked, -1))


def _qsa(module, hidden, batch, cos_sin):
    with _StableSelection():
        return _paged_attention(module, hidden, batch, cos_sin)


def _prefill_rows(kv_heads, query, selected, docs, gate):
    # On SM90 vLLM 0.35 splits K for <=2048 row/head pairs. Keep its
    # unsplit prefill reduction even when a prefix hit shortens a request.
    padding = 2048 // kv_heads + 1 - len(query)
    if padding <= 0:
        return query, selected, docs, gate

    def extend(tensor):
        return torch.nn.functional.pad(tensor, (0, 0) * (tensor.ndim - 1) + (0, padding))

    # The last column of each padded selection is its valid count (zero).
    return extend(query), extend(selected), extend(docs), extend(gate)


def _paged_attention(module, hidden, batch, cos_sin):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        expand_qsa_block_indices,
        qsa_select_paged_decode,
        qsa_select_paged_prefill,
    )

    lengths, prompts = batch.lengths, batch.prompt_lengths
    starts = list(accumulate(batch.padded_lengths, initial=0))[:-1]
    valid = torch.cat([torch.arange(s, s + n, device=hidden.device) for s, n in zip(starts, lengths, strict=True)])
    x = hidden[valid, 0]
    q, gate, kv, index_q, compressed, table, pos, doc = _qsa_prepare(module, x, lengths, cos_sin)
    cfg = module.config
    budget, ratio = cfg.indexer_budget, cfg.indexer_compress_ratio
    visible = (pos + 1) // ratio
    selected = pos.new_full((len(x), budget + ratio), -1)
    out = torch.empty_like(q)
    prompt_rows = pos < pos.new_tensor(prompts)[doc.long()]
    prompt_cu = pos.new_tensor(list(accumulate(prompts, initial=0)))
    num_decodes = max(n - p for n, p in zip(lengths, prompts, strict=True))
    for step in range(-1, num_decodes):
        prefill = step < 0
        rows = prompt_rows if prefill else pos == pos.new_tensor(prompts)[doc.long()] + step
        row_docs = doc[rows]
        blocks = pos.new_empty(len(row_docs), budget // ratio)
        if prefill:
            qsa_select_paged_prefill(
                index_q[rows],
                compressed,
                table,
                prompt_cu,
                visible[rows],
                budget,
                ratio,
                max(prompts),
                blocks,
                max(prompts),
            )
        else:
            qsa_select_paged_decode(
                index_q[rows], compressed, table[row_docs.long()], visible[rows], budget, ratio, 1, blocks
            )
        packed = selected[rows]
        expand_qsa_block_indices(blocks, pos[rows], visible[rows], ratio, budget, packed)
        selected[rows] = packed
        query, weights = q[rows], gate[rows]
        count = len(query)
        if prefill:
            query, packed, row_docs, weights = _prefill_rows(kv.shape[2], query, packed, row_docs, weights)
        out[rows] = qsa_sparse_paged_attention(
            query, *kv.chunk(2, dim=-1), packed, table, row_docs, use_prefill_config=prefill, output_gate=weights
        )[:count]

    # The last column carries a count. Convert local token ids to the
    # original padded THD coordinate system for the training backward.
    indices = selected.new_full((len(hidden), selected.size(1)), -1, dtype=torch.long)
    offsets = pos.new_tensor(starts)[doc.long(), None]
    columns = torch.arange(selected.size(1) - 1, device=x.device)
    indices[valid, :-1] = torch.where(columns < selected[:, -1:], selected[:, :-1] + offsets, -1).long()
    result = torch.zeros_like(hidden)
    result[valid, 0] = _linear(out.flatten(1), module.linear_proj.weight)
    return result, indices


def _bind_qsa(layer, bindings):
    from .replay import replay

    module = layer.self_attention
    native = module.forward

    def forward(hidden_states, attention_mask, **kwargs):
        batch = bindings.batch
        indices = None

        def fast(x):
            nonlocal indices
            # Text positions restart at zero in each document. Recover the
            # dense table from the longest document's per-token MRoPE angles.
            length = max(batch.lengths)
            start = sum(batch.padded_lengths[: batch.lengths.index(length)])
            angles = kwargs["rotary_pos_emb"][start : start + length].reshape(length, -1).chunk(2, dim=-1)[0]
            cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(x.dtype)
            output, indices = _qsa(module, x, batch, cache)
            return output

        def train(x):
            with layer._patch_apply_rotary_pos_emb():
                return native(hidden_states=x, attention_mask=indices, **kwargs)[0]

        result = replay(fast, train, hidden_states, parameters=tuple(p for p in module.parameters() if p.requires_grad))
        return result, None

    bindings.replace(layer, "_qsa_select", lambda *args: (None, False))
    bindings.replace(module, "forward", forward)


def _hc_mix(module, hidden):
    from vllm.models.qwen4_exp.nvidia.ops.hc import grouped_gemma_rmsnorm, hc_gate_mix, hc_silu

    streams = module.hc_count
    norm = module.hc_norm
    x = grouped_gemma_rmsnorm(hidden.squeeze(1), norm.weight, norm.eps, streams)
    down = _linear(x, module.input_mix_weight_down.weight)
    gate = _linear(hc_silu(down, streams), module.input_mix_weight_up.weight)
    mixed = hc_gate_mix(x, gate, streams).unsqueeze(1)
    if module.block_inject_weight is None:
        return mixed
    return mixed, hidden, _linear(x, module.block_inject_weight.weight).unsqueeze(1)


def _bind_hc(module, bindings):
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine

    from .replay import replay

    native, combine = module.forward, module.combine

    def mix(hyper_input, *, return_logits=False):
        if module.block_inject_weight is not None and not return_logits:
            return native(hyper_input)
        return replay(
            lambda x: _hc_mix(module, x),
            lambda x: native(x, return_logits=return_logits),
            hyper_input,
            parameters=module.parameters(),
        )

    def fast(residual, block, logits):
        result = hc_combine(residual.squeeze(1), block.squeeze(1), logits.squeeze(1), module.hc_count)
        return result.unsqueeze(1)

    bindings.replace(module, "forward", mix)
    bindings.replace(module, "combine", lambda *args: replay(fast, combine, *args))


def _ple(module, hidden, input_ids, lengths):
    from vllm.models.qwen4_exp.common.ops.ple import ple_conv, ple_gate, ple_ngram_ids

    table = module.ple_embedding
    x = hidden.squeeze(1).contiguous()
    cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32, device=x.device)
    # A complete teacher-forced document has no previous request history.
    context = input_ids.new_full((len(lengths), table.context_len), table.eos_token_id)
    rows = ple_ngram_ids(
        input_ids,
        cu,
        context,
        table.layer_multipliers,
        table.ngram_heads_vocab_sizes,
        table.ngram_heads_offsets,
        table.eos_token_id,
        table.heads_per_ngram,
    )
    embeddings = table.ngram_embedding(rows).flatten(1)
    result, conv_input = ple_gate(
        _linear(embeddings, module.key_proj.weight),
        _linear(embeddings, module.value_proj.weight),
        x,
        module.norm_key.weight,
        module.norm_query.weight,
        module.norm_conv.weight,
        module.norm_key.eps,
    )
    slots = torch.arange(1, len(lengths) + 1, dtype=torch.int32, device=x.device)
    ple_conv(
        conv_input,
        result,
        x.new_zeros(len(lengths) + 1, x.size(1), module.short_conv_state_len),
        module.conv1d.weight.squeeze(1),
        slots,
        x,
        mode="prefill",
        dilation=module.ngram_size,
        query_start_loc=cu,
        has_initial_states=torch.zeros_like(slots, dtype=torch.bool),
    )
    return result.unsqueeze(1)


def _bind_ple(layer, bindings):
    from .replay import replay

    native = layer._apply_ple

    def forward(hidden_states, input_ids, packed_seq_params):
        lengths = bindings.batch.padded_lengths
        return replay(
            lambda x, ids: _ple(layer.ple, x, ids, lengths),
            lambda x, ids: native(x, ids, packed_seq_params),
            hidden_states,
            input_ids,
            parameters=layer.ple.parameters(),
        )

    bindings.replace(layer, "_apply_ple", forward)


def bind(model, bindings):
    from mcore_bridge.model.gpts.qwen4_exp import Qwen4ExpGDN, Qwen4ExpLayer
    from mcore_bridge.model.modules.hyper_connection_gated import Qwen4ExpTextGatedResidual

    def q_phases():
        device = bindings.input_ids.device if bindings.input_ids is not None else next(model.parameters()).device
        # Qwen experts route each token independently. Pack all valid rows, leaving padding out of replay.
        batch = bindings.batch
        starts = list(accumulate(batch.padded_lengths, initial=0))[:-1]
        spans = [torch.arange(s, s + n, device=device) for s, n in zip(starts, batch.lengths, strict=True)]
        return (torch.cat(spans),)

    bindings.replace(bindings, "q_phases", q_phases)
    for module in model.modules():
        if isinstance(module, Qwen4ExpGDN):
            _bind_gdn(module, bindings)
        elif isinstance(module, Qwen4ExpTextGatedResidual):
            _bind_hc(module, bindings)
        elif isinstance(module, Qwen4ExpLayer):
            if hasattr(module.self_attention, "indexer"):
                _bind_qsa(module, bindings)
            if module.ple is not None:
                _bind_ple(module, bindings)
