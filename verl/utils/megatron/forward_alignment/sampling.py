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
"""Raw log probabilities and sampled ranks for vLLM short decode batches."""

import torch
from vllm.triton_utils import tl, triton

from verl.utils.distributed.device import get_torch_device


@triton.jit
def _maxima(logits, stride, width, maxima, NMAX: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = 4096 * tile + tl.arange(0, 4096)
    x = tl.load(logits + row * stride + col, mask=col < width, other=-float("inf"))
    tl.store(maxima + row * NMAX + tile, tl.max(x).to(tl.float32))


@triton.jit
def _partial_sums(logits, stride, width, maxima, partial, tokens, counts, NMAX: tl.constexpr, TILES: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    lane = tl.arange(0, triton.next_power_of_2(NMAX))
    high = tl.load(maxima + row * NMAX + lane, mask=lane < NMAX, other=-float("inf"))
    maximum = tl.max(high)
    col = 1024 * tile + tl.arange(0, 1024)
    x = tl.load(logits + row * stride + col, mask=col < width, other=0.0).to(tl.float32)
    e = tl.where(col < width, tl.exp(x - maximum), 0.0)
    tl.store(partial + row * (TILES + 1) + tile, tl.sum(e))
    token = tl.load(tokens + row)
    chosen = tl.load(logits + row * stride + token, mask=(token >= 0) & (token < width), other=0.0)
    count = tl.sum(((x >= chosen.to(tl.float32)) & (col < width)).to(tl.int32))
    tl.store(counts + row * TILES + tile, count)
    if tile == 0:
        tl.store(partial + row * (TILES + 1) + TILES, maximum)


@triton.jit
def _finish(logits, stride, tokens, width, partial, counts, output, ranks, TILES: tl.constexpr):
    row = tl.program_id(0)
    base = partial + row * (TILES + 1)
    token = tl.load(tokens + row)
    valid = (token >= 0) & (token < width)
    value = tl.load(logits + row * stride + token, mask=valid, other=0.0).to(tl.float32)
    maximum = tl.load(base + TILES)
    total = 0.0
    # Keep all FP32 additions in ascending tile order, including the final tail.
    for tile in tl.static_range(TILES):
        total += tl.load(base + tile)
    tile_ids = tl.arange(0, triton.next_power_of_2(TILES))
    rank = tl.sum(tl.load(counts + row * TILES + tile_ids, mask=tile_ids < TILES, other=0))
    # Native rank uses -inf padding in the last 8192-column block.
    rank += tl.where(value == -float("inf"), (8192 - width % 8192) % 8192, 0)
    tl.store(ranks + row, tl.where(valid, rank, 0))
    tl.store(output + row, tl.where(valid, value - maximum - tl.log(total), -float("inf")))


def _selected_scores(logits, tokens):
    """Score the original rows at the 1-D token IDs returned by Sampler.sample."""
    rows, width = logits.shape
    if not logits.is_cuda or tokens.device != logits.device or tokens.shape != (rows,):
        raise ValueError("Expected one sampled ID per logit row on the same CUDA device")
    if (
        logits.dtype not in (torch.bfloat16, torch.float32)
        or width not in (129280, 248320)
        or tokens.dtype != torch.int64
    ):
        from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores

        scores = compute_topk_scores(logits, 0, tokens)
        return scores.logprobs, scores.selected_token_ranks
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    tokens = tokens.contiguous()
    tiles = triton.cdiv(width, 1024)
    nmax = triton.cdiv(width, 4096)
    out = logits.new_empty((rows, 1), dtype=torch.float32)
    ranks = torch.empty_like(tokens)
    counts = logits.new_empty((rows, tiles), dtype=torch.int32)
    maxima = out.new_empty((rows, nmax))
    partial = out.new_empty((rows, tiles + 1))
    _maxima[(rows, nmax)](logits, logits.stride(0), width, maxima, nmax)
    _partial_sums[(rows, tiles)](logits, logits.stride(0), width, maxima, partial, tokens, counts, nmax, tiles)
    _finish[(rows,)](logits, logits.stride(0), tokens, width, partial, counts, out, ranks, tiles, num_warps=1)
    return out, ranks


@triton.jit
def _stage_inputs(
    hidden,
    logits_idx,
    idx,
    ids,
    positions,
    lengths,
    cu,
    local,
    inputs,
    dst_idx,
    dst_ids,
    dst_positions,
    dst_lengths,
    dst_cu,
    dst_local,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    # One real row per request. For chunked prefill the logit position
    # may refer to any physical token, including a partial prompt tail.
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * TILE + tl.arange(0, TILE)
    pos = tl.load(logits_idx + row)
    values = tl.load(hidden + pos * WIDTH + cols, cols < WIDTH, 0)
    tl.store(inputs + row * WIDTH + cols, values, cols < WIDTH)
    if tile == 0:
        tl.store(dst_idx + row, tl.load(idx + row))
        tl.store(dst_ids + row, tl.load(ids + pos))
        tl.store(dst_positions + row, tl.load(positions + pos))
        tl.store(dst_lengths + row, tl.load(lengths + row))
        if row == 0:
            tl.store(dst_cu, tl.load(cu))
        tl.store(dst_cu + row + 1, tl.load(cu + row + 1))
        tl.store(dst_local + row, tl.load(local + row))


def _sample(runner, hidden, batch, staged):
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    # Match GPUModelRunner.sample's single-logit path up to the raw reduction.
    sampler = runner.sampler
    indices = slice(None) if staged else batch.logits_indices
    logits = runner.model_state.compute_sample_logits(hidden[indices])
    if runner.masked_token_ids is not None:
        logits.index_fill_(-1, runner.masked_token_ids, float("-inf"))
    tokens, _ = sampler.sample(
        logits,
        batch.idx_mapping,
        batch.idx_mapping,
        batch.idx_mapping_np,
        batch.positions[indices],
        batch.input_ids[indices],
        batch.expanded_local_pos,
        batch.seq_lens_cpu_upper_bound.numpy(),
        return_logprobs=True,
    )
    values, ranks = _selected_scores(logits, tokens)
    counts, rejects = get_num_sampled_and_rejected(
        batch.seq_lens.new_ones(batch.num_reqs),
        batch.seq_lens,
        batch.cu_num_logits,
        batch.idx_mapping,
        sampler.req_states.prefill_len.gpu,
    )
    ids = tokens[:, None]
    return SamplerOutput(ids, LogprobsTensors(ids, values, ranks), None, counts, rejects)


def _capture(runner, hidden, batch, staged):
    from dataclasses import replace

    if staged:
        indices = batch.logits_indices
        inputs = hidden[indices]
        buffers = dict(
            idx_mapping=batch.idx_mapping.clone(),
            input_ids=batch.input_ids[indices],
            positions=batch.positions[indices],
            seq_lens=batch.seq_lens[: batch.num_reqs].clone(),
            cu_num_logits=batch.cu_num_logits.clone(),
            expanded_local_pos=batch.expanded_local_pos.clone(),
        )
    else:
        inputs = hidden.clone()
        names = (
            "idx_mapping",
            "input_ids",
            "positions",
            "seq_lens",
            "logits_indices",
            "cu_num_logits",
            "expanded_local_pos",
        )
        buffers = {name: getattr(batch, name).clone() for name in names}
    static = replace(batch, expanded_idx_mapping=buffers["idx_mapping"], **buffers)
    device = get_torch_device()
    current = device.current_stream()
    stream = device.Stream()
    stream.wait_stream(current)
    try:
        with device.stream(stream):
            _sample(runner, inputs, static, staged)
            graph = device.CUDAGraph()
            graph.capture_begin()
            try:
                result = _sample(runner, inputs, static, staged)
            finally:
                graph.capture_end()
    finally:
        current.wait_stream(stream)
    return graph, inputs, buffers, result


def _eligible(sampler, batch):
    states = sampler.sampling_states
    bias, penalties, words = sampler.logits_processors
    thinking = sampler.thinking_budget_state
    for idx in batch.idx_mapping_np:
        if (
            states.num_logprobs[idx] != 0
            or sampler.logprob_token_ids_state.num_token_ids.np[idx]
            or states.temperature.np[idx] != 1
            or states.min_p.np[idx] != 0
            or states.top_k.np[idx] != states.vocab_size
            or states.top_p.np[idx] != 1
            or sampler.needs_logits_processing[idx] != bias.use_logit_bias[idx]
            or penalties.use_penalty[idx]
            or words.num_bad_words.np[idx]
            or (thinking.enabled and thinking.use_thinking_budget[idx])
            or bias.restore_when_all_masked.np[idx]
        ):
            return False
    return True


def bind_sampler(runner, bindings):
    """Replay the single-rank raw decode path for one alignment binding."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    sampler = getattr(runner, "sampler", None)
    if (
        type(sampler) is not Sampler
        or sampler.logprobs_mode != "raw_logprobs"
        or sampler.compute_nans
        or sampler.return_sampling_mask
        or sampler.trace_replay_state is not None
        or len(sampler.logits_processors) != 3
        or sampler.sampling_states.vocab_size not in (129280, 248320)
        or runner.batch_sharder is not None
        or runner.vllm_config.model_config.enforce_eager
    ):
        return
    device = get_torch_device()
    original = runner.sample
    model = runner.get_model()
    head = getattr(model, "language_model", model).lm_head
    states = sampler.sampling_states
    bias = sampler.logits_processors[0]
    # Each staged write can rotate the pinned buffers. Reuse a capture only
    # with the same GPU-visible addresses and the same CPU sampling branches.
    metadata = (
        states.temperature,
        states.seeds,
        sampler.req_states.prefill_len,
        bias.min_lens,
        bias.num_allowed_token_ids,
        bias.num_logit_bias,
        bias.num_stop_token_ids,
        bias.restore_when_all_masked,
        bias.allowed_token_ids,
        bias.logit_bias_token_ids,
        bias.logit_bias,
        bias.stop_token_ids,
    )
    graphs = {}
    # Only the validated DeepSeek layout gathers logit rows into the
    # decode graph. Other policies keep their existing decode-only path.
    kernels = getattr(runner.vllm_config, "kernel_config", None)
    staged = (
        states.vocab_size == 129280
        and kernels is not None
        and kernels.moe_backend == "marlin"
        and kernels.linear_backend == "marlin"
    )

    def sample(hidden_states, input_batch, grammar_output):
        batch = input_batch
        if (
            runner.sampler is not sampler
            or grammar_output is not None
            or batch.num_draft_tokens
            or not 1 <= batch.num_reqs <= 4
            or batch.idx_mapping is not batch.expanded_idx_mapping
            or batch.idx_mapping.device != hidden_states.device
            or hidden_states.ndim != 2
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_cuda
            or hidden_states.device.index != device.current_device()
            or hidden_states.device != runner.device
            or hidden_states.device != head.weight.device
            or not hidden_states.is_contiguous()
            or not _eligible(sampler, batch)
            or device.is_current_stream_capturing()
        ):
            return original(hidden_states, batch, grammar_output)

        if staged:
            vectors = (
                batch.idx_mapping,
                batch.input_ids,
                batch.positions,
                batch.seq_lens,
                batch.cu_num_logits,
                batch.expanded_local_pos,
            )
            indices = batch.logits_indices
            if indices.shape != (batch.num_reqs,) or not all(
                x.ndim == 1 and x.is_contiguous() and x.device == hidden_states.device for x in (*vectors, indices)
            ):
                return original(hidden_states, batch, grammar_output)
        elif batch.has_prefill or batch.num_tokens != batch.num_reqs:
            return original(hidden_states, batch, grammar_output)

        mask = runner.masked_token_ids
        key = (
            device.current_stream().__cuda_stream__()[1],
            hidden_states.shape[-1] if staged else hidden_states.shape,
            batch.num_reqs,
            None if staged else batch.num_tokens_after_padding,
            batch.seq_lens.shape,
            head.weight.data_ptr(),
            None if mask is None else (mask.data_ptr(), mask.shape),
            any(bias.use_logit_bias[batch.idx_mapping_np]),
            tuple(item.gpu.data_ptr() for item in metadata),
        )
        if key not in graphs:
            if len(graphs) >= 32:
                graphs.clear()
            graphs[key] = _capture(runner, hidden_states, batch, staged)
        graph, inputs, buffers, result = graphs[key]
        if staged:
            rows, width = inputs.shape
            _stage_inputs[(rows, triton.cdiv(width, 2048))](
                hidden_states, indices, *vectors, inputs, *buffers.values(), width, 2048
            )
        else:
            inputs.copy_(hidden_states)
            for name, buffer in buffers.items():
                buffer.copy_(getattr(batch, name))
        graph.replay()
        # D2H and downstream consumers may still be using this step's outputs
        # when the next decode replays the same graph.
        ids = result.sampled_token_ids.clone()
        scores = result.logprobs_tensors
        logprobs = type(scores)(ids, scores.logprobs.clone(), scores.selected_token_ranks.clone())
        counts, rejects = result.num_sampled.clone(), result.num_rejected.clone()
        return type(result)(ids, logprobs, None, counts, rejects), counts, rejects

    bindings.replace(runner, "sample", sample)
    bindings.callback(graphs.clear)
