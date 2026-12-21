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

"""Layer-local DeepSeek V4.1 inference kernels for the packed training graph."""

from dataclasses import dataclass
from functools import partial
from itertools import accumulate, chain

import torch
from torch import nn
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.models.deepseek_v41.nvidia.model import (
    DeepseekV4Model,
    DeepseekV4MoE,
    _make_deepseek_v4_weights_mapper,
)
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu import attn_utils

from verl.utils.distributed.device import get_torch_device

from .bindings import Bindings
from .deepseek_v41_worker import bind_indexer, bind_projections
from .moe import release_weights
from .worker import bind_linears

_MAX_CAPTURE_BYTES = 2 << 30


@dataclass(frozen=True)
class Phase:
    indices: torch.Tensor
    requests: tuple[int, ...]
    starts: tuple[int, ...]
    counts: tuple[int, ...]


def _phases(batch, device):
    """Prefill together, decode one token per live request, then score any trailing inputs."""
    prompts, lengths, padded = batch.prompt_lengths, batch.lengths, batch.padded_lengths
    if not prompts or any(not 0 < p < n <= w for p, n, w in zip(prompts, lengths, padded, strict=True)):
        raise ValueError("DeepSeek teacher forcing needs prompt, response and physical THD lengths")
    offsets = tuple(accumulate(padded, initial=0))
    responses = [n - p for n, p in zip(lengths, prompts, strict=True)]
    rows = tuple(range(len(prompts)))

    def phase(requests, starts, counts):
        ids = [
            offsets[i] + pos
            for i, start, count in zip(requests, starts, counts, strict=True)
            for pos in range(start, start + count)
        ]
        return Phase(torch.tensor(ids, device=device), requests, starts, counts)

    yield phase(rows, (0,) * len(rows), prompts)
    for step in range(max(responses) - 1):
        live = tuple(i for i in rows if step + 1 < responses[i])
        yield phase(live, tuple(prompts[i] + step for i in live), (1,) * len(live))
    # The last sampled ID is an input to the actor only. Do not insert it into
    # a smaller live decode batch and change the kernel chosen for a scored row.
    yield phase(rows, tuple(n - 1 for n in lengths), (1,) * len(rows))


class _DecodePool:
    """Serial graph captures on one stream, scoped to a single actor."""

    def __init__(self):
        self.stream = get_torch_device().Stream()
        self.last_graph = None

    def __call__(self, run):
        """Keep a graph local to a single layer invocation and its private operator weights."""
        device = get_torch_device()
        stream = self.stream
        rows = 0
        graph = buffers = result = None

        def dispatch(*inputs):
            nonlocal rows, graph, buffers, result
            n = len(inputs[0])
            if n > 4 or device.is_current_stream_capturing():
                return run(*inputs)
            if rows != n:
                if not rows:
                    rows = n
                return run(*inputs)
            current = device.current_stream()
            stream.wait_stream(current)
            try:
                with device.stream(stream):
                    if graph is None:
                        buffers = tuple(value.clone() for value in inputs)
                        graph = device.CUDAGraph()
                        # The previous graph keeps both the pinned and device pools alive.
                        pool = self.last_graph.pool() if self.last_graph is not None else None
                        graph.capture_begin(pool=pool, capture_error_mode="thread_local")
                        try:
                            result = run(*buffers)
                        finally:
                            graph.capture_end()
                        self.last_graph = graph
                        # A final index_copy_ on the caller can outlive the graph.
                        for output in result if isinstance(result, tuple) else (result,):
                            output.record_stream(current)
                    else:
                        for buffer, value in zip(buffers, inputs, strict=True):
                            buffer.copy_(value)
                    graph.replay()
            finally:
                current.wait_stream(stream)
            # The caller copies both the values and routes before the next dispatch.
            return result

        return dispatch


def _operator_weight(name):
    return name.startswith("layers.") and any(key in name for key in (".attn.", ".ffn.", ".engram."))


def _layout(tensor):
    return tensor.shape, tensor.dtype, tensor.device, tensor.layout


class KernelBank(nn.Module):
    """Independent local operators, with weights packed from the current actor version."""

    get_expert_mapping = DeepseekV4Model.get_expert_mapping
    _pad_shared_expert_weight = staticmethod(DeepseekV4Model._pad_shared_expert_weight)

    def __init__(self, cfg, device, weights, hooks):
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm.models.deepseek_v41.common.engram import Engram, EngramLayout
        from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.attention import DeepseekV41HopperAttention

        super().__init__()
        hooks.callback(release_weights, self)
        self.config = text = cfg.model_config.hf_config
        self.quant_config = cfg.quant_config
        self.use_sequence_parallel = False
        self.start_layer, self.end_layer = 0, text.num_hidden_layers
        capacity = cfg.scheduler_config.max_num_batched_tokens
        self.topk = torch.empty(capacity, text.index_topk, device=device, dtype=torch.int32)
        self.candidates = torch.empty(capacity, text.candidate_topk_blocks, device=device, dtype=torch.int32)
        self.layers = nn.ModuleList()
        layout = EngramLayout.from_config(text)
        with device:
            for block in range(self.end_layer):
                prefix = f"language_model.model.layers.{block}"
                layer = nn.Module()
                layer.attn = DeepseekV41HopperAttention(
                    cfg, f"{prefix}.attn", topk_indices_buffer=self.topk, candidate_block_buffer=self.candidates
                )
                if layer.attn.indexer is not None:
                    bind_indexer(layer.attn, hooks)
                    # CustomOp's bound dispatch keeps the retired indexer and its KV pages alive.
                    hooks.callback(delattr, layer.attn.indexer.indexer_op, "_forward_method")
                if layout is not None and block in layout.layer_ids:
                    layer.engram = Engram(
                        text, cfg.quant_config, layout, layout.layer_ids.index(block), False, f"{prefix}.engram"
                    )
                layer.ffn = DeepseekV4MoE(cfg, prefix=f"{prefix}.ffn")
                self.layers.append(layer)

        mapper = _make_deepseek_v4_weights_mapper("fp4", "weight_scale")
        self.layout = {}

        def selected():
            size = 0
            for name, tensor in weights:
                if _operator_weight(name):
                    self.layout[name] = _layout(tensor)
                    size += tensor.nbytes
                    yield name, tensor
            # Larger models keep the streaming export on both paths.
            if size > _MAX_CAPTURE_BYTES:
                self.layout.clear()

        pairs = ((name.removeprefix("model."), tensor) for name, tensor in mapper.apply(selected()))
        loaded = DeepseekV4Model.load_weights(self, pairs)
        missing = set(dict(self.named_parameters())) - loaded
        if missing:
            raise ValueError(f"Incomplete DeepSeek operator weights: {sorted(missing)}")
        process_weights_after_loading(self, cfg.model_config, device)
        bind_linears(self, hooks)
        self.pages = _Pages(cfg, device)


class _Pages:
    """Assign disjoint blocks to requests and use vLLM's own per-backend metadata builders."""

    def __init__(self, cfg, device):
        from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
        from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, get_kv_cache_configs

        self.cfg, self.device = cfg, device
        info = attn_utils.get_kv_cache_layer_configs(cfg)
        resolve_kv_cache_layout(cfg, [["BLHNC"]], info.values())
        groups = get_global_kv_cache_groups(cfg, [info])
        (self.cache,) = get_kv_cache_configs(cfg, [info], [512 << 20], groups)
        self.groups, _, sizes = attn_utils.init_attn_backend(self.cache, cfg, device)
        attn_utils.init_kv_cache(
            cfg.compilation_config.static_forward_context,
            self.cache,
            device,
            sizes,
            cfg,
            attn_groups=chain.from_iterable(self.groups),
        )
        first = 1  # block zero is the scheduler's null block
        self.tables = []
        self.by_name = {}
        self.phases = None
        for group in self.cache.kv_cache_groups:
            size = group.block_size
            count = (cfg.model_config.max_model_len + size - 1) // size
            end = first + count * cfg.scheduler_config.max_num_seqs
            if end > self.cache.num_blocks:
                raise ValueError("Not enough independent DeepSeek operator cache pages")
            table = torch.arange(first, end, dtype=torch.int32, device=device).view(-1, count)
            self.tables.append((table, size))
            for name in group.layer_names:
                self.by_name[name] = table, size
            first = end

    def calls(self, phases, attention, decode):
        if phases is not self.phases:
            self.plans = tuple(self._plan(phase) for phase in phases)
            self.phases = phases
        # The actor's trailing phase supplies a per-request upper bound for every
        # full-batch decode. Build mutable scratch again on each replay.
        dispatch = decode(partial(self.plans[-1][0], attention))
        topk = self.cfg.model_config.hf_config.index_topk
        for phase, (run, *args) in zip(phases, self.plans, strict=True):
            # Below the top-k limit vLLM bypasses the indexer only in eager mode.
            # A capture there would select a different path with unwarmed scratch.
            full = phase.requests == phases[-1].requests and phase.counts == phases[-1].counts
            if full and all(phase.starts) and max(phase.starts) >= topk:
                yield phase, dispatch, args
            else:
                yield phase, partial(run, attention), args

    def _plan(self, phase):
        starts, counts = phase.starts, phase.counts
        cu = torch.tensor(tuple(accumulate(counts, initial=0)), dtype=torch.int32)
        lens = torch.tensor([s + n for s, n in zip(starts, counts, strict=True)], dtype=torch.int32)
        positions = torch.cat([torch.arange(s, s + n, device=self.device) for s, n in zip(starts, counts, strict=True)])
        requests = torch.tensor(phase.requests, device=self.device)
        tables, slots = [], []
        for table, size in self.tables:
            rows = table.index_select(0, requests)
            tables.append(rows)
            bases = torch.repeat_interleave(rows[:, 0].long(), cu.diff().to(self.device), output_size=positions.numel())
            slots.append(bases * size + positions)
        slots = torch.stack(slots)
        cu_gpu = cu.to(self.device)
        upper_bound = int(lens.max())
        is_prefilling = lens == cu.diff()

        def run(attention, values, positions, seq_lens, slots):
            metadata = attn_utils.build_attn_metadata(
                self.groups,
                len(counts),
                positions.numel(),
                cu_gpu,
                cu,
                max(counts),
                seq_lens,
                upper_bound,
                tables,
                slots,
                self.cache,
                seq_lens_cpu_upper_bound=lens,
                positions=positions,
                is_prefilling=is_prefilling,
            )
            mapping = attn_utils.build_slot_mappings_by_layer(slots, self.cache)
            with set_forward_context(metadata, self.cfg, num_tokens=positions.numel(), slot_mapping=mapping):
                return attention(positions, values, None)

        return run, positions, lens.to(self.device), slots


class Runtime:
    """Own only operator weights, phase indices and scratch pages for one actor."""

    def __init__(self, model, bindings):
        from vllm.distributed import parallel_state
        from vllm.v1.worker import workspace

        self.device = next(model.parameters()).device
        self.model, self.bindings = model, bindings
        self.version = self.batch = self._kernels = None
        self._pending = self._ready_version = None
        self.hooks = Bindings()
        self.cfg = bindings.vllm_config = self._config()
        with set_current_vllm_config(self.cfg):
            if not parallel_state.model_parallel_is_initialized():
                parallel_state.init_distributed_environment(1, 0, local_rank=0)
                parallel_state.initialize_model_parallel()
                bindings.callback(parallel_state.destroy_model_parallel)
            if not workspace.is_workspace_manager_initialized():
                workspace.init_workspace_manager(self.device)
                bindings.callback(workspace.reset_workspace_manager)
        bindings.callback(self.close)
        bindings.replace(bindings, "capture_weights", self.capture_weights)
        bindings.replace(bindings, "d_experts", lambda block: self.kernels.layers[block].ffn)
        bindings.replace(bindings, "d_phases", self.moe_phases)
        self.decode = _DecodePool()
        bindings.replace(bindings, "d_decode", self.decode)

    def _discard(self):
        if self._pending is not None:
            self._pending.clear()
        self._pending = self._ready_version = None

    def capture_weights(self, weights):
        """Keep a private copy of one complete export for the next operator bank."""
        self._discard()
        if self.version == self.bindings.version or self._kernels is None or not self._kernels.layout:
            return weights
        self._pending = {}
        return self._capture(weights, self._pending, self._kernels.layout, self.bindings.version)

    def _capture(self, weights, pending, layout, version):
        try:
            for name, tensor in weights:
                if self._pending is pending and _operator_weight(name):
                    if name in pending or layout.get(name) != _layout(tensor) or version != self.bindings.version:
                        self._discard()
                    else:
                        with torch.inference_mode(False):
                            pending[name] = tensor.detach().clone(memory_format=torch.contiguous_format)
                yield name, tensor
            if self._pending is pending and pending.keys() == layout.keys() and version == self.bindings.version:
                self._ready_version = version
        finally:
            if self._pending is pending and self._ready_version is None:
                self._discard()

    def moe_phases(self):
        """Keep each prompt's expert batches independent of other requests' cache hits."""
        prefill, *decode = self.phases
        prompts = prefill.indices.split(prefill.counts)
        return (*prompts, *(phase.indices for phase in decode))

    def _config(self):
        from packaging.version import Version
        from vllm import __version__
        from vllm.engine.arg_utils import EngineArgs

        if Version(__version__).release != (0, 35, 0) or torch.distributed.get_world_size() != 1:
            raise ValueError("DeepSeek forward alignment requires vLLM 0.35.0 on a single rank")
        backend = "marlin" if self.bindings.precision == "bf16" else "auto"
        return EngineArgs(
            model=self.bindings.model_path,
            max_model_len=1024,
            max_num_seqs=4,
            max_num_batched_tokens=2048,
            enforce_eager=True,
            enable_prefix_caching=False,
            async_scheduling=False,
            enable_chunked_prefill=False,
            swa_bounded_replay=False,
            dtype="bfloat16",
            moe_backend=backend,
            linear_backend=backend,
            engram_config={"cpu_offload": False},
            limit_mm_per_prompt={"image": 0},
        ).create_engine_config()

    @property
    def phases(self):
        batch = self.bindings.batch
        if batch is None:
            raise ValueError("Missing actor response boundaries")
        if batch is not self.batch:
            scheduler = self.cfg.scheduler_config
            if (
                len(batch.lengths) > scheduler.max_num_seqs
                or max(batch.lengths) > self.cfg.model_config.max_model_len
                or sum(batch.prompt_lengths) > scheduler.max_num_batched_tokens
            ):
                raise ValueError("DeepSeek request exceeds the local operator cache geometry")
            self._phases = tuple(_phases(batch, self.device))
            self.batch = batch
        return self._phases

    @property
    def kernels(self):
        if self.version != self.bindings.version:
            weights = None
            if self._ready_version == self.bindings.version:
                weights = self._pending.items()
                self._pending = None
            if self._kernels is not None:
                self.close()
                self.cfg = self.bindings.vllm_config = self._config()
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                set_current_vllm_config(self.cfg),
                set_default_torch_dtype(torch.bfloat16),
            ):
                if weights is None:
                    weights = self.bindings.bridge.export_weights([self.model], skip_unsupported_export=False)
                self._kernels = KernelBank(self.cfg, self.device, weights, self.hooks)
                dense, routed = bind_projections(self._kernels, self.hooks)
                if self.bindings.precision == "mixed" and (not dense or routed != len(self._kernels.layers)):
                    raise RuntimeError("DeepSeek mixed alignment requires Humming MXFP8 and MXFP4 dispatch")
            self.version = self.bindings.version
        return self._kernels

    def close(self):
        self.decode.last_graph = None
        self._discard()
        self.hooks.close()
        self.cfg.compilation_config.static_forward_context.clear()
        self._kernels = self.version = self.batch = None
