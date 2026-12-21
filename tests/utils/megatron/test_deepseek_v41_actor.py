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

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_marlin_projection_replay_owns_its_joined_tiles(monkeypatch):
    from verl.utils.megatron.forward_alignment import deepseek_v41_worker as worker

    layout = SimpleNamespace(
        num_decode_tokens=0, num_decodes=0, num_prefills=2, query_start_loc_cpu=torch.tensor([0, 129, 261])
    )
    monkeypatch.setattr(worker, "_attention_layout", lambda rows: layout)
    with torch.cuda.stream(torch.cuda.Stream()):
        values = torch.arange(522, device="cuda").view(261, 2)
        for prefix in ("block.attn.wq_b", "block.engram.proj"):
            layer = SimpleNamespace(prefix=prefix)
            run = worker._marlin_projection(lambda layer, rows, bias: rows * 2, capture=True)
            assert torch.equal(run(layer, values), values * 2)
            previous = run(layer, values + 1)
            assert torch.equal(run(layer, values + 2), (values + 2) * 2)
            assert torch.equal(previous, (values + 1) * 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_marlin_grouped_blocks_match_separate_alignment():
    from verl.utils.megatron.forward_alignment.deepseek_v41_marlin import _extend_blocks, _group_blocks

    for routes in (
        [15, 2, 7, 5, 9, 0],
        list(reversed(range(12))),
        [4, 9, 2, 11, 5, 1] * 3,
        [2] * 10 + [3] * 8 + [15, 4, -1, 0, 4, 16],
    ):
        ordered, experts = [], []
        for expert in range(16):
            slots = [i for i, value in enumerate(routes) if value == expert]
            experts.extend([expert] * ((len(slots) + 7) // 8))
            ordered.extend(slots + [len(routes)] * (-len(slots) % 8))
        topk = torch.tensor(routes, device="cuda", dtype=torch.int32)
        inputs = [topk.new_tensor(values) for values in (ordered, experts, [len(ordered)])]
        capacity = 64
        expected = [topk.new_empty(n) for n in (8 * capacity, capacity, 2)]
        actual = [torch.empty_like(t) for t in expected]
        up, down = {6: (2, 2), 12: (3, 4)}.get(len(routes), (3, 3))
        shape = (len(routes), 2304, 5120, up * 132, down * 132, capacity)
        _extend_blocks[(1,)](*inputs, *expected, *shape)
        _group_blocks[(capacity,)](topk, *actual, *shape, num_warps=1)
        for got, want in zip(actual, expected, strict=True):
            assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_marlin_prefill_gate_replay_preserves_residual(monkeypatch):
    from verl.utils.megatron.forward_alignment import deepseek_v41_worker as worker
    from verl.utils.megatron.forward_alignment import worker as common

    # A cached 36-row suffix followed by a 548-row cold prompt.
    layout = SimpleNamespace(num_decodes=0, num_prefills=2, query_start_loc_cpu=torch.tensor([0, 36, 584]))
    monkeypatch.setattr(worker, "_attention_layout", lambda x: layout)
    monkeypatch.setattr(common, "_prefill_boundaries", lambda: [36])
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = torch.randn(584, 5120, dtype=torch.bfloat16, device="cuda")
        ids = torch.arange(584, dtype=torch.int32, device="cuda")
        weight = torch.randn(16, 5120, dtype=rows.dtype, device=rows.device)

        def gate(x, input_ids):
            return torch.mm(x, weight.T, out_dtype=torch.float32)

        route = worker._marlin_moe(common._bounded_moe(gate))
        expected = route(rows, ids)
        # Simulate eviction releasing eager scratch while the gate graph stays live.
        torch._C._cuda_clearCublasWorkspaces()
        residual = rows.new_ones((584, 4, 5120))
        assert torch.equal(route(rows, ids), expected)
        assert (residual == 1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_serial_decode_graph_reloads_values_and_routes():
    pytest.importorskip("vllm", minversion="0.35.0")
    from verl.utils.megatron.forward_alignment.deepseek_v41_kernels import _DecodePool

    pool = _DecodePool()
    caller = torch.cuda.Stream()
    saved = []
    for _ in range(3):
        run = pool(lambda x, ids: (x * 2, ids + 1))
        with torch.cuda.stream(caller):
            for n in (8, 2, 2, 2, 1):
                values = torch.arange(n, device="cuda") + len(saved)
                result, routes = run(values.float(), values)
                saved.append((result.clone(), routes.clone(), values))
        torch.cuda.current_stream().wait_stream(caller)
        assert pool.last_graph is not None
    for result, routes, values in saved:
        assert torch.equal(result, values.float() * 2)
        assert torch.equal(routes, values + 1)


def test_attention_bypasses_graph_for_short_or_shrinking_batches():
    pytest.importorskip("vllm", minversion="0.35.0")
    from verl.utils.megatron.forward_alignment.deepseek_v41_kernels import Phase, _Pages

    def phase(starts):
        return Phase(torch.arange(len(starts)), tuple(range(len(starts))), starts, (1,) * len(starts))

    phases = (phase((0, 0)), phase((511, 400)), phase((512, 401)), phase((513,)), phase((514, 402)))
    pages = SimpleNamespace(
        cfg=SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(index_topk=512))),
        phases=phases,
        plans=[(lambda attention: "direct",)] * len(phases),
    )
    calls = _Pages.calls(pages, phases, None, lambda run: lambda: "graph")
    assert [run() for _, run, _ in calls] == ["direct", "direct", "graph", "direct", "graph"]
