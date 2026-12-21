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

import weakref
from types import SimpleNamespace

import pytest
import torch

from verl.utils.megatron.forward_alignment import deepseek_v41_worker as worker


def test_marlin_tiles_preserve_short_prompt_after_decode(monkeypatch):
    # Two decode rows, a two-token prefix hit and an independent cold prompt.
    layout = SimpleNamespace(
        num_decode_tokens=2,
        num_decodes=2,
        num_prefills=2,
        query_start_loc_cpu=torch.tensor([0, 1, 2, 4, 200]),
    )
    monkeypatch.setattr(worker, "_attention_layout", lambda x: layout)
    sizes = []

    def project(layer, rows, bias):
        sizes.append(len(rows))
        return rows + bias

    layer = SimpleNamespace(prefix="model.layers.1.attn.wq_b")
    values = torch.arange(400).view(200, 2)
    assert torch.equal(worker._marlin_projection(project)(layer, values, 3), values + 3)
    assert sizes == [2, 64, 128, 128]


def test_teacher_forcing_records_every_full_tile(monkeypatch):
    monkeypatch.setattr(worker, "_attention_layout", lambda x: None)
    monkeypatch.setattr(worker, "get_torch_device", lambda: SimpleNamespace(is_current_stream_capturing=lambda: False))
    recorded = []

    def route(rows, ids):
        recorded.append(ids)
        return rows

    run = worker._marlin_moe(route)
    ids = torch.arange(548)
    for tile in ids.split(128):
        run(tile[:, None], tile)
    assert torch.equal(torch.cat(recorded), ids)


def test_humming_shared_tail_matches_prefix_hit(monkeypatch):
    from verl.utils.megatron.forward_alignment import worker as common

    # One decode, a 514-row prompt, a four-row hit and a full tile.
    monkeypatch.setattr(common, "_prefill_boundaries", lambda: [1, 515, 519])
    assert list(worker._short_tiles(range(647), shared=True)) == [(0, 1), (513, 515), (515, 519)]
    monkeypatch.setattr(common, "_prefill_boundaries", lambda: [])
    assert list(worker._short_tiles(range(2), shared=True)) == [(0, 2)]
    assert list(worker._short_tiles(range(517), shared=True)) == []


def test_marlin_retires_previous_tile_outside_capture(monkeypatch):
    layout = SimpleNamespace(num_prefills=1, num_decodes=0, query_start_loc_cpu=torch.tensor([0, 128]))
    monkeypatch.setattr(worker, "_attention_layout", lambda x: layout)
    capturing = False
    stream = 1
    device = SimpleNamespace(
        current_stream=lambda: SimpleNamespace(__cuda_stream__=lambda: (0, stream)),
        is_current_stream_capturing=lambda: capturing,
    )
    monkeypatch.setattr(worker, "get_torch_device", lambda: device)
    graphs = []
    pools = []

    def capture(original, rows, ids, *, pool):
        def replay(values, tokens):
            return original(values, tokens)

        index = len(graphs)
        if pool is not None:
            assert graphs[pool]() is None
        pools.append(pool)
        graphs.append(weakref.ref(replay))
        return original(rows, ids), SimpleNamespace(pool=lambda: index), replay

    monkeypatch.setattr(worker, "_capture_prefill", capture)
    run = worker._marlin_moe(lambda x, ids: x + ids)
    tile = torch.arange(128)
    run(tile, tile)
    assert torch.equal(run(tile, tile + 1), 2 * tile + 1)
    assert len(graphs) == 1
    capturing = True
    run(tile[:2], tile[:2])
    assert graphs[0]() is not None
    capturing = False
    run(tile, tile)
    assert len(graphs) == 2 and graphs[0]() is None

    # Fill the three slots, then reuse only the oldest slot's pool.
    layout.num_prefills = 2
    for offset in (8, 16, 24):
        layout.query_start_loc_cpu = torch.tensor([0, offset, 128])
        run(tile, tile)
    assert pools == [None, None, None, None, 1]
    stream = 2
    run(tile, tile)
    assert len(graphs) == 6 and pools[-1] is None


def test_marlin_gate_workspace_cleanup_on_capture_failure(monkeypatch):
    events = []

    def fail():
        events.append("end")
        raise RuntimeError("capture failed")

    graph = SimpleNamespace(capture_begin=lambda **kwargs: events.append("begin"), capture_end=fail)
    monkeypatch.setattr(worker, "get_torch_device", lambda: SimpleNamespace(CUDAGraph=lambda: graph))
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: events.append("clear"), raising=False)
    rows = torch.arange(36)
    with pytest.raises(RuntimeError, match="capture failed"):
        worker._capture_prefill(torch.add, rows, rows)
    assert events == ["clear", "begin", "end", "clear"]

    events.clear()
    with pytest.raises(RuntimeError, match="capture failed"):
        worker._capture_prefill(torch.neg, rows)
    assert events == ["begin", "end"]
