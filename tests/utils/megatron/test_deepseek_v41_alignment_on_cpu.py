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
    device = SimpleNamespace(
        current_stream=lambda: SimpleNamespace(__cuda_stream__=lambda: (0, 1)),
        is_current_stream_capturing=lambda: capturing,
    )
    monkeypatch.setattr(worker, "get_torch_device", lambda: device)
    graphs = []

    def capture(original, rows, ids):
        def replay(values, tokens):
            return original(values, tokens)

        graphs.append(weakref.ref(replay))
        return original(rows, ids), replay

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
