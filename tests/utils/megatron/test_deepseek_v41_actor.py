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
