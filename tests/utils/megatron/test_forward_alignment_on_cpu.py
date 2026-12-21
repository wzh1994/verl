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

import sys
import weakref
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from verl.utils.megatron.forward_alignment import worker
from verl.utils.megatron.forward_alignment.bindings import Batch, Bindings
from verl.utils.megatron.forward_alignment.moe import _moe_forward, release_weights
from verl.utils.megatron.forward_alignment.replay import replay
from verl.utils.megatron.forward_alignment.scores import Scores, compare_scores


def test_alignment_rejects_missing_route_replay_at_binding(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(set_forward_context=nullcontext))
    with pytest.raises(RuntimeError, match="replay_topk_idx"):
        _moe_forward(torch.nn.Identity(), None, None, Bindings(), needs_ids=False)


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_qwen_replays_only_current_expert_ids(monkeypatch, precision):
    counts = []

    def context(_, config, num_tokens):
        counts.append(num_tokens)
        return nullcontext()

    monkeypatch.setitem(sys.modules, "vllm.forward_context", SimpleNamespace(set_forward_context=context))
    router = SimpleNamespace(capture_fn=None)
    router.set_capture_fn = lambda callback: setattr(router, "capture_fn", callback)

    def experts(x):
        ids = x.long()
        if precision == "fp8":
            ids = torch.cat((ids, torch.full_like(ids, 99)))
        router.capture_fn(ids)
        return x + 1

    experts.experts = SimpleNamespace(router=router)
    layer = torch.nn.Module()
    layer.forward = lambda x, replay_topk_idx: (x * replay_topk_idx, None)
    phases = (torch.tensor([2, 0]), torch.tensor([1]))
    bindings = Bindings(precision=precision)
    forward = _moe_forward(layer, lambda: experts, lambda: phases, bindings, needs_ids=False)
    x = torch.tensor([[1.0, 2.0], [3.0, 2.0], [2.0, 1.0]], requires_grad=True)
    y, bias = forward(x)
    forward(x + 3)
    y.sum().backward()
    assert bias is None and torch.equal(y, x + 1)
    assert torch.equal(x.grad, x)
    assert counts == [2, 1, 2, 1] and router.capture_fn is None


@pytest.mark.parametrize("recompute", [False, True])
def test_replay_keeps_the_native_vjp(recompute):
    weight = torch.nn.Parameter(torch.tensor([1.5, -0.75]))
    frozen = torch.tensor([3.0, -2.0])
    calls = []

    def native(x):
        calls.append("native")
        return x * weight, x * frozen

    def fast(x):
        calls.append("fast")
        return x * weight + 4, x * frozen - 1

    def apply(x):
        return replay(fast, native, x, parameters=(weight,))

    expected = torch.zeros_like(weight)
    for index in range(2):
        calls.clear()
        x = torch.tensor([1.0 + index, -3.5], requires_grad=True)
        dy = torch.tensor([-0.5, 0.75])
        dz = torch.tensor([2.0, -0.125])
        y, z = checkpoint(apply, x, use_reentrant=True) if recompute else apply(x)
        assert calls == ["fast"]
        assert torch.equal(y, x * weight + 4)
        assert torch.equal(z, x * frozen - 1)
        torch.autograd.backward((y, z), (dy, dz))
        assert calls == ["fast"] * (1 + recompute) + ["native"]
        assert torch.equal(x.grad, dy * weight + dz * frozen)
        expected += dy * x.detach()
        assert torch.equal(weight.grad, expected)
        assert frozen.grad is None


def test_replay_rejects_stale_parameters():
    layer = torch.nn.Linear(2, 1, bias=False)
    y = replay(layer, layer, torch.ones(2), parameters=layer.parameters())
    with torch.no_grad():
        layer.weight.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace"):
        y.backward()


def test_bindings_are_instance_local_and_reversible():
    model = torch.nn.Identity()
    other = torch.nn.Identity()
    batch = Batch((1,), (2,), (4,))
    with pytest.raises(RuntimeError, match="interrupted"), Bindings() as bindings:
        bindings.replace(model, "forward", lambda x: x + 1)
        assert model(1) == 2 and other(1) == 1
        with bindings.request(batch):
            assert bindings.batch is batch
            raise RuntimeError("interrupted")
    assert bindings.batch is None
    assert "forward" not in vars(model)
    assert model(1) == 1


def test_retired_expert_weights_are_released_without_collecting_shared_caches():
    retired = torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False))
    layer = retired[0]
    layer.weight.weight_loader = layer.forward
    layer.alias = layer.weight
    layer.routed_experts = torch.nn.Module()
    layer.routed_experts.quant_method = {"scale": layer.weight}
    weight = weakref.ref(layer.weight)
    cache = torch.nn.Module()
    cache.register_buffer("cos_sin_cache", torch.ones(2))
    retired.add_module("rotary", cache)
    with Bindings() as undo:
        undo.callback(release_weights, retired)
        assert layer.weight is weight()
    assert weight() is None
    assert cache.cos_sin_cache is not None


@pytest.mark.parametrize(
    ("boundaries", "expected"),
    [([], [128]), ([], [128, 1]), ([64], [64, 128, 1]), ([1, 132], [1, 128, 3, 128, 4])],
)
def test_expert_and_gate_tiles_follow_document_boundaries(monkeypatch, boundaries, expected):
    monkeypatch.setattr(worker, "_prefill_boundaries", lambda: boundaries)
    rows = torch.arange(sum(expected))
    sizes = []

    def gate(x):
        sizes.append(len(x))
        return x, None

    def experts(x, ids, mega_gate_metadata=None):
        assert torch.equal(x, ids)
        return gate(x)[0]

    logits, bias = worker._bounded_gate(gate)(rows)
    assert bias is None and torch.equal(rows, logits) and sizes == expected
    sizes.clear()
    assert torch.equal(worker._bounded_moe(experts)(rows, rows), rows) and sizes == expected
    if len(expected) > 1:
        with pytest.raises(ValueError, match="bias-free"):
            worker._bounded_gate(lambda x: (x, x))(rows)


def test_independent_raw_scores():
    tokens = torch.tensor([[3, 2, 0], [4, 8, 1]])
    mask = tokens.ne(0)
    raw = torch.tensor([[-3.0, -6.0, float("nan")], [-0.5, -0.25, -2.0]])
    actor = Scores(2, ("first", "second"), tokens, mask, raw)
    worker = replace(actor, raw=raw.clone())
    assert compare_scores(actor, worker) == {"tokens": 5, "max_abs": 0, "mean": 0, "std": 0, "kl": 0}
    wrong = raw.clone()
    wrong[1, 2] += 0.01
    for other in (
        actor,
        replace(worker, version=1),
        replace(worker, requests=("second", "first")),
        replace(worker, tokens=tokens.roll(1, 1)),
        replace(worker, mask=mask.roll(1, 1)),
        replace(worker, raw=wrong),
        replace(worker, raw=raw.clone().fill_diagonal_(float("inf"))),
    ):
        with pytest.raises(ValueError):
            compare_scores(actor, other)
    empty = torch.zeros_like(mask)
    with pytest.raises(ValueError):
        compare_scores(replace(actor, mask=empty), replace(worker, mask=empty))
