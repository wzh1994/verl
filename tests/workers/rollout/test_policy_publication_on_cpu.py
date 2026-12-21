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

from verl.workers.rollout.vllm.utils.publication import Publication, expected_keys, graph_storage, reuse_graph


@pytest.mark.parametrize("asynchronous", [False, True])
def test_aligned_prefix_lookup_keeps_prefill_and_respects_a_stricter_limit(asynchronous):
    pytest.importorskip("vllm")
    from verl.workers.rollout.vllm.utils import aligned_scheduler as aligned

    native = aligned.AsyncScheduler if asynchronous else aligned.Scheduler
    scheduler = SimpleNamespace(get_scheduler_cls=lambda: native, scheduler_cls=None)
    cache = SimpleNamespace(enable_prefix_caching=False)
    config = SimpleNamespace(scheduler_config=scheduler, cache_config=cache)
    aligned.configure_aligned_scheduler(config, "qwen4_exp")
    assert scheduler.scheduler_cls is None
    cache.enable_prefix_caching = True
    aligned.configure_aligned_scheduler(config, "qwen4_exp")
    assert issubclass(scheduler.scheduler_cls, native)

    def lookup(request, limit):
        hit = min(limit, request.cached) // 64 * 64
        return [], hit, 0

    manager = SimpleNamespace(get_computed_blocks=lookup)
    instance = object.__new__(scheduler.scheduler_cls)
    instance.connector = None
    instance.kv_cache_manager = manager
    policy = SimpleNamespace(model_type="qwen4_exp")
    instance.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=policy))
    for tokens, cached, bound, expected in [
        (1, 0, None, 0),
        (2, 0, None, 0),
        (513, 512, None, 448),
        (514, 512, None, 512),
        (514, 320, None, 320),
        (514, 512, 128, 128),
        (1601, 1600, None, 1536),
        (1602, 1600, None, 1600),
    ]:
        request = SimpleNamespace(num_tokens=tokens, cached=cached)
        assert instance._get_local_prefix_cache_hit(request, bound) == ([], expected, 0, False)

    policy.model_type = "deepseek_v41"
    for tokens, cached, bound, expected in [
        (66, 64, None, 0),
        (130, 128, None, 128),
        (513, 512, None, 384),
        (514, 512, None, 512),
        (514, 320, None, 256),
        (514, 512, 192, 128),
    ]:
        request = SimpleNamespace(num_tokens=tokens, cached=cached)
        assert instance._get_local_prefix_cache_hit(request, bound) == ([], expected, 0, False)

    # A hybrid cache can have no usable shorter prefix. Return the blocks
    # and shared boundary from the last lookup, even if it misses entirely.
    manager.get_computed_blocks = lambda request, limit: ([limit], {192: 192, 128: 0}[limit], limit)
    assert instance._get_local_prefix_cache_hit(SimpleNamespace(num_tokens=194)) == ([128], 0, 128, False)

    scheduler.get_scheduler_cls = lambda: object
    with pytest.raises(ValueError, match="standard"):
        aligned.configure_aligned_scheduler(config, "deepseek_v41")


def test_complete_snapshot_retains_the_received_bytes():
    keys = {"engram.embed.weight", "engram.embed.scale"}
    tx = Publication(3, keys)
    buffer = torch.tensor([1, 2], dtype=torch.uint8)
    for sequence, name in enumerate(sorted(keys)):
        tx.check(dict(version=3, sequence=sequence, bucket_meta={name: {}}, is_last=False))
        tx.stage([(name, buffer)], False)
        buffer.add_(1)
    with pytest.raises(RuntimeError, match="Incomplete"):
        tx.receipt()
    tx.check(dict(version=3, sequence=2, bucket_meta={}, is_last=True))
    tx.stage([], True)
    assert tx.receipt() == dict(version=3, buckets=3, tensors=2, nbytes=4)
    assert [tensor.tolist() for _, tensor in tx.weights] == [[1, 2], [2, 3]]


@pytest.mark.parametrize("fault", ["version", "sequence", "missing", "duplicate"])
def test_reject_bad_bucket_and_require_a_full_retry(fault):
    tx = Publication(7, {"weight", "scale"})
    tx.check(dict(version=7, sequence=0, bucket_meta={"weight": {}}, is_last=False))
    tx.stage([("weight", torch.ones(1))], False)
    message = dict(version=7, sequence=1, bucket_meta={"scale": {}}, is_last=True)
    if fault == "missing":
        message["bucket_meta"] = {}
    elif fault == "duplicate":
        message["bucket_meta"] = {"weight": {}}
    else:
        message[fault] += 1
    with pytest.raises(ValueError):
        tx.check(message)
    with pytest.raises(RuntimeError, match="Incomplete"):
        tx.receipt()


def test_receiver_requires_fp8_scales_from_its_own_manifest(tmp_path):
    from safetensors.torch import save_file

    expert = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    save_file({expert: torch.ones(1), "model.visual.proj": torch.zeros(1)}, tmp_path / "model.safetensors")
    config = SimpleNamespace(model=tmp_path, hf_config=SimpleNamespace(model_type="qwen4_exp"))
    assert expected_keys(config, "bf16") == {expert}
    assert expected_keys(config, "fp8") == {expert, expert + "_scale_inv"}


def test_graph_reuse_requires_stable_model_workspace_and_cache():
    class Owner:
        pass

    model = torch.nn.Linear(4, 4)
    model.scratch = torch.ones(2, 2)
    manager = Owner()
    manager.graphs = {1: Owner()}
    workspace = Owner()
    workspace.is_locked = lambda: True
    workspace._current_workspaces = [torch.empty(2)]
    workspace._persistent_resources = [{}]
    workspace._retained = [None]
    config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_exp"), quantization=None)
    runner = SimpleNamespace(
        get_model=lambda: model,
        vllm_config=SimpleNamespace(model_config=config),
        cudagraph_manager=manager,
        kv_caches=[torch.ones(2)],
    )

    def storage():
        return graph_storage(runner, workspace, "bf16")

    captured = storage()
    model.weight.detach().add_(1)
    assert reuse_graph(captured, storage())
    for tensors in (runner.kv_caches, workspace._current_workspaces):
        old = tensors[0]
        tensors[0] = old.clone()
        assert not reuse_graph(captured, storage())
        tensors[0] = old
    model.scratch = model.scratch.T
    assert not reuse_graph(captured, storage())
    model.scratch = model.scratch.T
    assert reuse_graph(captured, storage())
    manager.graphs[1] = Owner()
    assert not reuse_graph(captured, storage())
    model.quant_method = Owner()
    assert storage() is None
    del model.quant_method
    workspace._persistent_resources[0]["lock"] = Owner()
    assert storage() is None
    del workspace._persistent_resources
    assert storage() is None


def test_graph_reuse_checks_captured_storage_and_idle_locks(monkeypatch):
    from verl.utils.distributed import device
    from verl.workers.rollout.vllm.utils.publication import GraphStorage, _layout

    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(
        device, "get_torch_device", lambda: SimpleNamespace(synchronize=lambda: None, current_stream=lambda: stream)
    )

    def snapshot(value):
        scales = torch.full((2,), value)
        lock = torch.zeros(4, dtype=torch.int32)
        return GraphStorage({}, {"scale": scales}, (lock,), (_layout(scales), _layout(lock)))

    captured, current = snapshot(1), snapshot(2)
    previous = captured.scales["scale"]
    for lock in (*captured.locks, *current.locks):
        lock[0] = 1
        assert not reuse_graph(captured, current)
        assert previous.tolist() == [1, 1]
        lock.zero_()
    assert reuse_graph(captured, current)
    assert previous.tolist() == [2, 2]
    current.scales["scale"].fill_(3)
    captured.scales["scale"] = previous.clone()
    assert not reuse_graph(captured, current)
    assert previous.tolist() == [2, 2]
