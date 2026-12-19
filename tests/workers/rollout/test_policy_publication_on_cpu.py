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

from verl.workers.rollout.vllm.utils.publication import Publication, expected_keys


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
