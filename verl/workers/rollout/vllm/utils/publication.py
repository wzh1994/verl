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


"""Verify complete, ordered, single-rank policy publications before reloading vLLM."""

import json
from pathlib import Path


def expected_keys(config, precision):
    """Read the receiver's checkpoint manifest independently of the incoming buckets."""
    checkpoint = Path(config.model)
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        keys = set(json.loads(index.read_text())["weight_map"])
    else:
        from safetensors import safe_open

        with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
            keys = set(weights.keys())

    if config.hf_config.model_type == "qwen4_exp":
        # Language-only Qwen policies omit the frozen vision tower at both endpoints.
        keys = {name for name in keys if not name.startswith("model.visual.")}
        if precision == "fp8":
            from verl.utils.megatron.forward_alignment.qwen4_exp_fp8 import expected_keys as with_scales

            keys = with_scales(keys)
    return keys


class Publication:
    """Stage one transfer. A failed or interrupted transfer cannot mutate the serving model."""

    def __init__(self, version, keys):
        if not isinstance(version, int) or version < 0 or not keys:
            raise ValueError("A publication requires a nonnegative version and a nonempty key set")
        self.version = version
        self.remaining = set(keys)
        self.sequence = 0
        self.complete = False
        self.weights = []
        self.nbytes = 0

    def check(self, message):
        if self.complete or message.get("version") != self.version or message.get("sequence") != self.sequence:
            raise ValueError(f"Expected policy version {self.version}, bucket {self.sequence}")
        names = message["bucket_meta"].keys()
        extra = names - self.remaining
        if extra:
            raise ValueError(f"Duplicate or unexpected policy weights: {sorted(extra)[:5]}")
        self.remaining.difference_update(names)
        if message["is_last"] and self.remaining:
            raise ValueError(f"Missing policy weights: {sorted(self.remaining)[:5]}")
        self.sequence += 1

    def stage(self, weights, is_last):
        # The sender immediately reuses its IPC buffer after each bucket acknowledgement.
        for name, tensor in weights:
            self.weights.append((name, tensor.clone()))
            self.nbytes += tensor.nbytes
        self.complete = is_last and not self.remaining

    def receipt(self):
        if not self.complete:
            raise RuntimeError("Incomplete policy publication")
        return dict(version=self.version, buckets=self.sequence, tensors=len(self.weights), nbytes=self.nbytes)
