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

"""Keep inference bindings and request boundaries local to one policy instance."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class Batch:
    prompt_lengths: tuple[int, ...]
    lengths: tuple[int, ...]
    padded_lengths: tuple[int, ...]


class Bindings(ExitStack):
    batch: Batch | None = None

    def __init__(self, model_path=None, bridge=None, hf_config=None, precision="bf16"):
        super().__init__()
        self.model_path = model_path
        self.bridge = bridge
        self.hf_config = hf_config
        self.precision = precision
        self.version = 0
        self.vllm_config = None
        self.input_ids = None

    def begin_batch(self, input_ids, packed, response_mask, packed_ids):
        lengths = tuple(input_ids.offsets().diff().tolist())
        padded = tuple(packed.cu_seqlens_q_padded.diff().tolist())
        if response_mask is None:
            raise ValueError("Forward alignment needs response boundaries")
        if response_mask.is_nested:
            response_lengths = response_mask.offsets().diff()
        else:
            response_lengths = response_mask.sum(dim=1)
        prompts = tuple(n - r for n, r in zip(lengths, response_lengths.tolist(), strict=True))
        if any(p < 1 or p >= n or length < n for p, n, length in zip(prompts, lengths, padded, strict=True)):
            raise ValueError("Invalid prompt, response or padding lengths")
        self.batch = Batch(prompts, lengths, padded)
        self.input_ids = packed_ids.reshape(-1)

    def replace(self, module, name, value):
        """Restore inherited methods by deleting the override when the binding closes."""
        previous = vars(module)
        if name in previous:
            self.callback(setattr, module, name, previous[name])
        else:
            self.callback(delattr, module, name)
        setattr(module, name, value)

    @contextmanager
    def request(self, batch):
        previous = self.batch
        previous_ids = self.input_ids
        self.batch = batch
        try:
            yield
        finally:
            self.batch = previous
            self.input_ids = previous_ids


def bind_model(model, backend, hf_config, precision="bf16"):
    """Install the model-specific kernels on the original unwrapped training module."""
    from .moe import bind_moe
    from .scores import bind_head

    model_type = hf_config.model_type
    if model_type not in ("qwen4_exp", "deepseek_v41"):
        raise ValueError(f"Unsupported forward alignment model: {model_type}")
    if precision != "bf16" and precision != {"qwen4_exp": "fp8", "deepseek_v41": "mixed"}[model_type]:
        raise ValueError(f"Unsupported precision {precision!r} for {model_type}")
    bindings = Bindings(backend.model_path, backend.config.bridge, hf_config, precision)
    try:
        import_module(f".{model_type}", __package__).bind(model, bindings)
        bind_moe(model, bindings)
        bind_head(model, bindings)
    except BaseException:
        bindings.close()
        raise
    return bindings
