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
"""Keep vLLM 0.35's Marlin MoE stream-K tail away from live decode rows."""

import torch
import triton
import triton.language as tl

from verl.utils.distributed.device import get_torch_device


@triton.jit
def _whole_k(active, blocks, n: tl.constexpr, k: tl.constexpr, grid: tl.constexpr):
    # Marlin assigns whole K tiles to the leading waves. The residual
    # wave absorbs one more grid when it occupies at most a third of it.
    tiles = blocks * (n // 64)
    tail = tiles % grid
    tail = tl.where(tail * 3 <= grid, tail + grid, tail)
    full_k = (tail * (k // 128) + grid - 1) // grid == k // 128
    covered = tiles - tail >= active * (n // 64)
    return tl.min(tl.where((blocks >= active) & (full_k | covered), blocks, 2147483647), 0)


@triton.jit
def _extend_blocks(
    sorted_ids,
    expert_ids,
    count,
    ids,
    experts,
    counts,
    routes: tl.constexpr,
    width: tl.constexpr,
    hidden: tl.constexpr,
    grid: tl.constexpr,
    capacity: tl.constexpr,
):
    active = tl.load(count) // 8
    block = tl.arange(0, capacity)
    last = tl.minimum(block, active - 1)
    tl.store(experts + block, tl.load(expert_ids + last, active > 0, 0))
    slots = tl.arange(0, capacity * 8)
    # Repeat a legal expert ID with only padding tokens. Both projections
    # use the same routes but may require different numbers of empty tiles.
    tl.store(ids + slots, tl.load(sorted_ids + slots, slots < active * 8, routes))
    tl.store(counts, 8 * _whole_k(active, block, 2 * width, hidden, grid))
    tl.store(counts + 1, 8 * _whole_k(active, block, hidden, width, grid))


class _WholeK(torch.overrides.TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.blocks = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not torch.ops._moe_C.moe_wna16_marlin_gemm:
            return func(*args, **(kwargs or {}))

        # Direct vLLM 0.35 op. Leave the quantized weights, scales, top-k
        # weights, activation and native FP32 reduction path in place.
        route_weights, block_size, top_k = args[11:14]
        if self.blocks is None:
            hidden, width = args[18], args[17] // 2
            if block_size != 8 or hidden % 128 or width % 128:
                raise ValueError("Unsupported Marlin MXFP4 decode tile")
            self.ctas = 2 if route_weights.numel() == top_k else 3
            grid = self.ctas * get_torch_device().get_device_properties(route_weights.device).multi_processor_count
            # At most two waves are assigned to the stream-K tail.
            routes = route_weights.numel()
            capacity = triton.next_power_of_2(routes + 2 * grid * 64 // min(hidden, 2 * width) + 2)
            buffer = route_weights.new_empty((9 * capacity + 2,), dtype=torch.int32)
            self.blocks = buffer.split((8 * capacity, capacity, 2))
            _extend_blocks[(1,)](*args[8:11], *self.blocks, routes, width, hidden, grid, capacity)

        ids, experts, counts = self.blocks
        count = counts[1:] if top_k == 1 else counts[:1]
        return func(*args[:8], ids, experts, count, *args[11:-3], 128, 64, self.ctas)


def grouped_experts(original):
    def apply(output, hidden_states, *args, **kwargs):
        if 0 < len(hidden_states) <= 4:
            with _WholeK():
                return original(output, hidden_states, *args, **kwargs)
        return original(output, hidden_states, *args, **kwargs)

    return apply


def bind_small_linear(layer, method, bindings):
    from functools import partial

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from .worker import decode_linear

    shapes = {(32, 5120): (16, 128, 1, 4), (128, 512): (32, 128, 2, 4), (16, 5120): (16, 128, 1, 4)}
    if isinstance(method, UnquantizedLinearMethod) and tuple(layer.weight.shape) in shapes:
        bindings.replace(method, "apply", partial(decode_linear, shapes=shapes))
