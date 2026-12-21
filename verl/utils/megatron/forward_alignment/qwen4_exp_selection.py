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
"""Bitwise stable, causal QSA selection for the short SM90 context."""

import triton
import triton.language as tl


@triton.jit
def _qsa_order(
    scores, visible, selected, ld_score, ld_visible, ld_selected, width, K: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    ids = tl.arange(0, BLOCK)
    length = tl.load(visible + row * ld_visible)
    if length <= K:
        result = tl.where(ids < length, ids, -1)
        tl.store(selected + row * ld_selected + ids, result, mask=ids < K)
    else:
        valid = (ids < length) & (ids < width)
        value = tl.load(scores + row * ld_score + ids, mask=valid, other=-float("inf"))
        bits = value.to(tl.uint32, bitcast=True)
        bits = tl.where(value == 0, 0, bits).to(tl.uint32)
        ranked = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
        ranked = tl.where(value != value, 0xFFFFFFFF, ranked)
        # Higher scores first, then earlier column index on ties.
        packed = (ranked.to(tl.int64) << 16) + (65535 - ids).to(tl.int64)
        packed = tl.where(valid, packed, 0)
        ordered = tl.sort(packed, descending=True)
        result = (65535 - (ordered & 65535)).to(tl.int32)
        tl.store(selected + row * ld_selected + ids, result, mask=ids < K)


def select(logits, visible, blocks):
    rows, width = logits.shape
    k = blocks.shape[1]
    if rows:
        _qsa_order[(rows,)](
            logits,
            visible,
            blocks,
            logits.stride(0),
            visible.stride(0),
            blocks.stride(0),
            width,
            K=k,
            BLOCK=triton.next_power_of_2(max(width, k)),
            num_warps=4,
        )
