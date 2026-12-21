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
"""Stable short-row index selection for Hopper."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _score_key(values):
    # Match the signed ordering of CUDA radix sort, including the
    # payload of a NaN. Both representations of zero have one key.
    bits = values.to(tl.int32, bitcast=True)
    return tl.where((bits & 0x7FFFFFFF) == 0, 0, bits ^ ((bits >> 31) & 0x7FFFFFFF))


@triton.jit
def _stable_rank(scores, count, out, rowstride, outstride, WIDTH: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr):
    row = tl.program_id(1)
    group = tl.program_id(0)
    n = tl.minimum(tl.load(count + row), WIDTH)
    if n <= K:
        if group == 0:
            cols = tl.arange(0, K)
            tl.store(out + row * outstride + cols, tl.where(cols < n, cols, -1))
    elif group * GROUP < n:
        ids = group * GROUP + tl.arange(0, GROUP)
        cols = tl.arange(0, WIDTH)
        values = tl.load(scores + row * rowstride + cols, cols < n, -float("inf"))
        targets = tl.load(scores + row * rowstride + ids, ids < n, -float("inf"))
        vals = _score_key(values)
        tgts = _score_key(targets)
        # Two positions can never own the same destination. Rank each
        # score by the higher scores and all earlier equal scores.
        better = vals[None, :] > tgts[:, None]
        equal = vals[None, :] == tgts[:, None]
        before = cols[None, :] < ids[:, None]
        ranks = tl.sum(((cols[None, :] < n) & (better | (equal & before))).to(tl.int32), 1)
        tl.store(out + row * outstride + ranks, ids, (ids < n) & (ranks < K))


@triton.jit
def _compact(scores, values, indices, WIDTH: tl.constexpr, SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, SIZE)
    score = tl.load(scores + row * WIDTH + cols, cols < WIDTH, -float("inf"))
    valid = score != -float("inf")
    prefix = tl.cumsum(valid.to(tl.int32), 0)
    total = tl.sum(valid.to(tl.int32), 0)
    slot = tl.where(valid, prefix - 1, total + cols - prefix)
    tl.store(values + row * WIDTH + slot, score, cols < WIDTH)
    tl.store(indices + row * WIDTH + slot, cols, cols < WIDTH)


def compact(scores):
    """Keep all scored blocks in document order with the -inf holes moved to the end."""
    rows, width = scores.shape
    values = torch.empty_like(scores)
    indices = torch.empty_like(scores, dtype=torch.int64)
    _compact[(rows,)](scores, values, indices, width, triton.next_power_of_2(width))
    return torch.return_types.topk((values, indices))


def decode(scores, end, output, k):
    """Return true after writing a full short decode output without intermediate sorts."""
    rows = len(scores)
    if (
        rows not in (1, 2, 3, 4)
        or scores.size(1) != 1024
        or k != 512
        or output.shape != (rows, 512)
        or scores.stride(-1) != 1
        or output.stride(-1) != 1
        or end.numel() != rows
        or not end.is_contiguous()
        or not scores.is_cuda
        or scores.device != end.device
        or output.device != scores.device
        or scores.dtype != torch.float32
        or end.dtype != torch.int32
        or output.dtype != torch.int32
    ):
        return False
    _stable_rank[(128, rows)](scores, end, output, scores.stride(0), output.stride(0), 1024, 512, 8, num_warps=4)
    return True
