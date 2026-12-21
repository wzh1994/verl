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
"""Zero-pad small Hopper mHC inputs without a separate concatenation."""

from vllm.triton_utils import tl, triton


@triton.jit
def _pad_rows(source, output, live: tl.constexpr, full: tl.constexpr, TILE: tl.constexpr):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    values = tl.load(source + offsets, offsets < live, 0)
    tl.store(output + offsets, values, offsets < full)


def pad_decode(x):
    # 49 is the first TileLang size on SM90. It uses the same split count
    # as the actor's 64-row pack and stays above the CuTe dispatch cutoff.
    output = x.new_empty((49, *x.shape[1:]))
    _pad_rows[(triton.cdiv(output.numel(), 4096),)](x, output, x.numel(), output.numel(), 4096)
    return output
