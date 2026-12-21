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


"""Keep the final prompt fragment on vLLM's prefill path after a prefix hit."""

import vllm
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


class _AlignedPrefill:
    def _get_local_prefix_cache_hit(self, request, max_cache_hit_length=None):
        # A one-token tail would take the decode graph and change the first
        # response score. Let vLLM find the longest valid hit under this cap.
        limit = max(0, request.num_tokens - 2)
        if max_cache_hit_length is not None:
            limit = min(limit, max_cache_hit_length)
        lookup = super()._get_local_prefix_cache_hit
        result = lookup(request, limit)
        if self.vllm_config.model_config.hf_config.model_type == "deepseek_v41":
            # DeepSeek prefill uses 128-token MoE tiles. A partially shared
            # prefix may hit an odd 64-token page even with an aligned cap.
            # Ask vLLM again for valid blocks across all hybrid cache groups.
            while result[1] % 128:
                limit = result[1] // 128 * 128
                result = lookup(request, limit)
                if not 0 <= result[1] <= limit:
                    raise RuntimeError("vLLM returned a prefix outside the requested cache limit")
        return result


class AlignedScheduler(_AlignedPrefill, Scheduler):
    pass


class AlignedAsyncScheduler(_AlignedPrefill, AsyncScheduler):
    pass


def configure_aligned_scheduler(config, model_type):
    """Select the scheduler after vLLM resolves the platform's async setting."""
    if not config.cache_config.enable_prefix_caching:
        return
    if vllm.__version__.split("+")[0] != "0.35.0" or model_type not in ("qwen4_exp", "deepseek_v41"):
        raise ValueError("Aligned prefix caching requires vLLM 0.35.0 and a supported policy")
    scheduler = config.scheduler_config
    supported = {Scheduler: AlignedScheduler, AsyncScheduler: AlignedAsyncScheduler}
    current = scheduler.get_scheduler_cls()
    if current not in supported:
        raise ValueError("Aligned prefix caching requires a standard vLLM scheduler")
    scheduler.scheduler_cls = supported[current]
