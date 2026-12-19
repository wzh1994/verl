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

"""Compare independent response scores without dropping unmatched tokens."""

from dataclasses import dataclass

import torch

from .replay import replay


def bind_head(model, bindings):
    """Use the worker projection while keeping the policy head's backward pass."""
    from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant

    head = getattr(model, "language_model", model).output_layer
    native = head.forward
    if getattr(head, "bias", None) is not None:
        raise ValueError("Forward alignment requires a bias-free language model head")

    def forward(hidden_states, weight=None, **kwargs):
        parameter = weight if weight is not None else head.weight

        def training(x):
            return native(x, weight=weight, **kwargs)[0]

        logits = replay(
            lambda x: linear_batch_invariant(x, parameter), training, hidden_states, parameters=(parameter,)
        )
        return logits, None

    bindings.replace(head, "forward", forward)


def aligned_log_probs(logits, labels, native):
    """Run the worker's exact row reduction and replay Megatron CE for the gradient."""
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    def score(x, y):
        # Megatron's Float16Module upcasts the BF16 head output. The worker reduces the original rows.
        rows = x.reshape(-1, x.size(-1)).to(torch.bfloat16)
        values = compute_token_logprobs(rows, y.reshape(-1, 1))
        return values.view_as(y)

    # Core normalizes FP32 logits in place. Do not change the saved activation.
    return replay(score, lambda x, y: native(x.clone(), y), logits, labels)


@dataclass(frozen=True)
class Scores:
    version: int
    requests: tuple[str, ...]
    tokens: torch.Tensor
    mask: torch.Tensor
    raw: torch.Tensor


def compare_scores(actor: Scores, rollout: Scores) -> dict[str, float]:
    """Require matching versions, requests, positions, response tokens and finite raw log probabilities."""
    if actor.version != rollout.version or actor.requests != rollout.requests:
        raise ValueError("Request or weight version mismatch")
    if actor.raw.data_ptr() == rollout.raw.data_ptr() and actor.raw.device == rollout.raw.device:
        raise ValueError("Actor and rollout must supply independent scores")
    for side in (actor, rollout):
        if side.tokens.shape != side.raw.shape or side.mask.shape != side.raw.shape or side.raw.ndim != 2:
            raise ValueError("Expected response tokens, mask and scores with matching [batch, response] shapes")
        if len(side.requests) != len(side.raw) or len(set(side.requests)) != len(side.requests):
            raise ValueError("Missing or duplicate request")
    mask = actor.mask.bool().cpu()
    if not mask.any() or not mask.any(dim=1).all() or not torch.equal(mask, rollout.mask.bool().cpu()):
        raise ValueError("Empty or mismatched response mask")
    if not torch.equal(actor.tokens.cpu()[mask], rollout.tokens.cpu()[mask]):
        raise ValueError("Response token mismatch")
    delta = actor.raw.detach().cpu().double()[mask] - rollout.raw.detach().cpu().double()[mask]
    if not torch.isfinite(delta).all():
        raise ValueError("Non-finite response score")
    if delta.any():
        row, pos = mask.nonzero()[delta.ne(0).nonzero()[0, 0]].tolist()
        raise ValueError(f"Raw score mismatch for {actor.requests[row]} at response {pos}, max={delta.abs().max()}")
    return {
        "tokens": delta.numel(),
        "max_abs": delta.abs().max().item(),
        "mean": delta.mean().item(),
        "std": delta.std(correction=0).item(),
        "kl": (delta.expm1() - delta).mean().item(),
    }
