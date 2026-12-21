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

"""Use an inference forward and the original training VJP at a tensor boundary."""

import torch


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fast, native, input_count, *tensors):
        ctx.native = native
        ctx.input_count = input_count
        ctx.save_for_backward(*tensors)
        ctx.set_materialize_grads(False)
        return fast(*tensors[:input_count])

    @staticmethod
    def backward(ctx, *cotangents):
        saved = ctx.saved_tensors
        # Keep parameter identity for the bound native module, but cut the upstream graph at each input.
        inputs = [x.detach().requires_grad_(x.requires_grad) for x in saved[: ctx.input_count]]
        targets = [x for x in (*inputs, *saved[ctx.input_count :]) if x.requires_grad]
        with torch.enable_grad():
            outputs = ctx.native(*inputs)
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        pairs = [(y, grad) for y, grad in zip(outputs, cotangents, strict=True) if grad is not None and y.requires_grad]
        if not pairs:
            return (None,) * (3 + len(saved))
        values, upstream = zip(*pairs, strict=True)
        grads = iter(torch.autograd.grad(values, targets, upstream, allow_unused=True))
        return None, None, None, *(next(grads) if x.requires_grad else None for x in saved)


def replay(fast, native, *inputs, parameters=()):
    """Evaluate fast(*inputs). In backward replay native on the same inputs, choices and parameter versions.

    Pass differentiable state as tensor inputs and the native module's trainable parameters by reference.
    Capture immutable discrete choices in the callables. A callable returns one tensor or a tuple of tensors.
    """
    if not torch.is_grad_enabled():
        return fast(*inputs)
    parameters = tuple(parameters)
    if len(set(parameters)) != len(parameters):
        raise ValueError("replay requires each parameter exactly once")
    return _Replay.apply(fast, native, len(inputs), *inputs, *parameters)
