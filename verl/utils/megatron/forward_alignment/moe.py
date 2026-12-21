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

"""Replay the native mixture of experts with the inference kernel's discrete routes."""

import inspect

import torch
from torch import nn

from .replay import replay


def release_weights(module: nn.Module) -> None:
    """Release a retired bank's private weights even if vLLM keeps its modules alive."""
    # Weight loaders can point back to their layer. Buffers such as RoPE caches may be shared.
    for layer in module.modules():
        routed = getattr(layer, "routed_experts", None)
        if routed is not None:
            # Fused MoE descriptors also retain scales outside the parameter registry.
            routed.quant_method = None
        for name, _ in layer.named_parameters(recurse=False, remove_duplicate=False):
            setattr(layer, name, None)


def _moe_forward(layer, get_experts, phases, bindings, *, needs_ids):
    from vllm.forward_context import set_forward_context

    native = layer.forward
    try:
        inspect.signature(native).bind_partial(replay_topk_idx=None)
    except TypeError as exc:
        raise RuntimeError(
            "forward_alignment requires MoELayer.forward to accept replay_topk_idx. Use Megatron Core 0.22.0."
        ) from exc
    parameters = tuple(p for p in layer.parameters() if p.requires_grad)

    def forward(hidden_states, *args, **kwargs):
        choices = None

        def fast(x):
            nonlocal choices
            experts = get_experts()
            router = experts.experts.router
            flat = x.reshape(-1, x.shape[-1])
            output = torch.zeros_like(flat)
            captured = []
            previous = router.capture_fn
            router.set_capture_fn(lambda ids: captured.append(ids.long().clone()))

            def run(values, *inputs):
                with set_forward_context(None, bindings.vllm_config, num_tokens=len(values)):
                    result = experts(values, *inputs)
                if not captured:
                    raise RuntimeError("The inference MoE did not expose routed expert IDs")
                ids = torch.cat(captured)
                captured.clear()
                return result, ids

            try:
                dispatch = bindings.d_decode(run) if needs_ids else run
                for rows in phases():
                    values = flat.index_select(0, rows)
                    inputs = (bindings.input_ids.index_select(0, rows),) if needs_ids else ()
                    result, ids = dispatch(values, *inputs)
                    output.index_copy_(0, rows, result)
                    if bindings.precision == "fp8":
                        # The inference kernel pads only the final tile. Never replay its dummy routes.
                        ids = ids[: rows.numel()]
                    if choices is None:
                        # Padding never contributes to the loss, but Core expects distinct, in-range IDs.
                        choices = torch.arange(ids.size(1), device=ids.device).expand(len(flat), -1).clone()
                    choices.index_copy_(0, rows, ids)
            finally:
                router.set_capture_fn(previous)
            return output.view_as(x)

        def training(x):
            result, bias = native(x, *args, replay_topk_idx=choices, **kwargs)
            if bias is not None:
                raise RuntimeError("Forward alignment requires bias-free MoE output")
            return result

        return replay(fast, training, hidden_states, parameters=parameters), None

    return forward


def bind_moe(model, bindings):
    from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction

    is_deepseek = bindings.hf_config.model_type == "deepseek_v41"
    if is_deepseek:
        layers = [layer.inner_layer.mlp for layer in model.decoder.layers[1::2]]
        get_experts = bindings.d_experts
        phases = bindings.d_phases
    else:
        from .qwen_moe import build_experts

        layers = [layer.mlp for layer in model.language_model.decoder.layers]
        get_experts = build_experts(model, bindings)
        phases = bindings.q_phases

    for index, layer in enumerate(layers):
        # Scope routing replay to this instance. No batch-level recording or global replay action is needed.
        router = RouterReplay()
        RouterReplay.global_router_replay_instances.remove(router)
        router.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
        bindings.replace(layer.router, "router_replay", router)
        forward = _moe_forward(layer, lambda i=index: get_experts(i), phases, bindings, needs_ids=is_deepseek)
        bindings.replace(layer, "forward", forward)
