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
"""Publish Qwen4-Exp routed experts in vLLM's block-FP8 checkpoint layout."""

import torch

_BLOCK = (128, 128)
_PROJECTIONS = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")


def engine_kwargs(hf_config):
    """Use dynamic FP8 activations only for routed experts on the worker and the actor."""
    ignored = ["language_model.lm_head"]
    for index in range(hf_config.text_config.num_hidden_layers):
        prefix = f"language_model.model.layers.{index}."
        ignored.extend(
            prefix + name
            for name in (
                "linear_attn.in_proj_qkvz",
                "linear_attn.in_proj_ba",
                "linear_attn.out_proj",
                "self_attn.qkv_proj",
                "self_attn.o_proj",
                "self_attn.indexer.index_qk_proj",
                "mlp.shared_expert.gate_up_proj",
                "mlp.shared_expert.down_proj",
                "ple.ple_embedding.ngram_embedding",
                "ple.kv_proj",
            )
        )
    config = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": list(_BLOCK),
        "ignored_layers": ignored,
    }
    # Pin both options so the server's DeepGEMM defaults cannot change the
    # activation scaling policy for Triton experts. Dense layers stay BF16.
    return {
        "quantization": "fp8",
        "hf_overrides": {"quantization_config": config},
        "moe_backend": "triton",
        "linear_backend": "auto",
    }


def expected_keys(keys):
    """Extend the BF16 manifest before any weight buckets arrive."""
    names = set(keys)
    scales = {name + "_scale_inv" for name in names if name.endswith(_PROJECTIONS)}
    if not scales or scales & names:
        raise ValueError("Expected an unquantized Qwen4-Exp expert manifest")
    return names | scales


def quantize_weights(weights):
    """Convert stacked [expert, out, in] weights without modifying the policy master."""
    height, width = _BLOCK
    limit = torch.finfo(torch.float8_e4m3fn).max
    for name, value in weights:
        if not name.endswith(_PROJECTIONS):
            yield name, value
            continue
        if value.ndim != 3 or value.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be a stack of BF16 expert matrices")
        experts, rows, columns = value.shape
        if rows % height or columns % width:
            raise ValueError(f"{name} must contain complete 128x128 blocks")
        # Match verl's block quantizer, including the minimum scale for empty blocks.
        blocks = value.detach().float().reshape(experts, rows // height, height, columns // width, width)
        scales = blocks.abs().amax((2, 4)).clamp_min_(1e-4).mul_(1 / limit)
        blocks.div_(scales[:, :, None, :, None]).clamp_(-limit, limit)
        yield name, blocks.to(torch.float8_e4m3fn).reshape_as(value)
        yield name + "_scale_inv", scales


def graph_scales(model):
    """Retain the scale storage read by each captured Triton expert kernel."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
    from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod

    scales = {}
    for name, layer in model.named_modules():
        if not isinstance(layer, RoutedExperts):
            continue
        method = layer.quant_method
        if (
            type(method) is not Fp8MoEMethod
            or method.fp8_backend is not Fp8MoeBackend.TRITON
            or method.experts_cls is not TritonExperts
            or method.quant_config.activation_scheme != "dynamic"
            or tuple(method.weight_block_size or ()) != _BLOCK
            or method.moe_quant_config is None
        ):
            return None
        config = method.moe_quant_config
        for projection, scale in (("w13", config.w1_scale), ("w2", config.w2_scale)):
            registered = getattr(layer, f"{projection}_weight_scale_inv", None)
            if (
                not isinstance(scale, torch.Tensor)
                or scale.dtype != torch.float32
                or not scale.is_contiguous()
                or not isinstance(registered, torch.Tensor)
                or registered.device != scale.device
                or not torch.equal(scale, registered)
            ):
                return None
            scales[name, projection] = scale.detach()
    return scales or None


def refresh_graph_scales(captured, current):
    """Refill the original graph's private scales only after validating the whole layout."""
    if not captured or not current or captured.keys() != current.keys():
        return False
    for key, old in captured.items():
        new = current[key]
        if (old.shape, old.dtype, old.device, old.stride()) != (new.shape, new.dtype, new.device, new.stride()):
            return False
    for key, old in captured.items():
        old.copy_(current[key])
    return True
