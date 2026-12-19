# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Megatron model and HF weight backends. Import each optional stack only on selection."""

import torch


def create_backend(name, **kwargs):
    if name == "nvidia":
        return NvidiaBackend(**kwargs)
    if name == "mcore":
        from .mcore_backend import MCoreBackend

        return MCoreBackend(**kwargs)
    raise ValueError(f"Unsupported Megatron bridge_backend: {name!r}")


class NvidiaBackend:
    """Keep provider finalization and conversion planning local to the NVIDIA path."""

    def __init__(self, model_config, dtype, provider_overrides, enable_routing_replay):
        self.is_value_model = model_config.model_type == "value_model"
        self.model_config = model_config
        self._export_tasks = None
        from verl.workers.engine.megatron.models.bridge import AutoBridge

        # Use Megatron-Bridge to convert HF config to Megatron config
        bridge = AutoBridge.from_hf_pretrained(
            model_config.local_path, trust_remote_code=model_config.trust_remote_code
        )
        # Get Megatron provider and configure it
        provider = bridge.to_megatron_provider(load_weights=False)

        # Value head can't tie embeddings (see the value-model note above). Apply it on
        # the provider here rather than via override_transformer_config.
        if self.is_value_model and hasattr(provider, "share_embeddings_and_output_weights"):
            provider_overrides["share_embeddings_and_output_weights"] = False
        if (
            model_config.hf_config.model_type == "deepseek_v4"
            and not model_config.mtp.enable
            and getattr(provider, "mtp_num_layers", 0)
        ):
            provider_overrides["mtp_num_layers"] = 0
            csa_compress_ratios = getattr(provider, "csa_compress_ratios", None)
            if csa_compress_ratios is not None:
                provider_overrides["csa_compress_ratios"] = csa_compress_ratios[: provider.num_layers]
        if enable_routing_replay:
            if hasattr(provider, "moe_enable_routing_replay"):
                provider_overrides["moe_enable_routing_replay"] = True
            else:
                provider_overrides["enable_routing_replay"] = True

        # Megatron-Bridge >= v0.5.0 provides apply_overrides_and_finalize.
        # Megatron-Bridge <  v0.5.0 does not, so we fall back to manual setattr + finalize.
        if hasattr(provider, "apply_overrides_and_finalize"):
            provider.apply_overrides_and_finalize(
                dtype=dtype,
                overrides=provider_overrides,
            )
        else:
            provider.params_dtype = dtype
            provider.fp16 = dtype == torch.float16
            provider.bf16 = dtype == torch.bfloat16
            for name, value in provider_overrides.items():
                setattr(provider, name, value)
            if hasattr(provider, "finalize"):
                provider.finalize()
        self.provider = provider
        self.bridge = bridge

    def build(self, wrap_config, override_model_config, override_ddp_config, peft_cls):
        from verl.workers.engine.megatron.utils.megatron_utils import make_megatron_module

        return make_megatron_module(
            wrap_config=wrap_config,
            hf_config=self.model_config.hf_config,
            bridge=self.bridge,
            provider=self.provider,
            override_model_config=override_model_config,
            override_ddp_config=override_ddp_config,
            peft_cls=peft_cls,
            peft_config=self.model_config.get("lora", None),
        )

    def load(self, models):
        allowed_mismatched_params = ["output_layer.weight"] if self.is_value_model else []
        self.bridge.load_hf_weights(
            models, self.model_config.local_path, allowed_mismatched_params=allowed_mismatched_params
        )

    def iter_weights(self, models, *, adapter_only, non_merge_lora_sync, adapter_kwargs):
        if adapter_only:
            return self.bridge.export_adapter_weights(models, **adapter_kwargs)
        # FP8 checkpoints build specialized tasks inside Bridge on each export.
        if getattr(self.bridge, "export_weight_dtype", None) == "fp8":
            tasks = None
        else:
            if self._export_tasks is None:
                self._export_tasks = self.bridge.get_conversion_tasks(models)
            tasks = self._export_tasks
        kwargs = {"merge_adapter_weights": False} if non_merge_lora_sync else {}
        return self.bridge.export_hf_weights(models, conversion_tasks=tasks, **kwargs)
