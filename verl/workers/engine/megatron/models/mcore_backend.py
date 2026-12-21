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

"""ModelScope adapter for single-rank text policies and full HF weight transfer."""

import json
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version
from safetensors import safe_open


def validate_mcore_runtime():
    """Check the loaded Core against the adapter and the installed ModelScope distribution."""
    from megatron.core.package_info import __version__

    core = Version(__version__)
    if core.public not in ("0.19.2", "0.22.0"):
        raise RuntimeError(f"bridge_backend=mcore requires Megatron Core 0.19.2 or 0.22.0, found {core}")

    # ModelScope revisions with the same version string declare different Core ranges.
    try:
        requirements = metadata.requires("mcore-bridge")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("Install mcore-bridge to use bridge_backend=mcore") from exc
    for requirement in map(Requirement, requirements or ()):
        if canonicalize_name(requirement.name) != "megatron-core":
            continue
        if requirement.marker and not requirement.marker.evaluate():
            continue
        if core not in requirement.specifier:
            raise RuntimeError(f"Installed mcore-bridge requires {requirement}, found Megatron Core {core}")

    # Only the newer Core provides megatron.bridge itself. Installing both owners
    # of this namespace can overwrite files, even when pip accepts the versions.
    if core.public == "0.19.2":
        return
    try:
        metadata.version("megatron-bridge")
    except metadata.PackageNotFoundError:
        return
    raise RuntimeError("Use the Bridge bundled with Megatron Core 0.22.0 in an environment without megatron-bridge")


class MCoreBackend:
    """Own the model configuration, construction and checkpoint I/O for mcore-bridge."""

    provider = None
    checkpoint_backend = "mcore-bridge"

    def __init__(self, model_config, dtype, provider_overrides, enable_routing_replay):
        validate_mcore_runtime()
        if dtype != torch.bfloat16 or model_config.model_type != "language_model":
            raise ValueError("bridge_backend=mcore requires a bfloat16 language model")
        if model_config.mtp.enable or enable_routing_replay or model_config.lora.get("rank", 0) > 0:
            raise ValueError("bridge_backend=mcore does not support MTP, router replay or LoRA")
        if torch.distributed.get_world_size() != 1:
            raise ValueError("bridge_backend=mcore currently requires a single rank")

        from mcore_bridge import hf_to_mcore_config
        from mcore_bridge.model import get_mcore_model_type, get_model_meta

        hf_config = model_config.hf_config
        meta = get_model_meta(get_mcore_model_type(hf_config.model_type))
        if meta is None:
            raise ValueError(f"Unregistered mcore-bridge model type: {hf_config.model_type}")
        options = hf_to_mcore_config(hf_config)
        options.update(
            hidden_dropout=0.0,
            attention_dropout=0.0,
            apply_rope_fusion=False,
            use_cpu_initialization=False,
        )
        options.update(provider_overrides)
        options.update(
            hf_config=hf_config,
            mcore_model_type=meta.model_type,
            language_model_only=True,
            params_dtype=dtype,
            pipeline_dtype=dtype,
            bf16=True,
            fp16=False,
            mtp_num_layers=None,
        )
        self.config = meta.config_cls(**options)
        self.model_path = model_config.local_path
        self.bridge = self

    def build(self, wrap_config, override_model_config, override_ddp_config, peft_cls):
        from mcore_bridge import get_mcore_model
        from megatron.core import tensor_parallel
        from megatron.core.transformer.module import Float16Module

        from verl.utils.distributed.device import get_device_id
        from verl.workers.engine.megatron.utils.megatron_utils import wrap_model_chunks_with_layerwise_aware_ddp

        if override_model_config or wrap_config.use_megatron_fsdp or peft_cls is not None:
            raise ValueError("bridge_backend=mcore requires the standard full-model Megatron DDP path")
        models = get_mcore_model(self.config)
        for chunk in models:
            for parameter in chunk.parameters():
                tensor_parallel.set_defaults_if_not_set_tensor_model_parallel_attributes(parameter)
            chunk.to(get_device_id())
        models = [Float16Module(self.config, chunk) for chunk in models]
        if wrap_config.wrap_with_ddp:
            models = wrap_model_chunks_with_layerwise_aware_ddp(
                models,
                self.config,
                use_distributed_optimizer=wrap_config.use_distributed_optimizer,
                use_layer_wise_distributed_optimizer=wrap_config.use_layer_wise_distributed_optimizer,
                override_ddp_config=override_ddp_config,
            )
        return models, self.config

    def load(self, models):
        self.load_hf_weights(models, self.model_path)

    def load_hf_weights(self, models, path):
        self.config.bridge.load_weights(models, path)

    def save_hf_weights(self, models, path, *, strict):
        bridge = self.config.bridge
        if self.config.untie_embeddings_and_output_weights:
            bridge.save_weights(models, path, save_missing_weights=self.model_path)
            return

        # The bridge exports tied weights once. Restoring a duplicate head from
        # the original checkpoint would silently pair it with an updated embedding.
        # Keep every other source-only tensor available via a temporary HF index.
        source = Path(self.model_path).resolve()
        index = source / "model.safetensors.index.json"
        if index.exists():
            weights = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(source / "model.safetensors", framework="pt") as tensors:
                weights = dict.fromkeys(tensors.keys(), "model.safetensors")
        weights.pop(bridge.hf_lm_head_key, None)
        weight_map = {key: str(source / filename) for key, filename in weights.items()}
        with TemporaryDirectory() as directory:
            (Path(directory) / index.name).write_text(json.dumps({"weight_map": weight_map}))
            bridge.save_weights(models, path, save_missing_weights=directory)

    def iter_weights(self, models, *, adapter_only, non_merge_lora_sync, adapter_kwargs):
        if adapter_only or non_merge_lora_sync or adapter_kwargs:
            raise ValueError("bridge_backend=mcore only exports full weights")
        return self.config.bridge.export_weights(models, skip_unsupported_export=False)
