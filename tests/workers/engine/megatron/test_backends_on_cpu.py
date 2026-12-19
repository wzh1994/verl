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

from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from verl.workers.engine.megatron.models.backends import create_backend
from verl.workers.engine.megatron.models.mcore_backend import validate_mcore_runtime


def test_reject_unverified_core_and_external_bridge():
    with patch("megatron.core.package_info.__version__", "0.19.2"), pytest.raises(RuntimeError, match="0.22.0"):
        validate_mcore_runtime()
    with (
        patch("megatron.core.package_info.__version__", "0.22.0"),
        patch("importlib.metadata.version", return_value="0.6.2"),
        pytest.raises(RuntimeError, match="bundled"),
    ):
        validate_mcore_runtime()


@pytest.mark.parametrize("value_model,mtp", [(True, False), (False, True)])
def test_nvidia_provider_and_export(value_model, mtp):
    config = SimpleNamespace(
        model_type="value_model" if value_model else "language_model",
        hf_config=SimpleNamespace(model_type="deepseek_v4"),
        local_path="model",
        trust_remote_code=False,
        mtp=SimpleNamespace(enable=mtp),
    )
    bridge = MagicMock(export_weight_dtype="bf16")
    provider = bridge.to_megatron_provider.return_value
    provider.num_layers = 2
    provider.csa_compress_ratios = [4, 128, 4]
    provider.mtp_num_layers = 1
    with patch("verl.workers.engine.megatron.models.bridge.AutoBridge.from_hf_pretrained", return_value=bridge):
        backend = create_backend(
            "nvidia", model_config=config, dtype=torch.bfloat16, provider_overrides={}, enable_routing_replay=True
        )
    overrides = {"moe_enable_routing_replay": True}
    if value_model:
        overrides["share_embeddings_and_output_weights"] = False
    if not mtp:
        overrides.update(mtp_num_layers=0, csa_compress_ratios=[4, 128])
    provider.apply_overrides_and_finalize.assert_called_once_with(dtype=torch.bfloat16, overrides=overrides)
    backend.load(["model"])
    bridge.load_hf_weights.assert_called_once_with(
        ["model"], "model", allowed_mismatched_params=["output_layer.weight"] if value_model else []
    )
    options = dict(adapter_only=False, non_merge_lora_sync=False, adapter_kwargs={})
    backend.iter_weights(["model"], **options)
    backend.iter_weights(["model"], **options)
    bridge.get_conversion_tasks.assert_called_once_with(["model"])
    bridge.export_hf_weights.assert_has_calls(
        [call(["model"], conversion_tasks=bridge.get_conversion_tasks.return_value)] * 2
    )
    bridge.export_weight_dtype = "fp8"
    backend.iter_weights(["model"], adapter_only=False, non_merge_lora_sync=True, adapter_kwargs={})
    bridge.export_hf_weights.assert_called_with(["model"], conversion_tasks=None, merge_adapter_weights=False)
    backend.iter_weights(["model"], adapter_only=True, non_merge_lora_sync=True, adapter_kwargs={"adapter_name": "p"})
    bridge.export_adapter_weights.assert_called_once_with(["model"], adapter_name="p")
