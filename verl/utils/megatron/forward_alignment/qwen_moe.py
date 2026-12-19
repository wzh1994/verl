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

"""Build the vLLM Qwen expert blocks from the current training parameters."""

import torch
from torch import nn

from .bindings import Bindings
from .moe import release_weights
from .worker import bind_linears


class _QwenExperts(nn.Module):
    def __init__(self, cfg, device, weights, undo):
        super().__init__()
        undo.callback(release_weights, self)
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm.models.qwen4_exp.nvidia.model import (
            Qwen4ExpModel,
            Qwen4ExpSparseMoeBlock,
            get_fused_shared_expert_layers,
        )

        self.config = cfg.model_config.hf_text_config
        self.quant_config = cfg.quant_config
        self.hf_to_vllm_mapper = Qwen4ExpModel.hf_to_vllm_mapper
        self._qsa_layer_ids = frozenset()
        self.hyper_connection_mixer = None
        self.start_layer, self.end_layer = 0, self.config.num_hidden_layers
        self.layers = nn.ModuleList()
        with device:
            for index in range(self.end_layer):
                layer = nn.Module()
                layer.mlp = Qwen4ExpSparseMoeBlock(cfg, prefix=f"language_model.model.layers.{index}.mlp")
                self.layers.append(layer)
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self, Qwen4ExpSparseMoeBlock, enable_eplb=False
        )
        pairs = ((name.removeprefix("model.language_model."), value) for name, value in weights if ".mlp." in name)
        loaded = Qwen4ExpModel.load_weights(self, pairs)
        missing = set(dict(self.named_parameters())) - loaded
        if missing:
            raise ValueError(f"Missing policy expert weights: {sorted(missing)}")
        process_weights_after_loading(self, cfg.model_config, device)
        bind_linears(self, undo)


def build_experts(model, bindings):
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker import workspace

    device = next(model.parameters()).device
    options = {}
    if bindings.precision == "fp8":
        from .qwen4_exp_fp8 import engine_kwargs, quantize_weights

        options = engine_kwargs(bindings.hf_config)
    config = EngineArgs(
        model=bindings.model_path,
        language_model_only=True,
        enforce_eager=True,
        dtype="bfloat16",
        enable_prefix_caching=False,
        **options,
    ).create_engine_config()
    bindings.vllm_config = config
    with set_current_vllm_config(config):
        if not parallel_state.model_parallel_is_initialized():
            parallel_state.init_distributed_environment(1, 0, local_rank=0)
            parallel_state.initialize_model_parallel()
            bindings.callback(parallel_state.destroy_model_parallel)
        if not workspace.is_workspace_manager_initialized():
            workspace.init_workspace_manager(device)
            bindings.callback(workspace.reset_workspace_manager)

    experts = None
    generation = None
    undo = bindings.enter_context(Bindings())

    def get_experts(index):
        nonlocal generation, experts
        if generation != bindings.version:
            undo.close()
            experts = None
            undo.callback(config.compilation_config.static_forward_context.clear)
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                set_current_vllm_config(config),
                set_default_torch_dtype(torch.bfloat16),
            ):
                weights = bindings.bridge.export_weights([model], skip_unsupported_export=False)
                if bindings.precision == "fp8":
                    weights = quantize_weights(weights)
                experts = _QwenExperts(config, device, weights, undo)
            generation = bindings.version
        return experts.layers[index].mlp

    return get_experts
