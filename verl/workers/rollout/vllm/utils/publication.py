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


"""Verify complete, ordered, single-rank policy publications before reloading vLLM."""

import json
from pathlib import Path
from typing import NamedTuple
from weakref import ref

import torch


class GraphStorage(NamedTuple):
    signature: dict
    scales: dict | None
    locks: tuple = ()
    private_layouts: tuple = ()


def _identity(obj):
    # A reload can destroy an object and recycle its id. Avoid retaining the entire previous model.
    return id(obj), ref(obj)


def _layout(tensor):
    if tensor.is_meta or tensor.layout != torch.strided:
        raise ValueError("Graph storage requires a materialized, strided tensor")
    return tensor.data_ptr(), tensor.dtype, tensor.device, tensor.shape, tensor.stride()


def graph_storage(runner, workspace, precision):
    """Describe the known vLLM 0.35 graph inputs after capture or wake-up."""
    try:
        return _graph_storage(runner, workspace, precision)
    except (AttributeError, ImportError, TypeError, ValueError):
        # Unknown vLLM internals invalidate the optimization. Capture with the normal worker.
        return None


def _graph_storage(runner, workspace, precision):
    config = runner.vllm_config.model_config
    manager = getattr(runner, "cudagraph_manager", None)
    model = runner.get_model()
    if manager is None or not workspace.is_locked() or not manager.graphs or not runner.kv_caches:
        return None
    if any(item is not None for item in workspace._retained):
        return None
    deepseek = config.hf_config.model_type == "deepseek_v41"
    if deepseek:
        source_layers = tuple(config.hf_text_config.original_layer_ids)
        if config.quantization != "deepseek_v4_fp8" or source_layers != (1, 20, 24, 25):
            return None
    elif config.hf_config.model_type != "qwen4_exp" or precision not in ("bf16", "fp8"):
        return None
    elif any(workspace._persistent_resources) or config.quantization != ("fp8" if precision == "fp8" else None):
        return None
    weights = {}
    for name, tensor in (*model.named_parameters(), *model.named_buffers()):
        # vLLM keeps disabled vision markers on meta in its text-only V4.1 wrapper.
        if deepseek and tensor.is_meta and name in ("image_start", "image_end", "image_newline"):
            continue
        weights[name] = _layout(tensor)
    signature = {
        "owners": (_identity(manager), _identity(workspace), _identity(model)),
        "graphs": {key: _identity(graph) for key, graph in manager.graphs.items()},
        "workspace": [None if t is None else _layout(t) for t in workspace._current_workspaces],
        "kv": [_layout(t) for t in runner.kv_caches],
        "weights": weights,
    }
    for name, layer in model.named_modules():
        for key, tensor in vars(layer).items():
            if isinstance(tensor, torch.Tensor):
                signature[name, key] = _layout(tensor)
        method = getattr(layer, "quant_method", None)
        if method is not None:
            signature[name, "quant_method"] = _identity(method)
        if method is not None and not deepseek:
            method_type = type(method)
            if not method_type.__module__.startswith("vllm.") or method_type.__name__ not in {
                "Qwen4ExpLowLatencyLinearMethod",
                "Qwen4ExpPLEUnquantizedEmbeddingMethod",
                "UnquantizedLinearMethod",
                "UnquantizedEmbeddingMethod",
                "Fp8MoEMethod" if precision == "fp8" else "UnquantizedFusedMoEMethod",
            }:
                return None
    if deepseek:
        return _deepseek_storage(runner, model, manager, workspace, precision, signature)
    scales = None
    if precision == "fp8":
        from verl.utils.megatron.forward_alignment.qwen4_exp_fp8 import graph_scales

        scales = graph_scales(model)
        if not scales:
            return None
    return GraphStorage(signature, scales)


def _deepseek_storage(runner, model, manager, workspace, precision, signature):
    from verl.utils.megatron.forward_alignment.deepseek_v41_worker import graph_resources

    if manager.capture_stream is None or len(workspace._persistent_resources) != 1:
        return None
    kernels, scales, locks = graph_resources(model, precision)
    signature["kernels"] = kernels
    signature["stream"] = manager.capture_stream
    signature["precision"] = precision
    signature["engram_offsets"] = _layout(model.language_model.model.engram_layout.offsets)
    for group in (runner.input_buffers, runner.block_tables):
        for name, value in vars(group).items():
            if isinstance(value, torch.Tensor):
                signature[type(group), name] = _layout(value)
    signature["tables"] = tuple(_layout(t) for t in runner.block_tables.input_block_tables)

    # The Marlin semaphores belong to the stream that captured the graph.
    resources = workspace._persistent_resources[0]
    for key, resource in resources.items():
        if not isinstance(key, tuple) or not key:
            return None
        if key[0] == "dsv41_candidate" and isinstance(resource, tuple):
            signature[key] = tuple(_layout(t) for t in resource)
        elif key[0] is torch.Tensor and len(key) == 2 and key[1][:1] == ("marlin_locks",):
            signature[key] = _layout(resource)
            locks.append(resource.detach())
        else:
            return None
    if precision == "bf16" and (torch.Tensor, ("marlin_locks", manager.capture_stream)) not in resources:
        return None
    if not locks or any(t.dtype != torch.int32 or t.ndim != 1 or not t.is_cuda for t in locks):
        return None
    signature["locks"] = tuple((t.shape, t.device) for t in locks)
    layouts = tuple(_layout(t) for t in (*scales.values(), *locks))
    return GraphStorage(signature, scales, tuple(locks), layouts)


def reuse_graph(captured, current):
    if captured is None or current is None or captured.signature != current.signature:
        return False
    if captured.scales is None:
        return current.scales is None
    from verl.utils.distributed.device import get_torch_device
    from verl.utils.megatron.forward_alignment.qwen4_exp_fp8 import refresh_graph_scales

    if captured.locks:
        # The server has drained all requests. Keep graph-private Humming locks alive
        # across reloads, and verify both generations are idle before reusing them.
        layouts = tuple(_layout(t) for t in (*captured.scales.values(), *captured.locks))
        if layouts != captured.private_layouts:
            return False
        get_torch_device().synchronize()
        if torch.count_nonzero(torch.cat(captured.locks + current.locks)).item():
            return False
    if not refresh_graph_scales(captured.scales, current.scales):
        return False
    get_torch_device().current_stream().synchronize()
    return True


def expected_keys(config, precision):
    """Read the receiver's checkpoint manifest independently of the incoming buckets."""
    checkpoint = Path(config.model)
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        keys = set(json.loads(index.read_text())["weight_map"])
    else:
        from safetensors import safe_open

        with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
            keys = set(weights.keys())

    if config.hf_config.model_type == "qwen4_exp":
        # Language-only Qwen policies omit the frozen vision tower at both endpoints.
        keys = {name for name in keys if not name.startswith("model.visual.")}
        if precision == "fp8":
            from verl.utils.megatron.forward_alignment.qwen4_exp_fp8 import expected_keys as with_scales

            keys = with_scales(keys)
    return keys


class Publication:
    """Stage one transfer. A failed or interrupted transfer cannot mutate the serving model."""

    def __init__(self, version, keys):
        if not isinstance(version, int) or version < 0 or not keys:
            raise ValueError("A publication requires a nonnegative version and a nonempty key set")
        self.version = version
        self.remaining = set(keys)
        self.sequence = 0
        self.complete = False
        self.weights = []
        self.nbytes = 0

    def check(self, message):
        if self.complete or message.get("version") != self.version or message.get("sequence") != self.sequence:
            raise ValueError(f"Expected policy version {self.version}, bucket {self.sequence}")
        names = message["bucket_meta"].keys()
        extra = names - self.remaining
        if extra:
            raise ValueError(f"Duplicate or unexpected policy weights: {sorted(extra)[:5]}")
        self.remaining.difference_update(names)
        if message["is_last"] and self.remaining:
            raise ValueError(f"Missing policy weights: {sorted(self.remaining)[:5]}")
        self.sequence += 1

    def stage(self, weights, is_last):
        # The sender immediately reuses its IPC buffer after each bucket acknowledgement.
        for name, tensor in weights:
            self.weights.append((name, tensor.clone()))
            self.nbytes += tensor.nbytes
        self.complete = is_last and not self.remaining

    def receipt(self):
        if not self.complete:
            raise RuntimeError("Incomplete policy publication")
        return dict(version=self.version, buckets=self.sequence, tensors=len(self.weights), nbytes=self.nbytes)
