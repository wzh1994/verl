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
"""Compare teacher-forced GDN against vLLM's native attention dispatcher."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from verl.utils.megatron.forward_alignment.qwen4_exp import _GDNState


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_gdn_phase_and_state():
    pytest.importorskip("vllm", minversion="0.35.0")
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        ChunkGatedDeltaRule,
        GDNAttentionMetadata,
        QwenGatedDeltaNetAttention,
        is_conv_state_dim_first,
    )

    torch.manual_seed(42)
    key_heads, value_heads, width = 16, 48, 128
    channels = (2 * key_heads + value_heads) * width

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    layer = SimpleNamespace(
        A_log=rand(value_heads).float(),
        dt_bias=rand(value_heads),
        num_key_heads=key_heads,
        num_value_heads=value_heads,
        key_head_dim=width,
        value_head_dim=width,
    )
    kernel = rand(channels, 4)
    state = _GDNState(layer, kernel, 1)
    conv = torch.zeros_like(state.conv)
    recurrent = torch.zeros_like(state.ssm)
    # Supply only the weights and single-rank metadata consumed by _forward_core.
    native = SimpleNamespace(
        prefix="gdn",
        kv_cache=(conv if is_conv_state_dim_first() else conv.transpose(1, 2), recurrent),
        conv1d=SimpleNamespace(weight=kernel[:, None], bias=None),
        activation="silu",
        use_replayssm=False,
        enable_packed_recurrent_decode=True,
        gdn_prefill_backend="triton",
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        head_k_dim=width,
        head_v_dim=width,
        num_k_heads=key_heads,
        tp_size=1,
        beta_scale=1.0,
        chunk_gated_delta_rule=partial(ChunkGatedDeltaRule.forward_native, None),
    )
    native._forward_core_decode_non_spec = partial(QwenGatedDeltaNetAttention._forward_core_decode_non_spec, native)
    native.rearrange_mixed_qkv = partial(QwenGatedDeltaNetAttention.rearrange_mixed_qkv, native)
    slot = torch.tensor([1], device="cuda", dtype=torch.int32)
    for i, length in enumerate((64, 23, 1, 1)):
        prefill = length > 1
        qkv, b, a = rand(length, channels), rand(length, value_heads), rand(length, value_heads)
        cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)
        continuation = torch.tensor([i > 0], device="cuda")
        metadata = GDNAttentionMetadata(
            num_prefills=int(prefill),
            num_prefill_tokens=length if prefill else 0,
            num_decodes=int(not prefill),
            num_decode_tokens=int(not prefill),
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=length,
            non_spec_query_start_loc=cu,
            non_spec_state_indices_tensor=slot,
            has_initial_state=continuation,
            prefill_query_start_loc=cu,
            prefill_state_indices=slot,
            prefill_has_initial_state=continuation,
        )
        expected = torch.empty(length, value_heads, width, device="cuda", dtype=torch.bfloat16)
        with override_forward_context(SimpleNamespace(attn_metadata={"gdn": metadata})):
            QwenGatedDeltaNetAttention._forward_core(native, qkv.clone(), b, a, expected)
        if prefill:
            actual = state.prefill(qkv, b, a, [length], continuing=i > 0)
        else:
            actual = state.decode(qkv, b, a, slot)
        for observed, reference in ((actual, expected), (state.conv, conv), (state.ssm, recurrent)):
            assert observed.isfinite().all()
            assert observed.shape == reference.shape and observed.dtype == reference.dtype
            assert torch.equal(observed.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qsa_causal_selection_and_graph():
    pytest.importorskip("vllm", minversion="0.35.0")
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _topk, expand_qsa_block_indices

    from verl.utils.megatron.forward_alignment.qwen4_exp import _StableSelection

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    ratio, budget = 4, 2048
    k = budget // ratio
    positions = torch.tensor([0, 3, 12, 2047, 2050, 2051, 2056], device="cuda", dtype=torch.int32)
    visible = (positions + 1) // ratio
    logits = torch.zeros(len(positions), 576, device="cuda")
    logits[:, 511:513] = 1
    logits[:, 514:] = 2  # invisible for all rows
    blocks = torch.empty(len(positions), k, device="cuda", dtype=torch.int32)
    result = torch.empty(len(positions), budget + ratio, device="cuda", dtype=torch.int32)
    scratch = torch.empty(1024**2, dtype=torch.uint8, device="cuda")

    def select():
        with _StableSelection():
            _topk(logits, visible, budget, ratio, blocks, scratch, "auto", prefill=False)
        expand_qsa_block_indices(blocks, positions, visible, ratio, budget, result)

    select()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select()
    for value in (1, 0):
        logits[:, 511:513] = value
        graph.replay()
        for row, pos in enumerate(positions.tolist()):
            groups, tail = divmod(pos + 1, ratio)
            ids = list(range(groups))
            if groups > k:
                scores = logits[row].tolist()
                ids.sort(key=lambda i: (-scores[i], i))
            expected = [ratio * i + j for i in ids[:k] for j in range(ratio)]
            expected.extend(range(groups * ratio, groups * ratio + tail))
            assert result[row, -1] == len(expected)
            assert result[row, : len(expected)].tolist() == expected
            assert result[row, len(expected) : -1].eq(-1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qsa_cached_suffix():
    pytest.importorskip("vllm", minversion="0.35.0")
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

    from verl.utils.megatron.forward_alignment.qwen4_exp import _prefill_rows

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    torch.manual_seed(42)
    rows, suffix = 1100, 19
    query = torch.randn(rows, 8, 128, dtype=torch.bfloat16, device="cuda")
    gate = torch.randn_like(query)
    keys = torch.randn(1, 128, 2, 128, dtype=query.dtype, device=query.device)
    values = torch.randn_like(keys)
    selected = torch.arange(129, dtype=torch.int32, device=query.device).repeat(rows, 1)
    table = selected.new_zeros(1, 1)
    docs = selected.new_zeros(rows)
    expected = qsa_sparse_paged_attention(query, keys, values, selected, table, docs, True, output_gate=gate)
    q, indices, ids, weights = _prefill_rows(2, query[-suffix:], selected[-suffix:], docs[-suffix:], gate[-suffix:])
    assert not indices[suffix:, -1].any()
    actual = qsa_sparse_paged_attention(q, keys, values, indices, table, ids, True, output_gate=weights)
    assert torch.equal(actual[:suffix], expected[-suffix:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gdn_gate_decode_tile():
    pytest.importorskip("vllm", minversion="0.35.0")
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn

    from verl.utils.megatron.forward_alignment.qwen4_exp import _gdn_norm

    torch.manual_seed(42)
    x = torch.randn(128, 48, 128, device="cuda", dtype=torch.bfloat16)
    z = torch.randn_like(x)
    weight = torch.randn_like(x[0, 0])
    expected = rmsnorm_fn(
        x.flatten(0, 1), weight, None, z=z.flatten(0, 1), eps=1e-6, norm_before_gate=True, activation="sigmoid"
    )
    parts = [_gdn_norm(weight, 1e-6, "sigmoid", x[i : i + 2], z[i : i + 2]) for i in range(0, len(x), 2)]
    assert torch.equal(torch.cat(parts).view(torch.uint8), expected.view_as(x).view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("columns", "width"), [(320, 10240), (336, 10240), (1280, 2560)])
def test_qwen_decode_linear(monkeypatch, columns, width):
    vllm = pytest.importorskip("vllm", minversion="0.35.0")
    from vllm.platforms import current_platform

    from verl.utils.megatron.forward_alignment import qwen4_exp_worker, worker

    if vllm.__version__.split("+")[0] != "0.35.0" or not current_platform.is_device_capability(90):
        pytest.skip("Qwen decode dispatch requires vLLM 0.35.0 on SM90")
    torch.manual_seed(42)
    layer = SimpleNamespace(weight=torch.randn(columns, width, dtype=torch.bfloat16, device="cuda"))
    x = torch.randn(5, width, dtype=torch.bfloat16, device="cuda")
    reference = worker._linear(layer, x)
    monkeypatch.setattr(worker, "_linear", lambda layer, x, bias: reference)
    for n in range(1, 5):
        actual = qwen4_exp_worker.decode_linear(layer, x[:n])
        assert torch.equal(actual.view(torch.uint8), reference[:n].view(torch.uint8))
    assert qwen4_exp_worker.decode_linear(layer, x) is reference
    assert qwen4_exp_worker.decode_linear(layer, x[::2]) is reference
    assert qwen4_exp_worker.decode_linear(layer, x[:1], reference[0]) is reference


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen_worker_projection_reloads(monkeypatch):
    vllm = pytest.importorskip("vllm", minversion="0.35.0")
    from vllm.platforms import current_platform

    from verl.utils.megatron.forward_alignment import qwen4_exp_worker, worker

    if vllm.__version__.split("+")[0] != "0.35.0" or not current_platform.is_device_capability(90):
        pytest.skip("Qwen projection dispatch requires vLLM 0.35.0 on SM90")
    torch.manual_seed(42)
    project = qwen4_exp_worker.worker_linear()
    layer = SimpleNamespace(weight=torch.randn(320, 10240, dtype=torch.bfloat16, device="cuda"))
    x = torch.randn(17, 10240, dtype=torch.bfloat16, device="cuda")
    first = project(layer, x)
    expected = worker._linear(layer, x)
    for other in (project, qwen4_exp_worker.worker_linear()):
        layer.weight = torch.randn_like(layer.weight)
        x = torch.randn_like(x)
        result = other(layer, x)
        assert torch.equal(result.view(torch.uint8), worker._linear(layer, x).view(torch.uint8))
        assert torch.equal(first.view(torch.uint8), expected.view(torch.uint8))
    monkeypatch.setattr(qwen4_exp_worker, "decode_linear", lambda *args: expected)
    assert project(layer, x[::2]) is expected
    misaligned = torch.empty(x.numel() + 1, device=x.device, dtype=x.dtype)[1:].view_as(x)
    assert project(layer, misaligned) is expected


def test_qwen_fp8_manifest():
    from verl.utils.megatron.forward_alignment.qwen4_exp_fp8 import engine_kwargs, expected_keys

    options = engine_kwargs(SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=2)))
    assert options["linear_backend"] == "auto" and options["moe_backend"] == "triton"
    config = options["hf_overrides"]["quantization_config"]
    assert config["weight_block_size"] == [128, 128]
    assert "language_model.model.layers.1.ple.ple_embedding.ngram_embedding" in config["ignored_layers"]
    prefix = "model.language_model.layers.1.mlp."
    routed = {prefix + "experts." + proj for proj in ("gate_up_proj", "down_proj")}
    source = routed | {prefix + "shared_expert.down_proj.weight", prefix + "gate.weight"}
    manifest = expected_keys(source)
    assert manifest - source == {name + "_scale_inv" for name in routed}
    with pytest.raises(ValueError, match="unquantized"):
        expected_keys(manifest)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qwen_fp8_expert_blocks():
    pytest.importorskip("tilelang")
    from verl.utils.megatron.forward_alignment.qwen4_exp_fp8 import quantize_weights
    from verl.workers.qat.kernel.fp8 import fp8_quant

    torch.manual_seed(42)
    prefix = "model.language_model.layers.0.mlp."
    name, shared = prefix + "experts.gate_up_proj", prefix + "shared_expert.up_proj.weight"
    master = torch.randn(2, 256, 384, dtype=torch.bfloat16, device="cuda")
    master[0, :128, :128] = 0
    original = master.clone()
    exported = dict(quantize_weights([(name, master), (shared, master)]))
    assert exported[shared] is master and torch.equal(master, original)
    ref, scales = fp8_quant(original)
    assert scales.shape == (2, 2, 3)
    assert torch.equal(exported[name + "_scale_inv"], scales)
    assert torch.equal(exported[name].view(torch.uint8), ref.view(torch.uint8))
    with pytest.raises(ValueError, match="BF16"):
        list(quantize_weights([(name, exported[name])]))
    with pytest.raises(ValueError, match="128x128"):
        list(quantize_weights([(name, master[:, :-1])]))


def test_qwen_fp8_graph_scales():
    from verl.utils.megatron.forward_alignment.qwen4_exp_fp8 import refresh_graph_scales

    keys = [("layer", name) for name in ("w13", "w2")]
    captured = {key: torch.zeros(2, 2) for key in keys}
    addresses = [value.data_ptr() for value in captured.values()]
    first, second = keys
    valid = torch.ones(2, 2)
    assert not refresh_graph_scales(None, captured)
    assert not refresh_graph_scales(captured, {first: valid})
    for invalid in (valid.t(), valid.double(), valid.flatten()):
        assert not refresh_graph_scales(captured, {first: valid, second: invalid})
        assert not any(t.count_nonzero() for t in captured.values())
    for version in (1, 2):
        current = {first: valid * version, second: valid * (version + 1)}
        assert refresh_graph_scales(captured, current)
        assert [value.data_ptr() for value in captured.values()] == addresses
        assert all(torch.equal(captured[k], current[k]) for k in keys)
