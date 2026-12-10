# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the split KDA input projection of ModelSlim W8A8 checkpoints.

A ModelSlim W8A8 export quantizes only the q/k/v shards of the packed
``in_proj_qkvbfg_a`` projection and keeps every gate in floating point, which one
quantization method cannot represent. These tests cover the two halves the layer
builds instead, and the loader that routes the checkpoint shards onto them.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm.config import CUDAGraphMode
from vllm.model_executor import custom_op, parameter
from vllm.model_executor.layers import linear

import vllm_ascend.models.glm5next.kda as model_kda
from vllm_ascend.models.glm5next import model as glm_model
from vllm_ascend.ops import head_parallel
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

_PREFIX = "model.layers.0.self_attn"
_HEAD_DIM = 128
_NUM_HEADS = 8
_PROJECTION_SIZE = _HEAD_DIM * _NUM_HEADS


class _SplitQuantConfig:
    """ModelSlim stand-in: q/k/v are quantized and every KDA gate is float."""

    # vLLM resolves the checkpoint method and the configured online method
    # through this attribute while it builds a linear layer.
    online_quantization_config = None

    def __init__(self, mixed_projection: bool) -> None:
        self.mixed_projection = mixed_projection
        self.queried: list[str] = []

    def uses_glm5_next_mixed_kda_projection(self, prefix: str, model_type: str) -> bool:
        assert prefix == f"{_PREFIX}.in_proj_qkvbfg_a"
        assert model_type == "glm5_next"
        return self.mixed_projection

    def get_quant_method(self, layer, prefix: str):
        self.queried.append(prefix)
        return AscendUnquantizedLinearMethod()


class _PlainQuantConfig:
    """Quantization config that knows nothing about the KDA split layout."""

    # vLLM reads both while it builds a linear layer.
    online_quantization_config = None
    weight_block_size = None

    def get_quant_method(self, layer, prefix: str):
        return AscendUnquantizedLinearMethod()


def _install_parallel_state(monkeypatch, tp_size: int, pcp_size: int) -> None:
    monkeypatch.setattr(
        model_kda,
        "get_ascend_config",
        lambda: SimpleNamespace(finegrained_tp_config=SimpleNamespace(qkv_iproj_tensor_parallel_size=1)),
    )
    # Exercise inherited vLLM loaders without Ascend's OOT class replacement.
    for name in ("ColumnParallelLinear", "RowParallelLinear"):
        monkeypatch.delitem(custom_op.op_registry_oot, name, raising=False)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: tp_size - 1)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: tp_size - 1)
    # Exercise shard loaders and collectives without platform GEMM setup.
    monkeypatch.setattr(
        linear,
        "dispatch_unquantized_gemm",
        lambda backend: lambda layer, x, weight, bias: torch.nn.functional.linear(x, weight, bias),
    )
    pcp_group = SimpleNamespace(world_size=pcp_size, rank_in_group=pcp_size - 1, all_gather=Mock(), all_reduce=Mock())
    monkeypatch.setattr(model_kda, "get_pcp_group", lambda: pcp_group)
    # The head-parallel projections resolve their shard count and rank through
    # this module, which reads the same groups the layer does.
    monkeypatch.setattr(head_parallel, "get_pcp_group", lambda: pcp_group)
    monkeypatch.setattr(
        head_parallel, "get_tp_group", lambda: SimpleNamespace(world_size=tp_size, rank_in_group=tp_size - 1)
    )
    monkeypatch.setattr(model_kda, "get_qkv_iproj_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))


def _build_layer(monkeypatch, quant_config, tp_size: int, pcp_size: int) -> model_kda.Glm5NextLinearAttention:
    _install_parallel_state(monkeypatch, tp_size, pcp_size)
    config = SimpleNamespace(
        model_type="glm5_next",
        hidden_size=16,
        linear_head_dim=_HEAD_DIM,
        linear_num_heads=_NUM_HEADS,
        linear_conv_kernel_dim=4,
        linear_lower_bound=-4,
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=pcp_size,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            pcp_shard_decode_requests=pcp_size > 1,
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=config, hf_text_config=config),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto",
            use_replayssm=False,
            enable_prefix_caching=False,
            mamba_cache_mode="none",
        ),
        mamba_config=SimpleNamespace(enable_stochastic_rounding=False),
        kv_transfer_config=None,
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        quant_config=quant_config,
        compilation_config=SimpleNamespace(static_forward_context={}, cudagraph_mode=CUDAGraphMode.NONE),
    )

    def init_base(self, config, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        self.tp_size = tp_size
        self.tp_rank = tp_size - 1
        self.hidden_size = config.hidden_size
        self.quant_config = vllm_config.quant_config
        self.num_spec = 0

    # Bound before construction so the layer never reaches a real NPU context.
    monkeypatch.setattr(model_kda.GatedDeltaNetAttention, "__init__", init_base)
    monkeypatch.setattr(model_kda, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr("vllm_ascend.utils.register_ascend_fla_customop", lambda: None)
    monkeypatch.setattr(
        "vllm.third_party.flash_linear_attention.ops.kda.FusedRMSNormGated",
        lambda *args, **kwargs: nn.Identity(),
    )
    return model_kda.Glm5NextLinearAttention(config, vllm_config, prefix=_PREFIX)


@pytest.mark.parametrize(("tp_size", "pcp_size"), [(1, 1), (2, 1), (1, 2)])
def test_mixed_layout_splits_quantized_qkv_from_float_gates(monkeypatch, tp_size, pcp_size):
    quant_config = _SplitQuantConfig(mixed_projection=True)
    layer = _build_layer(monkeypatch, quant_config, tp_size, pcp_size)
    shard_count = tp_size * pcp_size

    assert layer.uses_mixed_projection
    # q, k, v keep one pack, resolved under the checkpoint's q/k/v shard names.
    assert layer.in_proj_qkvbfg_a.prefix == f"{_PREFIX}.in_proj_qkv"
    assert layer.in_proj_qkvbfg_a.output_sizes == [_PROJECTION_SIZE] * 3
    assert layer.in_proj_qkvbfg_a.weight.shape[0] == 3 * _PROJECTION_SIZE // shard_count
    assert f"{_PREFIX}.in_proj_qkv" in quant_config.queried

    # b is head-sharded like the fused pack; f_a/g_a stay replicated per rank.
    assert layer.in_proj_bfg_a is not None
    assert layer.in_proj_bfg_a.prefix == f"{_PREFIX}.in_proj_bfg_a"
    assert layer.in_proj_bfg_a.output_sizes == [
        _NUM_HEADS,
        _HEAD_DIM * shard_count,
        _HEAD_DIM * shard_count,
    ]
    assert layer.in_proj_bfg_a.weight.shape[0] == _NUM_HEADS // shard_count + 2 * _HEAD_DIM
    # The float half is built without a quant_config, so it never consults the
    # quantization description for a shard that is not described there.
    assert f"{_PREFIX}.in_proj_bfg_a" not in quant_config.queried

    # The up-projections and the output projection are unaffected.
    assert layer.f_b_proj.weight.shape[0] == _PROJECTION_SIZE // shard_count
    assert layer.g_b_proj.weight.shape[0] == _PROJECTION_SIZE // shard_count


@pytest.mark.parametrize(("tp_size", "pcp_size"), [(1, 1), (2, 1), (1, 2)])
def test_uniform_layout_keeps_the_fused_projection(monkeypatch, tp_size, pcp_size):
    quant_config = _SplitQuantConfig(mixed_projection=False)
    layer = _build_layer(monkeypatch, quant_config, tp_size, pcp_size)
    shard_count = tp_size * pcp_size

    assert not layer.uses_mixed_projection
    assert layer.in_proj_bfg_a is None
    assert layer.in_proj_qkvbfg_a.prefix == f"{_PREFIX}.in_proj_qkvbfg_a"
    assert layer.in_proj_qkvbfg_a.output_sizes == [
        _PROJECTION_SIZE,
        _PROJECTION_SIZE,
        _PROJECTION_SIZE,
        _NUM_HEADS,
        _HEAD_DIM * shard_count,
        _HEAD_DIM * shard_count,
    ]
    assert layer.in_proj_qkvbfg_a.weight.shape[0] == (
        3 * _PROJECTION_SIZE // shard_count + _NUM_HEADS // shard_count + 2 * _HEAD_DIM
    )


def test_layer_keeps_the_fused_projection_for_unrelated_quant_configs(monkeypatch):
    # A quantization config with no mixed-KDA marker keeps the fused pack, and so
    # does a marker that answers with a truthy value other than True.
    class _TruthyMarker(_PlainQuantConfig):
        def uses_glm5_next_mixed_kda_projection(self, prefix: str, model_type: str):
            return "mixed"

    for quant_config in (_PlainQuantConfig(), _TruthyMarker()):
        layer = _build_layer(monkeypatch, quant_config, 1, 1)

        assert not layer.uses_mixed_projection
        assert layer.in_proj_bfg_a is None


def _split_projection_model(layouts: tuple[bool, ...]):
    """Model whose KDA layers use the split layout where ``layouts`` says so."""
    model = glm_model.Glm5NextModel.__new__(glm_model.Glm5NextModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(n_routed_experts=None)
    calls: list[tuple[str, int]] = []

    def parameter_for(name: str, rows: int) -> nn.Parameter:
        param = nn.Parameter(torch.zeros(rows, 3), requires_grad=False)
        param.weight_loader = lambda loaded, weight, shard_id, _name=name: calls.append((_name, shard_id))
        return param

    layers = []
    for index, split in enumerate(layouts):
        prefix = f"layers.{index}.self_attn"
        attention = nn.Module()
        attention.in_proj_qkvbfg_a = nn.Module()
        attention.in_proj_qkvbfg_a.weight = parameter_for(f"{prefix}.in_proj_qkvbfg_a", 12)
        # W8A8 checkpoints ship a per-channel scale and offset next to each q/k/v
        # weight; both ride the same shard mapping and must reach the quantized half.
        attention.in_proj_qkvbfg_a.weight_scale = parameter_for(f"{prefix}.in_proj_qkvbfg_a.weight_scale", 12)
        attention.in_proj_qkvbfg_a.weight_offset = parameter_for(f"{prefix}.in_proj_qkvbfg_a.weight_offset", 12)
        if split:
            attention.in_proj_bfg_a = nn.Module()
            attention.in_proj_bfg_a.weight = parameter_for(f"{prefix}.in_proj_bfg_a", 6)
        layer = nn.Module()
        layer.self_attn = attention
        layers.append(layer)
    model.layers = nn.ModuleList(layers)
    return model, calls


# ModelSlim can quantize selected KDA layers, so one checkpoint can hold both the
# split and the fused layout and its gate shards arrive in the same call.
@pytest.mark.parametrize(
    "layouts",
    [(False,), (True,), (False, True), (True, False)],
    ids=["fused", "split", "fused-then-split", "split-then-fused"],
)
def test_loader_maps_gate_shards_onto_the_built_layout(monkeypatch, layouts):
    # Pipeline-parallel bookkeeping is irrelevant to the shard mapping here.
    monkeypatch.setattr(glm_model, "is_pp_missing_parameter", lambda name, model: False)
    model, calls = _split_projection_model(layouts)
    shards = [("q_proj", 4), ("k_proj", 4), ("v_proj", 4), ("b_proj", 2), ("f_a_proj", 2), ("g_a_proj", 2)]
    weights = []
    for index in range(len(layouts)):
        layer_weights = [
            (f"layers.{index}.self_attn.{name}.weight", torch.full((rows, 3), float(shard_index)))
            for shard_index, (name, rows) in enumerate(shards)
        ]
        # The weight scale of one quantized shard, which only exists for W8A8 q/k/v.
        layer_weights.insert(3, (f"layers.{index}.self_attn.q_proj.weight_scale", torch.full((4,), 0.5)))
        weights += layer_weights

    loaded = model.load_weights(weights)

    expected_calls: list[tuple[str, int]] = []
    expected: set[str] = set()
    for index, split in enumerate(layouts):
        prefix = f"layers.{index}.self_attn"
        gate_target, first_gate_shard = ("in_proj_bfg_a", 0) if split else ("in_proj_qkvbfg_a", 3)
        expected_calls += [
            (f"{prefix}.in_proj_qkvbfg_a", 0),
            (f"{prefix}.in_proj_qkvbfg_a", 1),
            (f"{prefix}.in_proj_qkvbfg_a", 2),
            (f"{prefix}.in_proj_qkvbfg_a.weight_scale", 0),
            (f"{prefix}.{gate_target}", first_gate_shard),
            (f"{prefix}.{gate_target}", first_gate_shard + 1),
            (f"{prefix}.{gate_target}", first_gate_shard + 2),
        ]
        expected |= {f"{prefix}.in_proj_qkvbfg_a.weight", f"{prefix}.in_proj_qkvbfg_a.weight_scale"}
        if split:
            expected.add(f"{prefix}.in_proj_bfg_a.weight")
    assert calls == expected_calls
    assert loaded == expected
