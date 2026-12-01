# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify DeepSeek-V4.1 wo_b SequenceParallelMMReduceScatterOp integration."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.attention import dsa_v1 as dsa_v1_module
from vllm_ascend.attention import dsa_v41 as dsa_v41_module
from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl
from vllm_ascend.models.deepseek_v41 import model as dsv41_model_module
from vllm_ascend.models.deepseek_v41.model import (
    _MMRS_MAX_TOKENS,
    _MMRS_MIN_TOKENS,
    DeepseekV41Attention,
    DeepseekV41DecoderLayer,
)
from vllm_ascend.ops import mmrs as mmrs_module
from vllm_ascend.ops.mmrs import SequenceParallelMMReduceScatterOp


def _make_wo_b(tp_size: int = 4, *, quantized: bool = False, existing_custom_op=None):
    return SimpleNamespace(
        custom_op=existing_custom_op,
        reduce_results=False,
        input_is_parallel=True,
        disable_tp=False,
        bias=None,
        tp_size=tp_size,
        tp_rank=0,
        quant_method=object() if quantized else UnquantizedLinearMethod(),
        weight=torch.ones(64, 384, dtype=torch.bfloat16),
        skip_bias_add=False,
        return_bias=False,
        input_size_per_partition=384,
        output_size=64,
        prefix="model.layers.0.self_attn.wo_b",
    )


def _make_decoder_layer(*, use_sp: bool = True, wo_b=None, swa_prefix: str = "model.layers.0.self_attn.swa_cache"):
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    layer.use_sequence_parallel = use_sp
    layer.self_attn = SimpleNamespace(
        wo_b=wo_b if wo_b is not None else _make_wo_b(),
        v41_impl=SimpleNamespace(swa_prefix=swa_prefix),
        output_token_shard_size=1,
    )
    return layer


def _patch_mmrs_env(*, tp_size: int = 4, supports_mmrs: bool = True, pcp_size: int = 1, dcp_size: int = 1, lora=None):
    group = MagicMock(world_size=tp_size, rank_in_group=0)
    group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "tp-hcom"
    config = SimpleNamespace(
        lora_config=lora,
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
        ),
    )
    profile = MagicMock()
    profile.supports.side_effect = lambda cap: (
        supports_mmrs if cap is mmrs_module.HardwareCapability.MM_REDUCE_SCATTER_BF16 else True
    )
    return group, config, profile


def test_enable_wo_b_mmrs_installs_op_and_sets_shard_size():
    wo_b = _make_wo_b(tp_size=4)
    layer = _make_decoder_layer(use_sp=True, wo_b=wo_b)
    group, config, profile = _patch_mmrs_env(tp_size=4)

    with (
        patch.object(dsv41_model_module, "oproj_tp_enable", return_value=False),
        patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
        patch.object(mmrs_module, "get_current_vllm_config", return_value=config),
        patch.object(mmrs_module, "get_current_hardware_profile", return_value=profile),
        patch.object(mmrs_module.torch_npu, "npu_mm_reduce_scatter_base", create=True),
    ):
        enabled = layer._enable_wo_b_mm_reduce_scatter()

    assert enabled is True
    assert isinstance(wo_b.custom_op, SequenceParallelMMReduceScatterOp)
    assert wo_b.custom_op.attention_layer_name == "model.layers.0.self_attn.swa_cache"
    assert wo_b.custom_op.min_tokens == _MMRS_MIN_TOKENS
    assert wo_b.custom_op.max_tokens == _MMRS_MAX_TOKENS
    assert layer.self_attn.output_token_shard_size == 4


@pytest.mark.parametrize(
    "case",
    ["no_sp", "oproj_tp", "existing_custom_op", "quantized_wo_b", "pcp", "lora", "unsupported_hw"],
)
def test_enable_wo_b_mmrs_skips_ineligible_configs(case):
    wo_b = _make_wo_b(
        tp_size=4,
        quantized=(case == "quantized_wo_b"),
        existing_custom_op=object() if case == "existing_custom_op" else None,
    )
    original_custom_op = wo_b.custom_op
    layer = _make_decoder_layer(use_sp=(case != "no_sp"), wo_b=wo_b)
    group, config, profile = _patch_mmrs_env(
        tp_size=4,
        supports_mmrs=(case != "unsupported_hw"),
        pcp_size=2 if case == "pcp" else 1,
        lora=object() if case == "lora" else None,
    )

    with (
        patch.object(dsv41_model_module, "oproj_tp_enable", return_value=(case == "oproj_tp")),
        patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
        patch.object(mmrs_module, "get_current_vllm_config", return_value=config),
        patch.object(mmrs_module, "get_current_hardware_profile", return_value=profile),
        patch.object(mmrs_module.torch_npu, "npu_mm_reduce_scatter_base", create=True),
    ):
        enabled = layer._enable_wo_b_mm_reduce_scatter()

    assert enabled is False
    assert wo_b.custom_op is original_custom_op
    assert layer.self_attn.output_token_shard_size == 1


@pytest.mark.parametrize(
    ("shard_size", "num_tokens", "expected_rows"),
    [
        (1, 5, 5),
        (4, 8, 2),
        (4, 5, 2),
        (4, 0, 0),
    ],
)
def test_attention_forward_allocates_sharded_output_buffer(monkeypatch, shard_size, num_tokens, expected_rows):
    attn = DeepseekV41Attention.__new__(DeepseekV41Attention)
    attn.output_token_shard_size = shard_size
    attn.v41_layer_name = "model.layers.0.self_attn.v41_attn"
    captured: dict[str, object] = {}

    def fake_dsa_v41_forward(hidden_states, output, layer_name):
        captured["shape"] = tuple(output.shape)
        captured["layer_name"] = layer_name
        output.fill_(1.0)

    monkeypatch.setattr(dsv41_model_module.torch.ops.vllm, "dsa_v41_forward", fake_dsa_v41_forward, raising=False)
    hidden_states = torch.randn(num_tokens, 64, dtype=torch.bfloat16)
    positions = torch.arange(num_tokens)

    out = attn.forward(positions, hidden_states)

    assert captured == {"shape": (expected_rows, 64), "layer_name": attn.v41_layer_name}
    assert tuple(out.shape) == (expected_rows, 64)


def test_dsa_v41_impl_forward_dummy_run_allocates_sharded_output(monkeypatch):
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    projector = SimpleNamespace(enable_pcp_o_proj_weight_sharding=False)
    attn = SimpleNamespace(
        output_token_shard_size=4,
        dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=projector)),
    )
    monkeypatch.setattr(dsa_v41_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))
    monkeypatch.setattr(dsa_v41_module, "oproj_tp_enable", lambda: False)

    out = impl.forward(attn, None, torch.randn(10, 64, dtype=torch.bfloat16), output=None)

    assert tuple(out.shape) == (3, 64)
    assert torch.count_nonzero(out) == 0


@pytest.mark.parametrize("fused_mmrs", [False, True])
def test_decoder_layer_forward_skips_external_rs_only_when_fused(monkeypatch, fused_mmrs):
    layer = DeepseekV41DecoderLayer.__new__(DeepseekV41DecoderLayer)
    layer.use_sequence_parallel = True
    layer.fuse_o_proj_mm_reduce_scatter = fused_mmrs
    layer.hc_attn_fn = layer.hc_attn_scale = layer.hc_attn_base = None
    layer.hc_ffn_fn = layer.hc_ffn_scale = layer.hc_ffn_base = None

    shard = torch.randn(2, 64, dtype=torch.bfloat16)
    full = torch.randn(8, 64, dtype=torch.bfloat16)
    attn_out = shard if fused_mmrs else full
    layer.hc_pre = MagicMock(side_effect=[(shard, None, None, None), (shard, None, None, "ffn_pre")])
    layer.input_layernorm = MagicMock(return_value=shard)
    layer.self_attn = MagicMock(return_value=attn_out)
    layer.hc_post = MagicMock(return_value=shard)
    layer.post_attention_layernorm = MagicMock(return_value=shard)
    layer.mlp = MagicMock(return_value=shard)

    sp_ag = MagicMock(return_value=full)
    sp_rs = MagicMock(return_value=shard)
    monkeypatch.setattr(dsv41_model_module, "sp_all_gather", sp_ag)
    monkeypatch.setattr(dsv41_model_module, "sp_reduce_scatter", sp_rs)

    out, ffn_pre = layer.forward(torch.arange(8), shard, pre_mix=None)

    assert out is shard
    assert ffn_pre == "ffn_pre"
    sp_ag.assert_called_once()
    if fused_mmrs:
        sp_rs.assert_not_called()
        assert layer.hc_post.call_args_list[0].args[0] is attn_out
    else:
        sp_rs.assert_called_once_with(full)


@pytest.mark.parametrize("has_apply_into", [True, False])
def test_dsa_v1_forward_o_proj_dispatches_apply_into(monkeypatch, has_apply_into):
    impl = AscendDSAImpl.__new__(AscendDSAImpl)
    impl.n_local_groups = 1
    projected = torch.randn(4, 1, 8, dtype=torch.bfloat16)
    impl._wo_a_bmm = MagicMock(return_value=projected)

    expected = torch.full((2 if has_apply_into else 4, 16), 3.0, dtype=torch.bfloat16)
    output = torch.zeros_like(expected)
    if has_apply_into:

        def fake_apply_into(inp, out):
            assert tuple(inp.shape) == (4, 8)
            out.copy_(expected)
            return out

        custom_op = SimpleNamespace(apply_into=MagicMock(side_effect=fake_apply_into))
        wo_b = MagicMock(side_effect=AssertionError("apply_into should bypass wo_b.__call__"))
        wo_b.custom_op = custom_op
    else:
        wo_b = MagicMock(return_value=expected)
        wo_b.custom_op = None
    impl.wo_b = wo_b
    monkeypatch.setattr(dsa_v1_module, "oproj_tp_enable", lambda: False)

    result = impl._forward_o_proj(torch.randn(4, 2, 4, dtype=torch.bfloat16), output)

    assert result is output
    torch.testing.assert_close(output, expected)
    if has_apply_into:
        wo_b.custom_op.apply_into.assert_called_once()
    else:
        wo_b.assert_called_once()
