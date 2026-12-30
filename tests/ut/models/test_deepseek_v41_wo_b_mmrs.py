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


def _patch_mmrs_env(*, tp_size: int = 4):
    group = MagicMock(world_size=tp_size, rank_in_group=0)
    group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "tp-hcom"
    config = SimpleNamespace(
        lora_config=None,
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    profile = MagicMock()
    profile.supports.return_value = True
    return group, config, profile


def _make_config(*, mmrs_fusion: bool = True):
    return SimpleNamespace(enable_mmrs_fusion=mmrs_fusion)


def test_enable_wo_b_mmrs_installs_op_and_sets_shard_size():
    wo_b = _make_wo_b(tp_size=4)
    layer = _make_decoder_layer(use_sp=True, wo_b=wo_b)
    group, config, profile = _patch_mmrs_env(tp_size=4)

    with (
        patch.object(dsv41_model_module, "oproj_tp_enable", return_value=False),
        patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
        patch.object(mmrs_module, "get_current_vllm_config", return_value=config),
        patch.object(mmrs_module, "get_current_hardware_profile", return_value=profile),
        patch.object(mmrs_module, "get_ascend_config", return_value=_make_config()),
        patch.object(mmrs_module, "use_cann_megamoe", return_value=False),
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
    ["no_sp", "oproj_tp", "existing_custom_op", "mmrs_disabled"],
)
def test_enable_wo_b_mmrs_skips_ineligible_configs(case):
    wo_b = _make_wo_b(
        tp_size=4,
        quantized=(case == "mmrs_disabled"),
        existing_custom_op=object() if case == "existing_custom_op" else None,
    )
    original_custom_op = wo_b.custom_op
    layer = _make_decoder_layer(use_sp=(case != "no_sp"), wo_b=wo_b)
    group, config, profile = _patch_mmrs_env(tp_size=4)

    with (
        patch.object(dsv41_model_module, "oproj_tp_enable", return_value=(case == "oproj_tp")),
        patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
        patch.object(mmrs_module, "get_current_vllm_config", return_value=config),
        patch.object(mmrs_module, "get_current_hardware_profile", return_value=profile),
        patch.object(mmrs_module, "get_ascend_config", return_value=_make_config()),
        patch.object(mmrs_module, "use_cann_megamoe", return_value=False),
        patch.object(mmrs_module.torch_npu, "npu_mm_reduce_scatter_base", create=True),
    ):
        enabled = layer._enable_wo_b_mm_reduce_scatter()

    assert enabled is False
    assert wo_b.custom_op is original_custom_op
    assert layer.self_attn.output_token_shard_size == 1


def test_enable_wo_b_mmrs_installs_op_with_megamoe_but_blocks_fused_kernel():
    # MegaMoe owns the device AI CPU (KFC) resources, so the fused MM+RS
    # kernel is blocked; the op still installs to keep the sharded
    # direct-write ReduceScatter for aligned decode batches.
    wo_b = _make_wo_b(tp_size=4)
    layer = _make_decoder_layer(use_sp=True, wo_b=wo_b)
    group, config, profile = _patch_mmrs_env(tp_size=4)

    with (
        patch.object(dsv41_model_module, "oproj_tp_enable", return_value=False),
        patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
        patch.object(mmrs_module, "get_current_vllm_config", return_value=config),
        patch.object(mmrs_module, "get_current_hardware_profile", return_value=profile),
        patch.object(mmrs_module, "get_ascend_config", return_value=_make_config()),
        patch.object(mmrs_module, "use_cann_megamoe", return_value=True),
        patch.object(mmrs_module.torch_npu, "npu_mm_reduce_scatter_base", create=True),
    ):
        enabled = layer._enable_wo_b_mm_reduce_scatter()

    assert enabled is True
    assert isinstance(wo_b.custom_op, SequenceParallelMMReduceScatterOp)
    assert wo_b.custom_op._block_fused_kernel is True
    assert layer.self_attn.output_token_shard_size == 4


def test_enable_wo_b_mmrs_installs_op_with_opt_out_but_blocks_fused_kernel():
    # enable_mmrs_fusion=false is the explicit opt-out for MC2-family holders
    # of the AI CPU (KFC) resources; like the MegaMoe guard it only blocks the
    # fused kernel, keeping the op installed for the sharded direct-write
    # ReduceScatter on aligned decode batches.
    wo_b = _make_wo_b(tp_size=4)
    layer = _make_decoder_layer(use_sp=True, wo_b=wo_b)
    group, config, profile = _patch_mmrs_env(tp_size=4)

    with (
        patch.object(dsv41_model_module, "oproj_tp_enable", return_value=False),
        patch("vllm_ascend.ops.linear_op.get_tp_group", return_value=group),
        patch.object(mmrs_module, "get_current_vllm_config", return_value=config),
        patch.object(mmrs_module, "get_current_hardware_profile", return_value=profile),
        patch.object(mmrs_module, "get_ascend_config", return_value=_make_config(mmrs_fusion=False)),
        patch.object(mmrs_module, "use_cann_megamoe", return_value=False),
        patch.object(mmrs_module.torch_npu, "npu_mm_reduce_scatter_base", create=True),
    ):
        enabled = layer._enable_wo_b_mm_reduce_scatter()

    assert enabled is True
    assert isinstance(wo_b.custom_op, SequenceParallelMMReduceScatterOp)
    assert wo_b.custom_op._block_fused_kernel is True
    assert layer.self_attn.output_token_shard_size == 4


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

    monkeypatch.setattr(dsv41_model_module, "dsa_v41_forward", fake_dsa_v41_forward)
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


class _FakeWoB(torch.nn.Module):
    def __init__(self, custom_op=None):
        super().__init__()
        self.custom_op = custom_op
        self.forward_calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        if self.custom_op is not None:
            return self.custom_op.apply(x)
        return x * 2.0


@pytest.mark.parametrize("mode", ["direct_apply_into", "forward_pre_hook", "forward_hook", "no_custom_op"])
def test_dsa_v1_forward_o_proj_dispatches_apply_into(monkeypatch, mode):
    impl = AscendDSAImpl.__new__(AscendDSAImpl)
    impl.n_local_groups = 1
    projected = torch.arange(32, dtype=torch.bfloat16).reshape(4, 1, 8)
    reshaped = projected.reshape(4, 8)
    impl._wo_a_bmm = MagicMock(return_value=projected)

    def shard_proj(inp: torch.Tensor) -> torch.Tensor:
        return inp[:2] + inp[2:]

    if mode == "no_custom_op":
        wo_b = _FakeWoB(custom_op=None)
        output = torch.full((4, 8), float("nan"), dtype=torch.bfloat16)
        expected = reshaped * 2.0
    else:

        def fake_apply(inp: torch.Tensor) -> torch.Tensor:
            assert tuple(inp.shape) == (4, 8)
            return shard_proj(inp)

        def fake_apply_into(inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            assert tuple(inp.shape) == (4, 8)
            assert out is output
            out.copy_(shard_proj(inp))
            return out

        custom_op = SimpleNamespace(
            apply=MagicMock(side_effect=fake_apply),
            apply_into=MagicMock(side_effect=fake_apply_into),
        )
        wo_b = _FakeWoB(custom_op=custom_op)
        output = torch.full((2, 8), float("nan"), dtype=torch.bfloat16)
        if mode == "forward_pre_hook":
            wo_b.register_forward_pre_hook(lambda _mod, args: (args[0] + 5.0,))
            expected = shard_proj(reshaped + 5.0)
        elif mode == "forward_hook":
            wo_b.register_forward_hook(lambda _mod, _args, out: out + 3.0)
            expected = shard_proj(reshaped) + 3.0
        else:
            expected = shard_proj(reshaped)

    impl.wo_b = wo_b
    monkeypatch.setattr(dsa_v1_module, "oproj_tp_enable", lambda: False)

    result = impl._forward_o_proj(torch.randn(4, 2, 4, dtype=torch.bfloat16), output)

    assert result is output
    torch.testing.assert_close(output, expected)
    if mode == "direct_apply_into":
        assert wo_b.custom_op is not None
        wo_b.custom_op.apply_into.assert_called_once()
        wo_b.custom_op.apply.assert_not_called()
        assert wo_b.forward_calls == 0
    elif mode in ("forward_pre_hook", "forward_hook"):
        assert wo_b.custom_op is not None
        wo_b.custom_op.apply_into.assert_not_called()
        wo_b.custom_op.apply.assert_called_once()
        assert wo_b.forward_calls == 1
    else:
        assert wo_b.forward_calls == 1
