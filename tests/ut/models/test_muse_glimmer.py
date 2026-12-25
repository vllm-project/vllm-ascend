# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AscendMuseGlimmerForCausalLM optimizations."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8StaticChannelSym

pytest.importorskip(
    "vllm.models.muse_glimmer.common.model",
    reason="Muse Glimmer is unavailable on this vLLM release",
)
ascend_mg = import_module("vllm_ascend.models.muse_glimmer")


def _make_vllm_config(*, dtype=torch.bfloat16, lora=False, quant=None, num_heads=32, num_kv_heads=2):
    hf_cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            hidden_size=6656,
        )
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=dtype, hf_config=hf_cfg),
        lora_config=object() if lora else None,
        quant_config=quant,
    )


@pytest.mark.parametrize(
    ("tp_size", "dtype", "lora", "quant", "expected"),
    [
        (1, torch.bfloat16, False, None, True),
        (2, torch.bfloat16, False, None, True),
        (4, torch.bfloat16, False, None, False),  # num_kv_heads=2 not divisible by TP=4
        (2, torch.float16, False, None, False),
        (2, torch.bfloat16, True, None, False),
        (2, torch.bfloat16, False, object(), False),
        (
            2,
            torch.bfloat16,
            False,
            OnlineQuantizationConfig(
                QuantizationConfigArgs(linear=QuantSpec(weight=kInt8StaticChannelSym, activation=None))
            ),
            True,
        ),
        (
            2,
            torch.bfloat16,
            False,
            OnlineQuantizationConfig(
                QuantizationConfigArgs(targets={"*q_proj": QuantSpec(weight=kInt8StaticChannelSym, activation=None)})
            ),
            False,
        ),
    ],
)
def test_can_pack_output_gate_ascend(tp_size, dtype, lora, quant, expected):
    cfg = _make_vllm_config(dtype=dtype, lora=lora, quant=quant)
    with patch.object(ascend_mg, "get_tensor_model_parallel_world_size", return_value=tp_size):
        assert ascend_mg._can_pack_output_gate_ascend(cfg) is expected


def test_ascend_fused_sandwich_norm_delegates_to_npu_ops():
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    residual = torch.randn(2, 8, dtype=torch.bfloat16)
    post_w = torch.ones(8, dtype=torch.bfloat16)
    pre_w = torch.ones(8, dtype=torch.bfloat16)
    post_out = torch.randn(2, 8, dtype=torch.bfloat16)
    y_out = torch.randn(2, 8, dtype=torch.bfloat16)
    res_out = torch.randn(2, 8, dtype=torch.bfloat16)

    mock_rms = MagicMock(return_value=(post_out, None))
    mock_add_rms = MagicMock(return_value=(y_out, None, res_out))
    with (
        patch.object(ascend_mg.torch_npu, "npu_rms_norm", mock_rms, create=True),
        patch.object(ascend_mg.torch_npu, "npu_add_rms_norm", mock_add_rms, create=True),
    ):
        y, r = ascend_mg._ascend_fused_sandwich_norm(x, residual, post_w, pre_w, 1e-8, 1e-5)

    assert y is y_out
    assert r is res_out
    mock_rms.assert_called_once_with(x, post_w, 1e-8)
    mock_add_rms.assert_called_once_with(post_out, residual, pre_w, 1e-5)


def test_prebaked_rms_norm_forward_with_and_without_residual():
    norm = SimpleNamespace(weight=torch.ones(8, dtype=torch.bfloat16), variance_epsilon=1e-5)
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    res = torch.randn(2, 8, dtype=torch.bfloat16)
    y1 = torch.randn(2, 8, dtype=torch.bfloat16)
    y2 = torch.randn(2, 8, dtype=torch.bfloat16)
    r2 = torch.randn(2, 8, dtype=torch.bfloat16)

    mock_rms = MagicMock(return_value=(y1, None))
    mock_add_rms = MagicMock(return_value=(y2, None, r2))
    with (
        patch.object(ascend_mg.torch_npu, "npu_rms_norm", mock_rms, create=True),
        patch.object(ascend_mg.torch_npu, "npu_add_rms_norm", mock_add_rms, create=True),
    ):
        assert ascend_mg._prebaked_rms_norm_forward(norm, x) is y1
        out_y, out_r = ascend_mg._prebaked_rms_norm_forward(norm, x, res)
        assert out_y is y2 and out_r is r2


def test_ascend_muse_attn_forward_merges_qk_norm():
    q_size, kv_size, head_dim = 8, 4, 4
    qkv = torch.randn(2, q_size + kv_size + kv_size + q_size, dtype=torch.bfloat16)
    attn_out = torch.randn(2, q_size, dtype=torch.bfloat16)
    final_out = torch.randn(2, 16, dtype=torch.bfloat16)

    attn_mod = SimpleNamespace(
        q_size=q_size,
        kv_size=kv_size,
        head_dim=head_dim,
        output_gate_proj=None,
        qkv_proj=MagicMock(return_value=(qkv, None)),
        _ascend_qk_ones=torch.ones(head_dim, dtype=torch.bfloat16),
        qk_norm=SimpleNamespace(variance_epsilon=1e-5),
        rotary_emb=None,
        attn=MagicMock(return_value=attn_out),
        o_proj=MagicMock(return_value=(final_out, None)),
    )

    mock_rms = MagicMock(side_effect=lambda t, w, eps: (t, None))
    with patch.object(ascend_mg.torch_npu, "npu_rms_norm", mock_rms, create=True):
        out = ascend_mg._ascend_muse_attn_forward(attn_mod, torch.arange(2), torch.randn(2, 16, dtype=torch.bfloat16))

    assert out is final_out
    # Single merged npu_rms_norm call across (q_heads + kv_heads) = (2 + 1) * 2 tokens = 6 rows.
    mock_rms.assert_called_once()
    assert mock_rms.call_args.args[0].shape == (6, head_dim)


def test_ascend_apply_packed_gate():
    x = torch.tensor([[2.0, -4.0]], dtype=torch.bfloat16)
    gate = torch.tensor([[0.0, 0.0]], dtype=torch.bfloat16)
    out = ascend_mg._ascend_apply_packed_gate(x, gate)
    expected = torch.sigmoid(gate) * x
    assert torch.equal(out, expected)
