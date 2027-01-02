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


def test_ascend_rms_norm_forward_uses_fp32_effective_weight():
    raw_weight = torch.full((8,), 0.002, dtype=torch.bfloat16)
    effective_weight = raw_weight.float() + 1.0
    norm = SimpleNamespace(
        weight=raw_weight,
        _ascend_effective_weight=effective_weight,
        variance_epsilon=1e-5,
    )
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    res = torch.randn(2, 8, dtype=torch.bfloat16)
    y1 = torch.randn(2, 8, dtype=torch.bfloat16)
    y2 = torch.randn(2, 8, dtype=torch.bfloat16)

    mock_rms = MagicMock(side_effect=[(y1, None), (y2, None)])
    with patch.object(ascend_mg.torch_npu, "npu_rms_norm", mock_rms, create=True):
        assert ascend_mg._ascend_rms_norm_forward(norm, x) is y1
        out_y, out_r = ascend_mg._ascend_rms_norm_forward(norm, x, res)
        assert out_y is y2
        assert torch.equal(out_r, x + res)

    assert mock_rms.call_count == 2
    first_call, second_call = mock_rms.call_args_list
    assert first_call.args[1] is effective_weight
    assert first_call.args[1].dtype == torch.float32
    assert second_call.args[1] is effective_weight
    assert torch.equal(second_call.args[0], x + res)


def test_process_weights_after_loading_preserves_raw_weight_and_refreshes_on_reload():
    class _DummyNorm(torch.nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((8,), value, dtype=torch.bfloat16))
            self.register_buffer(
                "_ascend_effective_weight",
                torch.ones(8, dtype=torch.float32),
                persistent=False,
            )

    layer = torch.nn.Module()
    for idx, norm_name in enumerate(ascend_mg._SANDWICH_NORM_NAMES):
        setattr(layer, norm_name, _DummyNorm(0.002 * (idx + 1)))

    model = ascend_mg.AscendMuseGlimmerForCausalLM.__new__(ascend_mg.AscendMuseGlimmerForCausalLM)
    torch.nn.Module.__init__(model)
    model._ascend_use_precomputed_norms = True
    model.model = SimpleNamespace(layers=torch.nn.ModuleList([layer]))

    # Initial post-load refresh: preserves raw BF16 parameter, builds FP32 (1 + w) buffer.
    initial_ptrs = {
        name: getattr(layer, name)._ascend_effective_weight.data_ptr() for name in ascend_mg._SANDWICH_NORM_NAMES
    }
    model.process_weights_after_loading()
    for idx, norm_name in enumerate(ascend_mg._SANDWICH_NORM_NAMES):
        norm = getattr(layer, norm_name)
        expected_raw = torch.full((8,), 0.002 * (idx + 1), dtype=torch.bfloat16)
        assert torch.equal(norm.weight, expected_raw)
        assert norm._ascend_effective_weight.dtype == torch.float32
        assert torch.equal(norm._ascend_effective_weight, expected_raw.float() + 1.0)
        # In-place copy preserves buffer storage address for ACLGraph stability.
        assert norm._ascend_effective_weight.data_ptr() == initial_ptrs[norm_name]
        assert "_ascend_effective_weight" not in norm.state_dict()

    # Simulated checkpoint-format reload with updated raw Gemma offsets.
    with torch.no_grad():
        for idx, norm_name in enumerate(ascend_mg._SANDWICH_NORM_NAMES):
            getattr(layer, norm_name).weight.fill_(-0.25 * (idx + 1))

    model.process_weights_after_loading()
    for idx, norm_name in enumerate(ascend_mg._SANDWICH_NORM_NAMES):
        norm = getattr(layer, norm_name)
        expected_raw = torch.full((8,), -0.25 * (idx + 1), dtype=torch.bfloat16)
        assert torch.equal(norm.weight, expected_raw)
        assert norm._ascend_effective_weight.dtype == torch.float32
        assert torch.equal(norm._ascend_effective_weight, expected_raw.float() + 1.0)
        assert norm._ascend_effective_weight.data_ptr() == initial_ptrs[norm_name]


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
