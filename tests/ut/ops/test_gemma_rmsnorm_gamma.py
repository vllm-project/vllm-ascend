from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm, DeviceOperator


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_residual_gamma_matches_original_expression(dtype):
    layer = AscendGemmaRMSNorm(hidden_size=2048).to(dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.linspace(-1.5, 1.5, 2048).to(dtype))
    original_weight = layer.weight.detach().clone()
    expected_gamma = 1.0 + original_weight
    layer.process_weights_after_loading()

    assert torch.equal(layer._residual_gamma, expected_gamma)
    assert layer._residual_gamma.dtype == dtype
    assert not layer._residual_gamma.requires_grad
    assert torch.equal(layer.weight, original_weight)
    assert set(layer.state_dict()) == {"weight"}
    x = torch.randn(2, 2048, dtype=dtype)
    residual = torch.randn_like(x)
    with (
        patch("torch_npu.npu_add_rms_norm", return_value=(x, None, residual)) as op,
        patch.object(layer, "process_weights_after_loading", side_effect=AssertionError("recomputed during forward")),
    ):
        layer.forward_oot(x, residual)
        layer.forward_oot(x, residual)
    assert op.call_count == 2
    assert op.call_args.args[2] is layer._residual_gamma


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_residual_gamma_reload_preserves_captured_storage(dtype):
    layer = AscendGemmaRMSNorm(hidden_size=8).to(dtype=dtype)
    layer.process_weights_after_loading()
    captured_gamma = layer._residual_gamma
    original_pointer = captured_gamma.data_ptr()
    with torch.no_grad():
        layer.weight.copy_(torch.arange(8, dtype=dtype) / 8)
    expected_gamma = 1.0 + layer.weight
    layer.process_weights_after_loading()
    assert layer._residual_gamma is captured_gamma
    assert layer._residual_gamma.data_ptr() == original_pointer
    assert torch.equal(captured_gamma, expected_gamma)
    layer.process_weights_after_loading()
    assert torch.equal(captured_gamma, expected_gamma)


def test_non_residual_path_keeps_raw_weight():
    layer = AscendGemmaRMSNorm(hidden_size=8)
    layer.process_weights_after_loading()
    x = torch.randn(2, 8)
    with patch.object(DeviceOperator, "npu_gemma_rms_norm", return_value=x) as op:
        assert layer.forward_oot(x) is x
    assert op.call_args.args[1] is layer.weight


def test_standalone_residual_call_initializes_gamma_once():
    layer = AscendGemmaRMSNorm(hidden_size=8)
    x = torch.randn(2, 8)
    with patch("torch_npu.npu_add_rms_norm", return_value=(x, None, x)):
        layer.forward_oot(x, x)
        cached_gamma = layer._residual_gamma
        layer.forward_oot(x, x)
    assert layer._residual_gamma is cached_gamma
    assert torch.equal(cached_gamma, 1.0 + layer.weight)
