from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

from vllm_ascend.models.glm5next import model as glm_model


@pytest.mark.parametrize(
    "reason",
    ["supported", "no_linear", "batch_invariant", "unsupported_hardware", "disabled", "padding", "group_size", "dtype"],
)
def test_maybe_fused_rms_norm_quant(monkeypatch, reason):
    hidden = torch.ones(4, 64, dtype=torch.bfloat16)
    weight = torch.ones(64, dtype=hidden.dtype)
    linear = MagicMock(mxfp8_tp_padding=(0, 0), custom_op=None, requires_unquantized_input=False)
    linear.quant_method.quant_method.group_size = 32
    linear.quant_method.quant_method.dynamic_mx_quant_scale_alg = 1
    linear.quant_method.quant_method.input_quant_key.return_value = kMxfp8Dynamic
    profile = MagicMock()
    profile.supports.return_value = reason != "unsupported_hardware"
    config = MagicMock()
    config.ascend_compilation_config.fuse_norm_quant = reason != "disabled"
    monkeypatch.setattr(glm_model, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(glm_model, "get_ascend_config", lambda: config)
    monkeypatch.setattr(glm_model.envs, "VLLM_BATCH_INVARIANT", reason == "batch_invariant")
    if reason == "no_linear":
        linear = None
    elif reason == "padding":
        linear.mxfp8_tp_padding = (0, 1)
    elif reason == "group_size":
        linear.quant_method.quant_method.group_size = 64
    elif reason == "dtype":
        hidden = hidden.float()
    data = torch.zeros_like(hidden, dtype=torch.float8_e4m3fn)
    scale = torch.ones(4, 2)
    fallback = torch.zeros_like(hidden)
    glm_model._norm_mx_quant_enabled.cache_clear()
    try:
        with (
            patch.object(glm_model.torch, "ops") as ops,
            patch.object(glm_model.torch_npu, "npu_rms_norm", return_value=(fallback,)) as norm,
        ):
            fused = ops.npu.npu_rms_norm_dynamic_mx_quant
            fused.return_value = (data, scale, None)
            result = glm_model._maybe_fused_rms_norm_quant(hidden, weight, 1e-6, linear)
        if reason in ("supported", "padding", "dtype"):
            assert isinstance(result, QuantizedActivation)
            assert result.data is data and result.scale is scale
            assert result.orig_dtype == hidden.dtype and result.orig_shape == hidden.shape
            assert result.quant_key == kMxfp8Dynamic
            fused.assert_called_once_with(hidden, weight, epsilon=1e-6, dst_type=torch.float8_e4m3fn, scale_alg=1)
            norm.assert_not_called()
        else:
            assert result is fallback
            fused.assert_not_called()
            norm.assert_called_once_with(hidden, weight, epsilon=1e-6)
    finally:
        glm_model._norm_mx_quant_enabled.cache_clear()
