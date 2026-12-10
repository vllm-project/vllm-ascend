from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

from vllm_ascend.models.glm5next import model as glm_model


@pytest.mark.parametrize(
    "reason",
    ["no_linear", "batch_invariant", "unsupported_hardware", "disabled", "group_size"],
)
def test_maybe_fused_rms_norm_quant(monkeypatch, reason):
    hidden = torch.ones(4, 64, dtype=torch.bfloat16)
    weight = torch.ones(64, dtype=hidden.dtype)
    linear = MagicMock(custom_op=None, requires_unquantized_input=False)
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
    elif reason == "group_size":
        linear.quant_method.quant_method.group_size = 64
    fallback = torch.zeros_like(hidden)
    enabled = glm_model._norm_mx_quant_enabled()
    with (
        patch.object(glm_model.torch, "ops") as ops,
        patch.object(glm_model.torch_npu, "npu_rms_norm", return_value=(fallback,)) as norm,
    ):
        fused = ops.npu.npu_rms_norm_dynamic_mx_quant
        result = glm_model._maybe_fused_rms_norm_quant(hidden, weight, 1e-6, linear, enabled)
    assert result is fallback
    fused.assert_not_called()
    norm.assert_called_once_with(hidden, weight, epsilon=1e-6)
