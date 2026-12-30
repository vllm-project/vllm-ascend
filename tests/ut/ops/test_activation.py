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
# This file is a part of the vllm-ascend project.
#

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.activation import QuickGELU, SiluAndMul, SiluAndMulWithClamp
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.activation import AscendSiluAndMul, AscendSiluAndMulWithClamp
from vllm_ascend.patch.worker import patch_ops_fusion as swiglu_module
from vllm_ascend.patch.worker.patch_ops_fusion import (
    _silu_and_mul_mxfp8_supported,
    register_swiglu_mx_quant_fusion,
)
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod


@pytest.fixture
def dummy_tensor():
    return torch.randn(4, 8, dtype=torch.float16)


@pytest.fixture
def default_vllm_config():
    mock_config = MagicMock()

    mock_config.compilation_config.dispatch_forward_backend = "eager"

    mock_config.compilation_config.custom_ops = ["all"]

    with set_current_vllm_config(mock_config):
        yield mock_config


@patch("torch_npu.npu_fast_gelu", side_effect=lambda x: x + 1)
def test_QuickGELU_forward(mock_gelu, dummy_tensor, default_vllm_config):
    layer = QuickGELU()
    out = layer.forward(dummy_tensor)

    expected_out = dummy_tensor + 1
    assert torch.allclose(out, expected_out)

    mock_gelu.assert_called_once()


@patch("torch_npu.npu_swiglu", side_effect=lambda x: x + 1)
def test_SiluAndMul_forward(
    mock_swiglu,
    dummy_tensor,
    default_vllm_config,
):
    layer = SiluAndMul()
    out = layer.forward(dummy_tensor)
    expected_arg = dummy_tensor

    mock_swiglu.assert_called_once()

    actual_arg = mock_swiglu.call_args[0][0]
    assert torch.allclose(actual_arg, expected_arg), "npu_swiglu called with unexpected input"

    expected_out = dummy_tensor + 1
    assert torch.allclose(out, expected_out)


@patch("torch_npu.npu_clipped_swiglu", side_effect=lambda x, **kwargs: x[..., : x.shape[-1] // 2] + 1)
def test_SiluAndMulWithClamp_forward(
    mock_clipped_swiglu,
    dummy_tensor,
    default_vllm_config,
):
    layer = SiluAndMulWithClamp(swiglu_limit=7.0, alpha=1.702, beta=1.0)

    assert isinstance(layer, AscendSiluAndMulWithClamp)

    out = layer.forward(dummy_tensor)

    mock_clipped_swiglu.assert_called_once()

    actual_arg = mock_clipped_swiglu.call_args[0][0]
    assert torch.allclose(actual_arg, dummy_tensor), "npu_clipped_swiglu called with unexpected input"
    assert mock_clipped_swiglu.call_args[1] == {
        "interleaved": False,
        "alpha": 1.702,
        "limit": 7.0,
        "bias": 1.0,
    }

    expected_out = dummy_tensor[..., : dummy_tensor.shape[-1] // 2] + 1
    assert torch.allclose(out, expected_out)


def _fake_row_linear(scale_alg=0, **overrides):
    scheme = object.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    scheme.use_dense_decode, scheme.group_size, scheme.dynamic_mx_quant_scale_alg = True, 32, scale_alg
    linear = object.__new__(RowParallelLinear)
    attrs = dict(quant_method=SimpleNamespace(quant_method=scheme), mxfp8_tp_padding=(0, 0))
    attrs.update({"input_size_per_partition": 128, "input_is_parallel": True, "custom_op": None, **overrides})
    linear.__dict__.update(attrs)
    return linear


def _fake_act_input(shape=(4, 128), dtype=torch.bfloat16, contiguous=True):
    return SimpleNamespace(
        ndim=2, dtype=dtype, device=SimpleNamespace(type="npu"), shape=shape, is_contiguous=lambda: contiguous
    )


@pytest.fixture
def mxfp8_fusion_context():
    registry = swiglu_module._vllm_fused_act_quant
    with (
        patch.object(
            swiglu_module, "get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A5)
        ),
        patch.dict(registry._FUSED_ACT_QUANT, clear=True),
        patch.dict(registry._FUSED_ACT_QUANT_SUPPORT, clear=True),
    ):
        yield get_hardware_profile(AscendDeviceType.A2)


def test_silu_and_mul_mxfp8_support_guards(default_vllm_config, mxfp8_fusion_context, monkeypatch):
    monkeypatch.setattr(swiglu_module, "torch_npu", SimpleNamespace(npu_swiglu_mx_quant=object()))
    x, act = _fake_act_input(), AscendSiluAndMul()
    linear = _fake_row_linear()
    other = _fake_row_linear()
    other.quant_method.quant_method.use_dense_decode = False
    cases = (
        (act, x, other, False),
        (SiluAndMulWithClamp(swiglu_limit=7.0), x, linear, False),
        (act, x, object(), False),
        (act, x, _fake_row_linear(custom_op=object()), False),
        (act, x, _fake_row_linear(input_is_parallel=False), False),
        (act, x, _fake_row_linear(scale_alg=1), False),
        (act, _fake_act_input(dtype=torch.float16), linear, False),
        (act, _fake_act_input(shape=(4, 96)), linear, False),
        (act, x, linear, True),
    )
    for act_fn, x_arg, linear_arg, expected in cases:
        assert _silu_and_mul_mxfp8_supported(act_fn, x_arg, linear_arg) is expected
    with patch.object(swiglu_module, "get_current_hardware_profile", return_value=mxfp8_fusion_context):
        assert not _silu_and_mul_mxfp8_supported(act, x, linear)


def test_silu_and_mul_mxfp8_dynamic_metadata(monkeypatch):
    x, q, scale = _fake_act_input(), torch.empty(4, 64, dtype=torch.float8_e4m3fn), torch.ones(4, 2)
    op = MagicMock(return_value=(q, scale))
    monkeypatch.setattr(swiglu_module, "torch_npu", SimpleNamespace(npu_swiglu_mx_quant=op))
    out = swiglu_module._silu_and_mul_mxfp8_dynamic(x, _fake_row_linear())
    assert out.data is q and out.scale is scale and out.orig_dtype is torch.bfloat16
    assert (out.orig_shape, out.quant_key) == (torch.Size((4, 64)), kMxfp8Dynamic)
    op.assert_called_once_with(x, activate_left=True, swiglu_mode=0, dst_type=torch.float8_e4m3fn, scale_alg=0)


def test_swiglu_mx_quant_registration_preserves_entries(default_vllm_config, mxfp8_fusion_context):
    registry = swiglu_module._vllm_fused_act_quant
    keys = [(cls, kMxfp8Dynamic) for cls in (SiluAndMul, AscendSiluAndMul)]
    with (
        patch.object(swiglu_module, "get_current_hardware_profile", return_value=mxfp8_fusion_context),
        patch.object(swiglu_module, "torch_npu", SimpleNamespace(npu_swiglu_mx_quant=object())),
    ):
        assert not register_swiglu_mx_quant_fusion()
    with patch.object(swiglu_module, "torch_npu", SimpleNamespace(npu_swiglu_mx_quant=object())):
        registry._FUSED_ACT_QUANT[keys[0]] = object()
        assert not register_swiglu_mx_quant_fusion()
        registry._FUSED_ACT_QUANT.pop(keys[0])
        assert register_swiglu_mx_quant_fusion() and register_swiglu_mx_quant_fusion()
        assert all(k in registry._FUSED_ACT_QUANT and k in registry._FUSED_ACT_QUANT_SUPPORT for k in keys)
