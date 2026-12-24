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

from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.activation import QuickGELU, SiluAndMul, SiluAndMulWithClamp

from vllm_ascend import utils
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.activation import AscendGeluAndMul, AscendSiluAndMulWithClamp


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


@pytest.mark.parametrize("device", list(AscendDeviceType))
@pytest.mark.parametrize("has_triton", [False, True])
def test_geglu_registration(device, has_triton):
    with (
        patch.object(utils, "_ASCEND_CUSTOMOP_IS_REIGISTERED", False),
        patch.object(utils, "REGISTERED_ASCEND_OPS", {}),
        patch.object(utils, "get_current_hardware_profile", return_value=get_hardware_profile(device)),
        patch("vllm.triton_utils.HAS_TRITON", has_triton),
        patch("vllm.model_executor.custom_op.CustomOp.register_oot") as register,
    ):
        utils.register_ascend_customop()
        if device == AscendDeviceType.A5 and has_triton:
            register.assert_any_call(_decorated_op_cls=AscendGeluAndMul, name="GeluAndMul")
        else:
            assert all(c.kwargs["name"] != "GeluAndMul" for c in register.call_args_list)


@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_geglu_cpu_fallback(default_vllm_config, approximate):
    x = torch.randn(2, 32, dtype=torch.bfloat16)
    layer = AscendGeluAndMul(approximate=approximate)
    gate, up = x.chunk(2, dim=-1)
    expected = torch.nn.functional.gelu(gate, approximate=approximate) * up
    torch.testing.assert_close(layer.forward_oot(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,width,approximate,expected_block",
    [
        (512, 2688, "tanh", 2688),
        (512, 2688, "none", None),
        (512, 21504, "tanh", 3072),
        (511, 21504, "tanh", None),
        (512, 2689, "tanh", None),
    ],
)
def test_geglu_dispatch(default_vllm_config, rows, width, approximate, expected_block):
    layer = AscendGeluAndMul(approximate=approximate)
    x = MagicMock(dtype=torch.bfloat16, ndim=2, shape=(rows, 2 * width), requires_grad=False)
    x.device.type = "npu"
    x.numel.return_value = rows * 2 * width
    with (
        patch.object(layer, "forward_native") as native,
        patch("vllm_ascend.ops.triton.activation.geglu._geglu_kernel") as kernel,
        patch("vllm_ascend.ops.triton.activation.geglu.init_device_properties_triton"),
        patch("vllm_ascend.ops.triton.activation.geglu.get_vectorcore_num", return_value=1),
    ):
        result = layer.forward_oot(x)
        if expected_block is None:
            native.assert_called_once_with(x)
            kernel.__getitem__.assert_not_called()
            assert result is native.return_value
        else:
            kernel.__getitem__.return_value.assert_called_once()
            assert kernel.__getitem__.return_value.call_args.args[-1] == expected_block
            native.assert_not_called()
            assert result is x.new_empty.return_value
