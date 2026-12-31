import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.rms_norm import triton_q_rms
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

DEVICE = "npu"


@pytest.fixture(scope="module", autouse=True)
def init_triton_device_properties():
    init_device_properties_triton()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
def test_triton_q_rms_rejects_unsupported_dim():
    q = torch.empty((1, 1, 2049), dtype=torch.float16, device=DEVICE)

    with pytest.raises(NotImplementedError, match="dim > 2048 not supported"):
        triton_q_rms(q, 1e-5)
