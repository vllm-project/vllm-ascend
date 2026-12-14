import gc

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

DEFAULT_ATOL = 1e-3
DEFAULT_RTOL = 1e-3

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="These tests cover the A2/A3/A5 native LoRA kernels",
)


def bgmv_shrink_cpu_impl(
    x: torch.Tensor, w: torch.Tensor, indices: torch.Tensor, y: torch.tensor, scaling: float
) -> torch.Tensor:
    W = w[indices, :, :].transpose(-1, -2).to(torch.float32)
    z = torch.bmm(x.unsqueeze(1).to(torch.float32), W).squeeze()
    y[:, :] += z * scaling
    return y


@torch.inference_mode()
def test_bgmv_shrink():
    B = 1
    x = torch.randn([B, 128], dtype=torch.float16)
    w = torch.randn([64, 16, 128], dtype=torch.float16)
    indices = torch.zeros([B], dtype=torch.int64)
    y = torch.zeros([B, 16])

    x_npu = x.npu()
    w_npu = w.npu()
    indices_npu = indices.npu()
    y_npu = y.npu()

    y = bgmv_shrink_cpu_impl(x, w, indices, y, 0.5)
    torch.ops._C_ascend.bgmv_shrink(x_npu, w_npu, indices_npu, y_npu, 0.5)

    # Compare the results.
    torch.testing.assert_close(y_npu.cpu(), y.cpu(), atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.parametrize("segmented", [False, True], ids=["bgmv", "sgmv"])
@pytest.mark.parametrize("local_rank", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_fully_sharded_shrink(segmented, local_rank, dtype):
    # Rank 8 before TP8/TP4/TP2 sharding. Each FP32 output row is shorter than a DMA block.
    x = torch.zeros((4, 128), dtype=dtype)
    x[:, 0] = torch.tensor([1, 2, 3, 4], dtype=dtype)
    a = torch.zeros((2, 1, local_rank, 128), dtype=dtype)
    a[:, 0, :, 0] = torch.arange(1, 2 * local_rank + 1, dtype=dtype).view(2, local_rank)
    storage = torch.full((6, local_rank), -7.0, dtype=torch.float32, device="npu")
    y = storage[1:-1]
    if segmented:
        ids = torch.tensor([0, -1, 1], device="npu")
        lengths = torch.tensor([2, 1, 1], device="npu")
        torch.ops._C_ascend.sgmv_shrink(x.npu(), a.npu(), ids, lengths, y, 0.5)
    else:
        ids = torch.tensor([0, 0, -1, 1], device="npu")
        torch.ops._C_ascend.bgmv_shrink(x.npu(), a.npu(), ids, y, 0.5)

    # Check the two guard rows and the inactive token as well as every local column.
    expected = torch.full((6, local_rank), -7.0, dtype=torch.float32)
    expected[1] = a[0, 0, :, 0].float() * 0.5
    expected[2] = a[0, 0, :, 0].float()
    expected[4] = a[1, 0, :, 0].float() * 2
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)
