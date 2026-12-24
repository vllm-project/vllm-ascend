import gc

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

DEFAULT_ATOL = 1e-3
DEFAULT_RTOL = 1e-3


def bgmv_shrink_cpu_impl(
    x: torch.Tensor, w: torch.Tensor, indices: torch.Tensor, y: torch.Tensor, scaling: float
) -> torch.Tensor:
    valid = indices >= 0
    if valid.any():
        W = w[indices[valid], :, :].transpose(-1, -2).to(torch.float32)
        z = torch.bmm(x[valid].unsqueeze(1).to(torch.float32), W).squeeze(1)
        y[valid] += z * scaling
    return y


def sgmv_shrink_cpu_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    lora_indices: torch.Tensor,
    seq_len: torch.Tensor,
    y: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    expanded_indices = torch.repeat_interleave(lora_indices, seq_len)
    return bgmv_shrink_cpu_impl(x, w, expanded_indices, y, scaling)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="BGMV is registered only in A2/A3 builds",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("hidden_in", [24, 25, 40, 128, 200, 11777, 11784])
@torch.inference_mode()
def test_bgmv_shrink(dtype: torch.dtype, hidden_in: int):
    B = 4
    rank = 16
    x = torch.randn([B, hidden_in], dtype=dtype)
    w = torch.randn([4, rank, hidden_in], dtype=dtype)
    indices = torch.tensor([0, 2, -1, 1], dtype=torch.int64)
    y = torch.zeros([B, rank], dtype=torch.float32)

    x_npu = x.npu()
    w_npu = w.npu()
    indices_npu = indices.npu()
    y_npu = y.npu()

    y = bgmv_shrink_cpu_impl(x, w, indices, y, 0.5)
    torch.ops._C_ascend.bgmv_shrink(x_npu, w_npu, indices_npu, y_npu, 0.5)

    # Compare the results.
    atol = 1e-2 if dtype == torch.bfloat16 else DEFAULT_ATOL
    rtol = 1e-2 if dtype == torch.bfloat16 else DEFAULT_RTOL
    torch.testing.assert_close(y_npu.cpu(), y.cpu(), atol=atol, rtol=rtol)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="SGMV is registered only in A2/A3 builds",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("hidden_in", [24, 25, 40, 128, 200, 11777, 11784])
@torch.inference_mode()
def test_sgmv_shrink(dtype: torch.dtype, hidden_in: int):
    B = 5
    rank = 16
    x = torch.randn([B, hidden_in], dtype=dtype)
    w = torch.randn([4, rank, hidden_in], dtype=dtype)
    lora_indices = torch.tensor([0, -1, 2], dtype=torch.int64)
    seq_len = torch.tensor([2, 1, 2], dtype=torch.int64)
    y = torch.zeros([B, rank], dtype=torch.float32)

    x_npu = x.npu()
    w_npu = w.npu()
    lora_indices_npu = lora_indices.npu()
    seq_len_npu = seq_len.npu()
    y_npu = y.npu()

    y = sgmv_shrink_cpu_impl(x, w, lora_indices, seq_len, y, 0.5)
    torch.ops._C_ascend.sgmv_shrink(x_npu, w_npu, lora_indices_npu, seq_len_npu, y_npu, 0.5)

    atol = 1e-2 if dtype == torch.bfloat16 else DEFAULT_ATOL
    rtol = 1e-2 if dtype == torch.bfloat16 else DEFAULT_RTOL
    torch.testing.assert_close(y_npu.cpu(), y.cpu(), atol=atol, rtol=rtol)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
