# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

FP16_TOL = (2e-3, 2e-3)
BF16_TOL = (2e-2, 2e-2)
DEVICE_TYPE = get_ascend_device_type()
SUPPORTED_DEVICES = (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType._310P)


def _skip_if_unsupported_dtype(dtype: torch.dtype) -> None:
    if DEVICE_TYPE == AscendDeviceType._310P and dtype == torch.bfloat16:
        pytest.skip("bfloat16 bgmv/sgmv_expand is not supported on Atlas 310P")


def bgmv_expand_cpu_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    indices: torch.Tensor,
    y: torch.Tensor,
    slice_offset: int,
    slice_size: int,
) -> torch.Tensor:
    y_out = y.clone()
    valid = indices >= 0
    if valid.any():
        W = w[indices[valid], :, :].transpose(-1, -2).to(torch.float32)
        z = torch.bmm(x[valid].unsqueeze(1).to(torch.float32), W).squeeze(1)
        y_out[valid, slice_offset : slice_offset + slice_size] = (
            y_out[valid, slice_offset : slice_offset + slice_size].to(torch.float32) + z
        ).to(y.dtype)
    return y_out


def _assert_expand_close(
    actual: torch.Tensor,
    ref: torch.Tensor,
    orig: torch.Tensor,
    indices: torch.Tensor,
    slice_offset: int,
    slice_size: int,
    atol: float,
    rtol: float,
) -> None:
    torch.testing.assert_close(actual, ref, atol=atol, rtol=rtol)
    if slice_offset > 0:
        assert torch.equal(actual[:, :slice_offset], orig[:, :slice_offset])
    if slice_offset + slice_size < orig.shape[1]:
        assert torch.equal(
            actual[:, slice_offset + slice_size :],
            orig[:, slice_offset + slice_size :],
        )
    sentinel = indices < 0
    if sentinel.any():
        assert torch.equal(actual[sentinel], orig[sentinel])


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="BGMV/SGMV direct AscendC kernels are built on A2/A3/310P",
)
@pytest.mark.parametrize("rank", [8, 16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 128])
@torch.inference_mode()
def test_bgmv_expand(rank: int, dtype: torch.dtype, batch_size: int):
    _skip_if_unsupported_dtype(dtype)
    torch.manual_seed(0)
    slice_offset = 128
    slice_size = 128
    x = torch.empty([batch_size, rank], dtype=torch.float).uniform_(-0.5, 0.5)
    w = torch.empty([4, slice_size, rank], dtype=dtype).uniform_(-0.5, 0.5)
    indices = torch.tensor(
        [0] if batch_size == 1 else [(i % 4) if (i % 5 != 2) else -1 for i in range(batch_size)],
        dtype=torch.int64,
    )
    y = torch.empty([batch_size, slice_size * 3], dtype=dtype).uniform_(-0.5, 0.5)

    x_npu = x.npu()
    w_npu = w.npu()
    indices_npu = indices.npu()
    y_npu = y.npu()

    y_out = bgmv_expand_cpu_impl(x, w, indices, y, slice_offset, slice_size)
    torch.ops._C_ascend.bgmv_expand(x_npu, w_npu, indices_npu, y_npu, slice_offset, slice_size)

    atol, rtol = FP16_TOL if dtype == torch.float16 else BF16_TOL
    _assert_expand_close(y_npu.cpu(), y_out.cpu(), y, indices, slice_offset, slice_size, atol, rtol)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="BGMV/SGMV direct AscendC kernels are built on A2/A3/310P",
)
@pytest.mark.parametrize("rank", [8, 16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_sgmv_expand(rank: int, dtype: torch.dtype):
    _skip_if_unsupported_dtype(dtype)
    torch.manual_seed(1)
    seq_len = torch.tensor([24, 40, 32, 32], dtype=torch.int64)
    lora_indices = torch.tensor([0, -1, 2, 1], dtype=torch.int64)
    batch_size = int(seq_len.sum().item())
    slice_offset = 128
    slice_size = 128

    x = torch.empty([batch_size, rank], dtype=torch.float).uniform_(-0.5, 0.5)
    w = torch.empty([4, slice_size, rank], dtype=dtype).uniform_(-0.5, 0.5)
    y = torch.empty([batch_size, slice_size * 3], dtype=dtype).uniform_(-0.5, 0.5)

    expanded_indices = torch.repeat_interleave(lora_indices, seq_len)
    y_out = bgmv_expand_cpu_impl(x, w, expanded_indices, y, slice_offset, slice_size)

    y_npu = y.npu()
    torch.ops._C_ascend.sgmv_expand(
        x.npu(), w.npu(), lora_indices.npu(), seq_len.npu(), y_npu, slice_offset, slice_size
    )

    atol, rtol = FP16_TOL if dtype == torch.float16 else BF16_TOL
    _assert_expand_close(y_npu.cpu(), y_out.cpu(), y, expanded_indices, slice_offset, slice_size, atol, rtol)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="BGMV/SGMV direct AscendC kernels are built on A2/A3/310P",
)
@pytest.mark.parametrize("rank", [8, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_expand_multi_tile_output(rank: int, dtype: torch.dtype):
    """Exercise full output tiles (numStreamOut >= 1) plus complete+tail W tiles in ComputeLastIteration."""
    _skip_if_unsupported_dtype(dtype)
    torch.manual_seed(3)
    # 4288 = Y_OUT_TILE_NUM_ELEMENTS (4096) + 192; for rank=64, remainingW = 192*64 = 1*8192 + 4096.
    slice_offset = 128
    slice_size = 4288
    seq_len = torch.tensor([24, 40, 32, 32], dtype=torch.int64)
    lora_indices = torch.tensor([0, -1, 2, 1], dtype=torch.int64)
    batch_size = int(seq_len.sum().item())

    x = torch.empty([batch_size, rank], dtype=torch.float).uniform_(-0.5, 0.5)
    w = torch.empty([4, slice_size, rank], dtype=dtype).uniform_(-0.5, 0.5)
    y = torch.empty([batch_size, slice_size + 256], dtype=dtype).uniform_(-0.5, 0.5)
    expanded_indices = torch.repeat_interleave(lora_indices, seq_len)

    y_ref = bgmv_expand_cpu_impl(x, w, expanded_indices, y, slice_offset, slice_size)
    atol, rtol = FP16_TOL if dtype == torch.float16 else BF16_TOL

    x_npu = x.npu()
    w_npu = w.npu()

    y_bgmv_npu = y.clone().npu()
    torch.ops._C_ascend.bgmv_expand(x_npu, w_npu, expanded_indices.npu(), y_bgmv_npu, slice_offset, slice_size)
    _assert_expand_close(y_bgmv_npu.cpu(), y_ref.cpu(), y, expanded_indices, slice_offset, slice_size, atol, rtol)

    y_sgmv_npu = y.clone().npu()
    torch.ops._C_ascend.sgmv_expand(
        x_npu, w_npu, lora_indices.npu(), seq_len.npu(), y_sgmv_npu, slice_offset, slice_size
    )
    _assert_expand_close(y_sgmv_npu.cpu(), y_ref.cpu(), y, expanded_indices, slice_offset, slice_size, atol, rtol)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    DEVICE_TYPE not in SUPPORTED_DEVICES,
    reason="BGMV/SGMV direct AscendC kernels are built on A2/A3/310P",
)
@torch.inference_mode()
def test_expand_empty_batch_and_sentinel_noop():
    rank = 16
    slice_size = 128
    w = torch.empty([2, slice_size, rank], dtype=torch.float16).uniform_(-0.5, 0.5).npu()

    # Empty batch (batch_size=0 -> num_tokens_per_core=0) must return cleanly without SIGFPE.
    x_empty = torch.empty([0, rank], dtype=torch.float).npu()
    idx_empty = torch.empty([0], dtype=torch.int64).npu()
    seq_empty = torch.empty([0], dtype=torch.int64).npu()
    y_empty = torch.empty([0, slice_size], dtype=torch.float16).npu()
    torch.ops._C_ascend.bgmv_expand(x_empty, w, idx_empty, y_empty, 0, slice_size)
    torch.ops._C_ascend.sgmv_expand(x_empty, w, idx_empty, seq_empty, y_empty, 0, slice_size)
    torch.npu.synchronize()
    assert y_empty.shape == (0, slice_size)

    # Zero-rank (maxLoRARank=0) is an empty reduction (y += 0) and must return cleanly without div0.
    x_zero_rank = torch.empty([4, 0], dtype=torch.float).npu()
    w_zero_rank = torch.empty([2, slice_size, 0], dtype=torch.float16).npu()
    idx_zero_rank = torch.zeros([4], dtype=torch.int64).npu()
    seq_zero_rank = torch.tensor([4], dtype=torch.int64).npu()
    lora_zero_rank = torch.tensor([0], dtype=torch.int64).npu()
    y_zero_ref = torch.empty([4, slice_size], dtype=torch.float16).uniform_(-0.5, 0.5)
    y_zero_bgmv = y_zero_ref.npu()
    y_zero_sgmv = y_zero_ref.npu()
    torch.ops._C_ascend.bgmv_expand(x_zero_rank, w_zero_rank, idx_zero_rank, y_zero_bgmv, 0, slice_size)
    torch.ops._C_ascend.sgmv_expand(x_zero_rank, w_zero_rank, lora_zero_rank, seq_zero_rank, y_zero_sgmv, 0, slice_size)
    torch.npu.synchronize()
    assert torch.equal(y_zero_bgmv.cpu(), y_zero_ref)
    assert torch.equal(y_zero_sgmv.cpu(), y_zero_ref)

    # All-sentinel (-1) indices must leave y untouched.
    torch.manual_seed(2)
    batch_size = 128
    x = torch.empty([batch_size, rank], dtype=torch.float).uniform_(-0.5, 0.5).npu()
    indices = torch.full([batch_size], -1, dtype=torch.int64).npu()
    seq_len = torch.tensor([64, 64], dtype=torch.int64).npu()
    lora_indices = torch.tensor([-1, -1], dtype=torch.int64).npu()
    y_bgmv = torch.empty([batch_size, slice_size], dtype=torch.float16).uniform_(-0.5, 0.5)
    y_sgmv = y_bgmv.clone()

    y_bgmv_npu = y_bgmv.npu()
    y_sgmv_npu = y_sgmv.npu()
    torch.ops._C_ascend.bgmv_expand(x, w, indices, y_bgmv_npu, 0, slice_size)
    torch.ops._C_ascend.sgmv_expand(x, w, lora_indices, seq_len, y_sgmv_npu, 0, slice_size)

    assert torch.equal(y_bgmv_npu.cpu(), y_bgmv)
    assert torch.equal(y_sgmv_npu.cpu(), y_sgmv)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
