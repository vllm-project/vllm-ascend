# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Single-card NPU precision tests for Ascend EPLB ``copy_rows``."""

import pytest
import torch
import torch_npu

from vllm_ascend.distributed.eplb.copy_rows import build_row_copy_plan, npu_copy_rows
from vllm_ascend.ops.fused_moe.routed_experts import EplbExpertTensorList
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


def _serial_copy(dst, dst_rows, src, src_rows):
    for d, s in zip(dst, src):
        for i, j in zip(dst_rows, src_rows):
            d[i].copy_(s[j], non_blocking=True)


def _stacked_nd(num_views: int, num_rows: int, shape: tuple[int, ...], dtype: torch.dtype):
    dst = [torch.zeros((num_rows, *shape), dtype=dtype, device="npu") for _ in range(num_views)]
    src = [
        torch.arange(num_rows * shape[0] * shape[1], dtype=torch.int64, device="npu")
        .remainder(127)
        .add(1)
        .to(dtype)
        .reshape(num_rows, *shape)
        for _ in range(num_views)
    ]
    return dst, src


@pytest.fixture
def internal_format_enabled():
    previous = getattr(torch.npu.config, "allow_internal_format", False)
    torch.npu.config.allow_internal_format = True
    yield
    torch.npu.config.allow_internal_format = previous


def _nz_tensor(shape: tuple[int, ...], values: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(values.reshape(shape).contiguous().to("npu"), ACL_FORMAT_FRACTAL_NZ)


@pytest.mark.parametrize("backend", ["triton", "sdma"])
def test_stacked_nd_multi_view_and_duplicate_source_rows(backend):
    dst, src = _stacked_nd(3, 5, (256, 128), torch.bfloat16)
    ref = [d.clone() for d in dst]
    dst_rows = [0, 2, 4]
    src_rows = [3, 1, 3]  # duplicate source row 3 mimics redundant expert copy

    _serial_copy(ref, dst_rows, src, src_rows)
    npu_copy_rows(dst, dst_rows, src, src_rows, backend=backend)
    torch.npu.synchronize()

    for got, want in zip(dst, ref):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "sdma"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.uint8])
def test_stacked_aligned_nz_preserves_retained_slots_including_slot_zero(internal_format_enabled, backend, dtype):
    num_rows = 4
    shape = (num_rows, 256, 128)
    dst_nd = torch.zeros(shape, dtype=dtype)
    for row in range(num_rows):
        dst_nd[row].fill_(row + 1)
    src_nd = torch.zeros(shape, dtype=dtype)
    for row in range(num_rows):
        src_nd[row].fill_(row + 20)

    dst = _nz_tensor(shape, dst_nd)
    src = _nz_tensor(shape, src_nd)
    assert int(torch_npu.get_npu_format(dst)) == ACL_FORMAT_FRACTAL_NZ

    plan = build_row_copy_plan([dst], [0, 2], [src], [0, 3])
    assert plan.aligned_src_ptrs
    assert not plan.fallback_views

    npu_copy_rows([dst], [0, 2], [src], [0, 3], backend=backend)
    torch.npu.synchronize()

    expected = dst_nd.clone()
    expected[0].copy_(src_nd[0])
    expected[2].copy_(src_nd[3])
    got_nd = torch_npu.npu_format_cast(dst, ACL_FORMAT_FRACTAL_ND).cpu()
    torch.testing.assert_close(got_nd, expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "sdma"])
def test_expert_tensor_list_nz_bitwise_matches_serial(internal_format_enabled, backend):
    num_rows = 4
    shape = (256, 128)
    dst = EplbExpertTensorList([_nz_tensor(shape, torch.full(shape, i, dtype=torch.uint8)) for i in range(num_rows)])
    src = EplbExpertTensorList(
        [_nz_tensor(shape, torch.full(shape, i + 10, dtype=torch.uint8)) for i in range(num_rows)]
    )
    ref = EplbExpertTensorList([t.clone() for t in dst])

    _serial_copy([ref], [0, 3], [src], [2, 1])
    npu_copy_rows([dst], [0, 3], [src], [2, 1], backend=backend)
    torch.npu.synchronize()

    for got, want in zip(dst, ref):
        torch.testing.assert_close(
            torch_npu.npu_format_cast(got, ACL_FORMAT_FRACTAL_ND).cpu(),
            torch_npu.npu_format_cast(want, ACL_FORMAT_FRACTAL_ND).cpu(),
            rtol=0,
            atol=0,
        )


def test_padded_nz_and_transposed_views_fall_back_safely(internal_format_enabled):
    # 176 is not a multiple of the int8 NZ tile width (32), so physical storage has padding.
    padded_shape = (2, 256, 176)
    padded_dst = _nz_tensor(padded_shape, torch.zeros(padded_shape, dtype=torch.uint8))
    padded_src = _nz_tensor(padded_shape, torch.full(padded_shape, 7, dtype=torch.uint8))
    assert int(torch_npu.get_storage_size(padded_dst)) > padded_dst.numel()

    transposed_dst = torch.zeros(2, 32, 16, dtype=torch.bfloat16, device="npu").transpose(1, 2)
    transposed_src = torch.ones(2, 32, 16, dtype=torch.bfloat16, device="npu").transpose(1, 2)

    plan = build_row_copy_plan([padded_dst, transposed_dst], [0, 1], [padded_src, transposed_src], [0, 1])
    assert not plan.aligned_src_ptrs
    assert len(plan.fallback_views) == 2

    npu_copy_rows([padded_dst, transposed_dst], [0, 1], [padded_src, transposed_src], [0, 1])
    torch.npu.synchronize()

    assert torch.equal(
        torch_npu.npu_format_cast(padded_dst, ACL_FORMAT_FRACTAL_ND).cpu(),
        torch_npu.npu_format_cast(padded_src, ACL_FORMAT_FRACTAL_ND).cpu(),
    )
    torch.testing.assert_close(transposed_dst.cpu(), transposed_src.cpu(), rtol=0, atol=0)


def test_self_copy_warmup_preserves_weights():
    dst, _ = _stacked_nd(2, 3, (128, 64), torch.bfloat16)
    before = [d.clone() for d in dst]

    npu_copy_rows(dst, [0], dst, [0], backend="auto")
    torch.npu.synchronize()

    for got, want in zip(dst, before):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
