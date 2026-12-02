# SPDX-License-Identifier: Apache-2.0
"""Exact BF16/FP32 ordering, payload and range coverage for fused candidate packing."""

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.dcp_test_utils import local_to_global
from vllm_ascend.ops.triton.sharded_indexer import pack_local_candidates


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64, torch.int32])
@pytest.mark.parametrize("rows", [0, 48])
def test_pack_rejects_unsupported_score_dtype(dtype, rows):
    indices = torch.empty((rows, 1, 2048), dtype=torch.int32)
    scores = torch.empty(indices.shape, dtype=dtype)
    with pytest.raises(TypeError, match="scores must have dtype torch.bfloat16 or torch.float32"):
        pack_local_candidates(indices, scores, 8, 7, 768, sort_candidates=True)


@pytest.mark.parametrize("rows", [48, 127, 144, 152, 161])
@pytest.mark.parametrize("column_stride", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "id_case", ["zero", "digit_max", "digit_boundary", "encoded_sign_boundary", "id_max_minus_one", "id_max"]
)
def test_sorted_pack_exact_order_and_payload(rows, column_stride, dtype, id_case):
    torch.npu.set_device(0)
    world, rank, interleave, k = 8, 7, 768, 2048
    generator = torch.Generator().manual_seed(20878)
    ids = torch.arange(k - 1, -1, -1, dtype=torch.int32).repeat(rows, 1).view(rows, 1, k)
    scores = torch.randint(-2, 3, ids.shape, generator=generator).to(dtype)
    boundary_id = {
        "zero": 0,
        "digit_max": (1 << 13) - 1,
        "digit_boundary": 1 << 13,
        "encoded_sign_boundary": 1 << 19,
        "id_max_minus_one": (1 << 20) - 2,
        "id_max": (1 << 20) - 1,
    }[id_case]
    # Same-score IDs exercise the radix digit boundary and supported ID limit.
    ids[..., -1] = boundary_id
    scores[..., -1] = 1.0
    ids[0] = -1
    scores[..., :7] = torch.tensor([torch.nan, torch.inf, -torch.inf, 0.0, -0.0, 1.0, -1.0])
    scores[..., 7] = torch.nextafter(torch.tensor(1.0, dtype=dtype), torch.tensor(2.0, dtype=dtype))
    scores = scores.float()
    valid = (ids >= 0) & scores.isfinite()
    values = torch.where(valid, scores, -torch.inf)
    mapped = torch.where(valid, local_to_global(ids, world, rank, interleave), -1)
    by_id = torch.where(valid, ids, torch.iinfo(torch.int32).max).argsort(stable=True)
    order = by_id.gather(-1, values.gather(-1, by_id).argsort(descending=True, stable=True))
    expected = torch.stack((mapped.gather(-1, order), values.gather(-1, order).contiguous().view(torch.int32)), -1)

    device_ids = torch.empty((rows, 1, k * column_stride), device="npu", dtype=torch.int32)[..., ::column_stride]
    # Allocate scores separately so both input column strides are exercised.
    device_scores = torch.empty((rows, 1, k * column_stride), device="npu", dtype=dtype)[..., ::column_stride]
    device_ids.copy_(ids)
    device_scores.copy_(scores)
    actual = pack_local_candidates(device_ids, device_scores, world, rank, interleave, sort_candidates=True)
    assert torch.equal(actual.cpu(), expected[:, 0])


@pytest.mark.parametrize("k", [512, 2048, 2051, 8193])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sorted_pack_identity_preserves_large_int32_ids(k, dtype):
    torch.npu.set_device(0)
    ids = (torch.arange(k, dtype=torch.int32) + (1 << 24)).view(1, 1, k)
    ids[..., :5] = torch.tensor(
        [(1 << 24) - 1, 1 << 24, (1 << 24) + 1, (1 << 30) + 1, torch.iinfo(torch.int32).max],
        dtype=torch.int32,
    )
    ids = ids.flip(-1)
    scores = torch.ones(ids.shape, dtype=dtype)
    # Equal scores make adjacent IDs beyond FP32's exact range decide order.
    expected_ids = ids.sort(stable=True).values[:, 0]
    expected_bits = scores[:, 0].float().contiguous().view(torch.int32)
    expected = torch.stack((expected_ids, expected_bits), -1)
    actual = pack_local_candidates(ids.npu(), scores.npu(), 1, 0, 1, sort_candidates=True)
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("k", [1, 7, 31, 512, 513, 1536, 2051, 8193])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sorted_pack_partial_tiles_and_multiple_runs(k, dtype):
    torch.npu.set_device(0)
    generator = torch.Generator().manual_seed(4097)
    ids = torch.randint(0, 1 << 20, (3, 1, k), dtype=torch.int32, generator=generator)
    scores = torch.randn(ids.shape, generator=generator).to(dtype)
    # Duplicate pairs across run boundaries must retain their score payload.
    ids[..., ::3] = 17
    scores[..., ::3] = 0.0
    scores[..., ::6] = -0.0
    by_id = ids.argsort(stable=True)
    order = by_id.gather(-1, scores.gather(-1, by_id).argsort(descending=True, stable=True))
    mapped = local_to_global(ids, 3, 1, 7).gather(-1, order)
    bits = scores.float().gather(-1, order).contiguous().view(torch.int32)
    expected = torch.stack((mapped, bits), -1)[:, 0]
    device_ids = torch.stack((ids, ids), -1).npu()[..., 1]
    device_scores = torch.stack((scores, scores), -1).npu()[..., 0]
    actual = pack_local_candidates(device_ids, device_scores, 3, 1, 7, sort_candidates=True)
    assert torch.equal(actual.cpu(), expected)
    assert torch.equal(device_ids.cpu(), ids)
    assert torch.equal(device_scores.cpu().float().view(torch.int32), scores.float().view(torch.int32))
