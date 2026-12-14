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
        pack_local_candidates(indices, scores, 8, 7, 768, sort_candidates=True, fuse_sort=True)


@pytest.mark.parametrize("rows", [48, 127, 144, 152, 161])
@pytest.mark.parametrize("column_stride", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("id_case", ["zero", "digit_max", "digit_boundary", "id_max_minus_one", "id_max"])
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
    actual = pack_local_candidates(
        device_ids, device_scores, world, rank, interleave, sort_candidates=True, fuse_sort=True
    )
    assert torch.equal(actual.cpu(), expected[:, 0])


@pytest.mark.parametrize("limit", [1 << 14, (1 << 14) + 1, None])
def test_bf16_pack_matches_general_sort_at_id_limit(limit):
    """Compare both packed words against the existing two-sort path."""
    torch.npu.set_device(0)
    shape = (8, 1, 2048)
    ids = torch.arange(2047, -1, -1, dtype=torch.int32).repeat(8, 1, 1)
    ids[..., :3] = torch.tensor([8191, 8192, 16383 if limit == 1 << 14 else 16384])
    ids = ids.npu()

    def check(scores, visible=None):
        args = (ids, scores.npu(), 16, 15, 768)
        expected = pack_local_candidates(*args, sort_candidates=True, visible_lengths=visible)
        actual = pack_local_candidates(
            *args, sort_candidates=True, fuse_sort=True, max_local_tokens=limit, visible_lengths=visible
        )
        assert torch.equal(actual.cpu(), expected.cpu())

    zeros = torch.zeros(shape, dtype=torch.bfloat16)
    zeros[..., ::2] = -0.0
    check(zeros, torch.tensor([1, 0, 1, 0, 0, 1, 1, 1], dtype=torch.int32, device="npu"))
    if limit == 1 << 14:
        # All BF16 payloads, including subnormals, infinities and NaNs.
        for scores in torch.arange(1 << 16, dtype=torch.int32).short().view(torch.bfloat16).view(-1, *shape):
            check(scores)
