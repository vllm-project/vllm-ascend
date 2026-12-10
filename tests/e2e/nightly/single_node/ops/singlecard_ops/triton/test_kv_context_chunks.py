# SPDX-License-Identifier: Apache-2.0
"""Device checks for shared context filtering and sparse output accumulation."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.attention.context_parallel.kv_chunk_utils import AttentionChunkAccumulator  # noqa: E402
from vllm_ascend.ops.triton.sharded_indexer import pack_local_candidates  # noqa: E402
from vllm_ascend.ops.triton.sparse_index_remap import slice_sparse_indices  # noqa: E402


@pytest.mark.parametrize("width", [1, 7, 2048, 4096])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_context_filter_matches_integer_reference(width, dtype):
    values = torch.randint(-1, 4096, (8, 1, width), generator=torch.Generator().manual_seed(width), dtype=dtype)
    values[0, :, ::3] = -1
    indices = values.npu()[::2]
    original = indices.cpu()
    starts = torch.tensor([64, 99999, 0, 512], dtype=torch.int32)
    ends = torch.tensor([2048, 99999, 5000, 513], dtype=torch.int32)
    result, counts = slice_sparse_indices(indices, starts.npu(), ends.npu())
    expected = torch.full_like(original, -1)
    expected_counts = []
    for row in range(4):
        kept = original[row][(original[row] >= starts[row]) & (original[row] < ends[row])]
        expected[row, 0, : kept.numel()] = kept - starts[row]
        expected_counts.append(kept.numel())
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
    assert counts.cpu().tolist() == expected_counts
    torch.testing.assert_close(indices.cpu(), original, atol=0, rtol=0)


@torch.inference_mode()
def test_context_accumulator_preserves_empty_and_late_mass():
    generator = torch.Generator().manual_seed(91)
    values = torch.randn(5, 4, 3, 256, generator=generator).bfloat16()
    scores = torch.randn(5, 4, 3, 1, generator=generator) + 1000
    scores[:, 0] = -torch.inf
    scores[:2, 1] = -torch.inf
    scores[1:4, 2] = -torch.inf
    values.masked_fill_(~torch.isfinite(scores), 0)
    accumulator = AttentionChunkAccumulator(values[0].npu())
    for value, score in zip(values, scores):
        result = accumulator.add(value.npu(), score.npu())
    weights = scores.double().softmax(0).nan_to_num(0)
    expected = (values.double() * weights).sum(0)
    torch.testing.assert_close(result.cpu().double(), expected, atol=2e-5, rtol=1e-4)


@torch.inference_mode()
def test_context_accumulator_updates_overlapping_query_ranges():
    query = torch.empty(7, 3, 64, device="npu", dtype=torch.bfloat16)
    accumulator = AttentionChunkAccumulator(query)
    values = torch.randn(3, *query.shape, device="npu", dtype=query.dtype)
    scores = torch.randn(3, 7, 3, 1, device="npu") + 1000
    ranges = [(0, 3), (2, 6), (5, 7)]
    for i, (begin, end) in enumerate(ranges):
        accumulator.add(values[i, begin:end], scores[i, begin:end], begin)
        scores[i, :begin] = -torch.inf
        scores[i, end:] = -torch.inf
    expected = (values.cpu().double() * scores.cpu().double().softmax(0)).sum(0)
    torch.testing.assert_close(accumulator.output.cpu().double(), expected, atol=2e-5, rtol=1e-4)


@torch.inference_mode()
@pytest.mark.parametrize("width", [7, 4096])
def test_chunk_candidates_reuse_exact_sort_with_global_ids(width):
    ids = torch.tensor([2**24 + 1, 2**24, 2**30 + 7, 2**31 - 1, 3, -1, 0], dtype=torch.int32)
    scores = torch.tensor([1, 1, 3, 3, -1, -torch.inf, 0], dtype=torch.float32)
    ids = ids[torch.arange(width) % ids.numel()]
    scores = scores[torch.arange(width) % scores.numel()]
    packed = pack_local_candidates(
        ids.view(1, 1, -1).npu(), scores.view(1, 1, -1).npu(), 1, 0, 1, sort_candidates=True
    ).cpu()[0]
    expected = sorted(range(ids.numel()), key=lambda i: (-scores[i].item(), ids[i].item()))
    torch.testing.assert_close(packed[:, 0], ids[expected], atol=0, rtol=0)
    torch.testing.assert_close(packed[:, 1].view(torch.float32), scores[expected], atol=0, rtol=0)
