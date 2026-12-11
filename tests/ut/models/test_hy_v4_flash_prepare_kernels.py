# SPDX-License-Identifier: Apache-2.0
"""CPU interpreter checks; TRITON_INTERPRET=1, no NPU or model workload."""

import os

import pytest
import torch

from vllm_ascend.ops.triton.hy_v4_flash import attention_ops as attention_ops
from vllm_ascend.ops.triton.hy_v4_flash import cache as cache_ops
from vllm_ascend.ops.triton.hy_v4_flash.cache import PackedC8KV

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires CPU Triton interpreter")


@pytest.mark.parametrize("candidates", [1, 7, 128, 2048, 2054])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_compact_integer_indices_matches_stable_partition(candidates, dtype):
    rng = torch.Generator().manual_seed(1024)
    values = torch.randint(-2, 97, (7, candidates), generator=rng, dtype=dtype)
    values[0].fill_(-1)
    values[1].fill_(17)
    values[2, ::2] = -1
    values[3, candidates // 2 :] = -1
    values[4, : candidates // 2] = -1
    # Exercise a non-contiguous row stride, plus repeated values and holes.
    storage = torch.full((7, candidates + 3), -33, dtype=dtype)
    storage[:, :candidates].copy_(values)
    actual = torch.empty_like(values)
    mask = torch.empty_like(values, dtype=torch.bool)
    cache_ops._compact_c8_positions_and_mask[(values.size(0),)](
        storage, actual, mask, candidates, storage.stride(0), 1 << (candidates - 1).bit_length()
    )
    expected = torch.full_like(values, -1)
    for i, row in enumerate(values):
        valid = row[row >= 0]
        expected[i, : valid.numel()] = valid
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(mask, expected < 0)


@pytest.mark.parametrize("prepacked", [False, True])
def test_native_context_respects_packed_reader_mask(prepacked):
    selected = torch.tensor([[1, -1, 2], [-1, -1, -1]])
    torch.manual_seed(1024)
    kv = torch.randn(2, 3, 576, dtype=torch.float32)
    query = torch.randn(2, 2, 576, dtype=torch.bfloat16)
    sink = torch.zeros(2)
    nope, rope = kv[..., :512].unsqueeze(2), kv[..., 512:].unsqueeze(2)
    if prepacked:
        nope, rope = cache_ops.compact_kv_rows(selected, nope, rope)
        mask = torch.tensor([[False, False, True], [True, True, True]])[:, None, None]
        rows = PackedC8KV(torch.cat((nope, rope), -1).squeeze(2), mask)
    else:
        rows = (nope, rope, selected.lt(0)[:, None, None])
    actual = attention_ops.mla_context(
        query,
        selected,
        rows,
        sink,
        0.04,
    )
    expected = attention_ops.mla_context(
        query,
        selected,
        kv,
        sink,
        0.04,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
