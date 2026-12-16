# SPDX-License-Identifier: Apache-2.0
"""Compare fixed-width GBSA decode metadata against the adapter's PyTorch path."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.qwen4_exp.gbsa_decode import prepare_decode_counts
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO


@pytest.mark.parametrize("rows,heads", [(1, 1), (13, 2), (128, 4), (2048, 8)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_decode_counts(rows, heads, dtype):
    indices = torch.tensor([-1, 0, 1, 1, 1, 2, 2, -1], dtype=dtype).repeat((rows + 7) // 8)[:rows]
    positions = torch.tensor([-1, 4, 2, 3, 4, 131071, 7, 15], dtype=torch.int64).repeat((rows + 7) // 8)[:rows]
    lengths = torch.tensor([0, 4, 131072, 9], dtype=dtype)
    counts, mask = prepare_decode_counts(indices.npu(), positions.npu(), lengths.npu(), heads, 16)
    selected = lengths[indices.long()]
    visible = torch.minimum((positions + 1).clamp_min(0), selected).int()
    expected = (visible // GBSA_COMPRESS_RATIO).clamp_max(16)
    torch.testing.assert_close(counts.cpu(), expected.expand(heads, -1))
    torch.testing.assert_close(mask.cpu(), ((positions >= 0) & (selected > 0)).view(-1, 1, 1))


def test_decode_counts_fallback():
    rows = torch.zeros(2049, device="npu", dtype=torch.int32)
    for x in (rows[:0], rows, rows[::2], rows[:1].float()):
        assert prepare_decode_counts(x, x, rows, 1, 16) is None
    assert prepare_decode_counts(rows[:1], rows[:1], rows, 9, 16) is None
