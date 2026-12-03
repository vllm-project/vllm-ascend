# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.gbsa import generic_block_sparse_attention


@pytest.mark.parametrize("tokens", [1, 32, 128])
def test_qsa_gbsa_writes_caller_output(monkeypatch, tokens):
    q = torch.randn(tokens, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(2, 128, 1, 128, dtype=q.dtype)
    out = torch.empty_like(q)
    indices = torch.zeros(1, tokens, 1, dtype=torch.int32)
    counts = torch.ones(1, tokens, dtype=torch.int32)
    metadata = torch.zeros(1024, dtype=torch.int32)

    def write(*args):
        assert args[11] is out
        out.fill_(3)

    kernel = Mock(side_effect=write)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_qsa_gbsa_out", kernel, raising=False)
    result, lse = generic_block_sparse_attention(
        q,
        k,
        k,
        indices,
        counts,
        [1, 4],
        metadata=metadata,
        softmax_precision=0,
        out=out,
    )
    assert result is out
    assert lse.numel() == 0
    torch.testing.assert_close(result, torch.full_like(result, 3))
    kernel.assert_called_once()


def test_gbsa_rejects_noncontiguous_output():
    q = torch.empty(2, 4, 128, dtype=torch.bfloat16)
    output = torch.empty(2, 4, 256, dtype=q.dtype)[..., ::2]
    with pytest.raises(ValueError, match="contiguous"):
        generic_block_sparse_attention(q, q, q, q, q, [1, 4], metadata=q, out=output)
