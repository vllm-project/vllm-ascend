# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.utils import enable_custom_op


@pytest.mark.parametrize("tokens", [64, 65])
def test_chunk_fwd_o_v64_matches_padded_output(tokens):
    assert enable_custom_op()
    torch.manual_seed(42)
    shape = (1, 6, tokens)
    q = torch.randn(*shape, 128, device="npu", dtype=torch.bfloat16) * 0.04
    k = torch.randn_like(q) * 0.04
    v = torch.randn(*shape, 64, device="npu", dtype=torch.bfloat16) * 0.04
    chunks = (tokens + 63) // 64
    h = torch.randn(1, 6, chunks, 128, 64, device="npu", dtype=torch.bfloat16) * 0.04
    g = -torch.rand(*shape, device="npu") * 0.01
    indices = tuple(x for i in range(chunks) for x in (0, i))

    def run(values, states):
        return torch.ops._C_ascend.chunk_fwd_o_vllm(
            q,
            k,
            values,
            states,
            128**-0.5,
            g=g,
            g_gamma=None,
            cu_seqlens=(0, tokens),
            chunk_indices=indices,
            chunk_size=64,
            transpose_state_layout=False,
        )

    expected = run(F.pad(v, (0, 64)), F.pad(h, (0, 64)))[..., :64]
    assert expected.count_nonzero() > 0
    torch.testing.assert_close(run(v, h), expected, rtol=0, atol=0)
