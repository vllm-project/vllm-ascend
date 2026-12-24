# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

from vllm_ascend.ops.triton.mamba.gdn_tree_qkv import prepare_tree_qkv


@pytest.mark.parametrize(
    ("tokens", "dk", "dv"), [(0, 64, 32), (1, 64, 32), (16, 128, 128), (17, 64, 32), (33, 64, 32), (33, 128, 128)]
)
def test_prepare_tree_qkv_matches_fla_with_strided_rows(tokens, dk, dv):
    nk, nv = 2, 4
    width = 2 * nk * dk + nv * dv
    generator = torch.Generator().manual_seed(23324)
    host = torch.randn(tokens, width + 8, generator=generator).bfloat16()
    if tokens:
        host[0, :dk] = 0
        host[0, nk * dk : nk * dk + dk] = 2**-16
    mixed = host.npu()[:, :width]
    q, k, v = prepare_tree_qkv(mixed, nk, nv, dk, dv)
    assert q.shape == k.shape == (1, tokens, nk, dk)
    assert v.shape == (1, tokens, nv, dv)
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    if not tokens:
        return
    q_src, k_src, _ = mixed.split([nk * dk, nk * dk, nv * dv], dim=-1)
    for actual, src in ((q, q_src), (k, k_src)):
        expected = l2norm_fwd(src.contiguous().view_as(actual))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # Also check against an independent host reduction, including zero
    # and near-zero heads where the epsilon changes the result.
    host_q, host_k, host_v = host[:, :width].split([nk * dk, nk * dk, nv * dv], dim=-1)
    for actual, src in ((q, host_q), (k, host_k)):
        vectors = src.reshape(actual.shape).float()
        reference = vectors * torch.rsqrt(vectors.square().sum(-1, keepdim=True) + 1e-6)
        # Allow one BF16 spacing for the independent FP32 comparison.
        torch.testing.assert_close(actual.cpu().float(), reference, rtol=torch.finfo(actual.dtype).eps, atol=1e-6)
    torch.testing.assert_close(v.cpu(), host_v.reshape(v.shape), atol=0, rtol=0)
