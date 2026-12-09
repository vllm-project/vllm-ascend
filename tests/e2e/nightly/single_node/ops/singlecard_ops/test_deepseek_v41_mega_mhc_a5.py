# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.models.deepseek_v41.mega_mhc import mega_mhc
from vllm_ascend.third_party.deepgemm import supports_deepgemm_mega_mhc


def test_bf16_mega_mhc_shifted_mix():
    if not supports_deepgemm_mega_mhc():
        pytest.skip("MegaMHC requires Ascend 950 with 32 Cube cores and the optional DeepGEMM-Ascend package")

    # Distinct post and delayed-pre mixes make interchanged arguments observable.
    generator = torch.Generator().manual_seed(41)
    rows, routes, hidden = 8, 4, 5120
    x = torch.randn(rows, hidden, generator=generator).bfloat16()
    residual = torch.randn(rows, routes, hidden, generator=generator).bfloat16()
    pre = torch.rand(rows, routes, generator=generator)
    post = torch.rand(rows, routes, generator=generator)
    comb = torch.rand(rows, routes, routes, generator=generator).softmax(-1)
    projection = torch.zeros(routes * (routes + 2), routes * hidden)
    scale = torch.ones(3)
    base = torch.linspace(-1, 1, projection.shape[0])
    gamma = torch.linspace(0.5, 1.5, hidden).bfloat16()
    eps, iterations = 1e-6, 20
    inputs = (x, residual, pre, post, comb, projection, scale, base, gamma)
    outputs = mega_mhc(*(value.npu() for value in inputs), eps, eps, iterations)

    state = (x.float().unsqueeze(1) * post.unsqueeze(-1) + comb.transpose(1, 2) @ residual.float()).bfloat16()
    collapsed = (state.float() * pre.unsqueeze(-1)).sum(1).bfloat16().float()
    norm = (collapsed * torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + eps) * gamma).bfloat16()
    # With zero projection, all new coefficients come from the known bias.
    pre_logits, post_logits, comb_logits = base.split((routes, routes, routes**2))
    mixing = comb_logits.reshape(routes, routes).softmax(-1) + eps
    mixing = mixing / (mixing.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        mixing = mixing / (mixing.sum(-1, keepdim=True) + eps)
        mixing = mixing / (mixing.sum(-2, keepdim=True) + eps)
    torch.testing.assert_close(outputs[0].cpu(), state, rtol=0.008, atol=0.016)
    torch.testing.assert_close(outputs[1].cpu(), norm, rtol=0.016, atol=0.032)
    expected_mixes = (2 * post_logits.sigmoid(), mixing, pre_logits.sigmoid() + eps)
    for output, expected in zip(outputs[2:], expected_mixes, strict=True):
        torch.testing.assert_close(output.cpu(), expected.expand_as(output), rtol=1e-4, atol=1e-5)
