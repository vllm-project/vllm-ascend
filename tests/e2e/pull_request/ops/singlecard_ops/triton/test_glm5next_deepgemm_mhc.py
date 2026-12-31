# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch

from vllm_ascend.models.glm5next.ops.mhc_ops import can_use_deepgemm_mhc, deepgemm_mhc
from vllm_ascend.ops.triton.mhc_pre_apply_norm import mhc_pre_apply_norm


def _norm(x, weight, eps):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()).bfloat16()


@pytest.mark.parametrize("rows", [1, 33, 66, 1025])
@torch.inference_mode()
def test_glm5next_deepgemm_mhc(rows):
    if not can_use_deepgemm_mhc(4, 4096, 20, torch.bfloat16):
        pytest.skip("Requires Ascend 950 with DeepGEMM-Ascend and Triton")

    generator = torch.Generator().manual_seed(53)
    state = torch.randn(rows, 4, 4096, generator=generator).bfloat16()
    weight = torch.linspace(0.5, 1.5, 4096).bfloat16()
    pre = torch.rand(rows, 4, generator=generator)
    out = torch.empty(rows, 4096, device="npu", dtype=torch.bfloat16)
    rms_eps, norm_eps, hc_eps = 1e-6, 1e-5, 1e-6
    mhc_pre_apply_norm(state.npu(), pre.npu(), weight.npu(), norm_eps, out)
    collapsed = (state.float() * pre.unsqueeze(-1)).sum(1).bfloat16()
    torch.testing.assert_close(out.cpu(), _norm(collapsed, weight, norm_eps), atol=0.016, rtol=0.008)

    # Nonzero projection and distinct incoming post ensure a shifted pre is observable.
    inputs = (
        torch.randn(rows, 4096, generator=generator).bfloat16(),
        state,
        torch.rand(rows, 4, 1, generator=generator),
        torch.rand(rows, 4, 4, generator=generator).softmax(-1),
        torch.randn(24, 4 * 4096, generator=generator) * 0.005,
        torch.tensor([0.5, 0.6, 0.7]),
        torch.linspace(-1, 1, 24),
        weight,
    )
    args = (*(t.npu() for t in inputs), rms_eps, norm_eps, hc_eps, 20)
    actual = deepgemm_mhc(*args)
    if rows == 66:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = deepgemm_mhc(*args)
        # Exercise both the coefficient producer and the norm consumer on replay.
        inputs[6].neg_()
        inputs[7].mul_(0.5)
        args[6].copy_(inputs[6])
        args[7].copy_(inputs[7])
        graph.replay()

    expected_state = mhc_post_torch(*inputs[:4])
    post, comb, y = mhc_pre_torch(expected_state, *inputs[4:7], rms_eps, hc_eps, hc_eps, 2.0, 20)
    torch.testing.assert_close(actual[0].cpu(), expected_state, atol=0.016, rtol=0.008)
    torch.testing.assert_close(actual[1].cpu(), post, atol=0.002, rtol=0.002)
    torch.testing.assert_close(actual[2].cpu(), comb, atol=0.002, rtol=0.002)
    torch.testing.assert_close(actual[3].cpu(), _norm(y, weight, norm_eps), atol=0.032, rtol=0.016)
