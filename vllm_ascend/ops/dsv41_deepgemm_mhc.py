# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepGEMM MegaMHC for the DeepSeek V4.1 shifted-mix contract."""

import torch

from vllm_ascend.ops.deepgemm import load_deepgemm


@torch.library.custom_op("vllm_ascend::dsv41_deepgemm_mhc", mutates_args=())
def mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    new_residual, y, new_post, new_comb, new_pre = _new_outputs(x, residual, pre, post, comb)
    load_deepgemm().mega_mhc(
        x.contiguous(),
        residual.contiguous(),
        pre.contiguous().unsqueeze(-1),
        post.contiguous().unsqueeze(-1),
        comb.contiguous(),
        projection,
        scale,
        base,
        residual.shape[-2],
        norm_eps,
        hc_eps,
        2.0,
        hc_eps,
        iterations,
        gamma,
        norm_eps,
        1.0,
        new_residual,
        new_pre.unsqueeze(-1),
        new_post.unsqueeze(-1),
        new_comb,
        y_bf16=y,
    )
    return new_residual, y, new_post, new_comb, new_pre


@mega_mhc.register_fake
def _fake_mega_mhc(x, residual, pre, post, comb, projection, scale, base, gamma, norm_eps, hc_eps, iterations):
    return _new_outputs(x, residual, pre, post, comb)


def _new_outputs(x, residual, pre, post, comb):
    return tuple(
        torch.empty_like(value, memory_format=torch.contiguous_format) for value in (residual, x, post, comb, pre)
    )
