# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hyper-connection operations used by the GLM-5.3-Flash decoder layers.

Upstream keeps the width helpers next to the MHC ops in ``vllm.model_executor.layers.mhc``.
They are plain shape ops with no backend-specific behavior, so vLLM Ascend
carries its own copy while the GLM-5.3-Flash architecture lives downstream.
"""

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.models.deepseek_v41.mega_mhc import mega_mhc_into
from vllm_ascend.ops.triton.mhc_pre_apply_norm import mhc_pre_apply_norm
from vllm_ascend.third_party.deepgemm import supports_deepgemm_mega_mhc


def can_use_deepgemm_mhc(streams: int, hidden: int, iterations: int, dtype: torch.dtype) -> bool:
    return (
        streams == 4
        and hidden == 4096
        and iterations >= 1
        and dtype == torch.bfloat16
        and HAS_TRITON
        and supports_deepgemm_mega_mhc()
    )


@torch.library.custom_op("vllm_ascend::glm5next_deepgemm_mhc", mutates_args=())
def deepgemm_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    weight: torch.Tensor,
    rms_eps: float,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # TODO: Remove the extra PreApply when DeepGEMM supports unshifted mHC.
    # Only the discarded hidden output depends on shifted_prev_mix. Reuse
    # post as its read-only placeholder and overwrite that output in place.
    post_2d = post.squeeze(-1).contiguous()
    state, hidden, next_post, next_comb, pre = mega_mhc_into(
        x, residual, post_2d, post_2d, comb, projection, scale, base, weight, rms_eps, hc_eps, iterations
    )
    mhc_pre_apply_norm(state, pre, weight, norm_eps, hidden)
    return state, next_post.unsqueeze(-1), next_comb, hidden


@deepgemm_mhc.register_fake
def _fake_deepgemm_mhc(x, residual, post, comb, projection, scale, base, weight, rms_eps, norm_eps, hc_eps, iterations):
    return tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in (residual, post, comb, x))


def hc_expand(x: torch.Tensor, n: int) -> torch.Tensor:
    """[s, hidden_size] -> [s, n * hidden_size] by replication."""
    return x.unsqueeze(1).expand(-1, n, -1).contiguous()


def hc_contract(x: torch.Tensor, n: int) -> torch.Tensor:
    """[s, n * hidden_size] -> [s, hidden_size] by averaging."""
    return x.mean(dim=1)
