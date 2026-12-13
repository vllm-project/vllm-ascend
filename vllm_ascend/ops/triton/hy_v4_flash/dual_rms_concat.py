# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly dual rms concat."""

import torch

from vllm_ascend.ops.triton.linearnorm.fused_eh_norm import fused_eh_norm


def dual_rms_concat(a: torch.Tensor, b: torch.Tensor, norm_a, norm_b) -> torch.Tensor:
    """Normalize strided [T, H] inputs and return a fresh [T, 2H] tensor.

    Each norm supplies a contiguous weight [H] and variance_epsilon. Both
    halves are stored in a.dtype, without mutating inputs or norm weights.
    """
    return fused_eh_norm(
        None,
        a,
        b,
        norm_a.weight,
        norm_b.weight,
        norm_a.variance_epsilon,
        hidden_eps=norm_b.variance_epsilon,
        enable_fp_fusion=False,
    )
