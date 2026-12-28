# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek-V4 grouped output projection with an NPU module boundary."""

import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.linear import AscendColumnParallelLinear
from vllm_ascend.utils import is_internal_npu_format

# Larger single-group batches favor the grouped transpose matmul.
WO_A_SMALL_M_LIMIT = 128


def grouped_wo_a_projection(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
    n_local_groups: int,
    support_fp8_attention: bool,
) -> torch.Tensor:
    """Apply the grouped output projection and keep the token/group layout."""
    if support_fp8_attention and weight_scale is not None:
        quantized, act_scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        return torch_npu.npu_transpose_quant_batchmatmul(
            quantized,
            weight,
            dtype=torch.bfloat16,
            bias=None,
            group_sizes=(0, 0, 32),
            x1_scale=act_scale.view(torch.float8_e8m0fnu),
            x2_scale=weight_scale.view(torch.float8_e8m0fnu),
            perm_x1=(1, 0, 2),
            perm_x2=(0, 1, 2),
            perm_y=(1, 0, 2),
        )
    if n_local_groups == 1 and weight_scale is None and weight.ndim == 2:
        # Single-group BF16 weights packed as 2D FRACTAL_NZ run through plain
        # matmul and avoid the 3D TransposeBatchMatMulWeightNz fixed overhead.
        return torch.matmul(x.squeeze(1), weight).unsqueeze(1)
    if (
        n_local_groups == 1
        and x.shape[0] <= WO_A_SMALL_M_LIMIT
        and weight_scale is None
        and not is_internal_npu_format(weight)
    ):
        # The plain matmul avoids the transpose kernel's fixed cost at decode
        # sizes. Removing the single group dimension is safe for ND weights.
        return torch.matmul(x.squeeze(1), weight.squeeze(0)).unsqueeze(1)
    return torch_npu.npu_transpose_batchmatmul(
        x,
        weight,
        bias=None,
        scale=None,
        perm_x1=(1, 0, 2),
        perm_x2=(0, 1, 2),
        perm_y=(1, 0, 2),
        batch_split_factor=1,
    )


class AscendDeepseekV4GroupedWoA(AscendColumnParallelLinear):
    """Project already inverse-rotated attention groups independently.

    The parameter keeps the Ascend BMM layout ``[group, input, output]``.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.support_fp8_attention = get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)

    def grouped_forward(self, x: torch.Tensor) -> torch.Tensor:
        return grouped_wo_a_projection(
            x,
            self.weight,
            getattr(self, "weight_scale", None),
            self.n_local_groups,
            self.support_fp8_attention,
        )
