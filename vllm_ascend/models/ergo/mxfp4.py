# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu

from vllm_ascend.ops.fused_moe.moe_utils import maybe_normalize_mxfp_scale_layout
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


def pack_weight(weight: torch.Tensor) -> torch.Tensor:
    packed = torch_npu.npu_format_cast(
        weight.contiguous(),
        ACL_FORMAT_FRACTAL_NZ,
        customize_dtype=torch.float8_e4m3fn,
        input_dtype=torch_npu.float4_e2m1fn_x2,
    )
    return packed.transpose(1, 2)


def pack_scale(scale: torch.Tensor) -> torch.Tensor:
    return scale.unflatten(-1, (-1, 2)).transpose(1, 2)


def expert_linear(
    activations: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, expert_counts: torch.Tensor
) -> torch.Tensor:
    values, scale = torch_npu.npu_dynamic_mx_quant(activations, dst_type=torch.float8_e4m3fn)
    return torch_npu.npu_grouped_matmul(
        x=[values],
        weight=[weight],
        antiquant_scale=[weight_scale],
        per_token_scale=[maybe_normalize_mxfp_scale_layout(scale)],
        split_item=2,
        group_type=0,
        group_list=expert_counts,
        group_list_type=1,
        output_dtype=torch.bfloat16,
        x_dtype=torch.float8_e4m3fn,
        weight_dtype=torch_npu.float4_e2m1fn_x2,
        per_token_scale_dtype=torch.float8_e8m0fnu,
    )[0]
