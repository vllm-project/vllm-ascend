# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch


def apply_attention_sink(
    output: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    sink: torch.Tensor,
) -> torch.Tensor:
    """Apply HY4's zero-value learned sink using Ascend SFA max/sum statistics.

    The image's LSE correction is retained, with the grouped [KV heads,
    tokens, query groups] layout used by DeviceOperator's floating-KV path.
    Keep the subtraction in FP32 and zero fully masked rows, including NaNs
    in unwritten output/max entries. Correction precedes V up-projection.
    """
    if output.ndim != 3 or softmax_max.ndim != 3 or softmax_sum.shape != softmax_max.shape:
        raise ValueError("Attention sink expects TND output and matching grouped SFA max/sum")
    num_tokens, num_heads = output.shape[:2]
    kv_heads, tokens, groups = softmax_max.shape
    if tokens != num_tokens or kv_heads * groups != num_heads or sink.shape != (num_heads,):
        raise ValueError("Attention sink statistics must match the local attention heads and tokens")
    maximum = softmax_max.float().permute(1, 0, 2).reshape(num_tokens, num_heads)
    denominator = softmax_sum.float().permute(1, 0, 2).reshape(num_tokens, num_heads)
    lse = torch.where(denominator > 0, maximum + denominator.log(), -torch.inf)
    factor = torch.sigmoid(lse - sink.float())
    corrected = output.float() * factor.unsqueeze(-1)
    return torch.where((denominator > 0).unsqueeze(-1), corrected, 0).to(output.dtype)
