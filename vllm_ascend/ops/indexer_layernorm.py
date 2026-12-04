# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu
from torch import nn
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.layernorm import LayerNorm

from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu

# Restrict the first integration to wide prefill batches of the 128-wide SFA key.
# The existing kernel processes 64 rows/program; smaller decode batches use CANN.
MIN_STRIDED_KEY_NORM_ROWS = 128
INDEXER_KEY_WIDTH = 128
INDEXER_PROJECTION_WIDTH = 160


def normalize_indexer_key(x: torch.Tensor, norm: nn.Module) -> torch.Tensor:
    """Normalize an A5 packed SFA key without materializing its row gaps.

    The caller checks the hardware capability. Only BF16 [T, 128] views with
    row pitch 160 and FP32 affine parameters use the existing Triton wrapper.
    Inputs and the adjacent projection columns are never modified. Unsupported
    modules, hooks, training, autocast, and layouts retain the module call.
    """
    if (
        type(norm) is not maybe_get_oot_by_class(LayerNorm)
        or norm._forward_hooks
        or norm._forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or "forward" in norm.__dict__
        or torch.is_grad_enabled()
        or x.device.type != "npu"
        or torch.is_autocast_enabled("npu")
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[0] < MIN_STRIDED_KEY_NORM_ROWS
        or x.shape[1] != INDEXER_KEY_WIDTH
        or x.stride() != (INDEXER_PROJECTION_WIDTH, 1)
        or tuple(norm.normalized_shape) != (INDEXER_KEY_WIDTH,)
        or norm.eps != 1e-6
    ):
        return norm(x)
    # Respect a replaced CustomOp dispatch method. The registered OOT class is
    # trusted just like the upstream class (including its mixed-dtype variant).
    forward = getattr(norm._forward_method, "__func__", None)
    if forward not in (type(norm).forward_native, type(norm).forward_oot):
        return norm(x)
    weight, bias = norm.weight, norm.bias
    if weight is None:
        return norm(x)
    for parameter in (weight, bias):
        if parameter is not None and (
            parameter.dtype != torch.float32
            or parameter.device != x.device
            or parameter.shape != (INDEXER_KEY_WIDTH,)
            or not parameter.is_contiguous()
            or torch_npu.get_npu_format(parameter) != 2
        ):
            return norm(x)
    if torch_npu.get_npu_format(x) != 2:
        return norm(x)
    output, _, _ = layer_norm_fwd_npu(x, weight, bias, norm.eps)
    return output
