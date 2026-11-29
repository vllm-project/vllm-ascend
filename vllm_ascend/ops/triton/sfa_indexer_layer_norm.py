# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu
from torch import nn
from torch.nn.modules import module as nn_module
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.layernorm import LayerNorm
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND

_INDEXER_WIDTH = 128
_MAX_DECODE_ROWS = 32
_INDEXER_EPS = 1e-6
_ROWS_PER_PROGRAM = 2

if HAS_TRITON:

    @triton.jit(do_not_specialize=["num_rows", "row_stride"])
    def _strided_indexer_layer_norm(
        input_ptr,
        weight_ptr,
        bias_ptr,
        output_ptr,
        num_rows,
        row_stride,
        WIDTH: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        EPS: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        cols = tl.arange(0, WIDTH)
        live = rows[:, None] < num_rows
        offsets = rows[:, None].to(tl.int64) * row_stride + cols[None, :]
        x = tl.load(input_ptr + offsets, mask=live, other=0).to(tl.float32)
        # Retain the two-dimensional, two-pass reduction, including for a single live row.
        centered = x - (tl.sum(x, axis=1) / WIDTH)[:, None]
        variance = tl.sum(centered * centered, axis=1) / WIDTH
        normalized = centered * (1.0 / tl.sqrt(variance + EPS))[:, None]
        y = normalized * tl.load(weight_ptr + cols)[None, :] + tl.load(bias_ptr + cols)[None, :]
        tl.store(output_ptr + rows[:, None] * WIDTH + cols[None, :], y, mask=live)


def _capturing_target_decode() -> bool:
    if not is_forward_context_available():
        return False
    ctx = get_forward_context()
    extra = ctx.additional_kwargs
    # V2 can report NONE inside an outer FULL graph capture.
    return (
        ctx.cudagraph_runtime_mode in (CUDAGraphMode.FULL, CUDAGraphMode.NONE)
        and (extra.get("capturing", False) or getattr(ctx, "capturing", False))
        and not (extra.get("is_draft_model", False) or getattr(ctx, "is_draft_model", False))
    )


def strided_indexer_layer_norm(x: torch.Tensor, norm: nn.Module) -> torch.Tensor:
    """Normalize the strided K slice during target decode capture, preserving the module fallback."""
    if not HAS_TRITON or not _capturing_target_decode() or type(norm) is not LayerNorm:
        return norm(x)

    weight, bias = norm.weight, norm.bias
    if (
        x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or not 0 < x.shape[0] <= _MAX_DECODE_ROWS
        or x.shape[1] != _INDEXER_WIDTH
        or x.stride(1) != 1
        or x.stride(0) < _INDEXER_WIDTH
        or norm.normalized_shape != (_INDEXER_WIDTH,)
        or norm.eps != _INDEXER_EPS
        or weight is None
        or bias is None
        or weight.shape != bias.shape
        or weight.shape != (_INDEXER_WIDTH,)
        or weight.dtype != torch.float32
        or bias.dtype != torch.float32
        or weight.device != x.device
        or bias.device != x.device
        or not weight.is_contiguous()
        or not bias.is_contiguous()
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("npu")
        or getattr(norm._forward_method, "__func__", None) not in (LayerNorm.forward_native, LayerNorm.forward_oot)
        or "forward" in norm.__dict__
        or "forward_native" in norm.__dict__
        or norm._compiled_call_impl is not None
        or norm._forward_pre_hooks
        or norm._forward_hooks
        or nn_module._global_forward_pre_hooks
        or nn_module._global_forward_hooks
        or any(
            tensor.is_neg() or torch_npu.get_npu_format(tensor) != ACL_FORMAT_FRACTAL_ND for tensor in (x, weight, bias)
        )
    ):
        return norm(x)

    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _strided_indexer_layer_norm[(triton.cdiv(x.shape[0], _ROWS_PER_PROGRAM),)](
        x, weight, bias, out, x.shape[0], x.stride(0), _INDEXER_WIDTH, _ROWS_PER_PROGRAM, _INDEXER_EPS
    )
    return out
