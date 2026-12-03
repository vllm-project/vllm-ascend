# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture-safe counts for complete, ordered EP-local GS32 expert banks."""

import torch

from vllm_ascend.ops.fused_moe.vq2a8_gs32_activation import _require_npu_tensor

MAX_ROUTE_EXPERTS = 256
NATIVE_ALIGNMENT = 32


def prepare_identity_metadata(
    hidden, group_list, group_type, *, allow_padding=False, allow_quantized=False, enable_quantization_checks
):
    """Validate dynamic counts after the FFN owner checks the complete bank once.

    Return safe logical counts, independent launch counts, int32 validity and
    int64 [live_rows, valid]. Launch counts assign all physical padding to the
    last expert so their sum equals the input capacity. Invalid metadata
    produces zero logical counts/live rows and an invalid status, but still
    safe full-capacity launch counts. Input preparation must initialize every
    excluded row to zero data and neutral scales before native execution.
    All outputs belong to this forward; dispatcher metadata is never mutated.
    """
    for name, tensor in (("hidden", hidden), ("group_list", group_list)):
        _require_npu_tensor(tensor, name)
        if tensor.device != hidden.device:
            raise ValueError("GS32 device routes require all tensors on the same NPU.")
    if (
        hidden.dtype not in ((torch.bfloat16, torch.float8_e4m3fn) if allow_quantized else (torch.bfloat16,))
        or hidden.ndim != 2
        or hidden.shape[1] < NATIVE_ALIGNMENT
        or hidden.shape[1] % NATIVE_ALIGNMENT
    ):
        raise ValueError("GS32 device routes require BF16/E4M3 [R,K], R>=0 and positive K divisible by 32.")
    if type(group_type) is not int or group_type not in (0, 1):
        raise ValueError("GS32 device routes group_type must be 0 (prefix) or 1 (counts).")
    if type(allow_padding) is not bool:
        raise ValueError("GS32 device routes allow_padding must be a bool.")
    if (
        group_list.dtype not in (torch.int32, torch.int64)
        or group_list.ndim != 1
        or not 1 <= group_list.numel() <= MAX_ROUTE_EXPERTS
    ):
        raise ValueError("GS32 device routes require int32/int64 group_list[L], 1<=L<=256.")
    from vllm_ascend.ops.triton.activation.vq2a8_gs32_routes import prepare_identity_metadata as launch

    with torch.npu.device(hidden.device):
        return launch(
            hidden,
            group_list,
            group_type,
            allow_padding=allow_padding,
            enable_quantization_checks=enable_quantization_checks,
        )
