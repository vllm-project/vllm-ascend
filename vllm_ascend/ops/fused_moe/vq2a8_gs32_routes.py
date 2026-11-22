# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture-safe identity routing metadata for the resident GS32 FFN."""

import torch

from vllm_ascend.ops.fused_moe.vq2a8_gs32_activation import _require_npu_tensor

MAX_ROUTE_EXPERTS = 256
NATIVE_ALIGNMENT = 32


def prepare_identity_route_metadata(
    hidden, group_list, group_type, expert_ids, logical_slots, *, allow_padding=False, retained=None
):
    from vllm_ascend.ops.triton.activation.vq2a8_gs32_routes import prepare_identity_metadata as launch

    return launch(hidden, group_list, group_type, expert_ids, logical_slots, allow_padding=allow_padding)


def prepare_identity_metadata(
    hidden,
    group_list,
    group_type,
    expert_ids,
    logical_slots,
    *,
    allow_padding=False,
    retained=None,
    allow_quantized=False,
):
    """Validate resident counts without constructing row permutations.

    Resident expert IDs must be strictly increasing. Missing logical experts
    must have zero counts, so every valid live row already has resident order.
    Return safe int64 counts, int32 validity and an int64 [live_rows, valid]
    summary. Invalid metadata produces zero counts and zero live rows.
    Padding is the trailing capacity after live_rows and must not be read by
    activation preparation. All returned tensors belong to this forward;
    there are no additional internal scratch tensors to retain for capture.
    """
    _validate_routes(hidden, group_list, group_type, expert_ids, logical_slots, allow_padding, False, allow_quantized)
    with torch.npu.device(hidden.device):
        return prepare_identity_route_metadata(
            hidden,
            group_list,
            group_type,
            expert_ids,
            logical_slots,
            allow_padding=allow_padding,
            retained=retained,
        )


def _validate_routes(
    hidden, group_list, group_type, expert_ids, logical_slots, allow_padding, subset, allow_quantized=False
):
    for name, tensor in (
        ("hidden", hidden),
        ("group_list", group_list),
        ("expert_ids", expert_ids),
        ("logical_slots", logical_slots),
    ):
        _require_npu_tensor(tensor, name)
        if tensor.device != hidden.device:
            raise ValueError("GS32 device routes require all tensors on the same NPU.")
    if (
        hidden.dtype not in ((torch.bfloat16, torch.float8_e4m3fn) if allow_quantized else (torch.bfloat16,))
        or hidden.ndim != 2
        or hidden.shape[0] < 0
        or hidden.shape[1] < NATIVE_ALIGNMENT
        or hidden.shape[1] % NATIVE_ALIGNMENT
    ):
        raise ValueError("GS32 device routes require BF16 [R,K], R>=0 and positive K divisible by 32.")
    if type(group_type) is not int or group_type not in (0, 1):
        raise ValueError("GS32 device routes group_type must be 0 (prefix) or 1 (counts).")
    if type(allow_padding) is not bool or type(subset) is not bool:
        raise ValueError("GS32 device routes allow_padding and subset must be bools.")
    if (
        group_list.dtype not in (torch.int32, torch.int64)
        or group_list.ndim != 1
        or not 1 <= group_list.numel() <= MAX_ROUTE_EXPERTS
    ):
        raise ValueError("GS32 device routes require int32/int64 group_list[L], 1<=L<=256.")
    if expert_ids.dtype != torch.int64 or expert_ids.ndim != 1 or not 1 <= expert_ids.numel() <= MAX_ROUTE_EXPERTS:
        raise ValueError("GS32 device routes require int64 expert_ids[E], 1<=E<=256.")
    if logical_slots.dtype != torch.int64 or logical_slots.shape != group_list.shape:
        raise ValueError("GS32 device routes require int64 logical_slots[L].")
