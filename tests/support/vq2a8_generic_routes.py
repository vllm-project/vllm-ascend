# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test-only general routing wrappers for the independent gather/restore oracle."""

import torch

from vllm_ascend.ops.fused_moe.vq2a8_gs32_activation import _require_npu_tensor
from vllm_ascend.ops.fused_moe.vq2a8_gs32_routes import MAX_ROUTE_EXPERTS, _validate_routes


def prepare_route_metadata(
    hidden, group_list, group_type, expert_ids, logical_slots, *, allow_padding=False, subset=False, retained=None
):
    from tests.support.vq2a8_generic_route_kernels import prepare_metadata as launch

    options = {} if retained is None else {"retained": retained}
    return launch(
        hidden, group_list, group_type, expert_ids, logical_slots, allow_padding=allow_padding, subset=subset, **options
    )


def restore_routes(output, inverse, counts, flags, result, *, metadata=None):
    from tests.support.vq2a8_generic_route_kernels import restore as launch

    return launch(output, inverse, counts, flags, result, metadata=metadata)


def prepare_metadata(
    hidden, group_list, group_type, expert_ids, logical_slots, *, allow_padding=False, subset=False, retained=None
):
    """Return counts, gather, inverse, validity and a restore summary.

    Row vectors retain the full hidden capacity. Unselected or padded rows
    have inverse=-1; physical padding has gather=-1. Invalid dynamic metadata
    produces zero counts and only -1 gather/inverse entries.
    Counts and offsets remain int64 for both decode and prefill capacities.
    The caller must retain and check the returned device validity.
    The int64 [2] summary contains validated live rows and validity, allowing
    restore to reuse that reduction within this same forward.
    During capture, retained collects internal scratch tensors that are not
    part of this public metadata tuple but are still referenced on replay.
    """
    _validate_routes(hidden, group_list, group_type, expert_ids, logical_slots, allow_padding, subset)
    with torch.npu.device(hidden.device):
        options = {} if retained is None else {"retained": retained}
        return prepare_route_metadata(
            hidden,
            group_list,
            group_type,
            expert_ids,
            logical_slots,
            allow_padding=allow_padding,
            subset=subset,
            **options,
        )


def restore(output, inverse, counts, flags, result, *, metadata=None):
    """Write selected logical rows in place and return deferred block validity.

    Only physical rows below sum(counts) are loaded and checked for finite
    values; native output padding may be uninitialized. Unselected result
    rows are untouched. Invalid mappings or nonfinite selected values set
    validity to zero, and nonfinite selected values are replaced by zero.
    Optional metadata must be the unmodified summary returned by
    prepare_metadata for these counts in the same forward and stream.
    """
    for name, tensor in (
        ("output", output),
        ("inverse", inverse),
        ("counts", counts),
        ("flags", flags),
        ("result", result),
    ):
        _require_npu_tensor(tensor, name)
        if tensor.device != output.device:
            raise ValueError("GS32 restore tensors must share the same NPU device.")
    if output.ndim != 2 or output.shape[1] < 1 or output.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("GS32 restore output requires BF16, FP16 or FP32 [R,N].")
    if result.shape != output.shape or result.dtype != output.dtype:
        raise ValueError("GS32 restore result must match output shape and dtype.")
    if inverse.dtype != torch.int64 or inverse.shape != (output.shape[0],):
        raise ValueError("GS32 restore inverse requires int64 [R].")
    if counts.dtype != torch.int64 or counts.ndim != 1 or not 1 <= counts.numel() <= MAX_ROUTE_EXPERTS:
        raise ValueError("GS32 restore counts requires int64 [E], 1<=E<=256.")
    if flags.dtype != torch.int32 or flags.shape != (1,):
        raise ValueError("GS32 restore flags requires int32 [1].")
    if metadata is not None:
        _require_npu_tensor(metadata, "GS32 restore metadata")
        if metadata.device != output.device or metadata.dtype != torch.int64 or metadata.shape != (2,):
            raise ValueError("GS32 restore metadata requires int64 [2] on the output device.")
    with torch.npu.device(output.device):
        if metadata is None:
            return restore_routes(output, inverse, counts, flags, result)
        return restore_routes(output, inverse, counts, flags, result, metadata=metadata)
