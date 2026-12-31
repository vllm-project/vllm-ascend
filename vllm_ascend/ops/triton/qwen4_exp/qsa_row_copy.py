# SPDX-License-Identifier: Apache-2.0
"""Experimental bit-preserving strided gather/scatter for QSA journal rows.

No automatic production enablement. Declined dispatch returns an explicit
reason without launching or mutating. Launch failures propagate. Nonnegative
slots must be in bounds, as required by the existing journal's slot mapping.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa_row_copy_plan import QsaRowLayout, describe_qsa_rows


@dataclass(frozen=True)
class QsaRowCopyDispatch:
    supported: bool
    launches: int = 0
    value: torch.Tensor | None = None
    reason: str | None = None


@triton.jit
def _copy_bits(pointer, BITS: tl.constexpr):
    if BITS == 16:
        return pointer.to(tl.pointer_type(tl.uint16))
    else:
        return pointer.to(tl.pointer_type(tl.uint32))


@triton.jit
def _gather_qsa_rows(
    cache,
    slots,
    output,
    rows,
    slot_stride,
    page_stride,
    row_stride,
    feature0_stride,
    feature1_stride,
    WIDTH: tl.constexpr,
    FEATURE1: tl.constexpr,
    PAGE: tl.constexpr,
    BITS: tl.constexpr,
    TILE: tl.constexpr,
):
    src, dst = _copy_bits(cache, BITS), _copy_bits(output, BITS)
    lane = tl.arange(0, TILE).to(tl.int64)
    for tile in range(tl.program_id(0), tl.cdiv(rows * WIDTH, TILE), tl.num_programs(0)):
        linear = tile.to(tl.int64) * TILE + lane
        active = linear < rows * WIDTH
        request, feature = linear // WIDTH, linear % WIDTH
        slot = tl.load(slots + request * slot_stride, active, other=0).to(tl.int64)
        # Invalid reads must return the actual cache[0, 0] row, not zero bits.
        safe = tl.maximum(slot, 0)
        offset = (safe // PAGE) * page_stride + (safe % PAGE) * row_stride
        offset += (feature // FEATURE1) * feature0_stride + (feature % FEATURE1) * feature1_stride
        bits = tl.load(src + offset, active, other=0)
        tl.store(dst + linear, bits, active)


@triton.jit
def _snapshot_qsa_values(
    values,
    slots,
    staged,
    staged_slots,
    rows,
    slot_stride,
    value_row_stride,
    value0_stride,
    value1_stride,
    WIDTH: tl.constexpr,
    FEATURE1: tl.constexpr,
    BITS: tl.constexpr,
    TILE: tl.constexpr,
):
    src, dst = _copy_bits(values, BITS), _copy_bits(staged, BITS)
    lane = tl.arange(0, TILE).to(tl.int64)
    for tile in range(tl.program_id(0), tl.cdiv(rows * WIDTH, TILE), tl.num_programs(0)):
        linear = tile.to(tl.int64) * TILE + lane
        active = linear < rows * WIDTH
        request, feature = linear // WIDTH, linear % WIDTH
        # Snapshot indices too: even an integer reinterpretation of the cache
        # may legally supply slots, and scatter must not corrupt later indices.
        slot = tl.load(slots + request * slot_stride, active & (feature == 0), other=0).to(tl.int64)
        tl.store(staged_slots + request, slot, active & (feature == 0))
        offset = request * value_row_stride
        offset += (feature // FEATURE1) * value0_stride + (feature % FEATURE1) * value1_stride
        tl.store(dst + linear, tl.load(src + offset, active, other=0), active)


@triton.jit
def _scatter_qsa_rows(
    cache,
    slots,
    staged,
    rows,
    slot_stride,
    page_stride,
    row_stride,
    feature0_stride,
    feature1_stride,
    WIDTH: tl.constexpr,
    FEATURE1: tl.constexpr,
    PAGE: tl.constexpr,
    BITS: tl.constexpr,
    TILE: tl.constexpr,
):
    src, dst = _copy_bits(staged, BITS), _copy_bits(cache, BITS)
    lane = tl.arange(0, TILE).to(tl.int64)
    for tile in range(tl.program_id(0), tl.cdiv(WIDTH, TILE), tl.num_programs(0)):
        feature = tile.to(tl.int64) * TILE + lane
        mask = feature < WIDTH
        feature_offset = (feature // FEATURE1) * feature0_stride + (feature % FEATURE1) * feature1_stride
        # Serial rows avoid races for repeated valid slots. Distinct feature
        # tiles cannot alias because eligibility proves cache non-overlap.
        for request in range(rows):
            slot = tl.load(slots + request.to(tl.int64) * slot_stride).to(tl.int64)
            if slot >= 0:
                offset = (slot // PAGE) * page_stride + (slot % PAGE) * row_stride + feature_offset
                bits = tl.load(src + request.to(tl.int64) * WIDTH + feature, mask, other=0)
                tl.store(dst + offset, bits, mask)
                tl.debug_barrier()


def _eligibility(cache, slots, row_axis, values=None) -> tuple[QsaRowLayout | None, str | None]:
    if cache.device.type != "npu" or slots.device != cache.device:
        return None, "NPU cache and same-device slots required"
    if cache.device.index != torch.npu.current_device():
        return None, "Cache must be on the current NPU stream device"
    if cache.dtype not in (torch.bfloat16, torch.float32):
        return None, "Only BF16/FP32 cache bits are supported"
    if slots.ndim != 1 or slots.dtype not in (torch.int32, torch.int64) or slots.stride(0) <= 0:
        return None, "One-dimensional positive-stride int32/int64 slots required"
    try:
        layout = describe_qsa_rows(tuple(cache.shape), tuple(cache.stride()), row_axis)
    except ValueError as exc:
        return None, str(exc)
    if slots.numel() * layout.width >= 2**31:
        return None, "Experimental launch extent must fit signed int32"
    if values is not None:
        if values.device != cache.device or values.dtype != cache.dtype:
            return None, "Source values must share cache device/dtype"
        if tuple(values.shape) != (slots.numel(), *layout.payload_shape) or any(s < 0 for s in values.stride()):
            return None, "Source shape/strides do not match journal rows"
    # Raw pointer addressing cannot interpret format-transformed NPU storage.
    # TODO: Remove this format gate when the pointer contract covers other formats.
    from torch_npu import get_npu_format

    if any(
        get_npu_format(tensor) not in (0, 2) for tensor in (cache, slots, *((values,) if values is not None else ()))
    ):
        return None, "Only plain NCHW/ND storage is supported"
    if torch.npu.is_current_stream_capturing():
        return None, "Experimental row copy is eager-only"
    return layout, None


def _grid(elements: int, device) -> tuple[int]:
    cores = int(triton.runtime.driver.active.utils.get_device_properties(device)["num_vectorcore"])
    if cores <= 0:
        raise RuntimeError("Triton device properties must expose a positive vector core count")
    return (min(triton.cdiv(elements, 256), cores),)


def try_gather_qsa_rows(cache: torch.Tensor, slots: torch.Tensor, *, row_axis: int = 1) -> QsaRowCopyDispatch:
    """Read rows as fresh compact storage, including safe-zero reads for invalid slots."""
    layout, reason = _eligibility(cache, slots, row_axis)
    if layout is None:
        return QsaRowCopyDispatch(False, reason=reason)
    rows = slots.numel()
    output = torch.empty((rows, *layout.payload_shape), dtype=cache.dtype, device=cache.device)
    if not rows:
        return QsaRowCopyDispatch(True, value=output, reason="empty-noop")
    _gather_qsa_rows[_grid(rows * layout.width, cache.device)](
        cache,
        slots,
        output,
        rows,
        slots.stride(0),
        layout.page_stride,
        layout.row_stride,
        layout.feature0_stride,
        layout.feature1_stride,
        layout.width,
        layout.feature1,
        layout.block,
        cache.element_size() * 8,
        256,
    )
    return QsaRowCopyDispatch(True, launches=1, value=output)


def try_scatter_qsa_rows_(
    cache: torch.Tensor, slots: torch.Tensor, values: torch.Tensor, *, row_axis: int = 1
) -> QsaRowCopyDispatch:
    """Snapshot all values before any write; invalid slots never target physical zero.

    Source values may alias any destination page or use overlapping read views.
    Conflicting duplicate destinations are ordered last-valid-row-wins; the
    existing advanced-index reference has no defined result for conflicting
    duplicates, so parity claims exclude that undefined reference case.
    """
    layout, reason = _eligibility(cache, slots, row_axis, values)
    if layout is None:
        return QsaRowCopyDispatch(False, reason=reason)
    rows = slots.numel()
    if not rows:
        return QsaRowCopyDispatch(True, reason="empty-noop")
    staged = torch.empty((rows, *layout.payload_shape), dtype=cache.dtype, device=cache.device)
    staged_slots = torch.empty((rows,), dtype=torch.int64, device=cache.device)
    strides = values.stride()
    _snapshot_qsa_values[_grid(rows * layout.width, cache.device)](
        values,
        slots,
        staged,
        staged_slots,
        rows,
        slots.stride(0),
        strides[0],
        strides[1],
        strides[2] if values.ndim == 3 else 0,
        layout.width,
        layout.feature1,
        cache.element_size() * 8,
        256,
    )
    _scatter_qsa_rows[_grid(layout.width, cache.device)](
        cache,
        staged_slots,
        staged,
        rows,
        1,
        layout.page_stride,
        layout.row_stride,
        layout.feature0_stride,
        layout.feature1_stride,
        layout.width,
        layout.feature1,
        layout.block,
        cache.element_size() * 8,
        256,
    )
    return QsaRowCopyDispatch(True, launches=2)
