# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Ascend NPU implementation of EPLB ``copy_rows``.

Upstream vLLM's ``copy_rows`` only accelerates CUDA tensors and falls back to a
nested Python loop of per-tensor, per-row ``d[i].copy_(s[j])`` calls on NPU.
On Ascend that loop pays full dispatcher and aclnn submission overhead for
every row, runs at a fraction of HBM bandwidth on ``FRACTAL_NZ`` weights, and
can hit the ``torch_npu`` stacked-NZ slot-0 overwrite defect.

This module decouples layout safety checks from execution backends:

1. Validate per-view physical contiguity (covering stacked ND, tile-aligned
   ``FRACTAL_NZ``, and ``EplbExpertTensorList`` views) and detect any WAR/WAW
   address hazards.
2. Dispatch qualifying 8-byte aligned blocks to a single Ascend Triton AIV
   chunked uint64 copy launch (falling back to ``swap_blocks_batch`` SDMA D2D
   on 310P or non-Triton environments, and to format-aware ``copy_`` for any
   strided, padded-NZ, parameterized-NZ, or cross-format view).
"""

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch_npu

from vllm_ascend.ops.triton.copy_rows import (
    BYTES_PER_UINT64,
    can_launch_triton_copy_rows,
    launch_triton_copy_rows,
)

CopyBackend = Literal["auto", "triton", "sdma", "serial"]
FallbackCopyFn = Callable[[Sequence[Any], list[int], Sequence[Any], list[int]], None]

# Direction code shared with csrc/torch_binding.cpp::swap_blocks_batch.
_DIRECTION_D2D = 2


@dataclass(frozen=True)
class RowCopyPlan:
    """Validated batch-copy descriptors partitioned by alignment and fallback."""

    aligned_src_ptrs: list[int]
    aligned_dst_ptrs: list[int]
    aligned_nbytes: list[int]
    aligned_views: list[tuple[Any, Any]]
    unaligned_src_ptrs: list[int]
    unaligned_dst_ptrs: list[int]
    unaligned_nbytes: list[int]
    unaligned_views: list[tuple[Any, Any]]
    fallback_views: list[tuple[Any, Any]]
    warmup_ptr: int | None
    device: torch.device | None


def view_device(view: Any) -> torch.device | None:
    """Return the device of a stacked tensor or ``EplbExpertTensorList``."""
    if isinstance(view, torch.Tensor):
        return view.device
    if len(view) == 0:
        return None
    first = view[0]
    return first.device if isinstance(first, torch.Tensor) else None


def is_npu_view(view: Any) -> bool:
    """Return whether an EPLB weight view resides on an Ascend NPU."""
    device = view_device(view)
    return device is not None and device.type == "npu"


def _storage_matches_logical(tensor: torch.Tensor) -> bool:
    """Return whether physical NPU storage carries no hidden fractal padding.

    ``FRACTAL_NZ`` tensors whose dimensions are not tile-aligned have a larger
    physical storage than ``numel``. Because ``data_ptr`` and ``nbytes`` follow
    the logical view, a raw ``nbytes`` copy would truncate the trailing tile
    and misalign stacked rows; such tensors must take the format-aware path.
    """
    if tensor.device.type != "npu":
        return True
    return int(torch_npu.get_storage_size(tensor)) == tensor.numel()


def _npu_format(tensor: torch.Tensor) -> int | None:
    if tensor.device.type != "npu":
        return None
    return int(torch_npu.get_npu_format(tensor))


def _view_npu_format(view: Any) -> int | None:
    if isinstance(view, torch.Tensor):
        return _npu_format(view)
    return _npu_format(view[0]) if len(view) else None


def _rows_are_physically_packed(view: Any) -> bool:
    """Return whether rows of a stacked tensor sit ``nbytes`` apart."""
    if not isinstance(view, torch.Tensor):
        return True
    if view.ndim == 0 or view.shape[0] <= 1:
        return True
    return (view[1].data_ptr() - view[0].data_ptr()) == view[0].nbytes


def _view_supports_raw_copy(view: Any) -> bool:
    """Return whether one weight view exposes self-contained physical rows."""
    if getattr(view, "nz_cast_spec", None) is not None:
        return False
    if isinstance(view, torch.Tensor):
        return view.ndim >= 1 and _storage_matches_logical(view) and _rows_are_physically_packed(view)
    if len(view) == 0:
        return True
    return _storage_matches_logical(view[0])


def _is_raw_copy_row_pair(
    dst_row: torch.Tensor,
    src_row: torch.Tensor,
    *,
    dst_is_stacked: bool,
    src_is_stacked: bool,
) -> bool:
    if dst_row.shape != src_row.shape or dst_row.dtype != src_row.dtype:
        return False
    if not (dst_row.is_contiguous() and src_row.is_contiguous()):
        return False
    if not dst_is_stacked and not _storage_matches_logical(dst_row):
        return False
    return src_is_stacked or _storage_matches_logical(src_row)


def _is_u64_aligned(src_ptr: int, dst_ptr: int, nbytes: int) -> bool:
    mask = BYTES_PER_UINT64 - 1
    return ((src_ptr | dst_ptr | nbytes) & mask) == 0


def _has_address_hazard(
    src_ptrs: Sequence[int],
    dst_ptrs: Sequence[int],
    sizes: Sequence[int],
) -> bool:
    """Detect WAR (dst overlaps another src) or WAW (dst overlaps another dst).

    Parallel copies must not write into any range read or written by another
    pair in the same batch. Duplicate reads from the same source row are safe.
    """
    n = len(dst_ptrs)
    if n <= 1:
        return False

    # Fast bounding-box check for WAR; WAW still requires checking dst intervals.
    src_min = min(src_ptrs)
    src_max = max(p + s for p, s in zip(src_ptrs, sizes))
    dst_min = min(dst_ptrs)
    dst_max = max(p + s for p, s in zip(dst_ptrs, sizes))
    check_war = dst_min < src_max and src_min < dst_max

    for i in range(n):
        d_lo = dst_ptrs[i]
        d_hi = d_lo + sizes[i]
        for j in range(i + 1, n):
            other_d_lo = dst_ptrs[j]
            other_d_hi = other_d_lo + sizes[j]
            if d_lo < other_d_hi and other_d_lo < d_hi:
                return True
        if check_war:
            for j in range(n):
                if i == j:
                    continue
                s_lo = src_ptrs[j]
                s_hi = s_lo + sizes[j]
                if d_lo < s_hi and s_lo < d_hi:
                    return True
    return False


def _collect_view_pairs(
    weights: Any,
    buffers: Any,
    dst_rows: Sequence[int],
    src_rows: Sequence[int],
) -> tuple[list[int], list[int], list[int], int | None] | None:
    """Collect raw-copy descriptors for one ``(dst_view, src_view)`` pair.

    Returns ``None`` if the view requires the format-aware fallback path.
    """
    if not (_view_supports_raw_copy(weights) and _view_supports_raw_copy(buffers)):
        return None
    if _view_npu_format(weights) != _view_npu_format(buffers):
        return None

    dst_is_stacked = isinstance(weights, torch.Tensor)
    src_is_stacked = isinstance(buffers, torch.Tensor)
    view_srcs: list[int] = []
    view_dsts: list[int] = []
    view_sizes: list[int] = []
    warmup_ptr: int | None = None

    for dst_idx, src_idx in zip(dst_rows, src_rows):
        dst_row = weights[dst_idx]
        src_row = buffers[src_idx]
        if not _is_raw_copy_row_pair(
            dst_row,
            src_row,
            dst_is_stacked=dst_is_stacked,
            src_is_stacked=src_is_stacked,
        ):
            return None
        nbytes = dst_row.nbytes
        if nbytes == 0:
            continue
        dst_ptr = dst_row.data_ptr()
        src_ptr = src_row.data_ptr()
        if dst_ptr == src_ptr:
            if warmup_ptr is None and nbytes >= BYTES_PER_UINT64 and (dst_ptr & (BYTES_PER_UINT64 - 1)) == 0:
                warmup_ptr = dst_ptr
            continue
        view_srcs.append(src_ptr)
        view_dsts.append(dst_ptr)
        view_sizes.append(nbytes)

    if _has_address_hazard(view_srcs, view_dsts, view_sizes):
        return None
    return view_srcs, view_dsts, view_sizes, warmup_ptr


def build_row_copy_plan(
    dst: Sequence[Any],
    dst_rows: Sequence[int],
    src: Sequence[Any],
    src_rows: Sequence[int],
) -> RowCopyPlan:
    """Classify each ``(dst, src)`` weight view into aligned, unaligned, or fallback."""
    aligned_srcs: list[int] = []
    aligned_dsts: list[int] = []
    aligned_sizes: list[int] = []
    aligned_views: list[tuple[Any, Any]] = []

    unaligned_srcs: list[int] = []
    unaligned_dsts: list[int] = []
    unaligned_sizes: list[int] = []
    unaligned_views: list[tuple[Any, Any]] = []

    fallback_views: list[tuple[Any, Any]] = []
    warmup_ptr: int | None = None
    device: torch.device | None = None

    for weights, buffers in zip(dst, src):
        if device is None:
            device = view_device(weights)
        collected = _collect_view_pairs(weights, buffers, dst_rows, src_rows)
        if collected is None:
            fallback_views.append((weights, buffers))
            continue

        view_srcs, view_dsts, view_sizes, view_warmup = collected
        if warmup_ptr is None and view_warmup is not None:
            warmup_ptr = view_warmup
        if not view_srcs:
            continue

        if all(_is_u64_aligned(s, d, sz) for s, d, sz in zip(view_srcs, view_dsts, view_sizes)):
            aligned_srcs.extend(view_srcs)
            aligned_dsts.extend(view_dsts)
            aligned_sizes.extend(view_sizes)
            aligned_views.append((weights, buffers))
        else:
            unaligned_srcs.extend(view_srcs)
            unaligned_dsts.extend(view_dsts)
            unaligned_sizes.extend(view_sizes)
            unaligned_views.append((weights, buffers))

    # Guard against cross-view storage aliasing across the batched descriptors.
    all_srcs = aligned_srcs + unaligned_srcs
    all_dsts = aligned_dsts + unaligned_dsts
    all_sizes = aligned_sizes + unaligned_sizes
    if _has_address_hazard(all_srcs, all_dsts, all_sizes):
        return RowCopyPlan(
            aligned_src_ptrs=[],
            aligned_dst_ptrs=[],
            aligned_nbytes=[],
            aligned_views=[],
            unaligned_src_ptrs=[],
            unaligned_dst_ptrs=[],
            unaligned_nbytes=[],
            unaligned_views=[],
            fallback_views=list(zip(dst, src)),
            warmup_ptr=None,
            device=device,
        )

    return RowCopyPlan(
        aligned_src_ptrs=aligned_srcs,
        aligned_dst_ptrs=aligned_dsts,
        aligned_nbytes=aligned_sizes,
        aligned_views=aligned_views,
        unaligned_src_ptrs=unaligned_srcs,
        unaligned_dst_ptrs=unaligned_dsts,
        unaligned_nbytes=unaligned_sizes,
        unaligned_views=unaligned_views,
        fallback_views=fallback_views,
        warmup_ptr=warmup_ptr,
        device=device,
    )


def _batch_memcpy_op() -> Callable[..., Any] | None:
    """Return ``torch.ops._C_ascend.swap_blocks_batch`` when available."""
    op = getattr(getattr(torch.ops, "_C_ascend", None), "swap_blocks_batch", None)
    if op is not None:
        return op
    try:
        importlib.import_module("vllm_ascend.vllm_ascend_C")
    except ImportError:
        return None
    return getattr(getattr(torch.ops, "_C_ascend", None), "swap_blocks_batch", None)


def _run_sdma_copy(
    src_ptrs: Sequence[int],
    dst_ptrs: Sequence[int],
    sizes: Sequence[int],
) -> bool:
    if not dst_ptrs:
        return True
    swap_blocks_batch = _batch_memcpy_op()
    if swap_blocks_batch is None:
        return False
    # Pointer and size tables must live on the host: the C++ op reads them on
    # CPU, so never let an ambient default device redirect them.
    swap_blocks_batch(
        torch.tensor(src_ptrs, dtype=torch.int64, device="cpu"),
        torch.tensor(dst_ptrs, dtype=torch.int64, device="cpu"),
        torch.tensor(sizes, dtype=torch.int64, device="cpu"),
        _DIRECTION_D2D,
    )
    return True


def _run_serial_copy(
    views: Sequence[tuple[Any, Any]],
    dst_rows: Sequence[int],
    src_rows: Sequence[int],
    fallback: FallbackCopyFn | None = None,
) -> None:
    if not views or not dst_rows:
        return
    dst_list = [d for d, _ in views]
    src_list = [s for _, s in views]
    if fallback is not None:
        fallback(dst_list, list(dst_rows), src_list, list(src_rows))
        return
    for d, s in views:
        for i, j in zip(dst_rows, src_rows):
            d[i].copy_(s[j], non_blocking=True)


def npu_copy_rows(
    dst: Sequence[Any],
    dst_rows: Sequence[int],
    src: Sequence[Any],
    src_rows: Sequence[int],
    *,
    backend: CopyBackend = "auto",
    fallback: FallbackCopyFn | None = None,
) -> None:
    """Copy ``dst[k][i] <- src[k][j]`` across all views using Ascend fast paths.

    Args:
        dst: Destination weight views (stacked tensors or ``EplbExpertTensorList``).
        dst_rows: Target local expert slot indices.
        src: Source buffer views aligned with ``dst``.
        src_rows: Source buffer slot indices aligned with ``dst_rows``.
        backend: Execution strategy (``"auto"``, ``"triton"``, ``"sdma"``, or
            ``"serial"``). ``"auto"`` prefers the fused Triton AIV kernel on
            A2/A3/A5 and falls back to SDMA ``swap_blocks_batch`` on 310P or
            when Triton is unavailable.
        fallback: Optional upstream serial ``copy_rows`` callable used for any
            view that does not qualify for raw-byte copying.
    """
    if not dst_rows or not dst:
        return
    if len(dst) != len(src) or len(dst_rows) != len(src_rows) or backend == "serial":
        _run_serial_copy(list(zip(dst, src)), dst_rows, src_rows, fallback=fallback)
        return

    plan = build_row_copy_plan(dst, dst_rows, src, src_rows)
    remaining_fallback = list(plan.fallback_views)

    use_triton = backend in ("auto", "triton") and plan.device is not None and can_launch_triton_copy_rows()

    if use_triton:
        assert plan.device is not None
        if plan.aligned_src_ptrs:
            launch_triton_copy_rows(
                plan.aligned_src_ptrs,
                plan.aligned_dst_ptrs,
                plan.aligned_nbytes,
                plan.device,
            )
        elif plan.warmup_ptr is not None and not plan.unaligned_src_ptrs and not remaining_fallback:
            # EplbState.add_model() invokes copy_rows(w, [0], w, [0]) at startup
            # to pre-compile the kernel. Issue a single 8-byte self-copy so the
            # Triton kernel compiles at init without moving an entire expert row.
            launch_triton_copy_rows(
                [plan.warmup_ptr],
                [plan.warmup_ptr],
                [BYTES_PER_UINT64],
                plan.device,
            )
        if plan.unaligned_src_ptrs and not _run_sdma_copy(
            plan.unaligned_src_ptrs,
            plan.unaligned_dst_ptrs,
            plan.unaligned_nbytes,
        ):
            remaining_fallback.extend(plan.unaligned_views)
    else:
        all_srcs = plan.aligned_src_ptrs + plan.unaligned_src_ptrs
        all_dsts = plan.aligned_dst_ptrs + plan.unaligned_dst_ptrs
        all_sizes = plan.aligned_nbytes + plan.unaligned_nbytes
        if all_srcs and not _run_sdma_copy(all_srcs, all_dsts, all_sizes):
            remaining_fallback.extend(plan.aligned_views)
            remaining_fallback.extend(plan.unaligned_views)

    if remaining_fallback:
        _run_serial_copy(remaining_fallback, dst_rows, src_rows, fallback=fallback)
