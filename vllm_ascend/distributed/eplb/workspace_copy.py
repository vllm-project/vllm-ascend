# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""One-shot D2D expert-row copies for the EPLB workspace commit.

``copy_rows`` copies the expert rows the background worker staged into the
receive buffer back into the live weights. On NPU the per-row ``copy_`` loop
pays a full dispatcher/aclnn submission per row, and for a FRACTAL_NZ weight it
also runs well below DMA bandwidth, so this module hands every row pair to one
C++ batch memcpy instead.
"""

import functools
from collections.abc import Sequence
from typing import Any

import torch
import torch_npu

# ``swap_blocks_batch`` direction code for device-to-device.
_D2D = 2


@functools.cache
def _batch_memcpy_op() -> Any:
    """Return the D2D batch memcpy op, or None when the extension is absent.

    Resolved on first use rather than at import: ``vllm_ascend_C`` is loaded
    lazily by ``enable_custom_op()``, so an import-time lookup would cache
    ``None`` and silently disable the batch path.
    """
    try:
        return torch.ops._C_ascend.swap_blocks_batch
    except AttributeError:
        return None


def _rows_are_physically_packed(view: torch.Tensor) -> bool:
    """Whether consecutive rows sit exactly ``nbytes`` apart in memory.

    True for a plain ND tensor and for one held in FRACTAL_NZ storage: the NZ
    fractal reorders elements inside a row, not across the outermost dimension,
    so a row still starts ``nbytes`` after its predecessor. False for a strided
    view such as a transposed weight, where the rows overlap.
    """
    if view.ndim == 0 or view.shape[0] <= 1:
        return True
    return view[1].data_ptr() - view[0].data_ptr() == view[0].nbytes


def _storage_matches_logical(tensor: torch.Tensor) -> bool:
    """Whether an NPU tensor's storage is exactly its logical elements.

    A FRACTAL_NZ tensor whose dimensions do not align to the fractal tile
    carries padding in its storage: ``torch_npu.get_storage_size`` then reports
    more elements than ``numel``. ``data_ptr``/``nbytes`` still follow the
    logical view, so a raw ``nbytes`` copy truncates the trailing fractal tile
    and misplaces stacked rows; such a tensor must fall back to ``copy_``.
    Non-NPU tensors have no padded storage and always pass.
    """
    if tensor.device.type != "npu":
        return True
    return int(torch_npu.get_storage_size(tensor)) == tensor.numel()


def _npu_format(tensor: torch.Tensor) -> int | None:
    """Return the NPU storage format of a tensor, or ``None`` outside the NPU."""
    if tensor.device.type != "npu":
        return None
    return int(torch_npu.get_npu_format(tensor))


def _view_npu_format(view: Any) -> int | None:
    """NPU storage format of one weight view, sampled from its first tensor."""
    if isinstance(view, torch.Tensor):
        return _npu_format(view)
    return _npu_format(view[0]) if len(view) else None


def _view_supports_raw_copy(view: Any) -> bool:
    """Whether one weight view exposes self-contained rows.

    A stacked tensor is probed once: its rows share one allocation, so a gap
    between them would corrupt a raw block copy. An ``EplbExpertTensorList``
    allocates every expert separately, so only the first element is sampled —
    walking all experts here would cost thousands of ``data_ptr`` calls per
    commit.
    """
    if isinstance(view, torch.Tensor):
        return _storage_matches_logical(view) and _rows_are_physically_packed(view)
    if len(view) == 0:
        return True
    first = view[0]
    return _storage_matches_logical(first) and _rows_are_physically_packed(first)


def _is_raw_copy_row_pair(dst_row: torch.Tensor, src_row: torch.Tensor) -> bool:
    """Whether one row pair can be moved as raw bytes."""
    if dst_row.shape != src_row.shape or dst_row.dtype != src_row.dtype:
        return False
    return dst_row.is_contiguous() and src_row.is_contiguous()


def _has_parameterized_cast(views: Sequence[Any]) -> bool:
    """Whether a view needs a parameterized NZ cast to be rebuilt."""
    return any(getattr(view, "nz_cast_spec", None) is not None for view in views)


def copy_rows_swap_blocks(
    dst: Sequence[Any],
    dst_rows: Sequence[int],
    src: Sequence[Any],
    src_rows: Sequence[int],
) -> bool:
    """Copy every ``dst[i] <- src[j]`` pair with one D2D batch memcpy.

    Returns ``False`` when the pair set needs the format-aware ``copy_`` path
    (strided rows, mismatched schema, a parameterized NZ cast, padded NZ
    storage, or a source/destination NPU format mismatch); the caller must
    then run that path instead. Row pairs that alias are skipped, and an
    empty selection succeeds without touching the device.
    """
    if not dst_rows:
        return True
    if len(dst) != len(src):
        return False
    if _has_parameterized_cast(dst) or _has_parameterized_cast(src):
        return False
    for weights, buffers in zip(dst, src):
        if not _view_supports_raw_copy(weights) or not _view_supports_raw_copy(buffers):
            return False
        # A raw copy moves the bytes without going through the format-aware
        # ``copy_``; a source and destination in different NPU formats (e.g.
        # ND vs FRACTAL_NZ) must take the format-aware path instead.
        if _view_npu_format(weights) != _view_npu_format(buffers):
            return False

    src_ptrs: list[int] = []
    dst_ptrs: list[int] = []
    sizes: list[int] = []
    for weights, buffers in zip(dst, src):
        for dst_row_idx, src_row_idx in zip(dst_rows, src_rows):
            dst_row = weights[dst_row_idx]
            src_row = buffers[src_row_idx]
            if not _is_raw_copy_row_pair(dst_row, src_row):
                return False
            dst_ptr = dst_row.data_ptr()
            src_ptr = src_row.data_ptr()
            if dst_ptr == src_ptr:
                continue
            dst_ptrs.append(dst_ptr)
            src_ptrs.append(src_ptr)
            sizes.append(dst_row.nbytes)

    if not dst_ptrs:
        return True
    swap_blocks_batch = _batch_memcpy_op()
    if swap_blocks_batch is None:
        return False
    # Pointer and size tables must live on the host: the C++ batch memcpy
    # reads them from the CPU, so never let an ambient default device move
    # them onto the accelerator.
    swap_blocks_batch(
        torch.tensor(src_ptrs, dtype=torch.int64, device="cpu"),
        torch.tensor(dst_ptrs, dtype=torch.int64, device="cpu"),
        torch.tensor(sizes, dtype=torch.int64, device="cpu"),
        _D2D,
    )
    return True
