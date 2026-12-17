# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from __future__ import annotations

import math

import torch

# Historical Triton block size. The Triton kernels are gone, but the constant
# stays because the e2e suite imports it.
STATE_IO_BLOCK_SIZE = 1024


def _validate_state_and_indices(
    state: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    if state.ndim < 2:
        raise ValueError(f"state must have at least 2 dimensions, got {state.ndim}")
    if state.shape[0] == 0:
        raise ValueError("state must contain at least one row")
    if indices.ndim != 1:
        raise ValueError(f"indices must be 1D, got shape={tuple(indices.shape)}")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"indices must be int32 or int64, got {indices.dtype}")
    if indices.device != state.device:
        raise ValueError("indices and state must be on the same device")
    row_size = math.prod(state.shape[1:])
    if state.stride(0) < row_size:
        raise ValueError("state stride(0) must be at least the flattened row size")
    if not state[0].is_contiguous():
        raise ValueError("each state row must be contiguous")


def _validate_gather_inputs(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
) -> None:
    _validate_state_and_indices(state, indices)
    if has_initial_state.ndim != 1 or has_initial_state.shape != indices.shape:
        raise ValueError("has_initial_state must be 1D and match indices")
    if has_initial_state.dtype != torch.bool:
        raise TypeError("has_initial_state must have bool dtype")
    if has_initial_state.device != state.device:
        raise ValueError("has_initial_state and state must be on the same device")


def _validate_scatter_inputs(
    state: torch.Tensor,
    indices: torch.Tensor,
    source: torch.Tensor,
) -> None:
    _validate_state_and_indices(state, indices)
    expected_shape = (indices.numel(), *state.shape[1:])
    if source.shape != expected_shape:
        raise ValueError(f"source shape must be {expected_shape}, got {tuple(source.shape)}")
    if source.device != state.device:
        raise ValueError("source and state must be on the same device")
    if source.numel() > 0 and not source[0].is_contiguous():
        raise ValueError("each source row must be contiguous")


def _wide_rows(state: torch.Tensor) -> torch.Tensor | None:
    """Re-interpret a page-padded state cache as a contiguous ``[rows, stride0]``
    matrix.

    Under the hybrid KV-cache manager the state cache is a view over padded
    physical pages (``stride(0) > row size``). Feeding such a view straight to
    ``index_select``/``index_copy_`` makes the aclnn adapter materialize the
    whole cache first (a full-pool copy per call). Re-interpreting each padded
    row as one wide contiguous row keeps the same bytes addressable without
    the materialization. Returns ``None`` when the underlying storage cannot
    hold the wide view (caller falls back to the direct op).
    """
    stride0 = state.stride(0)
    rows = state.shape[0]
    offset = state.storage_offset()
    if state.untyped_storage().nbytes() // state.element_size() < offset + rows * stride0:
        return None
    return state.as_strided((rows, stride0), (stride0, 1), offset)


def gather_ssm_states(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Gather selected rows from a state cache with a padded batch stride.

    ``state`` has shape ``[num_state_rows, *inner_dims]``. The inner
    dimensions must be contiguous; only ``state.stride(0)`` may include
    physical page padding. ``indices`` select physical state rows and may be
    unsorted or non-contiguous. ``has_initial_state=False`` produces a zero
    row; stale index contents on such rows are clamped to a valid row before
    the read, so arbitrary garbage row IDs stay harmless. The optional
    ``output_dtype`` only changes the gathered output dtype.

    The gather runs through ``torch.index_select`` (aclnn) on a contiguous
    row-width re-interpretation of the cache (see :func:`_wide_rows`), so only
    the selected rows move.
    """
    _validate_gather_inputs(state, indices, has_initial_state)

    out_dtype = state.dtype if output_dtype is None else output_dtype
    if indices.numel() == 0:
        return torch.empty((0, *state.shape[1:]), dtype=out_dtype, device=state.device)

    row_size = math.prod(state.shape[1:])
    idx = indices.reshape(-1).to(torch.int64).clamp_(0, state.shape[0] - 1)
    wide = _wide_rows(state)
    if wide is not None and state.stride(0) > row_size:
        output = torch.index_select(wide, 0, idx)
        if output.dtype != out_dtype:
            output = output.to(out_dtype)
        output = output[:, :row_size].view(indices.numel(), *state.shape[1:])
    else:
        output = torch.index_select(state, 0, idx)
        if output.dtype != out_dtype:
            output = output.to(out_dtype)
    return output.masked_fill_(~has_initial_state.reshape(-1, *([1] * (output.dim() - 1))), 0)


def scatter_ssm_states_(
    state: torch.Tensor,
    indices: torch.Tensor,
    source: torch.Tensor,
) -> None:
    """Write dense state rows into selected slots of a padded state cache.

    The state layout follows :func:`gather_ssm_states`: inner dimensions are
    contiguous and padding is represented by ``state.stride(0)``. ``indices``
    select physical rows and may be unsorted or non-contiguous. ``source``
    must have the logical state shape and contiguous inner dimensions.
    Callers must provide valid row IDs.

    Like the gather path this writes through the contiguous row-width
    re-interpretation of the cache. The per-row padding gap of the target
    rows is preserved: the rows are read back first and only the logical row
    contents are overwritten, so unselected bytes (including the physical
    padding) stay untouched, matching the triton kernels' contract.
    """
    _validate_scatter_inputs(state, indices, source)
    if indices.numel() == 0:
        return

    row_size = math.prod(state.shape[1:])
    idx = indices.reshape(-1).to(torch.int64).clamp_(0, state.shape[0] - 1)
    wide = _wide_rows(state)
    if wide is not None and state.stride(0) > row_size:
        # Read the target rows back (fast gather on the wide view), overwrite
        # only the logical row contents, then write the rows back. This keeps
        # the padding gap of every written row bit-identical to its previous
        # contents instead of zero-filling it.
        src_wide = torch.index_select(wide, 0, idx)
        src_wide[:, :row_size] = source.reshape(indices.numel(), row_size)
        wide.index_copy_(0, idx, src_wide)
    else:
        if source.dtype != state.dtype:
            # The Triton kernels converted on store; keep accepting mixed
            # dtypes (e.g. bf16 recurrent state into an fp32 cache).
            source = source.to(state.dtype)
        state.index_copy_(0, idx, source)
