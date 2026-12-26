# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""GDN ssm_state pool INT8 quantization helpers (torch level).

Quantize-on-write / dequant-on-load for the gated delta net recurrent state
pool, mounted at the pool read/write points in
``vllm_ascend.attention.gdn``:

- pool layout: bound as ``(conv, ssm_int8, scale)`` through the
  ``get_state_shape`` / ``get_state_dtype`` overrides, so the backing page
  shrinks from fp32 to int8 + per-group scales.
- quantization: symmetric, per-(slot, head, Dv-row) group computed along the
  Dk axis (the innermost pool dimension). ``scale = amax / qmax``; zero-amax
  groups keep ``scale = 1.0`` (dequantized strictly to zero); values are
  clamped to ``[-qmax, qmax]``.
- dequantization: ``q * scale`` computed in fp32.

All helpers are pure device-side torch ops with static shapes, so decode
call sites stay aclgraph capture-safe (no ``.item()`` / host syncs). The
fused Triton kernels in :mod:`vllm_ascend.ops.triton.mamba.state_quant`
produce bit-identical pool contents with one launch per direction and are
used whenever the Triton stack is available.

Slot-id assumptions shared with the stock baseline:
- ``NULL_BLOCK_ID == 0`` and mamba slot 0 is the reserved null block (never
  allocated to a request), so padded decode rows may gather/scatter slot 0
  harmlessly.
- decode ``ssm_state_indices`` entries are distinct per sequence (per-draft
  slots for spec decode), hence the compact decode scratch maps rows 1:1 via
  ``arange`` — no first-occurrence remap is needed.
- for callers that do need a first-occurrence remap (duplicate-bearing decode
  index paths), :func:`first_occurrence_remap` provides the NPU-native
  equivalent (fp32 stable argsort + plain scatter; no CPU fallback).
"""

import torch

from vllm_ascend import envs

# Fused Triton kernels (bit-exact vs the torch references below). When the
# triton stack is unavailable the torch-level implementations remain the
# fallback.
try:
    from vllm_ascend.ops.triton.mamba.state_quant import (
        triton_dequant_gather_rows,
        triton_quant_scatter_rows_,
    )

    _TRITON_STATE_QUANT_AVAILABLE = True
except Exception:  # pragma: no cover - triton stack unavailable
    triton_dequant_gather_rows = None
    triton_quant_scatter_rows_ = None
    _TRITON_STATE_QUANT_AVAILABLE = False

# Symmetric quantization ranges per bit width: qmax = 2**(bits-1) - 1.
_SUPPORTED_STATE_BITS = (4, 6, 8)
_QMAX_BY_BITS = {4: 7, 6: 31, 8: 127}


def gdn_state_quant_enabled() -> bool:
    return envs.VLLM_ASCEND_GDN_STATE_QUANT


def gdn_state_qmax() -> int:
    bits = envs.VLLM_ASCEND_GDN_STATE_BITS
    if bits not in _SUPPORTED_STATE_BITS:
        raise ValueError(f"VLLM_ASCEND_GDN_STATE_BITS must be one of {_SUPPORTED_STATE_BITS}, got {bits}")
    return _QMAX_BY_BITS[bits]


def quantize_state_rows(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize fp source rows per (head, Dv-row) group along Dk.

    Args:
        src: ``[..., Nv, Dv, Dk]`` float rows (any float dtype; math in fp32).

    Returns:
        (q int8 with the shape of ``src``, scale fp32 with the shape of
        ``src[..., :-1]`` i.e. one scalar per (head, Dv) group).
    """
    qmax = gdn_state_qmax()
    src_f32 = src.to(torch.float32)
    amax = src_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / qmax, torch.ones_like(amax))
    d = src_f32 / scale
    # Round half away from zero (matches the Triton kernel).
    rounded = torch.where(d >= 0, torch.floor(d + 0.5), torch.ceil(d - 0.5))
    q = torch.clamp(rounded, -qmax, qmax).to(torch.int8)
    return q, scale


def dequantize_state_rows(q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Dequantize ``q * scale`` (torch reference), computed in fp32."""
    return (q.to(torch.float32) * scale.to(torch.float32)).to(out_dtype)


def _torch_dequant_gather_rows(
    ssm_pool: torch.Tensor,
    scale_pool: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Torch-reference gather + dequantize (fallback)."""
    rows = dequantize_state_rows(ssm_pool[indices], scale_pool[indices], torch.float32)
    return rows


def dequant_gather_rows(
    ssm_pool: torch.Tensor,
    scale_pool: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Gather and dequantize pool rows addressed by ``indices``.

    ``indices`` must be non-negative (decode padding uses ``NULL_BLOCK_ID``
    which is slot 0, the reserved null slot). Returns fp32 rows shaped
    ``[len(indices), Nv, Dv, Dk]``. Dispatches to the fused Triton kernel
    when available (bit-identical output, one kernel launch); falls back to
    the torch reference otherwise.
    """
    if _TRITON_STATE_QUANT_AVAILABLE:
        return triton_dequant_gather_rows(ssm_pool, scale_pool, indices)
    return _torch_dequant_gather_rows(ssm_pool, scale_pool, indices)


def _torch_quant_scatter_rows_(
    ssm_pool: torch.Tensor,
    scale_pool: torch.Tensor,
    indices: torch.Tensor,
    src: torch.Tensor,
) -> None:
    """Torch-reference quantize + scatter (fallback)."""
    q, scale = quantize_state_rows(src)
    ssm_pool[indices] = q
    scale_pool[indices] = scale.to(scale_pool.dtype)


def quant_scatter_rows_(
    ssm_pool: torch.Tensor,
    scale_pool: torch.Tensor,
    indices: torch.Tensor,
    src: torch.Tensor,
) -> None:
    """Quantize ``src`` rows and write them (with fresh scales) into the pool.

    Padded rows (``NULL_BLOCK_ID``) address the reserved null slot and are
    written as well — slot 0 never carries live state, mirroring how the stock
    recurrent kernel tolerates ``NULL_BLOCK_ID`` entries in state indices.
    Dispatches to the fused Triton kernel when available (bit-identical pool
    contents, one kernel launch, amax reduced in-kernel along Dk); falls back
    to the torch reference otherwise.
    """
    if _TRITON_STATE_QUANT_AVAILABLE:
        triton_quant_scatter_rows_(ssm_pool, scale_pool, indices, src, gdn_state_qmax())
        return
    _torch_quant_scatter_rows_(ssm_pool, scale_pool, indices, src)


def quant_decode_begin(
    ssm_pool: torch.Tensor,
    scale_pool: torch.Tensor,
    state_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare a compact fp32 scratch pool for one decode recurrent call.

    Returns ``(rows, remap_indices)`` where ``rows`` is the dequantized copy
    of the referenced pool rows and ``remap_indices`` is ``arange(len(indices))``
    so the recurrent kernel addresses the compact scratch 1:1. Decode state
    indices are distinct per sequence in this baseline (per-draft slots for
    spec decode), so no first-occurrence remap is required.
    """
    rows = dequant_gather_rows(ssm_pool, scale_pool, state_indices)
    remap = torch.arange(state_indices.shape[0], dtype=state_indices.dtype, device=state_indices.device)
    return rows, remap


def first_occurrence_remap(
    state_indices: torch.Tensor,
    num_slots: int,
    pad_slot_id: int | None = None,
) -> torch.Tensor:
    """First-occurrence remap via fp32 stable argsort + plain scatter.

    Every distinct slot value maps to the scratch row of its first occurrence
    (lowest row index), so duplicate slot references share one scratch row,
    and ``pad_slot_id`` rows map to the garbage tail row ``num_refs``.
    Implemented with AiCore-supported ops only — fp32 stable argsort (int64
    slot ids are exact in fp32 up to 2**24, far above any pool size), plain
    ``scatter_`` with exactly one write per target row (deterministic: every
    distinct slot contributes exactly one run start), ``index_select`` — no
    ``.item()`` / host sync, capture-safe with static shapes.

    Args:
        state_indices: slot ids per row (any leading shape); ``pad_slot_id``
            entries select the garbage tail row.
        num_slots: pool slot count; the returned mapping indexes scratch rows
            ``[0, num_refs]`` where ``num_refs == state_indices.numel()``.
        pad_slot_id: sentinel marking padded rows, or ``None`` when every row
            is a real reference.

    Returns:
        remap tensor shaped like ``state_indices`` (int64).
    """
    flat = state_indices.reshape(-1)
    n = flat.shape[0]
    if pad_slot_id is None:
        valid = torch.ones_like(flat, dtype=torch.bool)
        clamped = flat.clamp(0, num_slots - 1)
    else:
        valid = flat.ne(pad_slot_id)
        clamped = flat.clamp(0, num_slots - 1)
    # Stable argsort in fp32: rows of one slot value keep their original
    # order, so the first sorted row of each run is that slot's first
    # occurrence (== min row index).
    order = torch.argsort(clamped.to(torch.float32), stable=True)
    sorted_slots = clamped.index_select(0, order)
    is_start = torch.ones(n, dtype=torch.bool, device=flat.device)
    if n > 1:
        is_start[1:] = sorted_slots[1:] != sorted_slots[:-1]
    # Dense first-occurrence map with one write per target row: every
    # distinct slot has exactly one run start, non-start rows are deflected
    # to the junk row ``num_slots`` (allocated but never read back).
    first_pos = torch.full((num_slots + 1,), n, dtype=torch.int64, device=flat.device)
    write_slot = torch.where(is_start, sorted_slots, num_slots)
    write_pos = torch.where(is_start, order, torch.zeros_like(order))
    first_pos.scatter_(0, write_slot, write_pos)
    remap = first_pos.index_select(0, clamped)
    remap = torch.where(valid, remap, torch.full_like(remap, n))
    return remap.view(state_indices.shape)


def quant_decode_commit(
    ssm_pool: torch.Tensor,
    scale_pool: torch.Tensor,
    state_indices: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Quantize the (kernel-updated) scratch rows back into the pool."""
    quant_scatter_rows_(ssm_pool, scale_pool, state_indices, rows)
