# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged NOVA-KV access. Code and scale views retain their own physical element strides."""

import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv import SCALE_LANES

from ._jit import launch
from .decode_bounds import _validate_bounds


def _layout(plane, scales, index):
    """Require dense inner planes, allowing arbitrary inter-page padding."""
    if plane.ndim != 4 or scales.ndim != 4:
        raise ValueError("Invalid NOVA-KV history layout")
    pages, heads, groups, page = plane.shape
    if (
        page < 1
        or groups not in (64, 128)
        or plane.dtype != torch.uint8
        or scales.dtype != torch.bfloat16
        or plane.device != scales.device
        or scales.shape != (pages, heads, SCALE_LANES, page)
        or not 0 <= index < SCALE_LANES
        or plane.stride()[1:] != (groups * page, page, 1)
        or scales.stride()[1:] != (SCALE_LANES * page, page, 1)
        or plane.stride(0) < heads * groups * page
        or scales.stride(0) < heads * SCALE_LANES * page
    ):
        raise ValueError("Invalid NOVA-KV history layout")
    return pages, heads, groups, page, plane.stride(0), scales.stride(0)


def _validate_write(plane, slots, codes, rms, sides):
    if (
        codes.ndim != 3
        or slots.numel() != codes.shape[0]
        or slots.dtype not in (torch.int32, torch.int64)
        or codes.dtype != torch.uint8
        or rms.dtype != torch.float32
        or rms.shape != codes.shape[:2]
        or slots.device != plane.device
        or any(t.device != plane.device or not t.is_contiguous() for t in (codes, rms))
    ):
        raise ValueError("Expected one slot per token and one contiguous RMS per vector")
    if codes.shape[1:] != (sides * plane.shape[1], plane.shape[2]):
        raise ValueError("Invalid NOVA-KV cache component")


def _integer_type(tensor):
    return "int32" if tensor.dtype == torch.int32 else "int64"


def write_vector(plane, scales, slots, codes, rms, index):
    """Scatter one side in place. The other side and all unmapped positions remain untouched."""
    layout = _layout(plane, scales, index)
    _validate_write(plane, slots, codes, rms, 1)
    if slots.numel():
        # In prefill, consecutive SIMT lanes write consecutive positions for a contiguous run.
        tile = 32 if slots.numel() >= 128 else 1
        key = (*layout, _integer_type(slots), index, tile)
        launch("cache_access", "build_write", key, (codes, rms, slots.reshape(-1).contiguous(), plane, scales))


def write_both(views, slots, codes, rms, lengths, starts, ends):
    """Commit both sides and single-token decode bounds in one launch.

    The encoder concatenates K heads then V heads on each rank. Cache scale
    channels are interleaved per head. Only the first head updates bounds.
    """
    k, v, scales = views
    layout = _layout(k, scales, 0)
    if _layout(v, scales, 1) != layout:
        raise ValueError("NOVA-KV requires matching K/V plane layouts")
    _validate_bounds(lengths, slots, starts, ends, 1)
    _validate_write(k, slots, codes, rms, 2)
    if slots.numel():
        key = (*layout, _integer_type(slots), _integer_type(lengths))
        launch("cache_access", "build_joint_write", key, (codes, rms, slots, lengths, k, v, scales, starts, ends))


def _read(plane, scales, table, centers, index, start, stop, tiled):
    layout = _layout(plane, scales, index)
    _, heads, groups, page, _, _ = layout
    if table.ndim != 1 or start < 0 or stop <= start or stop > table.numel() * page:
        raise ValueError("Invalid NOVA-KV history interval")
    if (
        table.dtype not in (torch.int32, torch.int64)
        or table.device != plane.device
        or centers.shape != (heads, groups, 256, 4)
        or centers.dtype != torch.float16
        or centers.device != plane.device
        or not centers.is_contiguous()
    ):
        raise ValueError("Invalid NOVA-KV history layout")
    # Remove the logical page number from specialization. The block table still
    # contains the allocator's physical page IDs, including permutations.
    pages = table[start // page : (stop + page - 1) // page].contiguous()
    output = torch.empty((stop - start, heads, groups * 4), device=plane.device, dtype=torch.bfloat16)
    builder = "build_history" if tiled and start % 128 == 0 and page % 128 == 0 else "build_read"
    key = (*layout, _integer_type(pages), index, start % page)
    launch("cache_access", builder, key, (plane, scales, pages, centers.view(-1), output))
    return output


def read_vector(plane, scales, table, centers, index, start, stop):
    """Decode an arbitrary half-open interval into transformed BF16 TND rows."""
    return _read(plane, scales, table, centers, index, start, stop, False)


def read_history(plane, scales, table, centers, index, start, stop):
    """Stage aligned code pages and FP16 centers in UB, or use a direct gather for unaligned intervals."""
    return _read(plane, scales, table, centers, index, start, stop, True)
