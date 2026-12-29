# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""C8 indexer grouping, packed cache views and physical index conversion."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

_LATENT = 512
_ROPE_BYTES = 128
_SCALE_BYTES = 16
C8_NOPE_ROW_BYTES = _LATENT + _SCALE_BYTES
C8_ROW_BYTES = C8_NOPE_ROW_BYTES + _ROPE_BYTES
_INT32_MAX = 2**31 - 1


@cache
def _fixed_slot_index_cache(device, stream, dtype, step):
    # Keep warmed buffers alive for captured graphs. Power-of-two buckets bound the number of sizes.
    return {}


def map_window_slots(slots: torch.Tensor, page: int, stride: int) -> torch.Tensor:
    """Skip interleaved pages while preserving the offset and invalid slots."""
    return torch.where(slots >= 0, slots // page * (page * stride) + slots % page, -1)


def scaled_window_table(table, stride, step_cache):
    # A fresh scaled tensor per layer would defeat the physical_slot_tables cache.
    stream = torch.npu.current_stream(table.device) if table.device.type == "npu" else None
    key = ("scaled", stream, table.device, table.data_ptr(), table.shape, table.stride(), table.dtype, stride)
    if key not in step_cache:
        step_cache[key] = table, table * stride
    return step_cache[key][1]


def physical_slot_tables(slots, window_table, starts, lengths, positions, block, window, *, step_cache=None):
    slots = slots.squeeze(1) if slots.ndim == 3 else slots
    tokens, topk = slots.shape
    device = slots.device
    stream = torch.npu.current_stream(device) if device.type == "npu" else None
    last = max(topk - 1, math.ceil((window - 1) / block))
    shape_key = (device, stream, tokens, topk, last, block, slots.dtype, starts.dtype)

    def fixed_range(size, dtype, step=1):
        capacity = 1 << (max(size, 1) - 1).bit_length()
        fixed = _fixed_slot_index_cache(device, stream, dtype, step)
        if capacity not in fixed and stream is not None and torch.npu.is_current_stream_capturing():
            # Cold capture buffers belong to this graph only.
            fixed = step_cache.setdefault(("ranges", device, stream, dtype, step), {}) if step_cache is not None else {}
        if capacity not in fixed:
            fixed[capacity] = torch.arange(0, capacity * step, step, dtype=dtype, device=device)
        return fixed[capacity][:size]

    virtual_starts = fixed_range(tokens + 1, starts.dtype)
    ids = fixed_range(topk, slots.dtype, block)
    columns = fixed_range(last + 1, torch.int64)
    # Invalid entries are masked by the physical page table.
    indices = ids.expand(tokens, -1)
    inputs = (window_table, starts, lengths, positions)
    if step_cache is not None:
        # Slices made by different layers can reference the exact same live layout.
        key = (
            shape_key,
            tuple((x.data_ptr(), x.shape, x.stride(), x.dtype) if x is not None else None for x in inputs),
        )
        if key in step_cache:
            _, pages, virtual_lengths = step_cache[key]
            return indices, slots if topk else pages[:, :1], pages, virtual_starts, virtual_lengths
    # A mixed batch can pass a slice of the original (absolute) query offsets.
    row = virtual_starts[:-1] + starts[0]
    req = torch.searchsorted(starts[1:].contiguous(), row, right=True).clamp_max(lengths.numel() - 1)
    pos = lengths[req] - starts[req + 1] + row.long() if positions is None else positions
    live = (row < starts[-1]) & (lengths[req] > 0) & (pos >= 0)

    # Shift by whole pages so the window retains its original offsets and causal left edge.
    page = columns + (pos.long() // block - last)[:, None]
    pages = window_table[req[:, None], page.clamp(0, window_table.shape[1] - 1)]
    pages = pages.masked_fill((page < 0) | (page >= window_table.shape[1]), -1)
    virtual_lengths = torch.where(live, last * block + pos % block + 1, 0).to(lengths.dtype)
    if step_cache is not None:
        step_cache[key] = inputs, pages, virtual_lengths  # Keep source views alive for the duration of the forward.
    return indices, slots if topk else pages[:, :1], pages, virtual_starts, virtual_lengths


def restore_c8_indexer_pages(
    groups: list[KVCacheGroup], layer_configs: dict[str, KVCacheLayerConfig], *, force: bool = False
) -> list[KVCacheGroup]:
    """Keep one original indexer page per block ID for the native C8 writer."""
    from vllm.v1.kv_cache_interface import KVCacheGroupRole

    from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec

    groups = list(groups)
    for index, group in enumerate(groups):
        if group.role is not KVCacheGroupRole.HISPARSE_INDEXER:
            continue
        specs = {name: layer_configs[name].spec for name in group.layer_names}
        block_size = next(iter(specs.values())).block_size
        if (force or group.block_size != block_size) and any(
            isinstance(spec, AscendSFAIndexerCacheSpec) and spec.cache_sparse_li_c8 for spec in specs.values()
        ):
            groups[index] = replace(group, kv_cache_specs=specs, block_size=block_size)
    return groups


def pack_c8_components(
    nope: torch.Tensor, rope: torch.Tensor, scales: torch.Tensor, *, rope_head_dim: int = 64
) -> torch.Tensor:
    """Pack existing SFA quantizer outputs using byte copies only."""
    if nope.dtype not in (torch.int8, torch.float8_e4m3fn):
        raise ValueError("HiSparse C8 requires INT8 or FP8 E4M3 NoPE")
    components = (nope, rope, scales)
    if any(t.device != nope.device or not t.is_contiguous() for t in components):
        raise ValueError("HiSparse C8 components must be contiguous on one device")
    rows = nope.numel() // _LATENT
    if rows == 0 or nope.numel() != rows * _LATENT:
        raise ValueError("HiSparse C8 requires complete 512-element NoPE rows")
    rope_bytes = rope_head_dim * torch.bfloat16.itemsize
    if rope_bytes not in (0, _ROPE_BYTES) or rope.numel() * rope.element_size() != rows * rope_bytes:
        raise ValueError("HiSparse C8 requires the configured 0 or 64 BF16 RoPE elements per row")
    if scales.numel() * scales.element_size() != rows * _SCALE_BYTES:
        raise ValueError("HiSparse C8 requires four FP32 scale values per row")
    return torch.cat(
        [
            t.view(torch.uint8).reshape(rows, width)
            for t, width in zip(components, (_LATENT, rope_bytes, _SCALE_BYTES))
            if width
        ],
        dim=-1,
    )


def c8_storage_view(cache: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
    """Alias all addressable pages, retaining HMA gaps and the layer offset.

    The allocator must align the physical block stride to a whole packed row.
    The returned TND view shares storage; no payload is gathered or dequantized.
    """
    if (
        cache.ndim != 3
        or cache.dtype not in (torch.int8, torch.float8_e4m3fn)
        or cache.shape[-1] not in (C8_NOPE_ROW_BYTES, C8_ROW_BYTES)
    ):
        raise ValueError("HiSparse C8 cache must be INT8 or FP8 [pages, block_size, 528 or 656]")
    pages, block, width = cache.shape
    stride = cache.stride(0)
    if min(pages, block) <= 0 or cache.stride(1) != width or cache.stride(2) != 1:
        raise ValueError("HiSparse C8 requires nonempty pages with dense token rows")
    if stride < block * width or stride % width:
        raise ValueError("HiSparse C8 physical block stride must cover whole packed rows")
    logical_capacity = pages * block
    span = (pages - 1) * stride + block * width
    addressable_rows = span // width
    if max(logical_capacity, addressable_rows) > _INT32_MAX:
        raise ValueError("HiSparse C8 physical row IDs must fit int32")
    offset = cache.storage_offset()
    if (offset + span) * cache.element_size() > cache.untyped_storage().nbytes():
        raise ValueError("HiSparse C8 view exceeds its backing allocation")
    view = torch.as_strided(cache, (addressable_rows, 1, width), (width, width, 1), storage_offset=offset)
    return view, block, stride // width, logical_capacity


def map_c8_physical_indices(indices: torch.Tensor, block: int, stride_rows: int, capacity: int) -> torch.Tensor:
    """Map virtual page rows to native contiguous-row addresses on device."""
    if indices.ndim != 2 or indices.dtype != torch.int32 or block <= 0 or stride_rows < block:
        raise ValueError("HiSparse C8 requires int32 [queries, top_k] indices and valid page geometry")
    if capacity <= 0 or capacity % block or (capacity // block - 1) * stride_rows + block > _INT32_MAX:
        raise ValueError("HiSparse C8 physical row capacity is invalid")
    valid = (indices >= 0) & (indices < capacity)
    if stride_rows == block:
        return torch.where(valid, indices, -1)
    safe = indices.clamp_min(0).to(torch.int64)
    mapped = safe.div(block, rounding_mode="floor") * stride_rows + safe.remainder(block)
    return torch.where(valid, mapped, -1).to(torch.int32)


def compact_c8_indices(indices: torch.Tensor) -> torch.Tensor:
    """Keep valid IDs in their original order, including every duplicate."""
    if indices.ndim != 2 or indices.dtype != torch.int32:
        raise ValueError("C8 compaction requires int32 [queries, top_k] indices")
    width = indices.shape[1]
    if width > 2**23:
        raise ValueError("C8 compaction keys must remain exact FP32 integers")
    positions = torch.arange(width, dtype=torch.float32, device=indices.device)
    keys = positions + (indices < 0).to(torch.float32) * width
    order = torch.argsort(keys, dim=-1)
    return torch.gather(indices, -1, order)
