# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare KV address metadata with the native cache allocation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID
from vllm.v1.kv_cache_interface import AttentionSpec, CircularBufferSpec, FullAttentionSpec


@dataclass(frozen=True)
class CacheLayout:
    group: int
    block_size: int
    kernel_size: int
    token_slots: bool
    full_history: bool

    @classmethod
    def from_group(cls, group_id: int, group: Any, block_size: int) -> CacheLayout:
        spec = group.kv_cache_spec
        kernel_size = group.kernel_block_size or block_size
        token_slots = (
            isinstance(spec, AttentionSpec)
            and not isinstance(spec, CircularBufferSpec)
            and getattr(spec, "uses_slot_mapping", True)
        )
        full_history = (
            token_slots
            and isinstance(spec, FullAttentionSpec)
            and not any(getattr(spec, name, None) for name in ("sliding_window", "attention_chunk_size", "rswa_window"))
            and getattr(spec, "tokens_per_state", getattr(spec, "compress_ratio", 1)) == 1
            and spec.block_size == block_size
            and kernel_size > 0
            and block_size % kernel_size == 0
        )
        return cls(group_id, block_size, kernel_size, token_slots, full_history)


def as_list(value: Any) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return value.tolist()


def field(metadata: Any, *names: str) -> Any:
    return next((value for name in names if (value := getattr(metadata, name, None)) is not None), None)


def check_dummy_slots(slots: Any, scratch_size: int, report: Callable[..., None]) -> None:
    """Dummy writes may only target padding or the declared null block."""
    values = as_list(slots)
    if not values:
        return
    paired = isinstance(values[0], list)
    if paired and len(values[0]) != 2:
        return
    for slot in values:
        if paired:
            block, offset = slot
            safe = slot == [PAD_SLOT_ID, PAD_SLOT_ID] or (block == NULL_BLOCK_ID and 0 <= offset < scratch_size)
        else:
            safe = slot == PAD_SLOT_ID or (
                scratch_size > 0 and NULL_BLOCK_ID * scratch_size <= slot < (NULL_BLOCK_ID + 1) * scratch_size
            )
        if not safe:
            report("write", "dummy_slot", actual=slot)
            return


def check_dummy_reads(metadata: Any, layout: CacheLayout, rows: int, report: Callable[..., None]) -> None:
    table = field(metadata, "block_tables", "block_table", "block_table_tensor")
    lengths = field(metadata, "seq_lens_gpu", "seq_lens", "seq_lens_list", "seq_lens_cpu")
    if not layout.full_history or table is None or lengths is None:
        return
    factor = layout.block_size // layout.kernel_size
    for row, (blocks, length) in enumerate(zip(as_list(table[:rows]), as_list(lengths[:rows]))):
        if not isinstance(blocks, (list, tuple)) or not isinstance(length, int):
            continue
        count = (length + layout.kernel_size - 1) // layout.kernel_size
        for block in blocks[:count]:
            if block != PAD_SLOT_ID and not NULL_BLOCK_ID * factor <= block < (NULL_BLOCK_ID + 1) * factor:
                report("read", "dummy_block", row=row, actual=block)
                return


@dataclass(frozen=True)
class RequestAccess:
    request_id: str
    length: int
    blocks: Sequence[int]
    start: int
    end: int


def request_access(
    batch: Any, lengths: list[int], bindings: dict, layout: CacheLayout
) -> list[tuple[int, RequestAccess]]:
    rows = batch.num_reqs
    ids = batch.req_ids[:rows]
    starts = field(batch, "query_start_loc_np", "query_start_loc")
    if starts is None or len(set(ids)) != len(ids):
        return []
    starts = as_list(starts[: rows + 1])
    access = []
    for row, (request_id, length, start, end) in enumerate(zip(ids, lengths, starts, starts[1:])):
        groups = bindings.get(request_id)
        count = (length + layout.block_size - 1) // layout.block_size
        if (
            groups is not None
            and layout.group < len(groups)
            and 0 < count <= len(groups[layout.group])
            and 0 <= start <= end <= batch.num_tokens
        ):
            access.append((row, RequestAccess(request_id, length, groups[layout.group], start, end)))
    return access


def check_request_reads(
    metadata: Any, layout: CacheLayout, access: list[tuple[int, RequestAccess]], report: Callable[..., None]
) -> None:
    if not access:
        return
    rows = access[-1][0] + 1
    table = field(metadata, "block_tables", "block_table", "block_table_tensor")
    lengths = [
        (name, as_list(values[:rows]))
        for name in ("seq_lens_gpu", "seq_lens", "seq_lens_list")
        if (values := getattr(metadata, name, None)) is not None
    ]
    table_rows = as_list(table[:rows]) if table is not None else []
    stride = layout.block_size // layout.kernel_size
    for row, request in access:
        count = (request.length + layout.kernel_size - 1) // layout.kernel_size
        if row < len(table_rows) and isinstance(table_rows[row], (list, tuple)) and len(table_rows[row]) >= count:
            for column, actual in enumerate(table_rows[row][:count]):
                index, offset = divmod(column, stride)
                expected = request.blocks[index] * stride + offset
                if actual != expected:
                    report(
                        "read",
                        "block_table",
                        request_id=request.request_id,
                        column=column,
                        expected=expected,
                        actual=actual,
                    )
                    break
        for name, values in lengths:
            if row < len(values) and isinstance(values[row], int) and values[row] != request.length:
                report("read", name, request_id=request.request_id, expected=request.length, actual=values[row])
                break


def check_request_writes(
    slots: Any, size: int, positions: list[int], access: list[tuple[int, RequestAccess]], report: Callable[..., None]
) -> None:
    values = as_list(slots)
    if values and isinstance(values[0], list):
        if len(values[0]) != 2:
            return
        flat = []
        for block, offset in values:
            if block == offset == PAD_SLOT_ID:
                flat.append(PAD_SLOT_ID)
            elif block >= 0 and 0 <= offset < size:
                flat.append(block * size + offset)
            else:
                flat.append(None)
        values = flat
    writes: dict[int, dict[int, str]] = {}
    for _, request in access:
        for index in range(request.start, min(request.end, len(values), len(positions))):
            slot = values[index]
            block, offset = divmod(positions[index], size)
            expected = request.blocks[block] * size + offset if 0 <= block < len(request.blocks) else None
            if expected is None or slot != expected:
                report(
                    "write",
                    "slot_mapping",
                    request_id=request.request_id,
                    token=index,
                    expected=expected,
                    actual=slot,
                )
                break
            owners = writes.setdefault(request.blocks[block], {})
            other = owners.setdefault(offset, request.request_id)
            if other != request.request_id:
                report("write", "slot_conflict", request_id=request.request_id, other_request_id=other, actual=slot)
                break
    for slot in values[len(positions) :]:
        if slot != PAD_SLOT_ID:
            report("write", "padding_slot", actual=slot)
            break
    for _, request in access:
        for index, block in enumerate(request.blocks[: (request.length + size - 1) // size]):
            limit = min(size, request.length - index * size)
            for offset, writer in writes.get(block, {}).items():
                if offset < limit and writer != request.request_id:
                    report(
                        "write",
                        "read_write_conflict",
                        request_id=writer,
                        other_request_id=request.request_id,
                        actual=block * size + offset,
                    )
                    return
