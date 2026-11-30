# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-step address evidence, independent of subsequent binding updates."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, cast

import torch
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.kv_cache_interface import CircularBufferSpec, iter_layer_specs

from vllm_ascend.observability.kv_trace.kv_trace_state import BlockTable, KVCacheState


@dataclass(slots=True)
class AccessPlan:
    phase: str
    request_ids: list[str]
    scheduled: dict[str, tuple[int | None, int]] | None
    metadata: dict[Any, Any]
    full_graph: bool
    bindings: dict[str, BlockTable]
    allow_null_block: bool = False
    step_id: int = 0
    role: str = "target"
    layout: dict[int, Any] = field(default_factory=dict)
    batch: dict[str, Any] = field(default_factory=dict)
    parallel: dict[str, Any] = field(default_factory=dict)
    dynamic: bool = False
    view_layouts: dict[Any, dict[str, Any]] = field(default_factory=dict)


@dataclass(slots=True)
class ExpectedRead:
    tables: list[list[int]] | None
    lengths: list[int]


@dataclass(slots=True)
class MetadataSnapshot:
    slot_mapping: Any
    block_tables: Any
    seq_lens: Any
    length_field: str = "seq_lens"
    host_seq_lens: Any = None


def as_list(value: Any) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    return value.detach().cpu().tolist() if hasattr(value, "detach") else value.tolist()


def metadata_field(metadata: Any, *names: str) -> Any:
    return next((value for name in names if (value := getattr(metadata, name, None)) is not None), None)


def read_lengths(plan: AccessPlan, item: Any, layout: dict) -> tuple[str, Any, Any]:
    if isinstance(item, MetadataSnapshot):
        return item.length_field, item.seq_lens, item.host_seq_lens
    device_lengths = getattr(item, "seq_lens_gpu", None)
    host_lengths = getattr(item, "seq_lens", None)
    if (
        not plan.dynamic
        and not plan.parallel
        and layout.get("cp_size", 1) == layout.get("dcp_size", 1) == 1
        and getattr(item, "causal", None) is True
        and isinstance(device_lengths, torch.Tensor)
        and isinstance(host_lengths, torch.Tensor)
        and host_lengths.device.type == "cpu"
        and isinstance(getattr(item, "seq_lens_list", None), list)
    ):
        # Ordinary GQA's host list is made from this tensor at metadata construction.
        return "seq_lens", device_lengths, host_lengths
    for name in ("seq_lens_gpu", "seq_lens", "seq_lens_list", "seq_lens_cpu"):
        if (value := getattr(item, name, None)) is not None:
            return name, value, None
    return "seq_lens", None, None


def describe_group(spec: Any, kernel_block_size: int, cp_size: int = 1, cp_rank: int = 0, interleave: int = 1) -> dict:
    """Choose checks by storage semantics, independently of feature names."""
    specs = tuple(iter_layer_specs(spec))
    reason = None
    for item in specs:
        if not hasattr(item, "head_size") or not getattr(item, "uses_slot_mapping", True):
            reason = "state_or_unmapped_storage"
        elif any(getattr(item, name, None) for name in ("sliding_window", "attention_chunk_size", "rswa_window")):
            reason = "bounded_history"
        elif getattr(item, "tokens_per_state", getattr(item, "compress_ratio", 1)) != 1:
            reason = "compressed_storage"
        elif isinstance(item, CircularBufferSpec) or getattr(item, "is_circular", False):
            reason = "circular_storage"
    size = spec.block_size
    if (
        size <= 0
        or kernel_block_size <= 0
        or size % kernel_block_size
        or cp_size <= 0
        or not 0 <= cp_rank < cp_size
        or interleave <= 0
    ):
        reason = "block_coordinates_unadapted"
    return dict(
        block_size=size,
        kernel_block_size=kernel_block_size,
        cp_size=cp_size,
        cp_rank=cp_rank,
        interleave=interleave,
        sharded=all(getattr(item, "dcp_sharded", True) for item in specs),
        reason=reason,
    )


def cache_group(key: Any) -> int:
    return key[0] if isinstance(key, tuple) else key


def view_layout(plan: AccessPlan, key: Any) -> dict:
    layout = plan.layout.get(cache_group(key), {})
    return layout if layout.get("reason") or key not in plan.view_layouts else layout | plan.view_layouts[key]


def cache_layouts(config, tables, parallel, dcp_rank):
    kernels = getattr(tables, "kernel_block_sizes", None)
    return {
        group: dict(
            describe_group(
                spec.kv_cache_spec,
                kernels[group] if kernels is not None else spec.kv_cache_spec.block_size,
                getattr(tables, "cp_size", getattr(parallel, "decode_context_parallel_size", 1)),
                getattr(tables, "cp_rank", 0),
                getattr(tables, "cp_interleave", 1),
            ),
            dcp_size=getattr(parallel, "decode_context_parallel_size", 1),
            dcp_rank=dcp_rank,
        )
        for group, spec in enumerate(config.kv_cache_groups)
    }


def local_sequence_lengths(lengths: list[int], cp: int, rank: int | None, interleave: int) -> list:
    if cp == 1 or not lengths:
        return [[length] for length in lengths] if rank is None else lengths
    return get_dcp_local_seq_lens(
        torch.tensor(lengths, dtype=torch.int32),
        dcp_size=cp,
        dcp_rank=rank,
        cp_kv_cache_interleave_size=interleave,
    ).tolist()


def metadata_views(metadata: dict, layer_groups: dict, layer_layouts: dict[str, dict]) -> tuple[dict, dict]:
    """Collect each distinct target metadata view once per cache group."""
    views, layouts, seen = {}, {}, set()
    counts: dict[int, int] = {}
    for name, item in metadata.items():
        group = layer_groups.get(name)
        if group is None or item is None or (group, id(item)) in seen:
            continue
        count = counts.get(group, 0)
        key = group if count == 0 else (group, count)
        views[key] = item
        if name in layer_layouts:
            layouts[key] = layer_layouts[name]
        counts[group] = count + 1
        seen.add((group, id(item)))
    return views, layouts


def violation(state, scope, operation, field, **fields):
    state.emit(
        "kv_trace.violation",
        reason=f"{operation}_mismatch",
        evidence="execution_plan",
        operation=operation,
        field=field,
        **scope,
        **fields,
    )


class PlanSnapshotter:
    """Reusable D2H buffers; one outstanding snapshot at a time."""

    def __init__(self):
        self._host_buffers: list[Any] = []
        self._copy_event: Any = None
        self._sources: list[Any] = []

    @torch.inference_mode()
    def freeze(self, plan: AccessPlan) -> tuple[AccessPlan, Any]:
        """Copy final values now; return the event that makes them host-readable."""
        copies: dict[Any, Any] = {}
        self._sources.clear()  # The caller drains the previous audit before reusing this snapshotter.
        event = None
        device_copies = 0

        def freeze(value):
            nonlocal event, device_copies
            if isinstance(value, torch.Tensor):
                key = value.device, value.dtype, value.data_ptr(), tuple(value.shape), tuple(value.stride())
                if key not in copies:
                    if value.device.type == "cpu":
                        host = value.clone()
                    else:
                        self._sources.append(value)
                        if self._copy_event is None:
                            self._copy_event = cast(Any, torch).npu.Event()
                        event = self._copy_event
                        index = device_copies
                        device_copies += 1
                        if index >= len(self._host_buffers):
                            self._host_buffers.append(None)
                        host = self._host_buffers[index]
                        if host is None or host.shape != value.shape or host.dtype != value.dtype:
                            host = torch.empty(value.shape, dtype=value.dtype, device="cpu", pin_memory=True)
                            self._host_buffers[index] = host
                        host.copy_(value, non_blocking=True)
                    copies[key] = host
                return copies[key]
            if isinstance(value, (list, tuple)):
                return [freeze(item) for item in value]
            if isinstance(value, dict):
                return {key: freeze(item) for key, item in value.items()}
            if hasattr(value, "copy"):
                return value.copy()
            return value

        try:
            metadata = {}
            for group, item in plan.metadata.items():
                slots = metadata_field(item, "slot_mapping")
                count = getattr(item, "num_actual_tokens", None)
                table = metadata_field(item, "block_tables", "block_table", "block_table_tensor")
                group_id = cache_group(group)
                layout = view_layout(plan, group)
                if (
                    isinstance(table, torch.Tensor)
                    and table.ndim == 2
                    and plan.scheduled is not None
                    and not plan.parallel
                    and not layout.get("reason")
                ):
                    factor = layout.get("block_size", 1) // layout.get("kernel_block_size", 1)
                    bindings = [plan.bindings.get(request, ()) for request in plan.request_ids]
                    if bindings and all(group_id < len(groups) and groups[group_id] for groups in bindings):
                        columns = max(len(groups[group_id]) for groups in bindings) * factor
                        table = table[: len(plan.request_ids), :columns]
                length_field, lengths, host_lengths = read_lengths(plan, item, layout)
                if lengths is not None and plan.request_ids:
                    lengths = lengths[: len(plan.request_ids)]
                if host_lengths is not None and plan.request_ids:
                    host_lengths = host_lengths[: len(plan.request_ids)]
                metadata[group] = MetadataSnapshot(
                    slot_mapping=freeze(slots if slots is None or count is None or plan.parallel else slots[:count]),
                    block_tables=freeze(table),
                    seq_lens=freeze(lengths),
                    length_field=length_field,
                    host_seq_lens=freeze(host_lengths),
                )
            batch = freeze(plan.batch)
            parallel = freeze(plan.parallel)
            if event is not None:
                event.record(cast(Any, torch).npu.current_stream())
        except Exception:
            if event is not None:
                # Even a partially failed snapshot must drain before buffer reuse.
                event.record(cast(Any, torch).npu.current_stream())
                event.synchronize()
            raise

        return replace(plan, metadata=metadata, batch=batch, parallel=parallel), event


def expand_blocks(blocks: Sequence[int], factor: int) -> list[int]:
    return [block * factor + offset for block in blocks for offset in range(factor)]


def expected_read(
    state: KVCacheState, plan: AccessPlan, group: int, kernel: int, gap: Callable[..., None]
) -> ExpectedRead | None:
    """Derive a read baseline from scheduler bindings, never from the observed read table."""
    if plan.scheduled is None or not plan.request_ids or len(set(plan.request_ids)) != len(plan.request_ids):
        gap("request_mapping_unavailable")
        return None
    size = state.group_sizes[group]
    layout = plan.layout.get(group, {})
    cp = layout.get("cp_size", 1) if layout.get("sharded", True) else 1
    starts, positions = [], []
    if plan.dynamic:
        query = plan.batch.get("query_start_loc")
        tokens = plan.batch.get("positions")
        if query is None or tokens is None:
            gap("request_mapping_unavailable")
            return None
        starts, positions = as_list(query), as_list(tokens)
        if not (
            isinstance(starts, list)
            and isinstance(positions, list)
            and valid_query(starts, len(plan.request_ids), len(positions))
        ):
            gap("request_mapping_unavailable")
            return None

    tables: list[list[int]] = []
    lengths: list[int] = []
    for row, request in enumerate(plan.request_ids):
        start, count = plan.scheduled.get(request, (None, 0))
        if start is None or start < 0 or count <= 0:
            gap("scheduler_read_range_missing", request_id=request)
            return None
        if plan.dynamic:
            begin, end = starts[row : row + 2]
            if begin == end or end - begin > count or not 0 <= positions[begin] <= start:
                gap("request_mapping_unavailable", request_id=request)
                return None
            start, count = positions[begin], end - begin
        lengths.append(start + count)

    factor = size // kernel
    local_lengths = local_sequence_lengths(lengths, cp, layout.get("cp_rank", 0), layout.get("interleave", 1))
    for request, length, local in zip(plan.request_ids, lengths, local_lengths):
        groups = plan.bindings.get(request, ())
        refs = groups[group] if group < len(groups) else ()
        needed = (length + size * cp - 1) // (size * cp)
        if len(refs) < needed:
            gap("scheduler_read_blocks_missing", request_id=request)
            return ExpectedRead(None, lengths)
        tables.append(expand_blocks(refs[:needed], factor)[: (local + kernel - 1) // kernel])
    return ExpectedRead(tables, lengths)


def valid_query(starts, rows, tokens):
    return (
        len(starts) == rows + 1
        and bool(starts)
        and starts[0] == 0
        and starts == sorted(starts)
        and starts[-1] <= tokens
    )


def record_plan_only(
    state: KVCacheState, plan: AccessPlan, item: Any, scope: dict, reason: str, *, status: str = "not_applicable"
) -> None:
    """Keep observable evidence when an address invariant does not apply."""
    emit = partial(state.emit, evidence="execution_plan", **scope)
    fields = {
        name: metadata_field(item, *aliases)
        for name, aliases in {
            "slots": ("slot_mapping",),
            "block_table": ("block_tables", "block_table", "block_table_tensor"),
            "seq_lens": ("seq_lens", "seq_lens_list", "seq_lens_gpu", "seq_lens_cpu"),
        }.items()
    }
    fields = {name: None if value is None else as_list(value) for name, value in fields.items()}
    emit("kv_trace.check", status=status, reason=reason)
    emit("kv_trace.write", phase=plan.phase, slots=fields.pop("slots"))
    if any(value is not None for value in fields.values()):
        emit("kv_trace.read", **fields)


def pcp_read_table(state, plan, group, kernel, gap):
    batch = plan.parallel.get("batch") or {}
    ids = batch.get("request_ids", ())
    tables = plan.parallel.get("block_tables")
    native_kernel = plan.layout.get(group, {}).get("kernel_block_size", state.group_sizes[group])
    if kernel == native_kernel:
        return None  # Both rows are gathered from the same Worker table.
    rows = {request: row for row, request in enumerate(ids)}
    if (
        not plan.request_ids
        or len(rows) != len(ids)
        or len(set(plan.request_ids)) != len(plan.request_ids)
        or not rows.keys() >= set(plan.request_ids)
        or tables is None
        or group >= len(tables)
        or tables[group] is None
        or native_kernel % kernel
    ):
        gap("parallel_read_baseline_unavailable")
        return None

    source = as_list(tables[group])
    native_factor = state.group_sizes[group] // native_kernel
    target_factor = native_kernel // kernel
    expected = []
    for request in plan.request_ids:
        groups = plan.bindings.get(request, ())
        row = rows[request]
        count = len(groups[group]) * native_factor if group < len(groups) else 0
        if not count or row >= len(source) or not isinstance(source[row], (list, tuple)) or len(source[row]) < count:
            gap("parallel_read_baseline_unavailable", request_id=request)
            return None
        expected.append(expand_blocks(source[row][:count], target_factor))
    return expected


def audit_read(state, plan, item, layout, scope, expected_tables, expected_lengths, gap):
    rows = len(plan.request_ids) or None
    table = metadata_field(item, "block_tables", "block_table", "block_table_tensor")
    if table is not None:
        table = as_list(table[:rows])
    field, lengths, host_lengths = read_lengths(plan, item, layout)
    lengths = as_list(lengths)[:rows] if lengths is not None else None
    actual_lengths = as_list(host_lengths)[:rows] if host_lengths is not None else lengths

    checked = []
    if table is None:
        gap("metadata_read_range_missing", field="block_table")
    elif expected_tables is not None:
        if len(table) != len(expected_tables) or any(
            not isinstance(row, (list, tuple)) or len(row) < len(want) for row, want in zip(table, expected_tables)
        ):
            gap("metadata_read_range_missing", field="block_table")
        else:
            actual = [list(row[: len(want)]) for row, want in zip(table, expected_tables)]
            if actual != expected_tables:
                violation(state, scope, "read", "block_table", expected_tables=expected_tables, actual_tables=actual)
            checked.append("block_table")
    if actual_lengths is None:
        gap("metadata_read_range_missing", field=field)
    elif expected_lengths is not None:
        if len(actual_lengths) != len(expected_lengths):
            gap("metadata_read_range_missing", field=field)
        else:
            if actual_lengths != expected_lengths:
                violation(state, scope, "read", field, expected_lengths=expected_lengths, actual_lengths=actual_lengths)
            checked.append(field)

    state.emit("kv_trace.read", evidence="execution_plan", block_table=table, seq_lens=lengths, **scope)
    if checked:
        state.emit("kv_trace.check", status="checked", check="read_plan", fields=checked, **scope)


def audit_access_plan(state: KVCacheState, plan: AccessPlan, gap: Callable[..., None], *, slot: bool = True) -> None:
    """Check observed addresses and skip comparisons whose inputs are unavailable."""
    if plan.parallel:
        audit_pcp_global(state, plan, gap, slot=slot)
    if not plan.metadata:
        if not plan.parallel and plan.phase != "warmup":
            gap("execution_access_plan_missing")
        return

    expectations = {}
    for key, item in plan.metadata.items():
        group = cache_group(key)
        layout = view_layout(plan, key)
        view = dict(
            step_id=plan.step_id,
            role=plan.role,
            request_ids=plan.request_ids,
            group_id=group,
            view_id=str(key),
            full_graph=plan.full_graph,
        )
        if reason := layout.get("reason"):
            record_plan_only(state, plan, item, view, reason)
            continue
        size = state.group_sizes.get(group)
        if not size:
            record_plan_only(state, plan, item, view, "cache_layout_unavailable", status="unavailable")
            continue
        emit = partial(state.emit, evidence="execution_plan", **view)
        view_gap = partial(gap, **view)
        slots = metadata_field(item, "slot_mapping")
        slots = (
            None
            if slots is None
            else [value for row in as_list(slots) for value in (row if isinstance(row, list) else [row])]
        )
        emit("kv_trace.write", phase=plan.phase, slots=slots)
        if not slot:
            emit("kv_trace.check", status="not_applicable", check="write_plan", reason="slot_disabled")
        elif slots is None:
            view_gap("metadata_write_mapping_missing", field="slot_mapping")
        else:
            minimum = 0 if plan.allow_null_block else size
            limit = size if plan.phase == "dummy" else state.num_blocks * size
            for value in slots:
                if value != -1 and not minimum <= value < limit:
                    violation(
                        state,
                        dict(view, phase=plan.phase),
                        "write",
                        "slot_mapping",
                        slot=value,
                        expected_min=minimum,
                        expected_max=limit - 1,
                    )
                    break

        if plan.phase != "forward":
            continue
        kernel = layout.get("kernel_block_size", size)
        expected_tables, expected_lengths = None, None
        if plan.parallel:
            # PCP-local query lengths come from the same partition as its metadata.
            expected_tables = pcp_read_table(state, plan, group, kernel, view_gap)
        else:
            coords = group, kernel
            if coords not in expectations:
                expectations[coords] = expected_read(state, plan, group, kernel, view_gap)
            if expected := expectations[coords]:
                expected_tables, expected_lengths = expected.tables, expected.lengths
        audit_read(state, plan, item, layout, view, expected_tables, expected_lengths, view_gap)


def audit_pcp_global(state, plan, gap, *, slot):
    context = plan.parallel
    batch = context.get("batch") or {}
    tables = context.get("block_tables")
    slots = context.get("slot_mappings")
    tables = () if tables is None else tables
    slots = () if slots is None else slots
    if not batch:
        gap("parallel_global_batch_unavailable", step_id=plan.step_id, role=plan.role + ".global")
    metadata = {
        group: MetadataSnapshot(
            slots[group][: batch.get("num_tokens")] if group < len(slots) and slots[group] is not None else None,
            tables[group] if group < len(tables) else None,
            batch.get("seq_lens"),
        )
        for group in range(max(len(tables), len(slots)))
    }
    audit_access_plan(
        state,
        replace(
            plan,
            request_ids=batch.get("request_ids", []),
            scheduled=plan.scheduled if batch else None,
            metadata=metadata,
            batch=batch,
            parallel={},
            role=plan.role + ".global",
            view_layouts={},
        ),
        gap,
        slot=slot,
    )
