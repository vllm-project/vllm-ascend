# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Observe target attention metadata for dummy and request execution."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from functools import partial, wraps
from typing import Any, cast

from vllm_ascend.observability.kv_trace.kv_trace_config import KVTraceConfig
from vllm_ascend.observability.kv_trace.kv_trace_plan import (
    CacheLayout,
    RequestAccess,
    as_list,
    check_dummy_reads,
    check_dummy_slots,
    check_request_reads,
    check_request_writes,
    request_access,
)
from vllm_ascend.observability.kv_trace.kv_trace_state import BlockTable, bind_requests


class KVTraceError(RuntimeError):
    """A forward used conflicting KV address metadata."""


class KVTrace:
    def __init__(self, options: KVTraceConfig, runner: Any):
        from vllm.logger import logger

        self.logger = logger
        self.options = options
        self.runner = runner
        self.requests: dict[str, BlockTable] = {}
        self.layouts: dict[str, CacheLayout] = {}
        self.dummy: bool | None = None
        self.step_id = 0
        self.failure: str | None = None

    def configure(self, runner: Any) -> None:
        sizes = runner.block_tables.block_sizes
        self.layouts = {
            layer: CacheLayout.from_group(group_id, group, sizes[group_id])
            for group_id, groups in enumerate(runner.attn_groups)
            for group in groups
            for layer in group.layer_names
        }
        prepare = runner.model_state.prepare_attn
        if getattr(prepare, "_ascend_kv_trace", False):
            return

        @wraps(prepare)
        def observed(input_batch, cudagraph_mode, block_tables, slot_mappings, *args, **kwargs):
            metadata = prepare(input_batch, cudagraph_mode, block_tables, slot_mappings, *args, **kwargs)
            if self.dummy is not None:
                self.check(input_batch, slot_mappings, metadata)
            return metadata

        cast(Any, observed)._ascend_kv_trace = True
        runner.model_state.prepare_attn = observed

    @contextmanager
    def step(self, output: Any, *, dummy: bool):
        self.check_failure()
        self.step_id += 1
        if not dummy:
            bind_requests(self.requests, output)
        self.dummy = dummy
        try:
            yield
        finally:
            self.dummy = None

    def check_failure(self) -> None:
        if self.failure is not None and self.options.action == "raise":
            raise KVTraceError(f"KV Trace stopped model output: {self.failure}")

    def report(self, operation: str, field: str, *, group: int, layer: str, **details: Any) -> None:
        self.failure = f"{operation}/{field}"
        self.logger.error(
            "[KV_TRACE] kv_trace.violation phase=%s step_id=%d dp_rank=%s group_id=%d layer=%s "
            "operation=%s field=%s %s",
            "dummy" if self.dummy else "request",
            self.step_id,
            getattr(self.runner, "dp_rank", None),
            group,
            layer,
            operation,
            field,
            " ".join(f"{key}={value}" for key, value in details.items()),
        )

    def check(self, batch: Any, native_slots: Any, metadata: Any) -> None:
        tables = self.runner.block_tables
        scratch = getattr(tables, "redirect_writes_to_null_block", False)
        if self.dummy and self.options.slot:
            for group, size in enumerate(tables.block_sizes):
                report = partial(self.report, group=group, layer="native")
                check_dummy_slots(native_slots[group], size if scratch else 0, report)
        if not isinstance(metadata, dict):
            return
        # Partitioned positions may differ from scheduler coordinates. Dummy
        # padding remains checkable, since it does not depend on token positions.
        comparable = not self.dummy and tables.cp_size == 1 and getattr(self.runner, "pcp_manager", None) is None
        lengths = as_list(batch.seq_lens[: batch.num_reqs]) if comparable else []
        positions = as_list(batch.positions[: batch.num_tokens]) if comparable and self.options.slot else []
        seen = set()
        native_checked: set[int] = set()
        accesses = {}
        for layer, item in metadata.items():
            layout = self.layouts.get(layer)
            if layout is None:
                continue
            report = partial(self.report, group=layout.group, layer=layer)
            for view in (item, getattr(item, "req_metadata", None)):
                key = layout, id(view)
                if view is None or key in seen:
                    continue
                seen.add(key)
                if self.dummy:
                    self.check_dummy(view, layout, batch.num_reqs, scratch, report)
                elif comparable and layout.full_history:
                    if layout.group not in accesses:
                        accesses[layout.group] = request_access(batch, lengths, self.requests, layout)
                    access = accesses[layout.group]
                    check_request_reads(view, layout, access, report)
                    if self.options.slot and positions:
                        self.check_writes(view, layout, positions, access, report)
                        if layout.group not in native_checked:
                            native_checked.add(layout.group)
                            check_request_writes(
                                native_slots[layout.group],
                                layout.block_size,
                                positions,
                                access,
                                partial(self.report, group=layout.group, layer="native"),
                            )

    def check_dummy(
        self, view: Any, layout: CacheLayout, rows: int, scratch: bool, report: Callable[..., None]
    ) -> None:
        check_dummy_reads(view, layout, rows, report)
        if not self.options.slot or not layout.token_slots:
            return
        size = getattr(view, "storage_block_size", None) or layout.block_size
        for name in ("slot_mapping", "flat_slot_mapping"):
            slots = getattr(view, name, None)
            if slots is not None:
                check_dummy_slots(slots, size if scratch else 0, report)

    @staticmethod
    def check_writes(
        view: Any,
        layout: CacheLayout,
        positions: list[int],
        access: list[tuple[int, RequestAccess]],
        report: Callable[..., None],
    ) -> None:
        size = getattr(view, "storage_block_size", None) or layout.block_size
        if size == layout.block_size:
            for name in ("slot_mapping", "flat_slot_mapping"):
                slots = getattr(view, name, None)
                if slots is not None:
                    check_request_writes(slots, size, positions, access, report)


def install_trace(runner: Any) -> KVTrace | None:
    options = KVTraceConfig.from_vllm_config(runner.vllm_config)
    return KVTrace(options, runner) if options.enabled else None
