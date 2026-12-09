# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-decoupled stream runtime for TopK-selected Main-KV prefill over GVA layerwise AscendStore."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import numpy as np
import torch
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.logger import logger
from vllm.v1.worker.gpu.kv_connector import KVConnector

from vllm_ascend.core.selected_kv_config import selected_kv_enabled
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.direct_gva_step_controller import (
    DirectGvaStepController,
    GvaExporterFn,
    HookState,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.sparse_column_layout import (
    SparseColumnDescriptor,
    build_role_col_masks,
)
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import plan as pl


class SelectedKVCacheHook(Protocol):
    """Per-layer attention hook contract invoked by sparse attention implementations."""

    def before_attention(
        self,
        layer_name: str | None,
        topk_indices: torch.Tensor,
        main_caches: Sequence[torch.Tensor],
        *,
        block_table: torch.Tensor | None,
        num_actual_tokens: int,
        page_rows: int,
    ) -> None: ...

    def after_attention(self, layer_name: str | None) -> None: ...


@dataclass
class _RingSlot:
    """Per-step ring slot isolating async H2D staging and cross-step stream fences."""

    host_bases: torch.Tensor
    host_meta: torch.Tensor
    dev_bases: torch.Tensor
    dev_meta: torch.Tensor
    main_evs: dict[str, Any]
    attn_evs: dict[str, Any]
    h2d_ev: Any
    entry_ev: Any
    compute_done: Any
    ddr_done: Any
    ddr_fence: Any = None


@dataclass
class _ActiveStep:
    """Mutable state for one committed selected-KV forward pass."""

    ring: _RingSlot
    object_bases: torch.Tensor
    request_metadata: torch.Tensor
    prev_compute_done: Any
    total_tokens: int
    histories: list[int]
    starts: list[int]
    queries: list[int]
    max_sel_row: int
    max_hist_pages: int
    compute_stream: Any
    failed: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock)
    block_table: torch.Tensor | None = None
    current_owner: str | None = None
    current_plan: tuple[torch.Tensor, torch.Tensor] | None = None
    submitted: set[str] = field(default_factory=set)
    slots_ready: set[int] = field(default_factory=set)
    prefetched: dict[str, Any] = field(default_factory=dict)
    pending_main: dict[int, Callable[[], None]] = field(default_factory=dict)


def _make_ring_slot(
    blocks: int, mshape: tuple[int, int], layer_names: Sequence[str], dev: torch.device, h2d: Any
) -> _RingSlot:
    pin, ev = dev.type != "cpu", torch.npu.Event
    hb = torch.empty(blocks, dtype=torch.uint64, pin_memory=pin)
    hm = torch.empty(mshape, dtype=torch.int32, pin_memory=pin)
    with torch.npu.stream(h2d):
        db = torch.empty(blocks, dtype=torch.uint64, device=dev)
        dm = torch.empty(mshape, dtype=torch.int32, device=dev)
    mn = {name: ev() for name in layer_names}
    at = {name: ev() for name in layer_names}
    return _RingSlot(hb, hm, db, dm, mn, at, ev(), ev(), ev(), ev())


class SelectedKVRuntime(DirectGvaStepController):
    _abort_thread_err = "KV transfer thread did not exit during selected-KV abort"
    step: _ActiveStep | None = None

    def __init__(
        self,
        worker: Any,
        *,
        entries: Sequence[SparseColumnDescriptor],
        owner_by_layer: dict[str, str],
        device: Any,
        max_num_batched_tokens: int,
        max_num_seqs: int,
        max_model_len: int = pl.MAX_HISTORY_TOKENS,
        max_topk_width: int = pl.DEFAULT_TOPK_WIDTH,
        max_query_ratio: float = pl.DEFAULT_MAX_QUERY_RATIO,
        min_history_tokens: int = pl.DEFAULT_MIN_HISTORY_TOKENS,
        enable_prefix_caching: bool = False,
        exporter: GvaExporterFn | None = None,
    ) -> None:
        from vllm_ascend.utils import enable_custom_op

        if not entries:
            raise ValueError("Selected KV runtime requires at least one SPARSE_MAIN descriptor")
        geom = {(e.group_id, e.page_rows, e.tokens_per_row, e.sched_block_tokens) for e in entries}
        if len(geom) != 1:
            raise ValueError(f"Selected KV runtime requires uniform group/page/ratio geometry across layers: {geom}")

        dev = torch.device(device)
        if (dev.type == "npu" or exporter is None) and enable_custom_op() is False:
            raise RuntimeError("Selected KV requires compiled vllm_ascend_C custom ops")
        if dev.type == "npu" and not (
            hasattr(torch.ops._C_ascend, "selected_kv_union_plan")
            and hasattr(torch.ops._C_ascend, "selected_kv_inplace_copy")
        ):
            raise RuntimeError("Selected KV custom ops are not registered on torch.ops._C_ascend")
        pl.verify_union_layout(getattr(torch.ops, "_C_ascend", None))

        self.entries = tuple(entries)
        self.entry_by_name = {e.layer_name: e for e in self.entries}
        self.group_id = self.entries[0].group_id
        self.page_rows = self.entries[0].page_rows
        self.tokens_per_row = self.entries[0].tokens_per_row
        self.sched_block_tokens = self.entries[0].sched_block_tokens
        self.sched_block_rows = self.entries[0].sched_block_rows
        recv = worker.kv_recv_thread
        bld = recv.group_builders[self.group_id] if recv.group_builders else recv.layer_batch_builder
        self._main_col_masks = build_role_col_masks(bld, self.entries)
        self.all_ephemeral_slots = all(e.is_ephemeral_slot for e in self.entries)
        self.enable_prefix_caching = bool(enable_prefix_caching)
        if not self.all_ephemeral_slots and self.enable_prefix_caching:
            logger.warning(
                "Selected KV targets non-rotating HBM slots while enable_prefix_caching=True; "
                "Main-KV load omission will stay inactive unless prefix caching is disabled."
            )
        self.max_query_ratio = float(max_query_ratio)
        self.min_history_tokens = int(min_history_tokens)
        self.max_topk_width = int(max_topk_width)
        self.required_span = max(
            off + e.sched_block_rows * rb for e in self.entries for off, rb in zip(e.src_offsets, e.row_bytes)
        )
        self.exporter = exporter if exporter is not None else pl.load_default_exporter(worker)

        spec = pl.SelectedWorkspaceSpec.from_bounds(
            max_num_batched_tokens,
            max_num_seqs,
            max_model_len,
            topk_width=self.max_topk_width,
            page_rows=self.page_rows,
            tokens_per_row=self.tokens_per_row,
        )
        self.device = dev
        self.query_capacity = max_num_batched_tokens
        self.max_requests = spec.max_requests
        self.capacity = spec.union_capacity
        self.owner_by_layer = dict(owner_by_layer)
        names = [e.layer_name for e in self.entries]
        self._next_follower = {
            a: b for a, b in zip(names, names[1:]) if self.owner_by_layer[b] == self.owner_by_layer[a]
        }
        self.scratch = [torch.empty(s, dtype=torch.int32, device=self.device) for s in spec.scratch_shapes]
        self.outputs = [torch.empty(s, dtype=torch.int32, device=self.device) for s in spec.output_shapes]
        self._h2d_stream = torch.npu.Stream(device=self.device)
        self._copy_stream = torch.npu.Stream(device=self.device)
        nb = int(worker.num_blocks)
        ring = [
            _make_ring_slot(nb, spec.meta_shape, names, self.device, self._h2d_stream) for _ in range(pl.RING_DEPTH)
        ]
        super().__init__(worker, ring)
        self._req_max_tokens: dict[str, int | None] = {}

    def _on_fail_step_locked(self, step: _ActiveStep) -> None:
        step.pending_main.clear()

    def _cleanup_buffers(self) -> None:
        for bufs in (self.scratch, self.outputs, self._ring):
            bufs.clear()
        self._req_max_tokens.clear()

    @contextmanager
    def _guard_step(self, step: _ActiveStep) -> Iterator[None]:
        try:
            yield
        except BaseException:
            self._fail_step(step)
            raise

    def record_scheduler_requests(self, scheduler_output: Any) -> None:
        for nr in getattr(scheduler_output, "scheduled_new_reqs", None) or ():
            if isinstance(rid := getattr(nr, "req_id", None), str):
                sp = getattr(nr, "sampling_params", None)
                self._req_max_tokens[rid] = getattr(sp, "max_tokens", None) if sp is not None else None
        for rid in getattr(scheduler_output, "finished_req_ids", None) or ():
            self._req_max_tokens.pop(rid, None)

    def cleanup_finished_requests(self, finished_req_ids: set[str]) -> None:
        for rid in finished_req_ids:
            self._req_max_tokens.pop(rid, None)

    def begin_step(self) -> None:
        if self._closed:
            raise RuntimeError("Selected KV runtime is closed")
        if (
            self.step is not None
            or self._has_uncommitted_or_aborted_step
            or getattr(self, "_needs_abort_fence", False)
            or self._completed_fence is not None
        ):
            self.abort_step()
        if self.is_poisoned:
            raise RuntimeError("Selected KV runtime is poisoned after a mid-step failure")

    def _resident_req_safe(self, req: Any) -> bool:
        if self.all_ephemeral_slots:
            return True
        return getattr(req, "is_last_chunk", None) is True and self._req_max_tokens.get(req.req_id) == 1

    def bind(self, scheduler_output: Any, input_batch: Any) -> bool:
        if self._closed or self.is_poisoned:
            raise RuntimeError("Selected KV runtime is closed or poisoned")
        try:
            self.record_scheduler_requests(scheduler_output)
            meta = getattr(scheduler_output, "kv_connector_metadata", None)
            if meta is not None and not hasattr(meta, "requests"):
                sub = getattr(meta, "metadata", None)
                meta = sub[0] if isinstance(sub, (tuple, list)) and len(sub) == 1 else None
            if meta is None or input_batch is None or self.worker.next_layer_to_submit != 0:
                return False
            if not self.all_ephemeral_slots and self.enable_prefix_caching:
                return False
            with self.worker._invalid_block_ids_lock:
                if self.worker._invalid_block_ids:
                    return False
            leased = self.worker._step_leased_gva_meta
            if not leased:
                return False
            sched = dict(scheduler_output.num_scheduled_tokens)
            reqs, ids = tuple(meta.requests), tuple(input_batch.req_ids)
            req_ids = {r.req_id for r in reqs}
            id_ok = 0 < len(ids) <= self.max_requests and len(set(ids)) == len(ids) == len(reqs)
            if not id_ok or req_ids != {rid for rid, q in sched.items() if q > 0} or set(ids) != req_ids:
                return False
            starts = tuple(int(v) for v in input_batch.query_start_loc_np[: len(ids) + 1])
            b_hist = tuple(int(v) for v in input_batch.num_computed_tokens_np[: len(ids)])
            if len(starts) != len(ids) + 1 or starts[0] != 0 or not 0 < starts[-1] <= self.query_capacity:
                return False
            b_q = tuple(e - s for s, e in zip(starts, starts[1:]))
            by_id = {name: (h, q) for name, h, q in zip(ids, b_hist, b_q)}
            mr, mh = self.max_query_ratio, self.min_history_tokens
            raw_plans = (pl.classify_request(r.req_id, r.target_token_len, sched[r.req_id], mr, mh) for r in reqs)
            plans = tuple(
                p if not p.selected or self._resident_req_safe(r) else p._replace(selected=False)
                for r, p in zip(reqs, raw_plans)
            )
            if not any(p.selected for p in plans) or any(
                by_id[p.request_id] != (p.history_tokens, p.query_tokens) for p in plans
            ):
                return False
            tr = pl.trim_load_plan(
                reqs,
                plans,
                leased,
                self.required_span,
                self.entries,
                self.worker,
                self._main_col_masks,
                exporter=self.exporter,
            )
            if tr is None or tr.va_addrs is None or bool(np.any(tr.va_addrs == 0)):
                return False
            sel_idx = [i for i, name in enumerate(ids) if name in tr.selected_req_ids]
            hists_rows = [b_hist[i] // self.tokens_per_row for i in sel_idx]
            if not sel_idx or any(
                hr <= 0
                or (hr + self.page_rows - 1) // self.page_rows > pl.MAX_TABLE_COLUMNS
                or min(hr, self.max_topk_width * b_q[i]) > self.capacity
                for i, hr in zip(sel_idx, hists_rows)
            ):
                return False
            sel_starts, qs = [starts[i] for i in sel_idx], [b_q[i] for i in sel_idx]
            meta_rows = np.column_stack((sel_idx, hists_rows, sel_starts, qs)).astype(np.int32)
            cand_tasks = pl.build_trimmed_load_tasks(self.worker.layer_load_tasks, tr.replacements, self.entries)
        except Exception as exc:
            logger.warning_once("Selected KV prefill declined step and fell back to native SDMA load: %s", exc)
            return False

        ring = self._acquire_ring_slot()
        n_sel = len(sel_idx)
        hb, db = ring.host_bases[: tr.domain], ring.dev_bases[: tr.domain]
        hm, dm = ring.host_meta[:n_sel], ring.dev_meta[:n_sel]
        hb.zero_()
        hb.numpy()[tr.ids], hm.numpy()[:] = tr.va_addrs, meta_rows
        with torch.npu.stream(self._h2d_stream):
            db.copy_(hb, non_blocking=True)
            dm.copy_(hm, non_blocking=True)
            ring.h2d_ev.record(self._h2d_stream)
        cur = torch.npu.current_stream()
        ring.entry_ev.record(cur)
        max_pg = max((hr + self.page_rows - 1) // self.page_rows for hr in hists_rows)
        self.worker.layer_load_tasks = cand_tasks
        self.step = _ActiveStep(
            ring=ring,
            object_bases=db,
            request_metadata=dm,
            prev_compute_done=self._prev_compute_done,
            total_tokens=starts[-1],
            histories=hists_rows,
            starts=sel_starts,
            queries=qs,
            max_sel_row=max(sel_idx),
            max_hist_pages=max_pg,
            compute_stream=cur.npu_stream,
        )
        self._state = HookState.READY
        return True

    def _release_main_slot(self, step: _ActiveStep, local_layer: int) -> None:
        if step.failed or self.step is not step:
            return
        step.slots_ready.add(local_layer)
        if (submit := step.pending_main.pop(local_layer, None)) is not None:
            with self._guard_step(step):
                submit()

    def on_layer_load_ready(self, local_layer: int) -> None:
        if (step := self.step) is None:
            if self._has_uncommitted_or_aborted_step:
                raise RuntimeError("Selected KV step has failed")
            return
        with step.lock:
            if step.failed:
                raise RuntimeError("Selected KV step has failed")
            self._release_main_slot(step, local_layer)

    def _run_main_copy(
        self,
        step: _ActiveStep,
        plan: tuple[torch.Tensor, torch.Tensor],
        name: str,
        stream: Any,
        *,
        record: bool = False,
    ) -> Any:
        assert step.block_table is not None
        entry = self.entry_by_name[name]
        torch.ops._C_ascend.selected_kv_inplace_copy(
            plan[0],
            plan[1],
            step.object_bases,
            step.request_metadata,
            step.block_table,
            list(entry.caches),
            list(entry.src_offsets),
            list(entry.row_bytes),
            list(entry.dst_block_strides),
            entry.page_rows,
            entry.block_scale,
        )
        if not record:
            return None
        (ev := step.ring.main_evs[name]).record(stream)
        return ev

    def before_attention(
        self,
        layer_name: str | None,
        topk_indices: torch.Tensor,
        main_caches: Sequence[torch.Tensor],
        *,
        block_table: torch.Tensor | None,
        num_actual_tokens: int,
        page_rows: int,
    ) -> None:
        name = layer_name or ""
        if not self._closed and self.step is not None and name in self.entry_by_name:
            self.load_layer(
                name,
                topk_indices,
                main_caches,
                block_table=block_table,
                num_actual_tokens=num_actual_tokens,
                page_rows=page_rows,
            )

    def after_attention(self, layer_name: str | None) -> None:
        name = layer_name or ""
        if not self._closed and self.step is not None and name in self.entry_by_name:
            self.prefetch_next(name)

    def load_layer(
        self,
        name: str,
        topk: torch.Tensor,
        main_caches: Sequence[torch.Tensor],
        *,
        block_table: torch.Tensor | None,
        num_actual_tokens: int,
        page_rows: int,
    ) -> None:
        s = self.step
        if self._closed or s is None or name not in self.entry_by_name or name in s.submitted:
            raise RuntimeError("Selected attention layer is inactive, missing, or duplicated")
        entry = self.entry_by_name[name]
        with self._guard_step(s):
            if (int(num_actual_tokens), int(page_rows)) != (s.total_tokens, entry.page_rows):
                raise ValueError("Selected loading requires matching token count and page_rows")
            if len(main_caches) != len(entry.caches) or any(
                main_caches[c].data_ptr() != entry.caches[c].data_ptr() for c in range(len(entry.caches))
            ):
                raise ValueError(f"Selected layer {name!r} received an unexpected main cache view")
            stream = torch.npu.current_stream()
            if stream.npu_stream != s.compute_stream:
                raise ValueError("Selected execution must stay on its bound compute stream")
            if not s.submitted:
                if (
                    not isinstance(block_table, torch.Tensor)
                    or (block_table.device, block_table.dtype, block_table.ndim) != (self.device, torch.int32, 2)
                    or block_table.shape[0] <= s.max_sel_row
                    or block_table.shape[1] < s.max_hist_pages
                    or block_table.stride(1) != 1
                ):
                    raise ValueError("Selected loading requires a 2D int32 block_table covering selected history")
                s.block_table = block_table
                stream.wait_event(s.ring.h2d_ev)
                stream.wait_event(s.ring.entry_ev)
                if s.prev_compute_done is not None:
                    stream.wait_event(s.prev_compute_done)
            elif block_table is not s.block_table and (
                not isinstance(block_table, torch.Tensor)
                or s.block_table is None
                or (block_table.data_ptr(), block_table.shape, block_table.stride())
                != (s.block_table.data_ptr(), s.block_table.shape, s.block_table.stride())
            ):
                raise ValueError("Selected loading requires a stable block_table across target sparse layers")

            owner = self.owner_by_layer[name]
            if s.current_owner != owner:
                if (
                    not isinstance(topk, torch.Tensor)
                    or not (topk.ndim == 2 or (topk.ndim == 3 and topk.shape[1] == 1))
                    or not (0 < topk.shape[-1] <= self.max_topk_width)
                ):
                    raise ValueError(
                        "Selected loading requires a [T, K] or [T, 1, K] topk tensor within max_topk_width"
                    )
                cnt = len(s.histories)
                u_args: tuple[Any, ...] = (
                    topk,
                    self.scratch,
                    self.outputs,
                    s.histories,
                    s.starts,
                    s.queries,
                    self.capacity,
                    entry.page_rows,
                )
                if entry.tokens_per_row != 1:
                    u_args = (*u_args, entry.tokens_per_row)
                torch.ops._C_ascend.selected_kv_union_plan(*u_args)
                s.current_plan, s.current_owner = (self.outputs[0][:cnt], self.outputs[1][:cnt]), owner
                self._run_main_copy(s, s.current_plan, name, stream)
            else:
                with s.lock:
                    if s.current_plan is None or name not in s.prefetched:
                        raise RuntimeError("Selected follower ran before its owner plan or prefetch")
                    pref_ev = s.prefetched[name]
                    if pref_ev is None:
                        s.pending_main.pop(entry.local_layer, None)
                if pref_ev is not None:
                    stream.wait_event(pref_ev)
                else:
                    assert s.current_plan is not None
                    self._run_main_copy(s, s.current_plan, name, stream)

            s.submitted.add(name)
            if len(s.submitted) == len(self.entry_by_name):
                s.ring.ddr_done.record(stream)

    def prefetch_next(self, name: str) -> None:
        if self._closed or (step := self.step) is None:
            raise RuntimeError("Stale or inactive selected attention step")
        with self._guard_step(step):
            if (following := self._next_follower.get(name)) is None:
                return
            stream = torch.npu.current_stream()
            if stream.npu_stream != step.compute_stream or step.current_plan is None or step.block_table is None:
                raise RuntimeError("Follower prefetch requires an active owner plan on the bound compute stream")
            attn_done = step.ring.attn_evs[name]
            foll_entry = self.entry_by_name[following]
            foll_id, plan = foll_entry.local_layer, step.current_plan
            c_cur, c_foll = self.entry_by_name[name].caches[0], foll_entry.caches[0]
            aliases_cur = (
                c_foll.untyped_storage().data_ptr() == c_cur.untyped_storage().data_ptr()
                and c_foll.data_ptr() == c_cur.data_ptr()
            )
            attn_done.record(stream)
            step.prefetched[following] = None

            def submit() -> None:
                cs = self._copy_stream
                with torch.npu.stream(cs):
                    cs.wait_event(attn_done)
                    cs.wait_event(step.ring.entry_ev)
                    if step.prev_compute_done is not None:
                        cs.wait_event(step.prev_compute_done)
                    step.prefetched[following] = self._run_main_copy(step, plan, following, cs, record=True)

            with step.lock:
                if foll_id in step.pending_main:
                    raise RuntimeError("Duplicate selected main prefetch")
                step.pending_main[foll_id] = submit
                if foll_id in step.slots_ready or (not aliases_cur and self._is_recv_layer_ready(foll_id)):
                    self._release_main_slot(step, foll_id)

    def finish(self, *, failed: bool = False) -> None:
        if (step := self.step) is None:
            if not failed and self._has_uncommitted_or_aborted_step:
                raise RuntimeError("Selected KV step has failed")
            return
        if failed or step.submitted != self.entry_by_name.keys():
            self._fail_step(step)
            if not failed:
                raise RuntimeError("Selected execution did not submit every target sparse layer")
            return
        with self._guard_step(step):
            stream = torch.npu.current_stream()
            if stream.npu_stream != step.compute_stream:
                raise RuntimeError("Selected completion must stay on its bound compute stream")
            with step.lock:
                if step.pending_main:
                    raise RuntimeError("Selected main prefetches were never released")
                step.ring.compute_done.record(stream)
                self._completed_fence, self.step = (step.ring, step.ring.compute_done), None


class SelectedKVConnector(KVConnector):
    def __init__(self, connector: KVConnector, runtime: SelectedKVRuntime) -> None:
        self._connector, self._runtime, self._disabled = connector, runtime, False

    def set_disabled(self, disabled: bool) -> None:
        self._disabled = disabled
        if disabled:
            self._runtime.abort_step()
        self._connector.set_disabled(disabled)

    def reset_capture_state(self) -> None:
        self._runtime.abort_step()
        self._connector.reset_capture_state()

    def pre_forward(self, scheduler_output: Any, *args: Any, **kwargs: Any) -> None:
        self._runtime.record_scheduler_requests(scheduler_output)
        try:
            if not self._disabled:
                self._runtime.begin_step()
            self._connector.pre_forward(scheduler_output, *args, **kwargs)
            if not self._disabled:
                batch = kwargs.get("input_batch") if "input_batch" in kwargs else (args[0] if args else None)
                self._runtime.bind(scheduler_output, batch)
        except BaseException:
            if not self._disabled:
                self._runtime.abort_step()
            raise

    def finish_forward(self) -> None:
        try:
            if not self._disabled:
                self._runtime.finish()
        finally:
            self._connector.finish_forward()

    def post_forward(self, finished_req_ids: set[str], *args: Any, **kwargs: Any) -> Any:
        try:
            return self._connector.post_forward(finished_req_ids, *args, **kwargs)
        finally:
            self._runtime.cleanup_finished_requests(finished_req_ids)

    def finalize_step(self) -> None:
        self._connector.finalize_step()

    def no_forward(self, scheduler_output: Any) -> Any:
        self._runtime.record_scheduler_requests(scheduler_output)
        self._runtime.abort_step()
        return cast("Any", self._connector.no_forward(scheduler_output))

    def close(self) -> None:
        try:
            self._runtime.close()
        finally:
            if callable(inner_close := getattr(self._connector, "close", None)):
                inner_close()


def _resolve_layerwise_pool_worker(connector: Any) -> Any:
    pw = getattr(connector, "connector_worker", None)
    if callable(getattr(pw, "attach_direct_step_hook", None)):
        return pw
    children = getattr(connector, "_connectors", None)
    if isinstance(children, (list, tuple)) and len(children) == 1:
        pw = getattr(children[0], "connector_worker", None)
        if callable(getattr(pw, "attach_direct_step_hook", None)):
            return pw
    return None


def start_selected_kv(runner: Any, kv_cache_config: Any) -> None:
    if not selected_kv_enabled(runner.ascend_config):
        return
    budget = getattr(runner, "selected_kv_budget", None)
    if getattr(runner, "_selected_kv_runtime", None) is not None or budget is None:
        raise RuntimeError("Selected KV must be budgeted once and started exactly once")
    pw = _resolve_layerwise_pool_worker(get_kv_transfer_group())
    if pw is None or getattr(pw, "selected_kv_runtime", None) is not None:
        raise RuntimeError("Selected KV requires an unattached GVA LayerwiseKVPoolWorker")

    ctx = runner.compilation_config.static_forward_context
    kv_caches = {k: v.kv_cache for k, v in ctx.items() if getattr(v, "kv_cache", None) is not None}
    tensors = (t for vals in kv_caches.values() for t in (vals if isinstance(vals, (tuple, list)) else (vals,)))
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors if t.numel() > 0}
    budget.validate(kv_cache_config.num_blocks, sum(storages.values()) if storages else None)
    entries, owners, topk_w = pl.discover_selected_main_entries(runner, pw, kv_cache_config)
    impls = [ctx[e.layer_name].impl for e in entries]

    s = runner.vllm_config.scheduler_config
    scfg = runner.ascend_config.selected_kv_config
    ratio = pl.DEFAULT_MAX_QUERY_RATIO if scfg.max_query_ratio is None else scfg.max_query_ratio
    min_h = pl.DEFAULT_MIN_HISTORY_TOKENS if scfg.min_history_tokens is None else scfg.min_history_tokens
    prefix_caching = bool(getattr(getattr(runner.vllm_config, "cache_config", None), "enable_prefix_caching", False))
    rt = SelectedKVRuntime(
        pw,
        entries=entries,
        owner_by_layer=owners,
        device=runner.device,
        max_num_batched_tokens=s.max_num_batched_tokens,
        max_num_seqs=s.max_num_seqs,
        max_model_len=runner.vllm_config.model_config.max_model_len,
        max_topk_width=topk_w,
        max_query_ratio=ratio,
        min_history_tokens=min_h,
        enable_prefix_caching=prefix_caching,
    )
    pw.attach_direct_step_hook(rt)
    pw.selected_kv_runtime = rt
    for impl in impls:
        impl.selected_kv_cache_hook = rt
    runner._selected_kv_runtime, runner.kv_connector = rt, SelectedKVConnector(runner.kv_connector, rt)
    logger.info(
        "Selected KV initialized on %d sparse layers (ephemeral_slots=%s, page_rows=%d, ratio=%d, max_topk_width=%d)",
        len(entries),
        rt.all_ephemeral_slots,
        rt.page_rows,
        rt.tokens_per_row,
        rt.max_topk_width,
    )


def _splice_out_selected_connector(root: Any, rt: SelectedKVRuntime) -> Any:
    if isinstance(root, SelectedKVConnector) and root._runtime is rt:
        return root._connector
    cur = root
    seen: set[int] = {id(cur)}
    while "_connector" in getattr(cur, "__dict__", {}) and (inner := cur._connector) is not None:
        if isinstance(inner, SelectedKVConnector) and inner._runtime is rt:
            cur._connector = inner._connector
            break
        if id(inner) in seen:
            break
        seen.add(id(inner))
        cur = inner
    return root


def stop_selected_kv(runner: Any) -> None:
    if (rt := getattr(runner, "_selected_kv_runtime", None)) is not None:
        ctx = getattr(getattr(runner, "compilation_config", None), "static_forward_context", None) or {}
        for name in rt.entry_by_name:
            impl = getattr(ctx.get(name), "impl", None)
            if impl is not None and getattr(impl, "selected_kv_cache_hook", None) is rt:
                impl.selected_kv_cache_hook = None
        if (conn := getattr(runner, "kv_connector", None)) is not None:
            runner.kv_connector = _splice_out_selected_connector(conn, rt)
        pw = rt.worker
        try:
            rt.close()
        finally:
            pw.detach_direct_step_hook(rt)
            if getattr(pw, "selected_kv_runtime", None) is rt:
                pw.selected_kv_runtime = None
            runner._selected_kv_runtime = None
