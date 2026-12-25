# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stream runtime and SFA bindings for TopK-selected prefill on reused AscendStore slots."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple, cast

import numpy as np
import torch
from numpy.typing import NDArray
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.logger import logger
from vllm.v1.worker.gpu.kv_connector import KVConnector

from vllm_ascend.ascend_config import SelectedKVConfig
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill import plan as pl
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill.spec import (
    MAX_PAGE_ROWS,
    OBJECT_BASE_BYTES_PER_BLOCK,
    RING_DEPTH,
    SelectedWorkspaceSpec,
    SparseColumnDescriptor,
    discover_selected_main_entries,
    is_supported_sfa,
    load_selected_kv_ops,
)
from vllm_ascend.distributed.kv_transfer.selected_kv_prefill.store import (
    _THREAD_JOIN_TIMEOUT_S,
    stop_layerwise_transfer_threads,
)


class HookState(IntEnum):
    """Lifecycle and fence state machine for direct GVA device reads.

    - ``READY``: Healthy; idle between steps or executing a published step.
    - ``ABORTED``: Step interrupted after staging began; requires device sync before lease reclamation or reuse.
    - ``STOPPED_SYNCED``: Transfer threads were stopped during abort and device sync succeeded; safe to retire leases.
    - ``POISONED_UNSYNCED``: Terminal fail-closed state when a fence wait, thread join, or ``npu.synchronize()`` fails
      and device read completion cannot be proved; refuses to release leases, buffers, or bindings to prevent UAF.
    - ``CLOSED``: Cleanly synchronized and torn down; device workspace and ring slots released.
    """

    READY = 0
    ABORTED = 1
    STOPPED_SYNCED = 2
    POISONED_UNSYNCED = 3
    CLOSED = 4


class StepFenceHandoff(NamedTuple):
    """Only a committed DDR read can defer its lease with an event."""

    step_committed: bool
    ddr_done_fence: Any = None


def _safe_resolve(p: Path) -> Path | None:
    try:
        return p.resolve(strict=True)
    except OSError:
        return None


def hybm_candidate_paths(pool_worker: Any) -> list[str]:
    """Locate loaded ``libmf_hybm_core.so`` candidate paths from the active MemCache store."""
    if (raw := getattr(getattr(pool_worker, "m_store", None), "store", None)) is None:
        raise RuntimeError("Direct GVA UVA mapping requires an initialized MemcacheBackend store")
    module_name = getattr(type(raw), "__module__", None)
    if not isinstance(module_name, str) or not (package := module_name.partition(".")[0]) or package == "builtins":
        return []
    sdk_packages = ("memcache_hybrid", "memfabric_hybrid")
    refs = {package} | {
        name.partition(".")[0]
        for obj in getattr(raw, "__dict__", {}).values()
        if isinstance(name := getattr(type(obj), "__module__", None), str)
    }
    if hasattr(store_mod := sys.modules.get(module_name), "__dict__"):
        refs.update(m.__name__.partition(".")[0] for m in vars(store_mod).values() if isinstance(m, ModuleType))
    is_hybm = bool(refs.intersection(sdk_packages))

    ext_paths: list[str] = []
    search_dirs: list[Path] = []
    loaded = tuple(sys.modules.items())
    for root in dict.fromkeys((package, *sdk_packages)):
        if root != package and not is_hybm:
            break
        for key, mod in sorted((k, m) for k, m in loaded if k == root or k.startswith(f"{root}.")):
            if not isinstance(filename := getattr(mod, "__file__", None), str) or not filename:
                continue
            path, resolved = Path(filename), _safe_resolve(Path(filename))
            dirs = (path.parent,) if resolved is None else (path.parent, resolved.parent)
            is_hybm = is_hybm or any(d.name in sdk_packages for d in dirs)
            if path.suffix in (".so", ".dylib") or ".so." in path.name:
                ext_paths.extend((filename, *(str(r) for r in (resolved,) if r is not None)))
            if key in (root, module_name):
                search_dirs.extend(dirs)
    lib = "libmf_hybm_core.so"
    rels = (f"lib/{lib}", lib, *(f"../memfabric_hybrid/lib/{lib}" for _ in (1,) if is_hybm))
    lib_paths: list[str] = []
    for d in dict.fromkeys(search_dirs):
        for rel in rels:
            if not rel.startswith(".."):
                lib_paths.append(str(d / rel))
            if (resolved := _safe_resolve(d / rel)) is not None:
                lib_paths.append(str(resolved))
    sonames = (lib,) if is_hybm and (ext_paths or lib_paths) else ()
    return list(dict.fromkeys((*ext_paths, *lib_paths, *sonames)))


def bind_default_gva_exporter(pool_worker: Any) -> pl.GvaExporterFn:
    """Load ``libselected_kv.so``, bind ``libmf_hybm_core.so`` once, and return a 4-arg numpy GVA->UVA exporter."""
    if not (cands := hybm_candidate_paths(pool_worker)):
        raise RuntimeError("Direct GVA loading requires the initialized native HyBM SDK (libmf_hybm_core.so)")
    kops = load_selected_kv_ops()
    kops.selected_kv_bind_hybm(cands)
    export_op = kops.selected_kv_export_bases

    def _export(
        gvas: NDArray[np.uint64],
        sizes: NDArray[np.uint64],
        span: int,
        allow_unmapped: bool,
    ) -> NDArray[np.uint64]:
        return export_op(torch.from_numpy(gvas), torch.from_numpy(sizes), int(span), bool(allow_unmapped)).numpy()

    return _export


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
    compute_done: Any
    ddr_done: Any
    ddr_fence: Any = None


@dataclass
class _Follower:
    entry: SparseColumnDescriptor
    attention_done: Any
    copy_done: Any = None


@dataclass
class _ActiveStep:
    """Mutable state for one committed selected-KV forward pass."""

    ring: _RingSlot
    object_bases: torch.Tensor
    request_metadata: torch.Tensor
    host: pl.HostRequests
    compute_stream: Any
    plan: tuple[torch.Tensor, torch.Tensor]
    omitted_ids: NDArray[np.int64]
    read_lease_expired: bool = False
    block_table: torch.Tensor | None = None
    cursor: int = 0
    in_attention: bool = False
    slots_ready: set[int] = field(default_factory=set)
    follower: _Follower | None = None


def _make_ring_slot(
    blocks: int,
    mshape: tuple[int, int],
    followers: dict[str, tuple[SparseColumnDescriptor, bool]],
    dev: torch.device,
    h2d: Any,
) -> _RingSlot:
    pin, ev = dev.type != "cpu", torch.npu.Event
    hb = torch.empty(blocks, dtype=torch.uint64, pin_memory=pin)
    hm = torch.empty(mshape, dtype=torch.int32, pin_memory=pin)
    with torch.npu.stream(h2d):
        db = torch.empty(blocks, dtype=torch.uint64, device=dev)
        dm = torch.empty(mshape, dtype=torch.int32, device=dev)
    mn = {entry.layer_name: ev() for entry, _ in followers.values()}
    at = {name: ev() for name in followers}
    return _RingSlot(hb, hm, db, dm, mn, at, ev(), ev(), ev())


class SelectedKVRuntime:
    """Stage selected loads and hand DDR and compute completion fences to the layerwise worker."""

    def __init__(
        self,
        pool_worker: Any,
        *,
        entries: Sequence[SparseColumnDescriptor],
        owner_by_layer: dict[str, str],
        device: Any,
        workspace: SelectedWorkspaceSpec,
        max_query_ratio: float,
        min_history_tokens: int,
        exporter: pl.GvaExporterFn | None = None,
    ) -> None:
        self.entries = tuple(entries)
        geom = {(e.group_id, e.page_rows, e.block_scale, e.sched_block_tokens) for e in self.entries}
        if len(geom) != 1:
            raise ValueError(f"Selected KV requires nonempty layers with uniform group/page geometry: {geom}")
        group_id, self.page_rows, scale, tokens = geom.pop()
        if not 0 < self.page_rows <= MAX_PAGE_ROWS or scale <= 0 or scale * self.page_rows != tokens:
            raise ValueError("Selected KV registered page geometry exceeds kernel limits")

        nb = int(pool_worker.num_blocks)
        dev = torch.device(device)
        builder = pool_worker.kv_recv_thread.group_builders[group_id]
        self._planner = pl.StepPlanner(
            entries=self.entries,
            main_col_masks=pl.build_main_col_masks(builder, self.entries),
            workspace=workspace,
            required_span=max(
                off + e.sched_block_tokens * rb for e in self.entries for off, rb in zip(e.src_offsets, e.row_bytes)
            ),
            max_query_ratio=max_query_ratio,
            min_history_tokens=min_history_tokens,
        )
        # Default GVA binding loads and verifies libselected_kv.so before workspace allocation.
        self.exporter = exporter if exporter is not None else bind_default_gva_exporter(pool_worker)
        self.device = dev
        self.max_topk_width = workspace.topk_width
        self.capacity = workspace.union_capacity
        self._followers = {
            a.layer_name: (b, any(c.data_ptr() == d.data_ptr() for c in a.caches for d in b.caches))
            for a, b in zip(self.entries, self.entries[1:])
            if owner_by_layer[a.layer_name] == owner_by_layer[b.layer_name]
        }
        self.scratch = [torch.empty(s, dtype=torch.int32, device=self.device) for s in workspace.scratch_shapes]
        self.outputs = [torch.empty(s, dtype=torch.int32, device=self.device) for s in workspace.output_shapes]
        self._h2d_stream = torch.npu.Stream(device=self.device)
        self._copy_stream = torch.npu.Stream(device=self.device) if self._followers else None
        self.pool_worker = pool_worker
        self._ring = [
            _make_ring_slot(nb, workspace.meta_shape, self._followers, dev, self._h2d_stream) for _ in range(RING_DEPTH)
        ]
        self._step_seq = 0
        self._state = HookState.READY
        self._attention_bindings: list[Callable[[], None]] = []
        self.step: _ActiveStep | None = None
        self._completed_slot: _RingSlot | None = None
        self._prev_compute_done: Any = None

    @property
    def _closed(self) -> bool:
        return self._state == HookState.CLOSED

    @property
    def is_unsynced(self) -> bool:
        return self._state == HookState.POISONED_UNSYNCED

    @property
    def has_unretired_step(self) -> bool:
        return self.step is not None or self._completed_slot is not None or self._state != HookState.READY

    def fail_handoff(self) -> None:
        # Keep the step and all buffers alive when completion cannot be proved.
        self._state = HookState.POISONED_UNSYNCED
        self.pool_worker._direct_reads_unsynced = True

    def begin_step(self) -> None:
        self.pool_worker._require_active_transfers()
        if self.step is not None or self._completed_slot is not None or self._state == HookState.ABORTED:
            self.abort_step()
        if self._state != HookState.READY:
            raise RuntimeError("Direct GVA runtime is closed or poisoned")

    def _wait(self, event: Any) -> None:
        if event is not None:
            try:
                event.synchronize()
            except BaseException:
                self.fail_handoff()
                raise

    def fence_before_initial_recv_submit(self) -> None:
        self._wait(self._prev_compute_done)
        self._prev_compute_done = None

    def _acquire_ring_slot(self) -> _RingSlot:
        ring = self._ring[self._step_seq % RING_DEPTH]
        self._wait(ring.ddr_fence)
        ring.ddr_fence = None
        self._step_seq += 1
        # An exception after the first H2D enqueue also requires an abort fence.
        self._state = HookState.ABORTED
        return ring

    def _synchronize(self, *, closing: bool = False) -> None:
        active = self.step is not None or self._state == HookState.ABORTED
        stopped = self._state == HookState.STOPPED_SYNCED
        self._state = HookState.ABORTED
        try:
            if active and (closing or self.pool_worker.next_layer_to_submit):
                stopped = bool(
                    stop_layerwise_transfer_threads(
                        self.pool_worker,
                        _THREAD_JOIN_TIMEOUT_S,
                        "KV transfer thread did not exit during direct GVA abort",
                    )
                )
            torch.npu.synchronize()
        except BaseException:
            self.fail_handoff()
            raise
        self.step = self._completed_slot = self._prev_compute_done = None
        for slot in self._ring:
            slot.ddr_fence = None
        if not closing:
            self._state = HookState.STOPPED_SYNCED if stopped else HookState.READY

    def take_step_fence(self, *, aborting: bool = False) -> StepFenceHandoff:
        if self._closed or self.is_unsynced or self._state == HookState.STOPPED_SYNCED:
            return StepFenceHandoff(False)
        if self.step is not None or self._state != HookState.READY or (aborting and self._completed_slot is not None):
            self._synchronize()
            return StepFenceHandoff(False)
        slot, self._completed_slot = self._completed_slot, None
        if slot is None:
            return StepFenceHandoff(True)
        # DDR completion covers the slot and leases. Compute completion guards
        # HBM reuse by the next step, even if that step uses only native SDMA.
        slot.ddr_fence = slot.ddr_done
        self._prev_compute_done = slot.compute_done
        return StepFenceHandoff(True, slot.ddr_done)

    def abort_step(self) -> None:
        if not self.is_unsynced:
            self.pool_worker.reclaim_aborted_step_leases()

    def close(self) -> None:
        if self._closed or self.is_unsynced:
            return
        self._synchronize(closing=True)
        self.scratch.clear()
        self.outputs.clear()
        self._ring.clear()
        self._state = HookState.CLOSED

    def _require_ready_when_idle(self) -> None:
        if self._state != HookState.READY:
            raise RuntimeError("Selected KV step has failed or is stale")

    @contextmanager
    def _guard_step(self, step: _ActiveStep | None) -> Iterator[_ActiveStep]:
        if self._state != HookState.READY or step is None or self.step is not step:
            raise RuntimeError("Selected KV step has failed or is stale")
        try:
            yield step
        except BaseException:
            if not self.is_unsynced:
                self._state = HookState.ABORTED
            raise

    def _require_unfailed_transfers(self) -> None:
        pool_worker = self.pool_worker
        pool_worker._require_active_transfers()
        for thread in (pool_worker.kv_recv_thread, pool_worker.kv_send_thread):
            if thread is not None:
                thread.raise_if_failed()
        if pool_worker._step_cancelled.is_set():
            raise RuntimeError("Layerwise load aborted")

    def _can_publish(self) -> bool:
        if self.pool_worker.is_read_lease_live():
            return True
        logger.warning_once("Selected KV read lease expired or missing before publication, using native SDMA")
        return False

    def bind(self, scheduler_output: Any, input_batch: Any) -> bool:
        pool_worker = self.pool_worker
        pool_worker._require_active_transfers()
        if self._state != HookState.READY or self.step is not None or self._completed_slot is not None:
            raise RuntimeError("Selected KV runtime is not ready for binding")
        self._require_unfailed_transfers()
        try:
            if pool_worker.next_layer_to_submit != 0:
                return False
            if pool_worker.has_preparation_load_errors():
                return False
            leased = pool_worker._step_leased_gva_meta
            if not leased or not self._can_publish():
                return False
            candidate = self._planner.prepare(scheduler_output, input_batch, pool_worker, leased, self.exporter)
        except Exception as exc:
            # Fatal transfer errors and hard cancellation also preclude native fallback.
            self._require_unfailed_transfers()
            logger.warning_once("Selected KV prefill declined step and fell back to native SDMA load: %s", exc)
            return False

        self._require_unfailed_transfers()
        if not self._can_publish() or candidate is None:
            return False
        return self._publish(candidate)

    def _publish(self, candidate: pl.PreparedStep) -> bool:
        ring = self._acquire_ring_slot()
        host = candidate.host
        n_sel = len(host.indices)
        hb, db = ring.host_bases[: candidate.domain], ring.dev_bases[: candidate.domain]
        hm, dm = ring.host_meta[:n_sel], ring.dev_meta[:n_sel]
        hb.zero_()
        hb.numpy()[candidate.ids] = candidate.va_addrs
        hm.numpy().T[:] = host.indices, host.histories, host.starts, host.queries
        with torch.npu.stream(self._h2d_stream):
            db.copy_(hb, non_blocking=True)
            dm.copy_(hm, non_blocking=True)
            ring.h2d_ev.record(self._h2d_stream)
        step = _ActiveStep(
            ring=ring,
            object_bases=db,
            request_metadata=dm,
            plan=(self.outputs[0][:n_sel], self.outputs[1][:n_sel]),
            omitted_ids=candidate.ids,
            host=host,
            compute_stream=torch.npu.current_stream().npu_stream,
        )
        # Ring reuse and staging can outlive the lease. Only H2D has touched
        # this slot, so the native loads and previous compute fence stay intact.
        self._require_unfailed_transfers()
        if not self._can_publish():
            self._wait(ring.h2d_ev)
            self._require_unfailed_transfers()
            self._state = HookState.READY
            return False
        self.pool_worker.layer_load_tasks = candidate.loads
        self.step = step
        self._state = HookState.READY
        return True

    def _can_read(self, step: _ActiveStep, layer: int) -> bool:
        """Check new direct reads only. A published omission cannot revert to SDMA."""
        self._require_unfailed_transfers()
        if step.read_lease_expired or self.pool_worker.is_layer_get_failed(layer):
            return False
        if self.pool_worker.is_read_lease_live():
            return True
        step.read_lease_expired = True
        self.pool_worker.record_expired_read_lease(step.omitted_ids, layer)
        return False

    def _copy_main(self, step: _ActiveStep, entry: SparseColumnDescriptor) -> None:
        # The owner union or follower stream wait can outlive the lease.
        if not self._can_read(step, entry.local_layer):
            return
        torch.ops._C_ascend_selected_kv_v1.selected_kv_inplace_copy(
            *step.plan,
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

    def _submit_follower(self, step: _ActiveStep, follower: _Follower) -> None:
        # attention_done transitively covers the owner's union, H2D and prior
        # compute fence. Never write the next slot before its SDMA release.
        stream = self._copy_stream
        assert stream is not None
        with torch.npu.stream(stream):
            stream.wait_event(follower.attention_done)
            self._copy_main(step, follower.entry)
            # Join the queued wait even if the lease expired before the copy.
            follower.copy_done = step.ring.main_evs[follower.entry.layer_name]
            follower.copy_done.record(stream)

    def _is_transfer_healthy(self, layer: int) -> bool:
        w = self.pool_worker
        recv = w.kv_recv_thread
        return (
            not w._transfers_stopped
            and not w._direct_reads_unsynced
            and not w._step_cancelled.is_set()
            and (recv is None or not recv.is_fatal_or_cancelled())
            and not w.is_layer_get_failed(layer)
        )

    def on_layer_load_ready(self, local_layer: int) -> None:
        # Dual-trigger path B (SDMA finishes after owner attention): once wait_for_layer_load confirms
        # local_layer's HBM slot is ready, launch any pending shared-owner follower copy on _copy_stream.
        if (step := self.step) is None:
            self._require_ready_when_idle()
            return
        with self._guard_step(step):
            if step.read_lease_expired or not self._is_transfer_healthy(local_layer):
                return
            step.slots_ready.add(local_layer)
            f = step.follower
            if (
                f is not None
                and f.entry.local_layer == local_layer
                and f.copy_done is None
                and self._can_read(step, local_layer)
            ):
                self._submit_follower(step, f)

    def _recv_ready(self, layer: int) -> bool:
        w = self.pool_worker
        if not w.layer_load_tasks[layer] and layer not in w.prefetch_layer_map:
            return self._is_transfer_healthy(layer)
        return (
            layer < w.next_layer_to_submit
            and w.layer_load_finished_events is not None
            and w.layer_load_finished_events[layer].is_set()
            and w.kv_recv_thread is not None
            and self._is_transfer_healthy(layer)
        )

    @staticmethod
    def _compute_stream(step: _ActiveStep) -> Any:
        stream = torch.npu.current_stream()
        if stream.npu_stream != step.compute_stream:
            raise ValueError("Selected execution must stay on its bound compute stream")
        return stream

    def before_attention(
        self,
        layer_name: str | None,
        topk_indices: torch.Tensor,
        main_caches: Sequence[torch.Tensor],
        *,
        block_table: torch.Tensor | None,
        num_actual_tokens: int,
        page_rows: int,
        expected_step: _ActiveStep | None = None,
    ) -> None:
        with self._guard_step(expected_step or self.step) as s:
            if s.in_attention or s.cursor >= len(self.entries) or self.entries[s.cursor].layer_name != layer_name:
                raise RuntimeError("Selected attention layer is out of order or duplicated")
            entry = self.entries[s.cursor]
            host = s.host
            if (num_actual_tokens, page_rows) != (host.total_tokens, entry.page_rows):
                raise ValueError("Selected loading requires matching token count and page_rows")
            if len(main_caches) != len(entry.caches) or any(
                a.data_ptr() != b.data_ptr() for a, b in zip(main_caches, entry.caches)
            ):
                raise ValueError(f"Selected layer {layer_name!r} received an unexpected main cache view")
            stream = self._compute_stream(s)
            if s.cursor == 0:
                stream.wait_event(s.ring.h2d_ev)
                if self._prev_compute_done is not None:
                    stream.wait_event(self._prev_compute_done)

            failed = s.read_lease_expired or self.pool_worker.is_layer_get_failed(entry.local_layer)
            if not failed:
                table = s.block_table
                if table is None:
                    if (
                        not isinstance(block_table, torch.Tensor)
                        or (block_table.device, block_table.dtype, block_table.ndim) != (self.device, torch.int32, 2)
                        or block_table.shape[0] <= host.indices[-1]
                        or block_table.shape[1] < host.max_hist_pages
                        or block_table.stride(1) != 1
                    ):
                        raise ValueError("Selected loading requires a 2D int32 block_table covering selected history")
                    s.block_table = block_table
                elif block_table is not table and (
                    not isinstance(block_table, torch.Tensor)
                    or (block_table.data_ptr(), block_table.shape, block_table.stride(), block_table.dtype)
                    != (table.data_ptr(), table.shape, table.stride(), table.dtype)
                ):
                    raise ValueError("Selected loading requires a stable block_table across target sparse layers")

            if (f := s.follower) is not None:
                # Shared-owner follower: reuse the union plan and join the overlapped _copy_stream
                # inplace_copy (launched by after_attention or on_layer_load_ready) onto compute_stream.
                if f.entry is not entry:
                    raise RuntimeError("Selected follower ran before its slot was released")
                if f.copy_done is not None:
                    stream.wait_event(f.copy_done)
                elif self._can_read(s, entry.local_layer):
                    raise RuntimeError("Selected follower ran before its slot was released")
                s.follower = None
            elif not failed:
                # First target layer for this TopK owner: compute the batch union plan and copy
                # selected Main-KV rows directly on compute_stream.
                if (
                    not isinstance(topk_indices, torch.Tensor)
                    or not (topk_indices.ndim == 2 or (topk_indices.ndim == 3 and topk_indices.shape[1] == 1))
                    or not 0 < topk_indices.shape[-1] <= self.max_topk_width
                ):
                    raise ValueError(
                        "Selected loading requires a [T, K] or [T, 1, K] topk tensor within max_topk_width"
                    )
                # The planner already validated the ordered, non-overlapping spans
                # before staging. Check coverage against this layer's actual TopK view.
                if topk_indices.shape[0] < host.starts[-1] + host.queries[-1]:
                    raise ValueError("Invalid selected H/Q span for the supplied TopK")
                if self._can_read(s, entry.local_layer):
                    torch.ops._C_ascend_selected_kv_v1.selected_kv_union_plan(
                        topk_indices,
                        self.scratch,
                        self.outputs,
                        s.request_metadata,
                        self.capacity,
                    )
                    self._copy_main(s, entry)
            s.in_attention = True
            if s.cursor + 1 == len(self.entries):
                # All direct Host-DDR UVA reads (including any joined follower copy) precede this point.
                s.ring.ddr_done.record(stream)

    def after_attention(self, layer_name: str | None, expected_step: _ActiveStep | None = None) -> None:
        with self._guard_step(expected_step or self.step) as s:
            if not s.in_attention or self.entries[s.cursor].layer_name != layer_name:
                raise RuntimeError("Selected attention completion is out of order")
            cur_entry = self.entries[s.cursor]
            name = cur_entry.layer_name
            s.in_attention = False
            s.cursor += 1
            if (follower := self._followers.get(name)) is not None:
                # Dual-trigger path A (consecutive targets share a TopK owner): record attn_evs so
                # _copy_stream waits for both the shared union plan and (when aliases_current is True)
                # this layer's attention reads from the aliased HBM slot. Submit the follower's
                # inplace_copy immediately if its SDMA slot is already ready; otherwise leave
                # s.follower pending for on_layer_load_ready() to launch once SDMA finishes that slot.
                entry, aliases_current = follower
                layer = entry.local_layer
                if not self.pool_worker.is_layer_get_failed(cur_entry.local_layer) and self._can_read(s, layer):
                    done = s.ring.attn_evs[name]
                    done.record(self._compute_stream(s))
                    s.follower = _Follower(entry, done)
                    if (layer in s.slots_ready and self._is_transfer_healthy(layer)) or (
                        not aliases_current and self._recv_ready(layer)
                    ):
                        self._submit_follower(s, s.follower)

    def finish(self) -> None:
        if (step := self.step) is None:
            self._require_ready_when_idle()
            return
        with self._guard_step(step) as s:
            if s.cursor != len(self.entries):
                raise RuntimeError("Selected execution did not submit every target sparse layer")
            s.ring.compute_done.record(self._compute_stream(s))
            self._completed_slot, self.step = s.ring, None


@dataclass(frozen=True, slots=True)
class _AttentionBinding:
    layer_name: str
    runtime: SelectedKVRuntime


class SelectedSFAImpl(AscendSFAImpl):
    """SFA backend hook that brackets sparse flash attention after Indexer TopK selection.

    On active selected-KV steps, ``before_attention`` populates omitted Main-KV rows in the layer's reused HBM slot
    (via on-chip TopK union + direct UVA->HBM copy, or by joining an overlapped follower copy) right before sparse
    attention reads ``kv_cache``, and ``after_attention`` records completion to trigger shared-owner follower overlap.
    """

    _selected_kv_binding: _AttentionBinding | None = None

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        binding = self._selected_kv_binding
        step = None
        if binding is not None:
            layer_name, runtime = binding.layer_name, binding.runtime
            if (step := runtime.step) is None:
                runtime._require_ready_when_idle()
            else:
                main_n = 1 if self.uses_packed_sfa_main_cache or self.qk_rope_head_dim == 0 else 2
                runtime.before_attention(
                    layer_name,
                    topk_indices,
                    kv_cache[:main_n],
                    block_table=attn_metadata.block_table if block_table is None else block_table,
                    num_actual_tokens=attn_metadata.num_actual_tokens,
                    page_rows=attn_metadata.block_size,
                    expected_step=step,
                )
        output = super()._execute_sparse_flash_attention_process(
            ql_nope,
            q_pe,
            kv_cache,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table,
        )
        if step is not None:
            runtime.after_attention(layer_name, step)
        return output


def validate_attention(impl: Any, layer_name: str) -> None:
    """Reject targets that would bypass selected reads after SDMA omission."""
    if type(impl) is not SelectedSFAImpl or not is_supported_sfa(impl):
        raise ValueError(f"Selected KV cannot bind sparse attention for {layer_name!r}")
    if impl._selected_kv_binding is not None:
        raise RuntimeError(f"Selected KV attention already bound for {layer_name!r}")


def bind_attention(impl: Any, layer_name: str, runtime: SelectedKVRuntime) -> Callable[[], None]:
    """Bind layer data only. Each undo owns exactly one registration generation."""
    validate_attention(impl, layer_name)
    binding = _AttentionBinding(layer_name, runtime)
    impl._selected_kv_binding = binding

    def unbind() -> None:
        if impl._selected_kv_binding is binding:
            impl._selected_kv_binding = None

    return unbind


class SelectedKVConnector(KVConnector):
    """ModelRunner ``KVConnector`` wrapper driving the per-step Selected KV lifecycle.

    Hooks ``pre_forward`` (after the inner store leases GVAs and builds layerwise tasks, to export UVAs, trim omitted
    Main-KV columns, and stage step metadata), ``finish_forward`` (to verify all target SFA layers ran and record
    ``compute_done`` before ``get_finished`` retires leases), and ``no_forward`` / ``reset_capture_state`` / ``close``
    (to abort or synchronize unretired steps fail-closed).
    """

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
        return self._connector.post_forward(finished_req_ids, *args, **kwargs)

    def finalize_step(self) -> None:
        self._connector.finalize_step()

    def no_forward(self, scheduler_output: Any) -> Any:
        self._runtime.abort_step()
        return cast("Any", self._connector.no_forward(scheduler_output))

    def close(self) -> None:
        self._runtime.close()
        if not self._runtime.is_unsynced and callable(inner_close := getattr(self._connector, "close", None)):
            inner_close()


def start_selected_kv(runner: Any, kv_cache_config: Any) -> None:
    if not SelectedKVConfig.is_enabled(runner.ascend_config):
        return
    reserved = getattr(runner, "_selected_kv_reserved_bytes", None)
    if getattr(runner, "_selected_kv_runtime", None) is not None or type(reserved) is not int or reserved <= 0:
        raise RuntimeError("Selected KV must be budgeted once and started exactly once")
    connector = get_kv_transfer_group()
    if children := getattr(connector, "sub_connectors", ()):
        if len(children) != 1:
            raise RuntimeError("Selected KV requires exactly one store in MultiConnector")
        connector = children[0]
    pw = getattr(connector, "connector_worker", None)
    if (
        pw is None
        or not callable(getattr(pw, "attach_selected_kv_runtime", None))
        or pw.selected_kv_runtime is not None
    ):
        raise RuntimeError("Selected KV requires an unattached GVA LayerwiseKVPoolWorker")
    pw._require_active_transfers()
    num_blocks = kv_cache_config.num_blocks
    if type(num_blocks) is not int or type(pw.num_blocks) is not int or pw.num_blocks != num_blocks:
        raise ValueError("Selected KV registered block count does not match KVCacheConfig")

    ctx = runner.compilation_config.static_forward_context
    entries, owners, topk_w = discover_selected_main_entries(runner, pw, kv_cache_config)
    # A TopK owner may be outside the cacheable set. Only the final load
    # targets need to participate in the selected attention protocol.
    targets = [(entry.layer_name, ctx[entry.layer_name].impl) for entry in entries]
    for name, impl in targets:
        validate_attention(impl, name)
    if len({id(impl) for _, impl in targets}) != len(targets):
        raise RuntimeError("Duplicate selected KV attention implementation")

    workspace = SelectedWorkspaceSpec.from_config(runner.vllm_config, topk_width=topk_w)
    if workspace.fixed_bytes + OBJECT_BASE_BYTES_PER_BLOCK * num_blocks > reserved:
        raise ValueError("Selected KV workspace exceeds the reserved bytes")
    scfg = runner.ascend_config.selected_kv_config
    rt = SelectedKVRuntime(
        pw,
        entries=entries,
        owner_by_layer=owners,
        device=runner.device,
        workspace=workspace,
        max_query_ratio=scfg.max_query_ratio,
        min_history_tokens=scfg.min_history_tokens,
    )
    pw.attach_selected_kv_runtime(rt)
    runner._selected_kv_runtime = rt
    try:
        for name, impl in targets:
            rt._attention_bindings.append(bind_attention(impl, name, rt))
        runner.kv_connector = SelectedKVConnector(runner.kv_connector, rt)
    except BaseException:
        # Roll back partial installs through the normal close path. In
        # particular, failed synchronization must retain all reader owners.
        stop_selected_kv(runner)
        raise
    logger.info(
        "Selected KV initialized on %d reused SFA layers (page_rows=%d, max_topk_width=%d)",
        len(entries),
        rt.page_rows,
        rt.max_topk_width,
    )


def stop_selected_kv(runner: Any) -> None:
    rt = getattr(runner, "_selected_kv_runtime", None)
    if rt is None:
        return
    # Keep all owners attached on failed synchronization, including during
    # repeated teardown. A poisoned worker must never serve a new runtime.
    rt.close()
    if rt.is_unsynced:
        raise RuntimeError("Cannot release unsynchronized selected KV reads")
    for unbind in reversed(rt._attention_bindings):
        unbind()
    rt._attention_bindings.clear()
    if isinstance(runner.kv_connector, SelectedKVConnector) and runner.kv_connector._runtime is rt:
        runner.kv_connector = runner.kv_connector._connector
    rt.pool_worker.detach_selected_kv_runtime(rt)
    runner._selected_kv_runtime = None
