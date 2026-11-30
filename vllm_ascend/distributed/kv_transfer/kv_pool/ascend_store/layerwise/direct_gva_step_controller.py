# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared Ring-2 step lifecycle, fence handoff, and HyBM UVA exporter for direct GVA layerwise hooks."""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import Any, NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import (
    stop_layerwise_transfer_threads,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.sparse_column_layout import (
    hybm_candidate_paths,
)

RING_DEPTH = 2
THREAD_JOIN_TIMEOUT_S = 5.0
GvaExporterFn = Callable[[NDArray[np.uint64], NDArray[np.uint64], int, bool], NDArray[np.uint64]]


class HookState(IntEnum):
    READY = 0
    PREPARING = 1
    ABORTED = 2
    STOPPED_SYNCED = 3
    POISONED_UNSYNCED = 4
    CLOSED = 5


class StepFenceHandoff(NamedTuple):
    """Step-completion fence handoff from a direct GVA hook to ``LayerwiseKVPoolWorker``.

    Return combinations and lease-release semantics (always paired with ``hook.is_unsynced``):
    - ``StepFenceHandoff(True, event)``: step committed and recorded ``ddr_done`` ``event``;
      worker waits or defers lease release until ``event`` completes.
    - ``StepFenceHandoff(True, None)``: hook was idle this step (not poisoned); ordinary lease
      cleanup proceeds without an extra hook fence.
    - ``StepFenceHandoff(False, None)``: step aborted or hook is poisoned; when ``is_unsynced``
      is False (either an aborted step just synchronized or an earlier ``STOPPED_SYNCED`` state),
      the worker synchronizes any sibling hook fences and drains ``kv_recv_thread`` before moving
      step keys to ``_held_removes``, whereas ``is_unsynced == True`` forbids lease release.
    """

    step_committed: bool
    ddr_done_fence: Any = None


def bind_default_gva_exporter(
    worker: Any = None,
    *,
    ops: Any = None,
    default_allow_unmapped: bool = False,
) -> GvaExporterFn:
    """Bind ``libmf_hybm_core.so`` once and return a 4-arg numpy GVA->UVA exporter."""
    from vllm_ascend.utils import enable_custom_op

    kops = ops
    if kops is None:
        if enable_custom_op() is False:
            raise RuntimeError("Direct GVA loading requires compiled vllm_ascend_C custom ops")
        kops = torch.ops._C_ascend
        if not (cands := hybm_candidate_paths(worker)):
            raise RuntimeError("Direct GVA loading requires the initialized native HyBM SDK (libmf_hybm_core.so)")
        kops.selected_kv_bind_hybm(cands)
    export_op = kops.selected_kv_export_bases

    def _export(
        gvas: NDArray[np.uint64],
        sizes: NDArray[np.uint64],
        span: int,
        allow_unmapped: bool = default_allow_unmapped,
    ) -> NDArray[np.uint64]:
        return export_op(torch.from_numpy(gvas), torch.from_numpy(sizes), int(span), bool(allow_unmapped)).numpy()

    return _export


class DirectGvaStepController:
    """Base lifecycle controller managing Ring-2 async DDR fences, aborts, and clean worker shutdown."""

    THREAD_JOIN_TIMEOUT_S = THREAD_JOIN_TIMEOUT_S
    _abort_thread_err = "KV transfer thread did not exit during direct GVA step abort"

    def __init__(self, worker: Any, ring: list[Any]) -> None:
        self.worker = worker
        self._ring = ring
        self.step: Any = None
        self._completed_fence: tuple[Any, Any] | None = None
        self._prev_compute_done: Any = None
        self._state = HookState.READY
        self._unsynced = False
        self._needs_abort_fence = False
        self._step_seq = 0

    @property
    def _closed(self) -> bool:
        return self._state == HookState.CLOSED

    @property
    def is_poisoned(self) -> bool:
        return self.is_unsynced or self._state == HookState.STOPPED_SYNCED

    @property
    def is_unsynced(self) -> bool:
        return bool(getattr(self, "_unsynced", False)) or self._state == HookState.POISONED_UNSYNCED

    @property
    def _has_uncommitted_or_aborted_step(self) -> bool:
        return self._state in (HookState.PREPARING, HookState.ABORTED)

    def _mark_unsynced(self) -> None:
        self._unsynced = True
        if not self._closed:
            self._state = HookState.POISONED_UNSYNCED

    def fail_handoff(self) -> None:
        self._fail_step()
        self._needs_abort_fence = True
        self._mark_unsynced()

    def _on_fail_step_locked(self, step: Any) -> None:
        pass

    def _fail_step(self, step: Any = None) -> None:
        if (target := step or self.step) is not None:
            with target.lock:
                target.failed = True
                self._on_fail_step_locked(target)
        self.step = self._completed_fence = None
        if self._state in (HookState.READY, HookState.PREPARING):
            self._state = HookState.ABORTED

    def fence_before_initial_recv_submit(self) -> None:
        if (prev := self._prev_compute_done) is not None:
            try:
                prev.synchronize()
            except BaseException:
                self.fail_handoff()
                raise
            self._prev_compute_done = None

    def on_before_prepare_step(self, _metadata: Any) -> None:
        pass

    def on_after_prepare_step(self, _metadata: Any) -> Any:
        return False

    def on_layer_load_ready(self, _local_layer: int) -> None:
        pass

    def on_layer_compute_done(self, _local_layer: int) -> None:
        pass

    def _acquire_ring_slot(self) -> Any:
        ring = self._ring[self._step_seq % RING_DEPTH]
        if ring.ddr_fence is not None:
            try:
                ring.ddr_fence.synchronize()
            except BaseException:
                self.fail_handoff()
                raise
            ring.ddr_fence = None
        self._step_seq += 1
        # Mark preparation in-flight so any mid-setup exception routes through
        # abort-sync cleanup until the subclass commits self.step and sets READY.
        self._state = HookState.PREPARING
        return ring

    def _is_recv_layer_ready(self, local_layer: int, *, check_ext_waiter: bool = False) -> bool:
        w = self.worker
        loads = w.layer_load_tasks
        pf_map = w.prefetch_layer_map
        has_ext = check_ext_waiter and w.external_slot_release_waiter is not None
        if not ((local_layer < len(loads) and bool(loads[local_layer])) or local_layer in pf_map or has_ext):
            return True
        evs, recv = w.layer_load_finished_events, w.kv_recv_thread
        if evs is None or recv is None or local_layer >= w.next_layer_to_submit:
            return False
        if recv.has_load_error_or_abort() or w._layer_load_aborted.is_set() or w._save_disabled.is_set():
            return False
        return bool(evs[local_layer].is_set())

    def _stop_worker_threads(self, *, timeout: float = THREAD_JOIN_TIMEOUT_S) -> bool:
        if self.worker.kv_send_thread is None and self.worker.kv_recv_thread is None:
            return False
        if not self.is_unsynced:
            self._state = HookState.STOPPED_SYNCED
        try:
            return bool(stop_layerwise_transfer_threads(self.worker, timeout, self._abort_thread_err))
        except BaseException:
            self._needs_abort_fence = True
            self._mark_unsynced()
            raise

    def _drain_if_ready(self) -> None:
        self.worker._drain_transfer_queues()

    def _clear_fences(self) -> None:
        self._completed_fence = self._prev_compute_done = None
        self._needs_abort_fence = False
        if self._has_uncommitted_or_aborted_step:
            self._state = HookState.READY
        for r in self._ring:
            r.ddr_fence = None

    def _finalize_pending_step_before_fence(self) -> None:
        pass

    def take_step_fence(self, *, closing: bool = False, aborting: bool = False) -> StepFenceHandoff:
        if self.step is not None and self._state == HookState.READY and not (closing or aborting):
            self._finalize_pending_step_before_fence()
        if self.step is not None or self._has_uncommitted_or_aborted_step or getattr(self, "_needs_abort_fence", False):
            self._fail_step()
            if closing or self.is_poisoned or self.worker.next_layer_to_submit > 0:
                if not self._stop_worker_threads():
                    self._drain_if_ready()
            elif self.worker.kv_recv_thread is None:
                self._drain_if_ready()
            try:
                torch.npu.synchronize()
            except BaseException:
                self._needs_abort_fence = True
                self._mark_unsynced()
                raise
            self._clear_fences()
            return StepFenceHandoff(False, None)
        done, self._completed_fence = self._completed_fence, None
        if done is None:
            return StepFenceHandoff(not self.is_poisoned, None)
        ring, compute_done = done
        ring.ddr_fence = ring.ddr_done
        self._prev_compute_done = compute_done
        return StepFenceHandoff(True, ring.ddr_done)

    def fence_aborted_step(self) -> None:
        if self.step is not None or self._has_uncommitted_or_aborted_step or getattr(self, "_needs_abort_fence", False):
            self._fail_step()
            self.take_step_fence(aborting=True)
        elif self._completed_fence is not None:
            try:
                torch.npu.synchronize()
            except BaseException:
                self._mark_unsynced()
                raise
            self._clear_fences()

    def abort_step(self) -> None:
        self.fence_aborted_step()
        if not self.is_unsynced:
            self.worker.reclaim_aborted_step_leases()

    def _cleanup_buffers(self) -> None:
        self._ring.clear()

    def close(self) -> None:
        if self._closed:
            return
        try:
            if (
                self.step is not None
                or self._has_uncommitted_or_aborted_step
                or getattr(self, "_needs_abort_fence", False)
            ):
                self._fail_step()
                self.take_step_fence(closing=True)
            else:
                try:
                    for fence in (*(r.ddr_fence for r in self._ring), self._prev_compute_done):
                        if fence is not None:
                            fence.synchronize()
                    torch.npu.synchronize()
                except BaseException:
                    self._mark_unsynced()
                    raise
                self._clear_fences()
        finally:
            if not self.is_unsynced:
                self._cleanup_buffers()
            self._state = HookState.CLOSED
