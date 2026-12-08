#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wave-head config+dump bus mixin for RuntimeGuardProcessor."""

from __future__ import annotations

import time
from typing import Any

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_config.dist import _runtime_config_sync_group_or_none
from vllm_ascend.observability.runtime_guard.bus_worker import DueBitsBusWorker, MergedBusRequest, MergedBusResult
from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
from vllm_ascend.observability.runtime_guard.rank_gate import should_dump_kv_on_rank
from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

logger = init_logger_ascend(__name__)

_BUS_WARN_INTERVAL_S = 30.0


class RuntimeGuardBusMixin:
    """Wave-head config sync + dump-job delivery (broadcast / file / TP).

    last-PP × TP>1 always submits the merged due-broadcast(+due bcasts) to
    :class:`DueBitsBusWorker` at wave head (``config_due`` is false when
    hot-reload is off); apply/stash in :meth:`_drain_merged_bus` at
    end-of-wave so the collective overlaps forward. Non-last PP and
    ``tp_size<=1`` poll JSON locally and stash dump jobs without a TP bus.
    """

    # Attributes provided by RuntimeGuardProcessor (mixin composition).
    runner: Any
    runtime_config: Any
    detectors: Any
    report_writer: Any
    action_executor: Any
    wave_tracker: Any
    _kv_dump_jobs: list[dict[str, Any]]
    _deferred_kv_dump_jobs: list[dict[str, Any]]
    _bus_worker: Any
    _merged_bus_inflight: bool
    # P10: wave-head result when the src rank runs the merged bus inline.
    # Class-level default so drain can read it before the first submit; the
    # drain uses getattr for SimpleNamespace-style test harnesses.
    _bus_inline_result: MergedBusResult | None = None
    _pending_merged_bus_dump_jobs: list[dict[str, Any]]
    _pending_merged_bus_can_dump: bool
    _pending_merged_bus_is_first: bool
    # Captured at wave-head submit, before TP0 bus-worker reload flips gates.
    _pending_prev_needs_sample_hooks: bool | None
    _bus_wave_seq: int
    _merged_bus_warn_ts: float

    # Defined on RuntimeGuardDumpMixin / RuntimeGuardProcessor.
    _stash_local_dump_jobs_to_deferred: Any
    _drop_pending_dump_jobs: Any
    _refund_dropped_dump_arms: Any
    needs_sample_phase_hooks: Any

    def _run_wave_head_bus(self) -> bool:
        # Wave-head: 1×due-broadcast([config_due, dump_due]) + per-lane bcasts.
        # Async path defers apply/stash to end-of-wave (overlap with forward).
        # Auto dump jobs from *previous* wave are bcast into deferred D2H;
        # same-wave detector arms stay queued until the next head (+1 wave).
        return self._wave_head_task_bus()

    def _apply_config_cascade(self, *, prev_needs_sample_hooks: bool) -> None:
        """Re-bind dependents after a successful wave-head config apply.

        When hot-reload turns all detectors off (``needs_sample_phase_hooks``
        True→False), soft-purge detect IO: clear outputs, detector private maps,
        and wave stamps, but keep Store rows and ``prompt_token_ids`` so a
        mid-request re-enable can still report the prompt. Finished rows stay
        for the next sync reap. Deferred KV dump jobs already claimed for D2H
        are kept.
        """
        self.action_executor.apply_runtime_config()
        self.runtime_config.apply_ascend_log_level()
        self.runtime_config.apply_metric_level()
        self.detectors.apply_runtime_config()
        self.report_writer.save_sensitive_info = self.runtime_config.report_save_sensitive_info()
        self.report_writer.max_prompt_token_ids = self.runtime_config.report_max_prompt_token_ids()
        self.report_writer.max_output_token_ids = self.runtime_config.report_max_output_token_ids()
        self.report_writer.decode_token_ids = self.runtime_config.report_decode_token_ids()
        self.report_writer.max_per_req = self.runtime_config.report_max_per_req()
        if prev_needs_sample_hooks and not self.needs_sample_phase_hooks():
            self._purge_guard_state_after_detectors_off()

    def _purge_guard_state_after_detectors_off(self) -> None:
        """Soft-purge detect-side state after all detectors are disabled.

        Keeps ``prompt_token_ids`` and Store entries. Shared cumulative
        ``output_token_ids`` are cleared so a later re-enable appends only the
        suffix (same mid-enable contract as never-on-during-prefill).
        """
        # P11: drop any coalescing feed buffer synchronously — its pinned jobs
        # must not outlive the detect state they reference, and no further
        # submits would arrive to trigger a flush.
        buf = getattr(self, "_rare_feed_buffer", None)
        if buf is not None and buf.entries:
            import contextlib

            with contextlib.suppress(Exception):
                self._drop_rare_feed_entries(self._rare_feed_buf_take(), reason="detectors off")
        store = RequestGuardStore.get()
        # Unclaimed auto arms will never fire from detectors; refund + drop.
        # Jobs already moved to ``_deferred_kv_dump_jobs`` still D2H this wave.
        if self._kv_dump_jobs:
            self._drop_pending_dump_jobs()
        ids = store.reset_detect_io_keep_prompts()
        # Belt-and-suspenders: refresh already called on_disabled for sections
        # that flipped True→False; clear every detector map in case some were
        # already off with leftover windows.
        self.detectors.disable_all()
        if ids:
            self.wave_tracker.discard_many(ids)
        RequestIoSnapshotManager.get().clear_wave_cache()
        logger.info(
            "[runtime_guard] cleared detect IO for %d req(s) after all detectors disabled (prompts kept)",
            len(ids),
        )

    def _drain_merged_bus_before_sample_tp_gloo(self) -> bool:
        """Drain wave-head bus before sample-phase TP Gloo (SFA ``get_finished``).

        Keeps DueBitsBusWorker overlap with forward, then joins on the
        inference thread so every last-PP TP rank finishes bus collectives
        before ``kv_connector.post_forward`` may ``all_gather_object`` on the
        same ``cpu_group``. No-op when nothing is inflight.
        """
        return self._drain_merged_bus(warn_if_pending=True)

    def _wave_head_task_bus(self) -> bool:
        """Wave-head config+dump gate. Returns whether config content changed.

        last-PP × TP>1 always uses the merged due bus so dump job delivery and
        (optional) config share one due-vector. ``config_due`` is false when
        hot-reload is off; dump still rides the dump lane. Non-last PP /
        ``tp_size<=1`` fall back to local file poll + local dump claim.
        """
        cfg = self.runtime_config
        group = _runtime_config_sync_group_or_none()
        if group is not None and int(getattr(group, "world_size", 1) or 1) > 1:
            return self._wave_head_merged_bus(group)
        # Non-last-PP / tp_size<=1: local config (if reload); dump is local stash.
        changed = False
        if cfg.hot_reload_enabled:
            prev_hooks = bool(self.needs_sample_phase_hooks())
            try:
                changed = cfg.sync_runtime_config()
            except Exception as exc:
                logger.warning(
                    "[runtime_guard sync] wave-head local config soft-failed error=%s",
                    exc,
                )
                changed = False
            if changed:
                self._apply_config_cascade(prev_needs_sample_hooks=prev_hooks)
        # tp<=1 / no TP group: no dump collective — stash local jobs for eow D2H.
        self._stash_local_dump_jobs_to_deferred()
        logger.debug(
            "[runtime_guard sync] leave stage=wave_head_task_bus changed=%s file_or_non_last_pp",
            changed,
        )
        return changed

    def _prepare_merged_bus_locals(self, sync_group: Any) -> tuple[bool, bool, list[dict[str, Any]], bool, bool]:
        """Local due bits + dump-job handoff (clears ``_kv_dump_jobs``)."""
        cfg = self.runtime_config
        config_due_local = bool(cfg.hot_reload_enabled and cfg.config_due_local())

        dump_jobs: list[dict[str, Any]] = []
        dump_due_local = False
        can_dump = should_dump_kv_on_rank()
        if can_dump:
            dump_jobs = list(self._kv_dump_jobs)
            self._kv_dump_jobs.clear()
            try:
                is_src = int(sync_group.rank_in_group) == 0
            except Exception:
                is_src = bool(getattr(sync_group, "is_first_rank", False))
            dump_due_local = bool(is_src and dump_jobs)
        else:
            self._drop_pending_dump_jobs()

        try:
            is_first = bool(sync_group.is_first_rank)
        except Exception:
            is_first = False
        return config_due_local, dump_due_local, dump_jobs, can_dump, is_first

    def _wave_head_merged_bus(self, sync_group: Any) -> bool:
        """Submit 1 due-broadcast([config_due, dump_due]) + due bcasts on
        ``DueBitsBusWorker``.

        Returns ``False`` immediately; apply/stash happens in
        :meth:`_drain_merged_bus` at end-of-wave (overlaps forward on the
        dst ranks' parked workers).

        P10: the src rank (``is_first``) runs the merged bus **inline** on the
        main thread when nothing is due. Its share is packing 3 floats plus
        one Gloo send (~0.1ms), and the main thread already holds the GIL at
        wave head. Deferring it to the bus worker made the worker re-acquire
        the GIL through a queue that also holds the forward loop and the
        rare feed worker — measured 4-7ms late under TP2 — while dst workers
        parked inside the collective waiting for the src, so every dst rank
        paid that delay at its end-of-wave drain. Entering inline completes
        the collective as soon as the dsts park (they wait GIL-free,
        overlapped with forward). Waves with due lanes (config reload /
        dump jobs) keep the async worker: payload build and object
        serialization must stay off the sample path.
        """
        config_due_local, dump_due_local, dump_jobs, can_dump, is_first = (
            RuntimeGuardBusMixin._prepare_merged_bus_locals(self, sync_group)
        )
        worker = self._bus_worker

        # Previous wave must already be drained at end-of-wave; belt-and-suspenders.
        RuntimeGuardBusMixin._drain_merged_bus(self, warn_if_pending=True)
        # Review Major 4: that drain consumes a leftover src-inline result
        # whenever ``_merged_bus_inflight`` is still set, but a residual
        # state can reach this point — an interleaved drain flipped inflight
        # off while the result (and the previous wave's armed dump jobs, in
        # ``_pending_merged_bus_*``) were never applied. Recover explicitly
        # BEFORE this wave's pending snapshot overwrites them: surface the
        # outcome, refund the stale arms, start this wave clean.
        stale = getattr(self, "_bus_inline_result", None)
        if stale is not None:
            stale_jobs = list(self._pending_merged_bus_dump_jobs)
            self._pending_merged_bus_dump_jobs = []
            self._pending_merged_bus_can_dump = False
            self._pending_merged_bus_is_first = False
            self._pending_prev_needs_sample_hooks = None
            self._merged_bus_inflight = False
            if getattr(stale, "error", None) is not None:
                logger.error(
                    "[runtime_guard sync] discarding undrained merged-bus result from a previous wave: %r",
                    stale.error,
                )
            else:
                logger.warning(
                    "[runtime_guard sync] discarding undrained merged-bus result "
                    "from a previous wave (config apply skipped; a later due "
                    "wave re-broadcasts)"
                )
            try:
                self._refund_dropped_dump_arms(stale_jobs)
            except Exception:
                logger.exception("[runtime_guard sync] refund of stale dump arms failed")
            self._bus_inline_result = None
        cfg = self.runtime_config
        build = cfg.build_config_sync_payload if is_first else None
        self._pending_merged_bus_dump_jobs = list(dump_jobs)
        self._pending_merged_bus_can_dump = can_dump
        self._pending_merged_bus_is_first = is_first
        # Snapshot before submit: TP0 ``build_config_sync_payload`` reloads on the
        # bus worker and can flip ``needs_sample_phase_hooks`` before drain.
        self._pending_prev_needs_sample_hooks = bool(self.needs_sample_phase_hooks())
        self._bus_wave_seq = int(self._bus_wave_seq) + 1
        wave_seq = self._bus_wave_seq
        request = MergedBusRequest(
            sync_group=sync_group,
            config_due_local=config_due_local,
            dump_due_local=dump_due_local,
            dump_jobs=dump_jobs,
            hot_reload_enabled=bool(cfg.hot_reload_enabled),
            is_first_rank=is_first,
            build_config_payload=build,
            wave_idx=wave_seq,
        )
        # Reset any stale inline result before choosing this wave's path.
        self._bus_inline_result = None
        if is_first and not config_due_local and not dump_due_local:
            try:
                self._bus_inline_result = DueBitsBusWorker._run_merged_bus(request)
            except Exception as exc:
                # Same contract as the worker loop: errors ride the result
                # and surface (with refund) at the end-of-wave drain.
                self._bus_inline_result = MergedBusResult(error=exc)
            self._merged_bus_inflight = True
            logger.debug(
                "[runtime_guard sync] leave stage=wave_head_merged_bus src_inline "
                "config_due_local=%s dump_due_local=%s",
                config_due_local,
                dump_due_local,
            )
            return False
        try:
            worker.submit(request)
        except Exception:
            self._refund_dropped_dump_arms(dump_jobs)
            self._pending_merged_bus_dump_jobs = []
            self._pending_merged_bus_can_dump = False
            self._pending_merged_bus_is_first = False
            self._pending_prev_needs_sample_hooks = None
            raise
        self._merged_bus_inflight = True
        logger.debug(
            "[runtime_guard sync] leave stage=wave_head_merged_bus async_submit config_due_local=%s dump_due_local=%s",
            config_due_local,
            dump_due_local,
        )
        return False

    def _drain_merged_bus(self, *, warn_if_pending: bool = False, timeout: float | None = None) -> bool:
        """Wait for async merged-bus result and apply on the inference thread.

        Returns whether config content changed. No-op when nothing inflight.
        ``timeout`` bounds the final ``wait`` for process teardown only —
        regular end-of-wave drains stay unbounded (lockstep collective).
        The not-finished warning is rate-limited to one line per 30s per rank
        (previously every late wave spammed one WARNING per rank).

        P10: a src-inline wave (nothing due) already completed its collective
        at wave head, so there is no worker slot — apply the stored result
        through the exact same snapshot/apply path as a drained slot.
        """
        if not self._merged_bus_inflight:
            return False
        worker = self._bus_worker

        inline_result = getattr(self, "_bus_inline_result", None)
        if inline_result is not None:
            self._bus_inline_result = None
            result: MergedBusResult | None = inline_result
        else:
            if warn_if_pending and not worker.poll_ready():
                now = time.monotonic()
                if now - self._merged_bus_warn_ts >= _BUS_WARN_INTERVAL_S:
                    self._merged_bus_warn_ts = now
                    logger.warning(
                        "[runtime_guard sync] merged bus not finished before end-of-wave; "
                        "waiting on the due broadcast (forward did not fully hide the collective)"
                    )
            try:
                result = worker.wait_result(timeout=timeout)
            except Exception:
                jobs = list(self._pending_merged_bus_dump_jobs)
                self._pending_merged_bus_dump_jobs = []
                self._pending_merged_bus_can_dump = False
                self._pending_merged_bus_is_first = False
                self._pending_prev_needs_sample_hooks = None
                self._merged_bus_inflight = False
                self._refund_dropped_dump_arms(jobs)
                raise

        self._merged_bus_inflight = False
        pending_jobs = list(self._pending_merged_bus_dump_jobs)
        can_dump = bool(self._pending_merged_bus_can_dump)
        is_first = bool(self._pending_merged_bus_is_first)
        prev_hooks = self._pending_prev_needs_sample_hooks
        self._pending_merged_bus_dump_jobs = []
        self._pending_merged_bus_can_dump = False
        self._pending_merged_bus_is_first = False
        self._pending_prev_needs_sample_hooks = None

        if result is None:
            return False
        return RuntimeGuardBusMixin._apply_merged_bus_result(
            self,
            result,
            pending_dump_jobs=pending_jobs,
            can_dump=can_dump,
            is_first_rank=is_first,
            prev_needs_sample_hooks=prev_hooks,
        )

    def _apply_merged_bus_result(
        self,
        result: MergedBusResult,
        *,
        pending_dump_jobs: list[dict[str, Any]],
        can_dump: bool,
        is_first_rank: bool,
        prev_needs_sample_hooks: bool | None = None,
    ) -> bool:
        if result.error is not None:
            self._refund_dropped_dump_arms(pending_dump_jobs)
            raise result.error

        cfg = self.runtime_config
        changed = False
        if result.config_due and isinstance(result.config_payload, dict):
            # Prefer the wave-head snapshot; fall back only for direct UT calls.
            if prev_needs_sample_hooks is None:
                prev_hooks = bool(self.needs_sample_phase_hooks())
            else:
                prev_hooks = bool(prev_needs_sample_hooks)
            try:
                changed = cfg.apply_config_sync_payload(
                    result.config_payload,
                    is_leader=is_first_rank,
                    leader_changed=result.leader_changed,
                )
                if changed:
                    self._apply_config_cascade(prev_needs_sample_hooks=prev_hooks)
            except Exception as exc:
                logger.warning(
                    "[runtime_guard sync] config apply soft-failed error=%s",
                    exc,
                )
                changed = False

        if result.dump_due and can_dump and result.dump_jobs:
            self._deferred_kv_dump_jobs.extend(list(result.dump_jobs))

        logger.debug(
            "[runtime_guard sync] drained merged bus config_due=%s dump_due=%s changed=%s",
            result.config_due,
            result.dump_due,
            changed,
        )
        return changed
