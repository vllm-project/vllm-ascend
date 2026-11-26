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

"""Process-wide runtime-guard orchestration (config sync, detectors, actions).

Owns construction of detectors / ``ReportWriter`` / ``ActionExecutor``. Model
runners ``bind`` the process singleton once; other call sites use
:meth:`RuntimeGuardProcessor.get`.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from vllm.distributed.parallel_state import get_pp_group
from vllm.v1.outputs import AsyncModelRunnerOutput

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_guard.action.actions import ActionExecutor
from vllm_ascend.observability.runtime_guard.detector.manager import DetectorManager
from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
from vllm_ascend.observability.runtime_guard.processor_bus import RuntimeGuardBusMixin
from vllm_ascend.observability.runtime_guard.processor_dump import RuntimeGuardDumpMixin
from vllm_ascend.observability.runtime_guard.processor_report import RuntimeGuardReportMixin
from vllm_ascend.observability.runtime_guard.rank_gate import (
    runner_tp_rank,
    should_run_wave_sync_on_rank,
)
from vllm_ascend.observability.runtime_guard.report import ReportWriter
from vllm_ascend.observability.runtime_guard.state import DumpQuota, RequestGuardStore, WaveTracker

if TYPE_CHECKING:
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

logger = init_logger_ascend(__name__)

# Shutdown must not hang forever on a stuck due-broadcast (dead peer): bound
# the final merged-bus drain. End-of-wave drains stay unbounded (lockstep).
_SHUTDOWN_BUS_DRAIN_TIMEOUT_S = 10.0


@dataclass
class SamplePhaseResult:
    """Runner-side sample-phase outputs needed by post-sample runtime_guard hooks.

    Returned by the ``sample_fn`` callback passed to
    :meth:`RuntimeGuardProcessor.run_sample_phase`. Bundles the values the runner
    already computes (``ModelRunnerOutput`` + ``sampler_output`` + the
    bookkeeping sync outputs) so hooks 3-8 don't need to re-fetch them.
    """

    scheduler_output: Any
    input_batch: Any
    model_runner_output: Any
    sampler_output: Any
    valid_sampled_token_ids: Any
    req_ids_output_copy: Any
    finished_req_ids: Any
    # Per-request accepted count from postprocess_sampled; 0 marks chunked-prefill
    # phantom rows that must not enter rare_chars (vLLM zeroes num_sampled there).
    num_sampled: Any = None


class RuntimeGuardProcessor(RuntimeGuardBusMixin, RuntimeGuardDumpMixin, RuntimeGuardReportMixin):
    """Process-wide singleton: config sync → detect → report / dump_kv.

    Create / attach a runner with :meth:`bind` (or ``RuntimeGuardProcessor(runner)``).
    Retrieve with :meth:`get`. One worker process should bind at most one model runner.
    """

    _instance: ClassVar[RuntimeGuardProcessor | None] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()

    def __new__(cls, runner: Any | None = None):
        # ``RuntimeGuardProcessor(runner)`` is an alias of :meth:`bind`.
        if runner is None:
            raise TypeError("RuntimeGuardProcessor() requires a model runner; use bind(runner)")
        return cls.bind(runner)

    def __init__(self, runner: Any | None = None) -> None:
        # Initialization is done in :meth:`bind` / ``_init_from_runner``.
        return

    @classmethod
    def get(cls) -> RuntimeGuardProcessor:
        """Return the process singleton. Raises if :meth:`bind` has not run."""
        inst = cls._instance
        if inst is None:
            raise RuntimeError("RuntimeGuardProcessor is not bound; call RuntimeGuardProcessor.bind(runner) first")
        return inst

    @classmethod
    def try_get(cls) -> RuntimeGuardProcessor | None:
        """Return the process singleton, or None if not bound yet."""
        return cls._instance

    @classmethod
    def bind(cls, runner: Any) -> RuntimeGuardProcessor:
        """Create or rebind the process singleton to ``runner``."""
        if runner is None:
            raise ValueError("RuntimeGuardProcessor.bind requires a model runner")
        with cls._lock:
            if cls._instance is None:
                inst = object.__new__(cls)
                inst._init_from_runner(runner)
                cls._instance = inst
            else:
                cls._instance._rebind_runner(runner)
            return cls._instance

    @classmethod
    def reset_for_tests(cls) -> None:
        """Drop singleton (unit tests only)."""
        with cls._lock:
            inst = cls._instance
            cls._instance = None
        if inst is not None:
            with contextlib.suppress(Exception):
                inst.shutdown()

    def _init_from_runner(self, runner: Any) -> None:
        ascend = runner.ascend_config
        runtime_config: RuntimeConfig = ascend.runtime_config

        self.runner = runner
        self.runtime_config = runtime_config
        # Leader materializes JSON once. Non-leaders no-op inside persist_bootstrap_config.
        runtime_config.persist_bootstrap_config()
        # Runtime config is solely ``runtime_config`` (JSON).
        self.wave_tracker = WaveTracker()
        # B1: reap must wait for the last async output of a finished request;
        # WaveTracker.pending is the drain signal (replaces the dead store FIFO).
        RequestGuardStore.get().set_drain_probe(self.wave_tracker.pending)
        self.quota = DumpQuota(runtime_config)
        # Detection + report only on last-PP TP0; all ranks share the same report root.
        self.report_writer = ReportWriter(
            runtime_config.report_dir,
            save_sensitive_info=runtime_config.report_save_sensitive_info(),
            max_prompt_token_ids=runtime_config.report_max_prompt_token_ids(),
            max_output_token_ids=runtime_config.report_max_output_token_ids(),
            decode_token_ids=runtime_config.report_decode_token_ids(),
            max_per_req=runtime_config.report_max_per_req(),
            dump_root_provider=runtime_config.dump_root,
        )
        self.action_executor = ActionExecutor(
            runner,
            runtime_config=runtime_config,
            report_writer=self.report_writer,
            quota=self.quota,
        )
        self.action_executor.start()
        # Merged due-bit AR (+ rare due bcasts) overlaps forward on this thread.
        from vllm_ascend.observability.runtime_guard.bus_worker import DueBitsBusWorker

        self._bus_worker = DueBitsBusWorker()
        self._bus_worker.start()
        self._merged_bus_inflight = False
        self._pending_merged_bus_dump_jobs: list[dict[str, Any]] = []
        self._pending_merged_bus_can_dump = False
        self._pending_merged_bus_is_first = False
        self._pending_prev_needs_sample_hooks: bool | None = None
        self._tokenizer: Any | None = None
        self._tokenizer_failed = False
        self._scheduler_output_for_step: Any | None = None
        self._last_input_batch: Any | None = None
        self._kv_dump_jobs: list[dict[str, Any]] = []
        # Auto dump jobs delivered at wave-head bcast; D2H runs at end-of-wave
        # (after prepare). Same-wave detector arms wait in ``_kv_dump_jobs``
        # until the *next* wave head (accepted +1 wave latency).
        self._deferred_kv_dump_jobs: list[dict[str, Any]] = []
        self._bus_wave_seq = 0
        self._merged_bus_warn_ts = 0.0
        self.detectors = DetectorManager(
            runtime_config=runtime_config,
            runner=runner,
            detection_gate=self.action_executor.is_action_leader,
            detection_skip_reason=self.action_executor.anomaly_check_skip_reason,
        )

    def _rebind_runner(self, runner: Any) -> None:
        """Point nested components at a new runner (same process, rare rebuild)."""
        if runner is self.runner:
            return
        logger.info("[runtime_guard] rebinding processor singleton to a new runner")
        ascend = runner.ascend_config
        runtime_config: RuntimeConfig = ascend.runtime_config
        self.runner = runner
        self.runtime_config = runtime_config
        self.action_executor.rebind_runner(runner, runtime_config=runtime_config)
        self.detectors.rebind_runner(runner)
        # Tokenizer may differ across runners; force lazy reload.
        self._tokenizer = None
        self._tokenizer_failed = False
        self.action_executor.start()
        if not self._bus_worker.started:
            self._bus_worker.start()

    def shutdown(self) -> None:
        """Stop async workers (process teardown / tests)."""
        try:
            # Finish any in-flight merged bus before tearing the worker down.
            # Bounded: a stuck collective (dead peer) must not hang teardown.
            with contextlib.suppress(Exception):
                self._drain_merged_bus(warn_if_pending=False, timeout=_SHUTDOWN_BUS_DRAIN_TIMEOUT_S)
            self._bus_worker.stop()
        except Exception:
            logger.debug("[runtime_guard] bus worker stop failed", exc_info=True)
        try:
            self.action_executor.stop()
        except Exception:
            logger.debug("[runtime_guard] action worker stop failed", exc_info=True)
        try:
            from vllm_ascend.observability.runtime_guard.rare_logprob_feed import (
                reset_rare_logprob_feed_queue_for_tests,
            )

            # Production teardown: stop the singleton feed worker (same helper
            # the UTs use to drop it). Avoid leaving a daemon thread after exit.
            reset_rare_logprob_feed_queue_for_tests()
        except Exception:
            logger.debug("[runtime_guard] rare feed queue stop failed", exc_info=True)

    def warmup_detectors(self) -> None:
        """Build detector artifacts that must exist before the first real step.

        Called from ModelRunner warmup / post-``load_model``. Currently builds
        the rare_chars per-tokenizer table when that detector is enabled.
        """
        try:
            tok = self._get_detector_tokenizer()
        except Exception:
            tok = None
        try:
            self.detectors.warmup_rare_chars(tok)
        except Exception:
            logger.exception("[runtime_guard] rare_chars warmup failed")

    # ---- step entry (all ranks) --------------------------------------------

    def wave_head_sync(
        self,
        *,
        scheduler_output: Any | None = None,
    ) -> bool:
        """Wave-head config+dump bus (merged due bus or local poll/stash).

        Not config-only: dump job delivery also rides this path. Async TP>1
        returns ``False`` immediately; apply/stash happens in ``end_of_wave``.
        Manual-dump arming is gated by ``begin_wave`` /
        ``end_of_wave(has_scheduled_tokens=…)``, not by this method.
        """
        logger.debug("[runtime_guard sync] enter stage=wave_head_sync")
        prev_so = self._scheduler_output_for_step
        so = scheduler_output if scheduler_output is not None else prev_so
        self._scheduler_output_for_step = so
        try:
            changed = self._run_wave_head_bus()
            # Clear IO wave cache only when something may append this step.
            # Runs *after* sync so a hot-reload that turns IO consumers on
            # still clears before sample/detect. Idle A (detectors off) skips.
            if self.runtime_config.needs_cumulative_io():
                RequestIoSnapshotManager.get().clear_wave_cache()
            return changed
        finally:
            self._scheduler_output_for_step = prev_so

    def begin_wave(
        self,
        *,
        has_scheduled_tokens: bool = True,
        scheduler_output: Any | None = None,
    ) -> None:
        """Lockstep runtime_guard sync for one engine wave (real step or idle dummy).

        Wave-head: merged config+dump TP0 due-broadcast (idle pays only that).
        End-of-wave: deferred auto D2H + local manual dump (no dump collective).

        Must run on every **last-PP** rank of that EngineCore each wave —
        including idle DP ranks that take ``execute_dummy_batch`` and skip
        ``execute_model``. Non-last PP returns immediately (no cross-PP bus;
        detect/dump already gated elsewhere). Do not put this inside
        ``_dummy_run``: ``execute_model`` may already sync then call
        ``_dummy_run``. Never use a cross-DP full-world collective for config
        hot-reload.

        ``scheduler_output`` (optional): lets MRV2 see scheduled tokens for
        later manual dump at end-of-wave after prepare.
        """
        if not should_run_wave_sync_on_rank():
            return
        # Rank introspection for debug logs only: skip the getattrs and the
        # get_pp_group() try/except when DEBUG is off (guard-all-off zero cost).
        debug_on = logger.isEnabledFor(logging.DEBUG)
        if debug_on:
            runner = self.runner
            dp = getattr(runner, "dp_rank", "?")
            tp = getattr(runner, "tp_rank", "?")
            try:
                pp = get_pp_group().rank_in_group
            except Exception:
                pp = "?"
            logger.debug(
                "[runtime_guard sync] enter begin_wave has_scheduled_tokens=%s dp=%s tp=%s pp=%s",
                has_scheduled_tokens,
                dp,
                tp,
                pp,
            )
        self._scheduler_output_for_step = scheduler_output
        try:
            self.wave_tracker.advance(has_scheduled_tokens=has_scheduled_tokens)
            cfg = self.runtime_config
            # Wave-head collectives exist only for config/dump lanes. Detectors
            # run in sample phase and must not force an empty due-broadcast every
            # wave when hot-reload and dump are both off. Gates below are shared
            # config (identical on every TP rank) — never key off local job
            # queues, which differ across ranks.
            need_wave_head_bus = (
                bool(cfg.hot_reload_enabled) or bool(cfg.manual_dump_armed()) or bool(cfg.dump_enabled())
            )
            if need_wave_head_bus:
                self.wave_head_sync(scheduler_output=scheduler_output)
            elif self._kv_dump_jobs:
                # Dump inactive: drop with per-arm refund (quota was consumed at
                # arm time; no D2H will happen).
                self._drop_pending_dump_jobs()
            # Prompt cache must not wait for sample-phase hooks / bus lanes.
            # With hot-reload, the only prefill wave that carries
            # ``scheduled_new_reqs`` can land while detectors are still off; bus
            # may enable hooks at end-of-wave, after which n_new=0 forever and
            # Bug #9 cache never writes (S06 empty prompt). Detector-only also
            # needs this path without paying an empty merged-bus collective.
            # Caching here is cheap (new reqs only) and idempotent.
            self._cache_prompt_token_ids_from_scheduler_output(scheduler_output)
            # Same gate as the prompt cache, not sample-phase hooks. Hot-reload
            # can cache prompts while detectors are still off; those entries
            # must still be marked and reaped or they leak until process exit.
            # A busy wave's finish is marked in ``run_sample_phase``; this only
            # covers the trailing empty batch, which never reaches sample.
            finished = getattr(scheduler_output, "finished_req_ids", None)
            if finished and int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0) == 0:
                self.mark_finished(finished)
            self._reap_finished_requests()
            self._end_of_wave_if_no_sample(has_scheduled_tokens=has_scheduled_tokens)
        finally:
            self._scheduler_output_for_step = None
            if debug_on:
                logger.debug(
                    "[runtime_guard sync] leave begin_wave has_scheduled_tokens=%s dp=%s tp=%s pp=%s",
                    has_scheduled_tokens,
                    dp,
                    tp,
                    pp,
                )

    def _end_of_wave_if_no_sample(self, *, has_scheduled_tokens: bool) -> None:
        """Safety-net end-of-wave when this wave will not ``run_sample_phase``."""
        if has_scheduled_tokens:
            return
        self.end_of_wave(has_scheduled_tokens=False)

    def _cache_prompt_token_ids_from_scheduler_output(
        self,
        scheduler_output: Any | None,
    ) -> None:
        """Capture prompt_token_ids from each scheduled new request.

        Bug #9 fix: v2 ``RequestState.all_token_ids`` is a StagedWriteTensor
        whose host mirror stays 0 until ``apply_staged_writes`` commits, and
        ``_remove_request`` pops the id from ``req_id_to_index`` on finish —
        both windows make the snapshot path return zeros or empty. Cache the
        ids here on the first prefill wave so later snapshots (crash or
        finish) read the real prompt. Idempotent per request.

        Called from ``begin_wave`` even when ``needs_sample_phase_hooks`` is
        false (hot-reload path): the sole ``scheduled_new_reqs`` wave must not
        be skipped while detectors are still off.
        """
        if scheduler_output is None:
            return
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
        if not new_reqs:
            return
        store = RequestGuardStore.get()
        for req in new_reqs:
            req_id = getattr(req, "req_id", None)
            if not req_id:
                continue
            ids = getattr(req, "prompt_token_ids", None)
            if ids is None:
                continue
            store.set_prompt_token_ids(str(req_id), ids)

    # ---- sample / get_output hooks ----------------------------------------

    def mark_finished(self, finished_req_ids: Any) -> None:
        """Mark requests finished; defer Store.clear until last sample is consumed.

        Runner order is ``mark_finished`` → (optional) ``record_sample_waves``
        → ``check_after_sample`` / async ``get_output``. Only Store
        :meth:`~RequestGuardStore.mark_finished` runs here so the last stamp /
        detect / append still see the same state. Sidecars + clear happen in
        :meth:`_reap_finished_requests`.

        When ``rare_chars`` is enabled, look-ahead flush runs at reap (after
        ``rare_feed_jobs`` drain) so async D2H+feed cannot race ``finish_row``.
        """
        if not finished_req_ids:
            return
        RequestGuardStore.get().mark_finished(finished_req_ids, wave=self._current_wave())

    def _current_wave(self) -> int:
        return int(self.wave_tracker.current_wave())

    def _reap_finished_requests(self) -> None:
        """Clear reqs that are finished and drained."""
        store = RequestGuardStore.get()
        wave = self._current_wave()
        reapable = store.list_reapable(current_wave=wave)
        if not reapable:
            return
        # Drain pins normally → finish look-ahead. Force-cleared pins → skip
        # finish (incomplete feed); still clear to avoid Store/detector leaks.
        if self.detectors.rare_chars_enabled():
            finishable, incomplete = store.partition_rare_finish_reapable(reapable)
            if incomplete:
                logger.warning(
                    "[runtime_guard: rare_chars] skip finish after force-clear (incomplete feed) req_ids=%s",
                    incomplete,
                )
            if finishable:
                for alert in self.detectors.finish_rare_chars(finishable):
                    self._handle_alert(alert, detector=self.detectors.get(alert.incident_type))
        store.clear_many(reapable, detectors=self.detectors)
        self.wave_tracker.discard_many(reapable)

    def should_check_after_spec(self) -> bool:
        if not self.action_executor.is_action_leader():
            return False
        return self.detectors.spec_acceptance_enabled()

    def needs_sample_phase_hooks(self) -> bool:
        """True when sample-phase runtime_guard hooks must run (else pure ``sample_fn``)."""
        return bool(self.runtime_config.needs_sample_phase_hooks())

    def is_fully_off(self) -> bool:
        """True when fully off — skip hot shells (see RuntimeConfig.is_fully_off)."""
        return bool(self.runtime_config.is_fully_off())

    def _soft_fail(self, hook: str, fn: Callable[[], Any]) -> Any:
        # Guard hooks are observational: any exception must stay inside the
        # guard and never reach the engine loop / async copy thread.
        try:
            return fn()
        except Exception:
            logger.exception("[runtime_guard soft-fail] hook=%s raised; skipped this step", hook)
            return None

    def check_after_spec(
        self,
        sampled_tokens: Any,
        accepted_token_nums: Any,
        req_ids: list[str] | None = None,
        input_batch: Any | None = None,
    ) -> None:
        """Speculative step hook: record accepted tokens + run registered spec detectors.

        Callers should gate with :meth:`should_check_after_spec` when they need
        to skip expensive accepted-count materialization.

        Prefer passing the wave ``input_batch`` (``_last_input_batch``): MRV2
        has already cleared ``runner.input_batch`` by the time this runs.
        """
        batch = input_batch if input_batch is not None else self._last_input_batch

        def _run() -> None:
            for alert in self.detectors.check_after_spec(
                sampled_tokens,
                accepted_token_nums,
                req_ids=req_ids,
                input_batch=batch,
            ):
                self._handle_alert(alert, detector=self.detectors.get(alert.incident_type))

        self._soft_fail("check_after_spec", _run)

    def record_sample_waves(self, req_ids: list[str] | None) -> None:
        self.wave_tracker.record_sample_waves(req_ids)

    def _should_record_sample_waves(self, *, use_async: bool) -> bool:
        """Async: only TP0 (output rank) stamps — matches AscendAsync* wrap.

        Non-TP0 never runs ``get_output`` / ``take_sample_wave`` under async
        scheduling; recording there would leave ``pending`` stamps until
        ``max_deferred_waves`` force-reap.
        """
        if not use_async:
            return True
        try:
            return runner_tp_rank(self.runner) == 0
        except Exception:
            return True

    # ---- single sink for post-pre-sample runtime_guard hooks ---------------

    def run_sample_phase(
        self,
        *,
        sample_fn: Callable[[], SamplePhaseResult],
        speculative_config: Any,
        use_async: bool,
        accepted_token_nums_fn: Callable[[SamplePhaseResult], Any] | None = None,
    ) -> SamplePhaseResult:
        """Single sink for post-pre-sample runtime_guard hooks (v2).

        Hook ordering is owned by ``RuntimeGuardProcessor`` rather than the runner.

        Hook 1 (``check_before_sample``) stays on the compute_logits wrap inside
        :func:`~vllm_ascend.observability.runtime_guard.hooks.runtime_guard_sample_tokens`
        so it fires BEFORE grammar bitmask.

        Hook sequence (``S1`` golden path):
            1.5. drain merged bus (TP Gloo) before ``sample_fn`` / connector
            2. ``sample_fn()`` returns :class:`SamplePhaseResult`
            3. ``mark_finished``
            4. ``check_after_spec`` (spec only; ``accepted_token_nums_fn`` for branch)
            5. ``record_sample_waves``
            6. ``check_after_sample`` (host-ready ids only; see defer note below)
            7. ``end_of_wave`` (deferred D2H + manual; bus drain is usually a no-op)

        Native KV capture uses ``dump_kv`` actions only (fully decoupled from
        Ascend/msprobe PrecisionDebugger dump).

        After-sample deferral: when ``use_async`` is set **or** the runner
        returned an :class:`~vllm.v1.outputs.AsyncModelRunnerOutput` (v2 always
        does, even under sync scheduling), hook 6 is skipped here.
        ``AscendAsync*`` ``get_output`` runs it after D2H + ``num_sampled`` trim.
        Appending ``AsyncOutput.sampled_token_ids`` (padded numpy) here inflated
        cumulative IO and false-triggered ``token_repeat`` (W2-3 / D-11).
        """
        # Finish any wave-head DueBitsBusWorker collective on the inference
        # thread *before* ``sample_fn``. ``sample_tokens`` calls
        # ``kv_connector.post_forward`` → SFA ``get_finished`` →
        # ``all_gather_object`` on the same TP ``cpu_group``. Draining here
        # keeps forward overlap, but guarantees a consistent Gloo order so
        # ranks cannot interleave bus broadcast with connector all_gather.
        # No-sample waves still drain in ``end_of_wave`` / begin_wave finally.
        self._drain_merged_bus_before_sample_tp_gloo()
        # sample and mark_finished are shared. Detectors off still stamps
        # finish before end-of-wave so a same-wave manual report can read the
        # prompt cache; reap waits until the next ``begin_wave``.
        result = sample_fn()
        if not self.needs_sample_phase_hooks():
            self._soft_fail("mark_finished", lambda: self.mark_finished(result.finished_req_ids))
            # End-of-wave gate uses collectives — do not soft-fail (desync/hang).
            self.end_of_wave(has_scheduled_tokens=True)
            return result

        # Retain wave batch for block_ids after MRV2 clears execute_model_state.
        if result.input_batch is not None:
            self._last_input_batch = result.input_batch
        # Hook 2b: rare_chars from Guard-stashed logits (no API
        # SamplingParams.logprobs). Must run before logits reuse /
        # async after-sample deferral.
        self._soft_fail(
            "check_rare_chars",
            lambda: self.check_rare_chars_from_stash(
                sampled_token_ids=getattr(result.sampler_output, "sampled_token_ids", None),
                num_sampled=getattr(result, "num_sampled", None),
            ),
        )
        # Hook 3: mark_finished (once; after rare collect stash)
        self._soft_fail("mark_finished", lambda: self.mark_finished(result.finished_req_ids))
        # Hook 4: check_after_spec (spec only). Gate here to skip the
        # accepted_token_nums_fn callback when detection is off; soft-fail
        # lives inside check_after_spec itself.
        if speculative_config is not None and self.should_check_after_spec():
            if accepted_token_nums_fn is not None:
                accepted_token_nums = accepted_token_nums_fn(result)
            else:
                accepted_token_nums = None
            self.check_after_spec(
                sampled_tokens=result.sampler_output.sampled_token_ids,
                accepted_token_nums=accepted_token_nums,
                req_ids=result.req_ids_output_copy,
                input_batch=self._last_input_batch,
            )
        # Hook 5: record_sample_waves (sync: all ranks; async: output-rank TP0 only)
        if self._should_record_sample_waves(use_async=use_async):
            self._soft_fail(
                "record_sample_waves",
                lambda: self.record_sample_waves(result.req_ids_output_copy),
            )
        # Hook 6: check_after_sample only when host ids are already trimmed.
        # v2 returns AsyncOutput under sync scheduling too — pad rows must wait
        # for AscendAsyncOutput.get_output (executor always calls get_output).
        defer_after_sample = use_async or isinstance(
            getattr(result, "model_runner_output", None), AsyncModelRunnerOutput
        )
        if not defer_after_sample:
            self._soft_fail(
                "check_after_sample",
                lambda: self.check_after_sample(
                    sampled_token_ids=result.valid_sampled_token_ids,
                    req_ids=result.req_ids_output_copy,
                ),
            )
        # Hook 7: end-of-wave config+dump gate (collectives — no soft-fail).
        self.end_of_wave(has_scheduled_tokens=True)
        return result

    def check_before_sample(
        self,
        *,
        logits: Any,
        logits_indices: Any = None,
        input_batch: Any = None,
    ) -> None:
        """Pre-sample hook: ``logits_finite`` (and future pre-sample detectors)."""
        self._last_input_batch = input_batch

        def _run() -> None:
            for alert in self.detectors.check_before_sample(
                logits=logits,
                logits_indices=logits_indices,
                input_batch=input_batch,
            ):
                self._handle_alert(alert, detector=self.detectors.get(alert.incident_type))

        self._soft_fail("check_before_sample", _run)

    def check_rare_chars_from_stash(
        self,
        *,
        sampled_token_ids: Any,
        num_sampled: Any = None,
    ) -> None:
        """After-sample rare_chars collect from stashed pre-sample logits."""
        from vllm_ascend.observability.runtime_guard.hooks import take_pre_sample_logits

        if not self.detectors.rare_chars_enabled():
            take_pre_sample_logits(self.runner)
            return

        logits = take_pre_sample_logits(self.runner)
        if logits is None:
            return
        self._schedule_rare_collect(logits, sampled_token_ids, num_sampled=num_sampled)

    @staticmethod
    def _mask_chunked_prefill_tokens(sampled_token_ids: Any, num_sampled: Any) -> Any:
        """Force ``-1`` on rows with ``num_sampled==0`` (chunked-prefill phantoms)."""
        import torch

        if num_sampled is None or not isinstance(sampled_token_ids, torch.Tensor):
            return sampled_token_ids
        if isinstance(num_sampled, torch.Tensor):
            ns = num_sampled.detach().reshape(-1)
        else:
            try:
                ns = torch.as_tensor(num_sampled, device=sampled_token_ids.device).reshape(-1)
            except Exception:
                return sampled_token_ids
        if ns.numel() != sampled_token_ids.shape[0]:
            return sampled_token_ids
        dead = ns <= 0
        if not bool(dead.any().item() if hasattr(dead, "any") else any(dead)):
            return sampled_token_ids
        out = sampled_token_ids.clone()
        out[dead] = -1
        return out

    def _note_rare_stream_gap(self, req_ids: list[str] | None = None) -> None:
        """Reset rare_chars UTF-8 decoder state after a skipped feed step."""
        detector = self.detectors.get("rare_chars")
        note = getattr(detector, "note_stream_gap", None) if detector is not None else None
        if not callable(note):
            return
        ids = req_ids
        if not ids:
            batch = getattr(self, "_last_input_batch", None)
            ids = list(getattr(batch, "req_ids", None) or []) if batch is not None else []
        if ids:
            note(ids)

    def _schedule_rare_collect(
        self,
        logits: Any,
        sampled_token_ids: Any,
        *,
        num_sampled: Any = None,
    ) -> None:
        """Launch (top1, sampled) on main; D2H+feed deferred to RareLogprobFeedQueue."""
        from vllm_ascend.observability.runtime_guard.hooks import is_async_output_rank

        if not is_async_output_rank():
            return
        try:
            if not get_pp_group().is_last_rank:
                return
        except Exception:
            pass
        import torch

        from vllm_ascend.observability.runtime_guard.detector.rare_chars import (
            align_sampled_token_ids_to_logits,
        )

        if not isinstance(logits, torch.Tensor) or not isinstance(sampled_token_ids, torch.Tensor):
            return
        if logits.numel() == 0 or logits.dim() != 2:
            return
        try:
            sampled_token_ids = self._mask_chunked_prefill_tokens(sampled_token_ids, num_sampled)
            cu_num_logits = self._rare_cu_num_logits(num_logit_rows=int(logits.shape[0]))
            num_logit_rows = int(logits.shape[0])
            aligned = align_sampled_token_ids_to_logits(
                sampled_token_ids,
                num_logit_rows,
                cu_num_logits=cu_num_logits,
            )
            if aligned is None:
                # Layout miss: skip this step's collect (fail closed). Rate-limited
                # so MTP/adaptive shape bugs are visible without per-step spam.
                samp_shape = tuple(sampled_token_ids.shape)
                cu_tail = None
                if cu_num_logits is not None:
                    try:
                        cu_list = list(cu_num_logits)
                        cu_tail = (len(cu_list), cu_list[-1] if cu_list else None)
                    except TypeError:
                        cu_tail = type(cu_num_logits).__name__
                logger.warning_once(
                    "[runtime_guard: rare_chars] align miss; skip collect this step "
                    "(enabled but no detection for mismatched layouts). "
                    "logit_rows=%s sampled_shape=%s cu_num_logits=%s",
                    num_logit_rows,
                    samp_shape,
                    cu_tail,
                )
                # Skipped feed creates a UTF-8 stream hole; reset decoder state.
                self._note_rare_stream_gap()
                return
            token_ids, slots_per_req, cu_aligned = aligned
            from vllm_ascend.worker.v2.sample.logprob import compute_top1_and_chosen_logprobs

            packed = compute_top1_and_chosen_logprobs(logits, token_ids, packed=True)
            if slots_per_req > 1:
                logger.info_once("[runtime_guard: rare_chars] MTP-aligned collect enabled (slots_per_req>1)")
            elif cu_aligned is not None:
                logger.info_once("[runtime_guard: rare_chars] adaptive/cu_num_logits collect enabled")
            self._stash_rare_batch(
                packed,
                token_ids=token_ids,
                slots_per_req=slots_per_req,
                cu_num_logits=cu_aligned,
            )
        except Exception:
            logger.exception("[runtime_guard: rare_chars] collect failed")

    def _rare_cu_num_logits(self, *, num_logit_rows: int | None = None) -> Any | None:
        """Best-effort ``cu_num_logits`` from the current sample-phase batch.

        Prefer the device tensor when the host ``cu_num_logits_np`` is stale
        (adaptive verification keeps true boundaries on device only).
        """
        batch = getattr(self, "_last_input_batch", None)
        if batch is None:
            batch = getattr(self.runner, "input_batch", None)
        if batch is None:
            return None
        cu_np = getattr(batch, "cu_num_logits_np", None)
        cu_dev = getattr(batch, "cu_num_logits", None)
        if cu_np is not None and num_logit_rows is not None:
            try:
                tail = int(cu_np[-1]) if len(cu_np) else -1
            except Exception:
                tail = -1
            if tail != int(num_logit_rows):
                # Stale host mirror under adaptive verification — use device.
                if cu_dev is not None:
                    return cu_dev
                return None
            return cu_np
        if cu_np is not None:
            return cu_np
        return cu_dev

    def _stash_rare_batch(
        self,
        packed: Any,
        *,
        token_ids: Any | None = None,
        slots_per_req: int = 1,
        cu_num_logits: list[int] | None = None,
    ) -> None:
        """Stash this step's :class:`RareLogprobBatch` for AsyncOutput."""
        import torch

        from vllm_ascend.observability.runtime_guard.rare_logprob_feed import RareLogprobBatch

        leaked = getattr(self, "_step_rare_batch", None)
        if leaked is not None:
            if leaked.ready_event is not None:
                leaked.ready_event.synchronize()
            del leaked
            logger.warning("[runtime_guard: rare_chars] dropped unconsumed step rare batch")
        main_stream = getattr(self.runner, "main_stream", None)
        ready_event = torch.cuda.Event(blocking=True)
        if main_stream is not None:
            ready_event.record(main_stream)
        else:
            ready_event.record()
        tok = None
        if isinstance(token_ids, torch.Tensor):
            tok = token_ids.detach()
        self._step_rare_batch = RareLogprobBatch(
            device_logprobs=packed,
            ready_event=ready_event,
            device_token_ids=tok,
            slots_per_req=int(slots_per_req),
            cu_num_logits=list(cu_num_logits) if cu_num_logits is not None else None,
        )

    def take_step_rare_batch(self) -> Any | None:
        """Detach this step's :class:`RareLogprobBatch` for AsyncOutput."""
        pending = getattr(self, "_step_rare_batch", None)
        self._step_rare_batch = None
        return pending

    def _copy_rare_batch_to_host(self, batch: Any) -> tuple[Any, Any] | None:
        """Wait for collect, then D2H pairs (+ optional aligned token ids)."""
        import torch
        from vllm.v1.worker.gpu.async_utils import stream as copy_stream_ctx

        packed = batch.device_logprobs
        token_ids = getattr(batch, "device_token_ids", None)
        ready_event = batch.ready_event
        if ready_event is not None:
            ready_event.synchronize()
        if packed is None:
            return None
        runner = self.runner
        copy_stream = getattr(runner, "output_copy_stream", None)
        main_stream = getattr(runner, "main_stream", None)
        cpu = torch.empty(packed.shape, dtype=torch.float32, device="cpu", pin_memory=True)
        cpu_tok = None
        if isinstance(token_ids, torch.Tensor):
            cpu_tok = torch.empty(token_ids.shape, dtype=torch.int64, device="cpu", pin_memory=True)
        if copy_stream is None or main_stream is None:
            cpu.copy_(packed)
            if cpu_tok is not None:
                cpu_tok.copy_(token_ids)
            return cpu, cpu_tok
        copy_ev = torch.cuda.Event(blocking=True)
        with copy_stream_ctx(copy_stream, main_stream):
            cpu.copy_(packed, non_blocking=True)
            if cpu_tok is not None:
                cpu_tok.copy_(token_ids, non_blocking=True)
            copy_ev.record(copy_stream)
        copy_ev.synchronize()
        return cpu, cpu_tok

    def feed_rare_logprobs(self, output: Any, *, batch: Any | None = None) -> None:
        """Submit rare logprob D2H + detector feed onto RareLogprobFeedQueue."""
        if batch is None:
            return
        req_ids = [str(rid) for rid in (getattr(output, "req_ids", None) or []) if rid]
        n_req = len(req_ids)
        sampled = getattr(output, "sampled_token_ids", None)
        slots_per_req = int(getattr(batch, "slots_per_req", 1) or 0)
        cu_num_logits = getattr(batch, "cu_num_logits", None)

        if n_req <= 0:
            if batch.ready_event is not None:
                batch.ready_event.synchronize()
            del batch
            return

        pinned = tuple(rid for rid in req_ids[:n_req] if rid)
        store = RequestGuardStore.get()
        pinned_live = False
        try:
            if pinned:
                store.add_rare_feed_jobs(pinned)
                pinned_live = True

            def _finish_feed(
                rare_batch=batch,
                req_ids=req_ids,
                n_req=n_req,
                sampled=sampled,
                pinned_ids=pinned,
                slots_per_req=slots_per_req,
                cu_num_logits=cu_num_logits,
            ) -> None:
                try:
                    copied = self._copy_rare_batch_to_host(rare_batch)
                    del rare_batch
                    if copied is not None and n_req > 0:
                        cpu, cpu_tok = copied
                        self._pack_and_feed_rare(
                            cpu,
                            sampled,
                            req_ids,
                            n_req,
                            host_token_ids=cpu_tok,
                            slots_per_req=slots_per_req,
                            cu_num_logits=cu_num_logits,
                        )
                except Exception:
                    logger.exception("[runtime_guard: rare_chars] async feed finish failed")
                finally:
                    if pinned_ids:
                        RequestGuardStore.get().finish_rare_feed_jobs(pinned_ids)
                    # Idle servers: last pin drop must still flush finish/look-ahead.
                    with contextlib.suppress(Exception):
                        self._reap_finished_requests()

            from vllm_ascend.observability.runtime_guard.rare_logprob_feed import (
                get_rare_logprob_feed_queue,
                rare_sync_feed_enabled,
            )

            # Debug short path: D2H+feed on this thread (no async hide). Default stays queue.
            if rare_sync_feed_enabled():
                logger.info_once("[runtime_guard: rare_chars] sync feed (VLLM_ASCEND_RG_RARE_SYNC_FEED=1; debug only)")
                _finish_feed()
                pinned_live = False
                return

            ok = bool(get_rare_logprob_feed_queue().submit(_finish_feed))
            if not ok:
                if pinned_live:
                    store.finish_rare_feed_jobs(pinned)
                    pinned_live = False
                if batch.ready_event is not None:
                    batch.ready_event.synchronize()
                del batch
                self._note_rare_stream_gap(req_ids)
                logger.warning(
                    "[runtime_guard: rare_chars] feed queue full; dropped sync+feed req_ids=%s",
                    req_ids,
                )
                return
            pinned_live = False  # ownership transferred to the feed job
        except Exception:
            if pinned_live:
                with contextlib.suppress(Exception):
                    store.finish_rare_feed_jobs(pinned)
            if batch.ready_event is not None:
                with contextlib.suppress(Exception):
                    batch.ready_event.synchronize()
            del batch
            self._note_rare_stream_gap(req_ids)
            logger.exception("[runtime_guard: rare_chars] feed submit failed")

    def _pack_and_feed_rare(
        self,
        cpu: Any,
        sampled: Any,
        req_ids: list[str],
        n_req: int,
        *,
        host_token_ids: Any | None = None,
        slots_per_req: int = 1,
        cu_num_logits: list[int] | None = None,
    ) -> None:
        try:
            from vllm_ascend.observability.runtime_guard.detector.rare_chars import build_rare_feed_arrays

            token_ids, top1, chosen, expanded_req_ids = build_rare_feed_arrays(
                cpu,
                sampled,
                n_req,
                host_token_ids=host_token_ids,
                slots_per_req=slots_per_req,
                req_ids=req_ids,
                cu_num_logits=cu_num_logits,
            )
        except Exception:
            logger.exception("[runtime_guard: rare_chars] feed array materialize failed")
            return
        n = int(token_ids.shape[0])
        if n <= 0:
            return
        feed_req_ids = expanded_req_ids if expanded_req_ids is not None else req_ids[:n]
        detector = self.detectors.get("rare_chars")
        if detector is None:
            return
        try:
            for alert in detector.feed_precomputed(
                req_ids=feed_req_ids[:n],
                token_ids=token_ids,
                top1_logprobs=top1,
                chosen_logprobs=chosen,
            ):
                self._handle_alert(alert, detector=detector)
        except Exception:
            logger.exception("[runtime_guard: rare_chars] feed_precomputed failed")

    def check_after_sample(
        self,
        sampled_token_ids: Any,
        req_ids: list[str] | None = None,
    ) -> None:
        """Sample-step hook: drain logits_finite + enqueue CPU detect.

        `logits_finite` already launched / resolved its gate on before-sample
        (async ``.item()`` wait completes here; ``item_sync`` resolved earlier);
        here we drain those incidents. Wave stamp + IO append stay on this
        thread (sync sample or async ``get_output``).
        ``token_repeat`` runs later on ActionQueue;
        request finish does not wait. ``dump_kv`` may still arm after
        ``mark_finished`` (stamps ``request_finished_at_dump``); reaped ids
        are refused at arm.
        """

        def _run() -> None:
            wave_by_req: dict[str, int] = {}
            wave_tracker = self.wave_tracker
            async_sched = bool(getattr(self.runner, "use_async_scheduling", False))
            ids = list(req_ids) if req_ids else []
            if async_sched and not ids:
                logger.warning_once(
                    "[runtime_guard wave] async check_after_sample without req_ids; "
                    "arm_wave will fall back to current_wave (may race advance_wave)"
                )
            for rid in ids:
                if not rid:
                    continue
                rid_s = str(rid)
                stamped = wave_tracker.take_sample_wave(rid_s)
                if stamped is not None:
                    wave_by_req[rid_s] = stamped
                elif async_sched:
                    logger.warning(
                        "[runtime_guard wave] missing sample-wave stamp for req_id=%s under async "
                        "scheduling; arm_wave falls back to current_wave (may be polluted)",
                        rid_s,
                    )
            logits_alerts, snap = self.detectors.after_sample_hot_path(
                sampled_token_ids,
                req_ids=req_ids,
            )
            log_sampling_meta_debug(self.runner, req_ids)
            for alert in logits_alerts:
                arm_wave = wave_by_req.get(alert.req_id) if alert.req_id else None
                self._handle_alert(
                    alert,
                    detector=self.detectors.get(alert.incident_type),
                    arm_wave=arm_wave,
                )
            if snap is not None:
                # Chunked-prefill discard clears sampled rows: skip empty CPU
                # jobs so ActionQueue is not flooded (W1-3 / R-06 long ctx).
                # Store-only token_repeat fold needs a job only when this step
                # produced at least one non-empty row (append already ran).
                if snap.has_nonempty_sampled:
                    self._enqueue_after_sample_cpu(snap, wave_by_req)
            self._reap_finished_requests()

        self._soft_fail("check_after_sample", _run)

    def _enqueue_after_sample_cpu(
        self,
        snap: Any,
        wave_by_req: dict[str, int],
    ) -> None:
        """Submit CPU after-sample detect; never run inline on get_output."""
        req_ids_job = [rid for rid in snap.req_ids if rid]
        store = RequestGuardStore.get()
        store.add_cpu_jobs(req_ids_job)

        def _cpu_job(
            snap: Any = snap,
            wave_by_req: dict[str, int] = wave_by_req,
            req_ids_job: list[str] = req_ids_job,
        ) -> None:
            try:
                for alert in self.detectors.run_after_sample_cpu(snap):
                    arm_wave = wave_by_req.get(alert.req_id) if alert.req_id else None
                    self._handle_alert(
                        alert,
                        detector=self.detectors.get(alert.incident_type),
                        arm_wave=arm_wave,
                    )
            except Exception:
                logger.exception("[runtime_guard] after-sample CPU detect failed")
            finally:
                RequestGuardStore.get().finish_cpu_jobs(req_ids_job)
                self._reap_finished_requests()

        queue = self.action_executor.action_queue
        ok = bool(queue.submit(_cpu_job, heavy=True))
        if not ok:
            logger.warning(
                "[runtime_guard] after-sample CPU detect dropped (queue full or stopping); "
                "token_repeat may miss this step req_ids=%s",
                req_ids_job,
            )
            store.finish_cpu_jobs(req_ids_job)


# ---- sampling meta debug ----


def log_sampling_meta_debug(runner: Any, req_ids: list[str] | None) -> None:
    """DEBUG ``[SamplingMeta]`` for local-batch reqs (TP0 + last PP).

    Gated by logger level only (no JSON switch). Skips ``.item()`` work when
    DEBUG is off. Soft-fail: never raise into the sample path.
    """
    if not logger.isEnabledFor(logging.DEBUG):
        return
    try:
        _emit_sampling_meta_debug(runner, req_ids)
    except Exception as exc:
        logger.debug("[runtime_guard] SamplingMeta log failed: %s", exc, exc_info=True)


def _emit_sampling_meta_debug(runner: Any, req_ids: list[str] | None) -> None:
    # Process-group TP rank (v1 runners have no reliable ``tp_rank`` attr).
    if runner_tp_rank(runner) != 0:
        return
    if not get_pp_group().is_last_rank:
        return

    input_batch = getattr(runner, "input_batch", None)
    if input_batch is None:
        return
    sampling_metadata = getattr(input_batch, "sampling_metadata", None)
    if sampling_metadata is None:
        return

    batch_ids = list(getattr(input_batch, "req_ids", None) or [])
    want = {str(r) for r in (req_ids or []) if r} if req_ids else set(batch_ids)
    if not want:
        return

    for req_idx, req_id in enumerate(batch_ids):
        if not req_id or str(req_id) not in want:
            continue

        temp = sampling_metadata.temperature[req_idx].item() if sampling_metadata.temperature is not None else None
        topk = sampling_metadata.top_k[req_idx].item() if sampling_metadata.top_k is not None else None
        topp = sampling_metadata.top_p[req_idx].item() if sampling_metadata.top_p is not None else None

        freq_pen = sampling_metadata.frequency_penalties[req_idx].item()
        pres_pen = sampling_metadata.presence_penalties[req_idx].item()
        rep_pen = sampling_metadata.repetition_penalties[req_idx].item()

        bad_words = sampling_metadata.bad_words_token_ids
        req_bad_words = bad_words.get(req_idx, []) if bad_words else []
        req_output_tokens = (
            sampling_metadata.output_token_ids[req_idx]
            if sampling_metadata.output_token_ids and req_idx < len(sampling_metadata.output_token_ids)
            else []
        )
        req_spec_tokens = (
            sampling_metadata.spec_token_ids[req_idx]
            if sampling_metadata.spec_token_ids and req_idx < len(sampling_metadata.spec_token_ids)
            else None
        )
        if sampling_metadata.logprob_token_ids:
            req_logprob_tokens = sampling_metadata.logprob_token_ids.get(req_idx, [])
        else:
            req_logprob_tokens = None

        logger.debug(
            "[SamplingMeta] req_id=%s req_idx=%d "
            "dp_rank=%d tp_rank=%d "
            "temperature=%.4f top_k=%s top_p=%.4f "
            "freq_pen=%.4f pres_pen=%.4f rep_pen=%.4f "
            "bad_words_group_num=%d output_tokens_len=%d spec_tokens_len=%s logprob_target_tokens_len=%s "
            "all_greedy=%s all_random=%s max_num_logprobs=%s",
            req_id,
            req_idx,
            runner.dp_rank,
            runner.tp_rank,
            temp if temp is not None else -1,
            topk,
            topp if topp is not None else 1.0,
            freq_pen,
            pres_pen,
            rep_pen,
            len(req_bad_words),
            len(req_output_tokens),
            len(req_spec_tokens) if req_spec_tokens else None,
            len(req_logprob_tokens) if req_logprob_tokens else None,
            sampling_metadata.all_greedy,
            sampling_metadata.all_random,
            sampling_metadata.max_num_logprobs,
        )
