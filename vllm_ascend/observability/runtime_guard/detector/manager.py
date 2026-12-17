#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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

"""Detector manager: stage hooks over a private detector registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from weakref import ReferenceType, ref

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_guard.detector.base import (
    AnomalyDetector,
    DetectorRegistry,
    resolve_batch_req_ids,
)
from vllm_ascend.observability.runtime_guard.detector.logits_finite import LogitsFiniteDetector
from vllm_ascend.observability.runtime_guard.detector.spec_acceptance import SpecAcceptanceDetector
from vllm_ascend.observability.runtime_guard.detector.token_repeat import TokenRepeatDetector
from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
from vllm_ascend.observability.runtime_guard.rank_gate import runner_tp_rank, should_run_anomaly_check_on_rank
from vllm_ascend.observability.runtime_guard.state import Incident, RequestGuardStore

if TYPE_CHECKING:
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.state import RequestGuardState

logger = init_logger_ascend(__name__)


@dataclass
class AfterSampleCpuSnapshot:
    """Host-side after-sample gate inputs for ActionQueue CPU detect.

    Each output length is captured when the sample is appended to the Store.
    """

    req_ids: list[str]
    output_ends: dict[str, int]
    skip_req_ids: set[str] | None
    detector_epoch: int | None = None
    # Identity checks must not retain token buffers after a forced reap.
    request_states: dict[str, ReferenceType[Any] | None] | None = None


class DetectorManager:
    """Owns detectors; callers use stage hooks / ``get`` for alert routing."""

    def __init__(
        self,
        *,
        runtime_config: RuntimeConfig,
        runner: Any,
        detection_gate: Callable[[], bool] | None = None,
        detection_skip_reason: Callable[[], str | None] | None = None,
    ) -> None:
        self._runner = runner
        self._runtime_config = runtime_config
        self._detection_gate = detection_gate
        self._detection_skip_reason = detection_skip_reason
        self._spec_det = SpecAcceptanceDetector(
            runtime_config=runtime_config,
            runner=runner,
        )
        self._token_repeat_det = TokenRepeatDetector(
            runtime_config=runtime_config,
            runner=runner,
        )
        self._logits_finite_det = LogitsFiniteDetector(
            runtime_config=runtime_config,
            runner=runner,
        )
        self._registry = DetectorRegistry()
        for det in (
            self._spec_det,
            self._token_repeat_det,
            self._logits_finite_det,
        ):
            self._registry.register(det)

    def rebind_runner(self, runner: Any, *, defer_warmup: bool = False) -> None:
        """Point this manager and all detectors at a new runner."""
        self._runner = runner
        self._runtime_config = runner.ascend_config.runtime_config
        for det in self._registry:
            if det is self._token_repeat_det:
                self._token_repeat_det.rebind_runner(
                    runner, runtime_config=self._runtime_config, defer_warmup=defer_warmup
                )
            else:
                det.rebind_runner(runner, runtime_config=self._runtime_config)

    def get(self, incident_type: str) -> AnomalyDetector | None:
        """Resolve a detector for alert routing (``RuntimeGuardProcessor._handle_alert`` only)."""
        return self._registry.get(incident_type)

    def clear_finished(self, req_id: str, *, expected_state: RequestGuardState | None = None) -> None:
        """Drop per-request detector state when a request finishes.

        Shared fields (IO / waves) are cleared by
        :meth:`RequestGuardStore.clear`. This also clears ``detection_stopped``
        so direct callers / tests can re-detect without popping the whole state.
        Prefer Store.clear from ``RuntimeGuardProcessor._reap_finished_requests``.
        """
        state = RequestGuardStore.get().get_state(req_id)
        if state is not None and (expected_state is None or state is expected_state):
            state.detection_stopped = False
        for det in self._registry:
            det.clear_finished(req_id, expected_state=expected_state)

    def apply_runtime_config(self, *, defer_warmup: bool = False) -> None:
        """All-rank hook after runtime_config JSON sync — refresh detector deps.

        ``ConfigBackedDetector`` calls :meth:`AnomalyDetector.on_disabled` when
        a section flips ``enabled`` True→False (private maps only; not Store).
        """
        for det in self._registry:
            if det is self._token_repeat_det:
                self._token_repeat_det.refresh_from_config(defer_warmup=defer_warmup)
            else:
                det.refresh_from_config()

    def warmup_token_repeat(self) -> bool:
        return self._token_repeat_det.warmup()

    def disable_all(self) -> None:
        """Clear every detector's private maps (all-detectors-off soft purge)."""
        for det in self._registry:
            det.on_disabled()

    # ---- detection gating -------------------------------------------------

    def _gated(self, stage: str) -> bool:
        """True when anomaly detection is gated off this step; logs skip reason once.

        ``stage`` is a short tag (``after_spec`` / ``before_sample`` / ``after_sample``)
        for the once-per-process skip log. Gate is rank-only (last PP + TP0);
        callers never re-implement it per hook.
        """
        if self._detection_gate is None:
            return False
        if bool(self._detection_gate()):
            return False
        reason = None
        if self._detection_skip_reason is not None:
            reason = self._detection_skip_reason()
        if reason and runner_tp_rank(self._runner) == 0:
            logger.info_once(
                "[runtime_guard: detect short] skip gate (%s): %s (any_detector=%s dump.enabled=%s)",
                stage,
                reason,
                self._runtime_config.any_detector_enabled(),
                self._runtime_config.dump_enabled(),
            )
        return True

    # ---- stage hooks ------------------------------------------------------

    def spec_acceptance_enabled(self) -> bool:
        if self._runtime_config is not None and self._runtime_config.hot_reload_enabled:
            # Live flag only; full refresh happens in check_all → _precheck.
            return bool(self._runtime_config.detector_get("spec_acceptance", "enabled", False))
        return bool(self._spec_det.enabled)

    def token_repeat_enabled(self) -> bool:
        """True when after-sample should enqueue token_repeat CPU work.

        False when JSON ``enabled`` is off, after a process-local warmup/
        native-init failure latch (cleared when config disables token_repeat),
        or on a rank that must not run anomaly detection (last-PP TP0, the
        same gate ``warmup`` uses — stage hooks already filter, this is a
        defensive re-check paid only when token_repeat is on). Matches
        ``rare_chars_enabled``.
        """
        if self._runtime_config is not None and self._runtime_config.hot_reload_enabled:
            # Live flag only; full refresh happens in check_all → _precheck.
            cfg_on = bool(self._runtime_config.detector_get("token_repeat", "enabled", False))
        else:
            cfg_on = bool(self._token_repeat_det.enabled)
        if not cfg_on or self._token_repeat_det.warmup_failed:
            return False
        return self._runner is None or should_run_anomaly_check_on_rank(self._runner)

    def check_after_spec(
        self,
        sampled_tokens: Any,
        accepted_token_nums: Any,
        req_ids: list[str] | None = None,
        input_batch: Any | None = None,
    ) -> list[Incident]:
        """Run spec-acceptance detect only (no cumulative IO append).

        Accepted tokens are recorded once in :meth:`check_after_sample` from
        the engine's validated sampled ids. Appending here as well doubled
        MTP/Eagle output in reports.

        ``input_batch`` is the retained wave batch (see processor
        ``_last_input_batch``) so ``num_draft_tokens_per_req`` survives MRV2
        clearing ``runner.input_batch``.
        """
        if self._gated("after_spec"):
            return []
        skip = RequestGuardStore.get().stopped_req_ids()
        return self._spec_det.check_all(
            sampled_tokens,
            accepted_token_nums,
            skip_req_ids=skip,
            req_ids=req_ids,
            input_batch=input_batch,
        )

    def after_sample_hot_path(
        self,
        sampled_token_ids: Any,
        req_ids: list[str] | None = None,
        *,
        wave_by_req: dict[str, int] | None = None,
    ) -> tuple[list[Incident], AfterSampleCpuSnapshot | None]:
        """Append IO; drain logits_finite incidents; build CPU-detect gate snapshot.

        Must run on ``check_after_sample`` / async ``get_output``. Logits
        ``.item()`` + hit resolve already happened in ``check_before_sample``;
        this only drains queued incidents (dump timing) then snapshots for
        :meth:`run_after_sample_cpu`.

        Skip set comes from ``report.max_per_req`` write-full
        (:meth:`RequestGuardStore.mark_detection_stopped`).
        """
        resolved_ids, need_io, io_owner, skip = self._after_sample_setup(req_ids)
        if self._gated("after_sample"):
            if need_io and io_owner:
                RequestIoSnapshotManager.get().append_batch(resolved_ids, sampled_token_ids)
            return [], None

        repeat_enabled = bool(resolved_ids) and self.token_repeat_enabled()
        output_ends: dict[str, int] | None = {} if repeat_enabled else None
        owners = None
        if need_io and io_owner:
            io = RequestIoSnapshotManager.get()
            if output_ends is not None:
                owners = io.append_single_token_batch(
                    resolved_ids, sampled_token_ids, output_ends=output_ends, wave_by_req=wave_by_req
                )
            if owners is None:
                io.append_batch(
                    resolved_ids,
                    sampled_token_ids,
                    output_ends=output_ends,
                    wave_by_req=wave_by_req if repeat_enabled else None,
                )

        alerts: list[Incident] = []
        alerts.extend(self._logits_finite_det.check_deferred(skip_req_ids=skip))

        # CPU snapshot only when there is something left to detect: no reqs,
        # CPU detectors off, or every req already stop-detected (max_per_req).
        if not output_ends or all(rid in skip for rid in output_ends):
            return alerts, None

        snap = AfterSampleCpuSnapshot(
            req_ids=list(resolved_ids),
            detector_epoch=self._token_repeat_det.epoch,
            request_states={rid: ref(state) for rid, state in owners.items()}
            if owners is not None
            else {
                rid: ref(state) if (state := RequestGuardStore.get().get_state(rid)) is not None else None
                for rid in resolved_ids
            },
            output_ends=output_ends,
            skip_req_ids=skip,
        )
        return alerts, snap

    def run_after_sample_cpu(self, snap: AfterSampleCpuSnapshot) -> list[Incident]:
        """``token_repeat`` after hot-path Store append.

        Reads :class:`RequestGuardStore` only. MR v2 appends each step once in
        :meth:`after_sample_hot_path`. Passing the sampled rows here would
        append them again.
        """
        skip = RequestGuardStore.get().stopped_req_ids() | (snap.skip_req_ids or set())
        alerts = self._token_repeat_det.check_all(
            sampled_token_ids=None,
            req_ids=snap.req_ids,
            skip_req_ids=skip,
            expected_epoch=snap.detector_epoch,
            expected_states=snap.request_states,
            output_ends=snap.output_ends,
        )
        for alert in alerts:
            alert.detail.setdefault("output_token_count", snap.output_ends[alert.req_id])
        return alerts

    def finish_requests(self, req_ids: list[str], *, deferred: set[str] | None = None) -> list[Incident]:
        return self._token_repeat_det.finish_requests(req_ids, deferred=deferred)

    def _after_sample_setup(self, req_ids: list[str] | None) -> tuple[list[str], bool, bool, set[str]]:
        resolved_ids = resolve_batch_req_ids(self._runner, req_ids)
        need_io = True
        if self._runtime_config is not None:
            need_io = bool(self._runtime_config.needs_cumulative_io())
        io_owner = runner_tp_rank(self._runner) == 0
        skip = RequestGuardStore.get().stopped_req_ids()
        return list(resolved_ids), need_io, io_owner, skip

    def check_before_sample(
        self,
        *,
        logits: Any,
        logits_indices: Any = None,
        input_batch: Any = None,
    ) -> list[Incident]:
        """Run pre-sample detectors (``logits_finite`` only)."""
        if self._gated("before_sample"):
            return []
        # logits_finite: check_all launches the all-finite gate (default async
        # D2H; item_sync blocks .item() here) + hit-only resolve; check_deferred
        # waits async gates and drains host Incidents on after_sample /
        # get_output so dump still runs before CPU detect. Pass stop-detect skip
        # so stopped reqs avoid enqueue (and whole-batch skip avoids the gate).
        skip = RequestGuardStore.get().stopped_req_ids()
        self._logits_finite_det.check_all(
            logits=logits,
            logits_indices=logits_indices,
            input_batch=input_batch,
            skip_req_ids=skip,
        )
        return []
