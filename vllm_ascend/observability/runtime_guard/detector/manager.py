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

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_guard.detector.base import (
    AnomalyDetector,
    DetectorRegistry,
    resolve_batch_req_ids,
)
from vllm_ascend.observability.runtime_guard.detector.logits_finite import LogitsFiniteDetector
from vllm_ascend.observability.runtime_guard.detector.rare_chars import RareCharsDetector
from vllm_ascend.observability.runtime_guard.detector.spec_acceptance import SpecAcceptanceDetector
from vllm_ascend.observability.runtime_guard.detector.token_repeat import TokenRepeatDetector
from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
from vllm_ascend.observability.runtime_guard.rank_gate import runner_tp_rank, should_run_anomaly_check_on_rank
from vllm_ascend.observability.runtime_guard.state import Incident, RequestGuardStore

if TYPE_CHECKING:
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

logger = init_logger_ascend(__name__)


@dataclass
class AfterSampleCpuSnapshot:
    """Host-side after-sample gate inputs for ActionQueue CPU detect.

    Each output length is captured when the sample is appended to the Store.
    """

    req_ids: list[str]
    output_ends: dict[str, int]
    skip_req_ids: set[str] | None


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
        self._rare_chars_det = RareCharsDetector(
            runtime_config=runtime_config,
            runner=runner,
        )
        self._registry = DetectorRegistry()
        for det in (
            self._spec_det,
            self._token_repeat_det,
            self._logits_finite_det,
            self._rare_chars_det,
        ):
            self._registry.register(det)

    def rebind_runner(self, runner: Any) -> None:
        """Point this manager and all detectors at a new runner."""
        self._runner = runner
        for det in self._registry:
            det._runner = runner

    def get(self, incident_type: str) -> AnomalyDetector | None:
        """Resolve a detector for alert routing (``RuntimeGuardProcessor._handle_alert`` only)."""
        return self._registry.get(incident_type)

    def clear_finished(self, req_id: str) -> None:
        """Drop per-request detector state when a request finishes.

        Shared fields (IO / waves) are cleared by
        :meth:`RequestGuardStore.clear`. This also clears ``detection_stopped``
        so direct callers / tests can re-detect without popping the whole state.
        Prefer Store.clear from ``RuntimeGuardProcessor._reap_finished_requests``.
        """
        state = RequestGuardStore.get().get_state(req_id)
        if state is not None:
            state.detection_stopped = False
        for det in self._registry:
            det.clear_finished(req_id)

    def apply_runtime_config(self) -> None:
        """All-rank hook after runtime_config JSON sync — refresh detector deps.

        ``ConfigBackedDetector`` calls :meth:`AnomalyDetector.on_disabled` when
        a section flips ``enabled`` True→False (private maps only; not Store).
        """
        for det in self._registry:
            det.refresh_from_config()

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
        """``token_repeat`` only. ``logits_finite`` / ``rare_chars`` do not use this path."""
        if self._runtime_config is not None and self._runtime_config.hot_reload_enabled:
            # Live flag only; full refresh happens in check_all → _precheck.
            return bool(self._runtime_config.detector_get("token_repeat", "enabled", False))
        return bool(self._token_repeat_det.enabled)

    def rare_chars_enabled(self) -> bool:
        """True when Guard should stash logits and run rare_chars.

        False when JSON ``enabled`` is off, after a process-local warmup/
        native-bind failure latch (cleared when config disables rare_chars),
        or on a rank that must not run anomaly detection (last-PP TP0, the
        same gate ``warmup`` and the report/dump leader use — stage hooks
        already filter; this is a defensive re-check paid only when
        rare_chars is on, so other TP ranks skip logits stashing instead of
        paying D2H copies that can never be fed).
        """
        if self._runtime_config is not None and self._runtime_config.hot_reload_enabled:
            cfg_on = bool(self._runtime_config.detector_get("rare_chars", "enabled", False))
        else:
            cfg_on = bool(self._rare_chars_det.enabled)
        if not cfg_on:
            self._rare_chars_det.note_config_disabled()
            return False
        if self._rare_chars_det.warmup_failed:
            return False
        return self._runner is None or should_run_anomaly_check_on_rank(self._runner)

    def warmup_rare_chars(self, tokenizer: Any | None = None) -> None:
        """Build rare_chars tables from the served tokenizer (no-op when disabled)."""
        # Use config enable (not the fail latch) so a fresh process can warm up.
        if self._runtime_config is not None and self._runtime_config.hot_reload_enabled:
            cfg_on = bool(self._runtime_config.detector_get("rare_chars", "enabled", False))
        else:
            self._rare_chars_det.refresh_from_config()
            cfg_on = bool(self._rare_chars_det.enabled)
        if not cfg_on or self._rare_chars_det.warmup_failed:
            return
        self._rare_chars_det.warmup(tokenizer)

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

        output_ends: dict[str, int] | None = {} if self.token_repeat_enabled() else None
        if need_io and io_owner:
            RequestIoSnapshotManager.get().append_batch(resolved_ids, sampled_token_ids, output_ends=output_ends)

        alerts: list[Incident] = []
        alerts.extend(self._logits_finite_det.check_deferred(skip_req_ids=skip))

        # CPU snapshot only when there is something left to detect: no reqs,
        # CPU detectors off, or every req already stop-detected (max_per_req).
        if not output_ends or all(rid in skip for rid in output_ends):
            return alerts, None

        snap = AfterSampleCpuSnapshot(
            req_ids=list(resolved_ids),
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
        skip = snap.skip_req_ids if snap.skip_req_ids is not None else RequestGuardStore.get().stopped_req_ids()
        return self._token_repeat_det.check_all(
            sampled_token_ids=None,
            req_ids=snap.req_ids,
            skip_req_ids=skip,
            output_ends=snap.output_ends,
        )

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

    def finish_rare_chars(self, req_ids: list[str] | set[str] | tuple[str, ...]) -> list[Incident]:
        """Flush rare_chars look-ahead state when requests finish.

        P9: one batched detector call (single lock + single GIL-releasing
        native crossing) instead of a per-request loop. The reap path used to
        hold the detector lock ~220 us per request of Python, which starved
        the config-bus worker's Gloo due-broadcast under TP.
        """
        if not self.rare_chars_enabled():
            return []
        # Order-preserving dedup: a reap list may repeat a req (MTP / late
        # feed), and the old per-request loop tolerated that naturally.
        ids = list(dict.fromkeys(str(rid) for rid in req_ids if rid))
        if not ids:
            return []
        return list(self._rare_chars_det.finish_requests(ids))
