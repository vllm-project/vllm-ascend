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

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.distributed.parallel_state import get_pp_group

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_config._constants import SPEC_SHORT_LOG_INTERVAL_SECONDS
from vllm_ascend.observability.runtime_config.schema import ConfigField, DetectorSchema
from vllm_ascend.observability.runtime_guard.detector.base import ConfigBackedDetector, resolve_batch_req_ids
from vllm_ascend.observability.runtime_guard.io import output_token_count_for_request
from vllm_ascend.observability.runtime_guard.rank_gate import runner_tp_rank
from vllm_ascend.observability.runtime_guard.state import ILL_TYPE_NONE, Incident

if TYPE_CHECKING:
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig
    from vllm_ascend.observability.runtime_guard.state import RequestGuardState

logger = init_logger_ascend(__name__)


def _validate_thresholds(section: dict[str, Any]) -> None:
    """Cross-field check for ``detector.spec_acceptance`` (config-level hook).

    Runs inside ``validate_runtime_config`` — a violation raises and rejects
    the whole runtime-config update atomically (revision not advanced,
    detectors keep prior state), instead of half-applying it (Major 1 /
    zhaochuang001 / wenjinhust review on #24781).
    """
    low = section.get("low_threshold")
    high = section.get("high_threshold")
    len_low = section.get("len_low_threshold")
    len_high = section.get("len_high_threshold")
    if isinstance(low, (int, float)) and isinstance(high, (int, float)) and low >= high:
        raise ValueError("detector.spec_acceptance.low_threshold must be < high_threshold")
    if isinstance(len_low, (int, float)) and isinstance(len_high, (int, float)) and len_low >= len_high:
        raise ValueError("detector.spec_acceptance.len_low_threshold must be < len_high_threshold")


class SpecAcceptanceDetector(ConfigBackedDetector):
    """Detect abnormal speculative-decoding acceptance rate / length."""

    incident_type = "spec_acceptance"
    section_key = "spec_acceptance"
    schema = DetectorSchema(
        section_key="spec_acceptance",
        stage="after_spec",
        help="Speculative-decoding acceptance rate / length drift.",
        fields=(
            ConfigField("enabled", False, "bool", help="Master switch"),
            ConfigField("window", 10, "int", min_value=1, help="Rolling window size"),
            ConfigField(
                "low_threshold",
                0.3,
                "float",
                min_value=0.0,
                max_value=1.0,
                help="Low acceptance rate threshold",
            ),
            ConfigField(
                "len_low_threshold",
                1.4,
                "float",
                min_value=0.0,
                help="Length ratio at low rate",
            ),
            ConfigField(
                "high_threshold",
                0.96,
                "float",
                min_value=0.0,
                max_value=1.0,
                help="High acceptance rate threshold",
            ),
            ConfigField(
                "len_high_threshold",
                2.8,
                "float",
                min_value=0.0,
                help="Length ratio at high rate",
            ),
        ),
        cross_field_validate=_validate_thresholds,
    )

    def __init__(
        self,
        *,
        runtime_config: RuntimeConfig | None = None,
        runner: Any | None = None,
    ) -> None:
        super().__init__(runtime_config=runtime_config, runner=runner, enabled=False)
        # Per-req sliding window: (accepted_draft, draft_len, sampled_ids, accepted_ids)
        self._history: dict[str, deque[tuple[int, int, list[int], list[int]]]] = defaultdict(deque)
        # PP rank is static for the process lifetime; None = not resolved yet.
        self._pp_is_last: bool | None = None
        _section = self.schema.defaults_dict()
        self._window = int(_section["window"])
        self._low_threshold = float(_section["low_threshold"])
        self._len_low_threshold = float(_section["len_low_threshold"])
        self._high_threshold = float(_section["high_threshold"])
        self._len_high_threshold = float(_section["len_high_threshold"])
        # Throttle INFO short logs (per req) so TP0 is not flooded.
        self._short_log_ts: dict[str, float] = {}
        self._short_log_interval_s = SPEC_SHORT_LOG_INTERVAL_SECONDS
        # Live knobs from runtime_config JSON only.
        if runtime_config is not None:
            self.refresh_from_config()

    def _validate_detector_update(self, section: dict[str, Any]) -> bool:
        """Pre-apply gate: reject the whole update before the enabled flip.

        The cross-field check runs in the base ``_apply_detector_section``
        *before* ``enabled`` is committed, so a contradictory-thresholds
        update (e.g. ``enabled: true`` with ``low >= high``) is refused
        atomically — the detector keeps its previous enabled state and
        previous thresholds instead of a half-applied ``enabled + stale
        thresholds`` state (Orla-see review on #24781). Values are checked
        against the *effective* result (new value or the current one when
        the field is omitted), matching what ``_apply_detector_values``
        would commit.
        """
        try:
            low = float(section.get("low_threshold", self._low_threshold))
            len_low = float(section.get("len_low_threshold", self._len_low_threshold))
            high = float(section.get("high_threshold", self._high_threshold))
            len_high = float(section.get("len_high_threshold", self._len_high_threshold))
        except (TypeError, ValueError):
            logger.error(
                "[runtime_guard: spec_acceptance] non-numeric thresholds in update; "
                "keeping previous enabled state and values"
            )
            return False
        if low >= high or len_low >= len_high:
            logger.error(
                "[runtime_guard: spec_acceptance] contradictory thresholds "
                "(low=(%s, %s) must be below high=(%s, %s)); "
                "keeping previous enabled state and values",
                low,
                len_low,
                high,
                len_high,
            )
            return False
        return True

    def _apply_detector_values(self, getter: Callable[[str, Any], Any]) -> None:
        # Cross-field consistency was enforced by _validate_detector_update
        # before the enabled flip (atomic rejection, Orla-see review on
        # #24781); commit the values unconditionally here.
        self._window = int(getter("window", self._window))
        self._low_threshold = float(getter("low_threshold", self._low_threshold))
        self._len_low_threshold = float(getter("len_low_threshold", self._len_low_threshold))
        self._high_threshold = float(getter("high_threshold", self._high_threshold))
        self._len_high_threshold = float(getter("len_high_threshold", self._len_high_threshold))

    def clear_finished(self, req_id: str, *, expected_state: RequestGuardState | None = None) -> None:
        self._history.pop(req_id, None)
        self._short_log_ts.pop(req_id, None)

    def on_disabled(self) -> None:
        self._history.clear()
        self._short_log_ts.clear()

    def _resolve_pp_is_last(self) -> bool:
        """Resolve the PP gate once per step, not once per request.

        Minor 1 (#24781) / Orla-see review: only a *successful* resolution
        is cached (PP rank is static for the process lifetime). A failed
        resolution is NOT cached — the treat-as-last fallback applies to
        this step only and is retried on the next step, so a transient
        failure can never pin a non-last PP rank into emitting incidents
        it should skip; it is warned about exactly once.
        """
        if self._pp_is_last is not None:
            return self._pp_is_last
        try:
            self._pp_is_last = bool(get_pp_group().is_last_rank)
            return self._pp_is_last
        except (AttributeError, AssertionError, RuntimeError) as exc:
            # Sparkheart review on #24781: narrow the rollback to the
            # "parallel state not ready" family (vllm parallel_state raises
            # AssertionError when uninitialized, RuntimeError when destroyed)
            # and record the reason — unexpected exception types propagate to
            # the manager soft-fail instead of being disguised as a rollback.
            logger.warning_once(
                "[runtime_guard: spec_acceptance] parallel state unavailable "
                "(%s: %s); treating this rank as last for this step "
                "(retried each step until resolved)",
                type(exc).__name__,
                exc,
            )
            return True

    def check_all(
        self,
        sampled_tokens: torch.Tensor,
        accepted_token_nums: Any,
        skip_req_ids: set[str] | None = None,
        req_ids: list[str] | None = None,
        input_batch: Any | None = None,
    ) -> list[Incident]:
        """Batch entry: return alerts for the processor / ActionExecutor.

        Note: this detector does **not** accumulate accepted output tokens into
        the runtime_guard cumulative IO buffer. IO is appended once in
        ``DetectorManager.after_sample_hot_path`` from validated sampled ids
        (avoids MTP double-count when both hooks run).

        ``skip_req_ids`` (optional): requests to skip (stopped after
        ``report.max_per_req``). Batch index alignment is preserved for the rest.

        The caller retains the wave batch so the detector can read draft
        metadata after MRV2 clears its execution state.
        """
        runner = self._runner
        if not self._precheck():
            if runner_tp_rank(runner) == 0:
                logger.info_once(
                    "[runtime_guard: spec short] skip: detector.spec_acceptance.enabled=false in live runtime config"
                )
            return []
        # PP gate once per step: a non-last rank skips the whole batch (each
        # request would be skipped in check_one anyway). A failed resolution
        # falls back to "treat as last" for this step, so detection proceeds.
        if not self._resolve_pp_is_last():
            return []
        # Spec check needs speculative decoding (MTP / Eagle / …).
        if getattr(runner, "speculative_config", None) is None:
            if runner_tp_rank(runner) == 0:
                logger.info_once("[runtime_guard: spec short] skip: speculative_config is None")
            return []
        if input_batch is None:
            input_batch = getattr(runner, "input_batch", None)
        req_ids = resolve_batch_req_ids(runner, req_ids)
        if not req_ids:
            return []

        num_draft_tokens = getattr(input_batch, "num_draft_tokens", None)
        if accepted_token_nums is None or num_draft_tokens == 0:
            return []

        num_reqs = len(req_ids)
        if torch.is_tensor(accepted_token_nums):
            accepted_list = accepted_token_nums[:num_reqs].tolist()
        else:
            accepted_list = [int(x) for x in accepted_token_nums[:num_reqs]]

        sampled_token_rows = sampled_tokens[:num_reqs]
        requests = getattr(runner, "requests", None)
        draft_lens = getattr(input_batch, "num_draft_tokens_per_req", None)
        admitted = getattr(input_batch, "num_admitted_draft_tokens", None)
        adaptive = getattr(runner, "adaptive_verification", None)
        if admitted is not None:
            draft_lens = admitted.wait()
        elif (
            adaptive is not None
            and draft_lens is not None
            and num_draft_tokens is not None
            and num_draft_tokens < np.sum(draft_lens)
        ):
            # Without a host copy, only the device logits offsets reflect the admitted split.
            cu_num_logits = getattr(input_batch, "cu_num_logits", None)
            if cu_num_logits is None:
                return []
            offsets = cu_num_logits[: num_reqs + 1].cpu().numpy()
            draft_lens = np.diff(offsets) - adaptive.num_bonus_tokens

        alerts: list[Incident] = []
        for batch_idx, req_id in enumerate(req_ids):
            if skip_req_ids and req_id in skip_req_ids:
                continue
            # B9 fix: short batch edge — accepted_list may be shorter than
            # req_ids under partial-batch / MTP edge cases. IndexError here
            # would abort the whole batch's spec check.
            if batch_idx >= len(accepted_list):
                continue
            accepted_token_num = int(accepted_list[batch_idx])
            if batch_idx >= len(sampled_token_rows):
                continue
            sampled_ids = sampled_token_rows[batch_idx]

            draft_len_hint: int | None = None
            if draft_lens is not None:
                try:
                    draft_len_hint = int(draft_lens[batch_idx])
                except (TypeError, ValueError, IndexError):
                    draft_len_hint = None

            alert = self.check_one(
                req_idx=batch_idx,
                req_id=req_id,
                req_state=requests.get(req_id) if requests is not None else None,
                accepted_token_num=accepted_token_num,
                sampled_ids=sampled_ids,
                draft_len_hint=draft_len_hint,
            )
            if alert is not None:
                alerts.append(alert)
        return alerts

    def check_one(
        self,
        req_idx: int,
        req_id: str,
        req_state: Any,
        accepted_token_num: int,
        sampled_ids: list[int] | torch.Tensor | None = None,
        draft_len_hint: int | None = None,
    ) -> Incident | None:
        if not req_id:
            return None
        # Defensive: direct callers / UT shells may run without initialized
        # parallel state. Failure to resolve the PP group treats this rank as
        # last (proceed) for this call only, mirroring rank_gate's
        # runner_tp_rank fallback; the fallback is not cached, so a later
        # parallel-state init still lands the real value (Orla-see review on
        # #24781). Direct callers hitting this path pay at most one exception
        # per call.
        if not self._resolve_pp_is_last():
            return None
        runner = self._runner
        log_leader = runner_tp_rank(runner) == 0
        draft_len = draft_len_hint if draft_len_hint is not None else getattr(req_state, "prev_num_draft_len", None)
        if draft_len is None:
            if log_leader:
                logger.warning_once("[runtime_guard: spec] missing draft length metadata, skipping attribution")
            return None
        draft_len = int(draft_len)
        if draft_len <= 0:
            return None
        prompt_raw = getattr(req_state, "prompt_token_ids", None)
        prompt_ids = self._normalize_token_ids(prompt_raw) if prompt_raw is not None else None
        sampled_norm = self._normalize_token_ids(sampled_ids)
        # Clamp: each of the ``draft_len`` drafts can be accepted at most once
        # (plus the bonus). A corrupt ``accepted_token_num`` beyond
        # ``draft_len + 1`` would otherwise push acceptance_rate above 1.0 and
        # spuriously trip the high-side threshold. Clamping at the source keeps
        # every downstream field (accepted slice, report counts, window steps)
        # consistent instead of propagating impossible values. The raw value
        # and a clamped flag travel with the incident (Minor 2, #24781) so a
        # report reader can tell real acceptance from detector-rewritten
        # corruption.
        accepted_count_raw = int(accepted_token_num)
        accepted_token_num = max(0, min(accepted_token_num, draft_len + 1))
        if sampled_norm and accepted_token_num > len(sampled_norm):
            accepted_token_num = len(sampled_norm)
        accepted_count_clamped = accepted_token_num != accepted_count_raw
        accepted_draft_tokens = max(0, accepted_token_num - 1)
        accepted_norm = sampled_norm[:accepted_token_num] if accepted_token_num > 0 else []
        history = self._history[req_id]
        prev_hist_len = len(history)
        history.append((accepted_draft_tokens, draft_len, sampled_norm, accepted_norm))
        while len(history) > self._window:
            history.popleft()

        prompt_token_count = len(prompt_ids) if prompt_ids is not None else 0
        accepted_sum = sum(accepted for accepted, _, _, _ in history)
        draft_sum = sum(draft for _, draft, _, _ in history)
        acceptance_rate = accepted_sum / draft_sum if draft_sum > 0 else 0.0
        acceptance_len = accepted_sum / len(history) if history else 0.0

        window_ready = len(history) >= self._window
        just_filled = prev_hist_len < self._window <= len(history)
        should_alert = False
        if window_ready:
            should_alert = bool(
                (acceptance_rate < self._low_threshold and acceptance_len < self._len_low_threshold)
                or (acceptance_rate > self._high_threshold and acceptance_len > self._len_high_threshold)
            )

        # INFO only on a real alert candidate; window fill / routine steps stay DEBUG
        # (report + on_alert_armed still emit INFO on action).
        if log_leader:
            short_msg = (
                "[runtime_guard: spec short] req_id=%s draft_len=%d "
                "accepted_count=%d accepted_draft_count=%d "
                "accept_rate=%.4f accept_len=%.4f window=%d/%d accepted=%d drafted=%d "
                "prompt_tokens=%d "
                "low=(%.2f,%.2f) high=(%.2f,%.2f) alert=%s"
            )
            short_args = (
                req_id,
                draft_len,
                accepted_token_num,
                accepted_draft_tokens,
                acceptance_rate,
                acceptance_len,
                len(history),
                self._window,
                accepted_sum,
                draft_sum,
                prompt_token_count,
                self._low_threshold,
                self._len_low_threshold,
                self._high_threshold,
                self._len_high_threshold,
                should_alert,
            )
            if should_alert:
                logger.info(short_msg, *short_args)
            elif just_filled:
                logger.debug(short_msg, *short_args)
            else:
                now = time.time()
                last = self._short_log_ts.get(req_id, 0.0)
                if now - last >= self._short_log_interval_s:
                    self._short_log_ts[req_id] = now
                    logger.debug(short_msg, *short_args)

        if not window_ready or not should_alert:
            return None

        # Detector detail for report: acceptance metrics + per-step sample stats.
        # Full prompt/output ids attached by RequestIoSnapshotManager at report time.
        window_steps = [
            {
                "accepted_draft": int(accepted_draft),
                "draft_len": int(draft),
                "sampled_count": len(step_sampled),
                "accepted_count": len(step_accepted),
                "step_accept_rate": (float(accepted_draft) / float(draft)) if draft > 0 else 0.0,
            }
            for accepted_draft, draft, step_sampled, step_accepted in history
        ]
        detail: dict[str, Any] = {
            "acceptance_rate": acceptance_rate,
            "acceptance_len": acceptance_len,
            "accepted_sum": accepted_sum,
            "draft_sum": draft_sum,
            "window": len(history),
            "window_size": self._window,
            # Current step sample / accept.
            "draft_len": int(draft_len),
            "accepted_count": int(accepted_token_num),
            "accepted_count_raw": accepted_count_raw,
            "accepted_count_clamped": accepted_count_clamped,
            "accepted_draft_count": int(accepted_draft_tokens),
            "sampled_count": len(sampled_norm),
            "thresholds": {
                "low_rate": self._low_threshold,
                "low_len": self._len_low_threshold,
                "high_rate": self._high_threshold,
                "high_len": self._len_high_threshold,
            },
            "window_steps": window_steps,
            # Detection-window evidence (not full request I/O).
            "window_sampled_token_ids": [list(step_sampled) for _, _, step_sampled, _ in history],
            "window_accepted_token_ids": [list(step_accepted) for _, _, _, step_accepted in history],
            "current_sampled_token_ids": list(sampled_norm),
            "current_accepted_token_ids": list(accepted_norm),
            # prompt/output counts attached at report time by IoSnapshot merge.
        }
        return Incident(
            incident_type=self.incident_type,
            req_id=req_id,
            req_idx=req_idx,
            is_ill=True,
            ill_type=ILL_TYPE_NONE,
            detail=detail,
            log_context={
                "sampled_ids": sampled_norm,
                "accepted_token_num": accepted_token_num,
                "prompt_token_count": prompt_token_count,
                "output_token_count": output_token_count_for_request(self._runner, req_id, req_idx),
                "window_sampled_steps": len(history),
                "window_accepted_steps": len(history),
            },
        )

    def on_alert_armed(self, alert: Incident) -> None:
        ctx = alert.log_context
        if not ctx:
            return
        sampled_ids = ctx.get("sampled_ids") or []
        accepted_token_num = int(ctx.get("accepted_token_num") or 0)
        logger.error(
            "[runtime_guard: spec] req_id=%s sampled_len=%d accepted_len=%d "
            "window_sampled_steps=%d window_accepted_steps=%d "
            "prompt_token_count=%d output_token_count=%d",
            alert.req_id,
            len(sampled_ids),
            accepted_token_num if accepted_token_num > 0 else 0,
            int(ctx.get("window_sampled_steps") or 0),
            int(ctx.get("window_accepted_steps") or 0),
            int(ctx.get("prompt_token_count") or 0),
            int(ctx.get("output_token_count") or 0),
        )
