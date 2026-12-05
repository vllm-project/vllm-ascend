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

"""Draft-row NaN/Inf detector at verify entry (speculative decoding).

The target-side :class:`LogitsFiniteDetector` gates the pre-sample target
logits only; the draft rows the rejection sampler verifies are a different
tensor with a different lifetime, and upstream has no detection for them.
This detector closes that gap at the verify entry point (the rejection
sampler call), where the draft rows, the request ids and the per-request
row boundaries are all in scope.

Same two-phase design as the target side:

1. Launch (verify entry, ``check_all``): device ``isfinite`` row gate over
   the draft rows + a scalar ``all()`` gate, non-blocking D2H, no host sync
   on the sampling path. Stream order pins the reduction to THIS step's
   draft rows even when overlapped scheduling recycles the buffer later.
2. Resolve (after-sample / ``get_output``, ``check_deferred``): wait the
   gate; on a hit, attribute bad rows to requests via the per-request
   cumulative draft-row boundaries, classify ``finite_kind`` and emit host
   ``Incident``s.

Attribution is boundary-based and refuses to guess (A1): without usable
cumulative boundaries, or with rows the boundaries cannot cover, the rows
are reported as unresolved (warning only) and no Incident is emitted.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_config.schema import ConfigField, DetectorSchema
from vllm_ascend.observability.runtime_guard.detector.base import ConfigBackedDetector
from vllm_ascend.observability.runtime_guard.state import ILL_TYPE_NAN, Incident

logger = init_logger_ascend(__name__)

# Pending async gates + deferred alert batches. Draft hits are rarer than
# waves, so a smaller cap than the target side is enough.
DRAFT_GATE_QUEUE_MAX = 64

_DRAFT_SECTION = "draft_logits_finite"


@dataclass
class _PendingDraftGate:
    """Verify-entry gate launch; ``.item()`` waits in :meth:`check_deferred`."""

    all_finite_host: torch.Tensor
    row_finite: torch.Tensor
    draft_logits: torch.Tensor
    req_ids: list[str]
    # Cumulative END offset of each request's draft-row block in the packed
    # draft rows (``cumsum(draft_counts)``), length == len(req_ids).
    cu_draft: list[int]
    skip_req_ids: set[str]


def _coerce_cu_draft(cu_num_draft_tokens: Any, num_reqs: int) -> list[int] | None:
    """Normalize the cumulative draft-row boundaries to ``list[int]``.

    Accepts a tensor / ndarray / list of length ``num_reqs``. Returns None
    (caller skips attribution, never guesses) when the shape or values do
    not describe a valid boundary sequence.
    """
    if cu_num_draft_tokens is None:
        return None
    if isinstance(cu_num_draft_tokens, torch.Tensor):
        cu_num_draft_tokens = cu_num_draft_tokens.detach().cpu().tolist()
    elif isinstance(cu_num_draft_tokens, np.ndarray):
        cu_num_draft_tokens = cu_num_draft_tokens.tolist()
    if not isinstance(cu_num_draft_tokens, (list, tuple)):
        return None
    if len(cu_num_draft_tokens) != num_reqs:
        return None
    out: list[int] = []
    prev = 0
    for item in cu_num_draft_tokens:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            return None
        val = int(item)
        if val < prev:
            return None  # boundaries must be non-decreasing
        out.append(val)
        prev = val
    return out


def _finite_kind_from_row(logits: torch.Tensor | None, row: int) -> str:
    """Hit-only kind classification on one draft row (ill_type stays NAN)."""
    if logits is None:
        return "non_finite"
    try:
        row_t = logits[row]
        if bool(torch.isnan(row_t).any().item()):
            return "nan"
        if bool(torch.isposinf(row_t).any().item()):
            return "pos_inf"
        if bool(torch.isneginf(row_t).any().item()):
            return "neg_inf"
    except Exception:
        return "non_finite"
    return "non_finite"


class DraftLogitsFiniteDetector(ConfigBackedDetector):
    """Detect non-finite values in the draft rows read by the verifier.

    Observation point: verify entry (the rejection sampler call), where the
    draft rows and their per-request boundaries are available. The gate is
    launched there; incidents are delivered on the after-sample drain so
    report / dump_kv run before CPU detect, mirroring the target side.
    """

    incident_type = "draft_logits_finite"
    section_key = _DRAFT_SECTION
    schema = DetectorSchema(
        section_key=_DRAFT_SECTION,
        stage="after_spec",
        help="Draft-row NaN/Inf at verify entry (isfinite gate, hit-only resolve).",
        fields=(
            ConfigField("enabled", False, "bool", help="Master switch"),
        ),
    )

    def __init__(self, *, runtime_config: Any | None = None, runner: Any | None = None) -> None:
        super().__init__(runtime_config=runtime_config, runner=runner, enabled=False)
        self._deferred: deque[list[Incident]] = deque()
        self._pending_gates: deque[_PendingDraftGate] = deque()
        self._queue_max = DRAFT_GATE_QUEUE_MAX
        if runtime_config is not None:
            self.refresh_from_config()

    def _apply_detector_values(self, getter: Callable[[str, Any], Any]) -> None:
        del getter  # only the shared ``enabled`` flag for now

    def clear_finished(self, req_id: str) -> None:
        del req_id  # no per-request state; gates/batches are queue-scoped

    def on_disabled(self) -> None:
        self._stage_none()

    def _stage_none(self) -> None:
        """Drop pending gates / queued alerts when the detector is disabled."""
        self._deferred.clear()
        self._pending_gates.clear()

    def check_all(
        self,
        *,
        draft_logits: Any,
        req_ids: list[str] | None,
        cu_num_draft_tokens: Any,
        skip_req_ids: set[str] | None = None,
    ) -> list[Incident]:
        """Verify entry: launch the all-finite gate; enqueue on hit.

        Always returns ``[]``; :meth:`check_deferred` delivers queued
        incidents (and completes async gates). No host sync on this path.
        """
        if not self._precheck():
            self._stage_none()
            return []
        if draft_logits is None or not isinstance(draft_logits, torch.Tensor):
            return []
        if draft_logits.numel() == 0:
            return []
        ids = [str(r) for r in (req_ids or []) if r]
        if not ids:
            return []
        skip = set(skip_req_ids or set())
        if skip and ids and all(rid in skip for rid in ids):
            return []

        nrows = int(draft_logits.shape[0]) if draft_logits.dim() > 0 else 1
        cu_draft = _coerce_cu_draft(cu_num_draft_tokens, len(ids))
        if cu_draft is None:
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] unusable draft-row "
                "boundaries; skipping this batch (never guessed)",
            )
            return []
        if cu_draft[-1] > nrows:
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] boundaries exceed draft "
                "rows (cu=%s rows=%d); skipping this batch",
                cu_draft[-1],
                nrows,
            )
            return []

        try:
            row_finite = torch.isfinite(draft_logits).all(dim=-1)
            all_dev = row_finite.all()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] scan failed: %s", exc)
            return []

        # Async: D2H the gate without waiting; resolve in check_deferred.
        # The reductions above are queued on the same stream as the draft
        # forward, so they read THIS step's rows even when overlapped
        # scheduling recycles the buffer right after the sampler.
        try:
            all_host = all_dev.detach().to("cpu", non_blocking=True)
        except Exception:
            all_host = all_dev.detach().cpu()

        self._pending_gates.append(
            _PendingDraftGate(
                all_finite_host=all_host,
                row_finite=row_finite,
                draft_logits=draft_logits,
                req_ids=ids,
                cu_draft=cu_draft,
                skip_req_ids=skip,
            )
        )
        if len(self._pending_gates) > self._queue_max:
            self._pending_gates.popleft()
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] gate queue overflow; dropped oldest batch",
            )
        return []

    def check_deferred(self, *, skip_req_ids: set[str] | None = None) -> list[Incident]:
        """Finish async gates (if any), then drain host-side incidents."""
        skip = set(skip_req_ids or set())
        if not self._enabled:
            self._stage_none()
            return []
        self._resolve_pending_gates(skip)
        if not self._deferred:
            return []
        out: list[Incident] = []
        while self._deferred:
            batch = self._deferred.popleft()
            if not skip:
                out.extend(batch)
                continue
            for alert in batch:
                if alert.req_id and alert.req_id in skip:
                    continue
                out.append(alert)
        return out

    def _resolve_pending_gates(self, skip_req_ids: set[str]) -> None:
        """Wait for async gates and enqueue hit alerts."""
        while self._pending_gates:
            pending = self._pending_gates.popleft()
            try:
                all_finite = bool(pending.all_finite_host.item())
            except Exception as exc:
                logger.warning("[runtime_guard: draft_logits_finite] gate wait failed: %s", exc)
                continue
            if all_finite:
                continue
            skip = set(pending.skip_req_ids) | skip_req_ids
            alerts = self._build_alerts(pending, skip)
            if alerts:
                self._enqueue_deferred(alerts)

    def _enqueue_deferred(self, alerts: list[Incident]) -> None:
        self._deferred.append(alerts)
        if len(self._deferred) > self._queue_max:
            self._deferred.popleft()
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] alert queue overflow; dropped oldest batch",
            )

    def _build_alerts(self, pending: _PendingDraftGate, skip: set[str]) -> list[Incident]:
        """Attribute bad draft rows to requests via the cumulative boundaries."""
        try:
            bad_rows = (~pending.row_finite).nonzero(as_tuple=False).flatten().tolist()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] bad-row resolve failed: %s", exc)
            return []

        # Blocking copy is fine here: this only runs on a hit.
        try:
            row_finite = pending.row_finite.cpu().tolist()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] row resolve failed: %s", exc)
            return []

        alerts: list[Incident] = []
        seen_req: set[str] = set()
        unresolved: list[int] = []
        for row in bad_rows:
            if row >= len(row_finite) or row_finite[row]:
                continue  # gate race: row went finite, or out of range
            req_idx = None
            for i, end in enumerate(pending.cu_draft):
                if row < end:
                    req_idx = i
                    break
            req_id = pending.req_ids[req_idx] if req_idx is not None else None
            if req_id is None:
                # A1: rows the boundaries cannot cover → warn only.
                unresolved.append(row)
                continue
            if req_id in seen_req or req_id in skip:
                continue
            seen_req.add(req_id)
            kind = _finite_kind_from_row(pending.draft_logits, row)
            alerts.append(
                Incident(
                    incident_type=self.incident_type,
                    req_id=req_id,
                    req_idx=req_idx,
                    is_ill=True,
                    ill_type=ILL_TYPE_NAN,
                    detail={
                        "stage": "draft_verify",
                        "bad_rows": [r for r in bad_rows if self._row_owner(r, pending.cu_draft) == req_idx],
                        "violation": "non_finite_draft_logits",
                        "finite_kind": kind,
                    },
                )
            )
        if unresolved:
            logger.warning(
                "[runtime_guard: draft_logits_finite] cannot attribute non-finite "
                "draft rows to any request; skipping those rows. rows=%s num_unresolved=%d",
                unresolved[:16],
                len(unresolved),
            )
        return alerts

    @staticmethod
    def _row_owner(row: int, cu_draft: list[int]) -> int | None:
        for i, end in enumerate(cu_draft):
            if row < end:
                return i
        return None
