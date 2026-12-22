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
sampler call), where the draft logits, the request ids and their metadata
are all in scope.

The draft logits arrive in one of two shapes (mirroring how
``rejection_sampler_utils`` resolves them):

- a plain ``torch.Tensor`` ``[num_rows, vocab]`` (legacy callers / the
  frozen one-card E2E path), attributed per request through the cumulative
  draft-row boundaries;
- a ``DraftLogitsCache`` (``vllm/v1/worker/gpu/spec_decode/draft_logits.py``,
  the probabilistic-sampling path on current vLLM): ``values`` is
  ``[num_rows, num_steps, vocab]``, indexed by request slot and draft step.
  Only the rows of the requests scheduled this step, restricted to their
  drafted steps, are gated — a NaN in an unused slot, a negative slot
  (upstream marks skipped requests with ``req_state_idx < 0``), or content
  beyond a request's draft count never fires. Legitimate ``-inf`` vocab
  masks written by pruning speculators (DFlash2 top-k init, DSpark
  reduced-vocab scatter) do not fire either: only a step whose whole vocab
  row is ``-inf`` counts as ``-inf``. A batch-sharded cache
  (``row_mapping`` set) is not supported by the NPU rejection sampler and
  is skipped here too.

Host-asynchronous by design (diagnosis must not perturb the async
scheduling it observes):

1. Launch (verify entry, ``check_all``): device-side reductions narrowed
   to the scheduled rows (gather first, then reduce — three passes over
   ``[num_reqs, num_steps, vocab]`` instead of three over the whole
   cache), non-blocking D2H of the gate and of per-request kind snapshot
   flags into **pinned** host buffers, one recorded event. No host sync
   and no blocking H2D on this path. Kind flags are launch-time snapshots,
   so a later in-place rewrite or buffer reuse cannot poison the
   classification.
2. Resolve (after-sample drain, ``check_deferred``): wait the single
   launch event, then read the hosted snapshots — no live-tensor access,
   no per-row blocking transfer.

Attribution never guesses (A1): without usable metadata (boundaries for
the tensor shape, device slots for the cache shape) the batch is skipped
with a warning instead of attributing rows to the wrong request.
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


def _staged_copy(dev_t: torch.Tensor, pin: bool) -> torch.Tensor:
    """Enqueue a non-blocking D2H into pinned memory and return the buffer.

    A pageable destination makes ``non_blocking=True`` degrade to a
    synchronous copy on most backends (wenjinhust review on #24755), so
    every host snapshot lands in a freshly allocated pinned buffer
    instead. Per-launch pinned allocation keeps gates independent (no
    shared-buffer overwrite between steps); the allocator cost is a few
    small host allocations per verify step, paid only while the detector
    is enabled.
    """
    if pin:
        host = torch.empty(dev_t.shape, dtype=dev_t.dtype, pin_memory=True)
    else:
        host = torch.empty(dev_t.shape, dtype=dev_t.dtype)
    host.copy_(dev_t.detach(), non_blocking=pin)
    return host


@dataclass
class _PendingDraftGate:
    """Verify-entry gate launch; the drain waits ``event``, not the stream.

    Both modes enqueue non-blocking D2H of the gate and of per-request /
    per-row kind snapshot flags into pinned buffers, guarded by one
    recorded event. ``mode`` selects the attribution fields read after the
    event:

    - ``"flat"``: ``row_finite`` / ``nan_row`` / ``pos_row`` / ``neg_row``
      are per-row snapshots over the ``[num_rows, vocab]`` tensor; bad
      rows are attributed through ``cu_draft`` boundaries.
    - ``"cache"``: ``row_ok`` / ``nan_r`` / ``pos_r`` / ``neg_r`` are
      per-request snapshots over the rows and steps the verifier reads;
      ``cache_rows`` holds the request→cache-row mapping for the report.
    """

    all_finite_host: torch.Tensor
    req_ids: list[str]
    skip_req_ids: set[str]
    mode: str
    event: Any | None = None
    # cache mode: per-request snapshots, [num_reqs].
    row_ok: torch.Tensor | None = None
    nan_r: torch.Tensor | None = None
    pos_r: torch.Tensor | None = None
    neg_r: torch.Tensor | None = None
    cache_rows: torch.Tensor | None = None
    # flat mode: per-row snapshots, [num_rows].
    row_finite: torch.Tensor | None = None
    nan_row: torch.Tensor | None = None
    pos_row: torch.Tensor | None = None
    neg_row: torch.Tensor | None = None
    cu_draft: list[int] | None = None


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
            return None
        out.append(val)
        prev = val
    return out


def _kind_from_host_row(row_t: torch.Tensor) -> str:
    """Classify one **host** logits row (ill_type stays NAN)."""
    if bool(torch.isnan(row_t).any().item()):
        return "nan"
    if bool(torch.isposinf(row_t).any().item()):
        return "pos_inf"
    if bool(torch.isneginf(row_t).any().item()):
        return "neg_inf"
    return "non_finite"


def _kind_from_flags(nan: bool, pos: bool, neg: bool) -> str:
    """Kind from launch-time snapshot flags (nan > pos > neg priority)."""
    if nan:
        return "nan"
    if pos:
        return "pos_inf"
    if neg:
        return "neg_inf"
    return "non_finite"


class DraftLogitsFiniteDetector(ConfigBackedDetector):
    """Detect non-finite values in the draft rows read by the verifier.

    Observation point: verify entry (the rejection sampler call), where the
    draft logits and their per-request metadata are available. The gate is
    launched there; incidents are delivered on the after-sample drain so
    report / dump_kv run before CPU detect, mirroring the target side.
    """

    incident_type = "draft_logits_finite"
    section_key = _DRAFT_SECTION
    schema = DetectorSchema(
        section_key=_DRAFT_SECTION,
        stage="after_spec",
        help="Draft-row NaN/Inf at verify entry (isfinite gate, hit-only resolve).",
        fields=(ConfigField("enabled", False, "bool", help="Master switch"),),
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
        cu_num_draft_tokens: Any = None,
        draft_row_slots: Any = None,
        cu_num_logits_dev: Any = None,
        skip_req_ids: set[str] | None = None,
    ) -> list[Incident]:
        """Verify entry: launch the all-finite gate; enqueue on hit.

        Always returns ``[]``; :meth:`check_deferred` delivers queued
        incidents (and completes async gates). No host sync on this path.

        ``draft_logits`` may be a ``[num_rows, vocab]`` tensor (attributed
        via ``cu_num_draft_tokens`` host boundaries) or a ``DraftLogitsCache``
        (attributed via ``draft_row_slots`` / ``cu_num_logits_dev`` — the
        device tensors already carried by the input batch, so the launch
        adds no host-to-device copy and no stream sync).
        """
        if not self._precheck():
            self._stage_none()
            return []
        ids = [str(r) for r in (req_ids or []) if r]
        if not ids:
            return []
        skip = set(skip_req_ids or set())
        if skip and ids and all(rid in skip for rid in ids):
            return []

        if draft_logits is None:
            # No draft logits this step (e.g. greedy verification samples
            # from the target) — nothing to gate.
            return []

        if isinstance(draft_logits, torch.Tensor):
            gate = self._launch_flat(draft_logits, ids, cu_num_draft_tokens, skip)
        elif hasattr(draft_logits, "values"):
            gate = self._launch_cache(draft_logits, ids, draft_row_slots, cu_num_logits_dev, skip)
        else:
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] unsupported draft-logits type %s; skipping this batch",
                type(draft_logits).__name__,
            )
            return []
        if gate is not None:
            self._pending_gates.append(gate)
            if len(self._pending_gates) > self._queue_max:
                dropped = self._pending_gates.popleft()
                logger.warning(
                    "[runtime_guard: draft_logits_finite] gate queue overflow; dropped "
                    "oldest batch (req_ids=%s, size=%d)",
                    dropped.req_ids[:8],
                    len(dropped.req_ids),
                )
        return []

    def _launch_flat(
        self,
        draft_logits: torch.Tensor,
        ids: list[str],
        cu_num_draft_tokens: Any,
        skip: set[str],
    ) -> _PendingDraftGate | None:
        """Legacy flat-tensor path: ``[num_rows, vocab]`` rows."""
        if draft_logits.numel() == 0:
            return None
        cu_draft = _coerce_cu_draft(cu_num_draft_tokens, len(ids))
        if cu_draft is None:
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] unusable draft-row "
                "boundaries; skipping this batch (never guessed)",
            )
            return None
        nrows = int(draft_logits.shape[0]) if draft_logits.dim() > 0 else 1
        if cu_draft[-1] > nrows:
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] boundaries exceed draft "
                "rows (cu=%s rows=%d); skipping this batch",
                cu_draft[-1],
                nrows,
            )
            return None

        try:
            # Launch-time kind snapshots (Minor 3, #24755): the drain reads
            # these flags instead of the live tensor, so overlapped
            # scheduling / buffer reuse cannot flip the classification.
            row_finite = torch.isfinite(draft_logits).all(dim=-1)
            nan_row = torch.isnan(draft_logits).any(dim=-1)
            pos_row = torch.isposinf(draft_logits).any(dim=-1)
            neg_row = torch.isneginf(draft_logits).any(dim=-1)
            all_dev = row_finite.all()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] scan failed: %s", exc)
            return None

        pin = draft_logits.device.type != "cpu"
        try:
            all_finite_host = _staged_copy(all_dev, pin)
            row_finite_h = _staged_copy(row_finite, pin)
            nan_h = _staged_copy(nan_row, pin)
            pos_h = _staged_copy(pos_row, pin)
            neg_h = _staged_copy(neg_row, pin)
            event = None
            if pin:
                ev_cls = getattr(torch, draft_logits.device.type).Event
                event = ev_cls()
                event.record()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] async D2H failed: %s", exc)
            return None
        return _PendingDraftGate(
            all_finite_host=all_finite_host,
            req_ids=ids,
            skip_req_ids=skip,
            mode="flat",
            event=event,
            row_finite=row_finite_h,
            nan_row=nan_h,
            pos_row=pos_h,
            neg_row=neg_h,
            cu_draft=cu_draft,
        )

    def _launch_cache(
        self,
        cache: Any,
        ids: list[str],
        draft_row_slots: Any,
        cu_num_logits_dev: Any,
        skip: set[str],
    ) -> _PendingDraftGate | None:
        """``DraftLogitsCache`` path: gate only the rows the verifier reads.

        All metadata comes in as device tensors already carried by the input
        batch (``idx_mapping`` and ``cu_num_logits``), so the launch performs
        no host-to-device copy and never synchronizes the current stream —
        a clean batch reaches rejection sampling without waiting on the
        diagnostic.
        """
        row_mapping = getattr(cache, "row_mapping", None)
        if row_mapping is not None:
            # Consistent with the NPU rejection sampler, which rejects
            # batch-sharded draft logits outright.
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] batch-sharded draft "
                "logits are not supported on NPU; skipping this batch",
            )
            return None
        values = cache.values
        if not isinstance(values, torch.Tensor):
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] cache values is not a tensor; skipping this batch",
            )
            return None
        if values.dim() != 3:
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] unexpected cache values rank %d; skipping this batch",
                values.dim(),
            )
            return None
        num_steps = int(values.shape[1])
        num_reqs = len(ids)
        if not (isinstance(draft_row_slots, torch.Tensor) and isinstance(cu_num_logits_dev, torch.Tensor)):
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] missing device slot/logits "
                "metadata; skipping this batch (never guessed)",
            )
            return None

        try:
            # Zero-copy device views: ``idx_mapping`` maps batch position to
            # the request's cache row; per-request draft counts come from the
            # device cu_num_logits (diff - 1), exactly the metadata the
            # verifier itself consumes. Upstream marks skipped requests with
            # a negative slot (Major 1, #24755): a negative index would
            # silently read the last cache row, so negative slots are masked
            # out of the gate entirely and never attributed.
            slots_t = draft_row_slots[:num_reqs]
            valid_slot = slots_t >= 0
            safe_slots = slots_t.clamp(min=0)
            counts_t = cu_num_logits_dev[1 : num_reqs + 1] - cu_num_logits_dev[:num_reqs] - 1
            step_idx = torch.arange(num_steps, device=values.device)
            step_mask = (step_idx[None, :] < counts_t[:, None]) & valid_slot[:, None]

            # Narrow before reducing (Major 2, #24755): one gather to the
            # scheduled rows, then three reductions over
            # [num_reqs, num_steps, vocab] instead of three whole-cache
            # traversals. Trades one ordered read + write of the gathered
            # block for three whole-cache sweeps.
            sel = values.index_select(0, safe_slots)
            nan_r = torch.where(step_mask, torch.isnan(sel).any(dim=-1), False).any(dim=-1)
            pos_r = torch.where(step_mask, torch.isposinf(sel).any(dim=-1), False).any(dim=-1)
            # -inf is two-stage (Liuchenbing-2026 review): a step counts as
            # -inf only when its whole vocab row is -inf — partial -inf is
            # the legitimate mask shape of pruning speculators (DFlash2
            # top-k init, DSpark reduced-vocab scatter); any() over drafted
            # steps then flags a full -inf step as an anomaly.
            neg_r = torch.where(step_mask, torch.isneginf(sel).all(dim=-1), False).any(dim=-1)
            row_ok = ~(nan_r | pos_r | neg_r)
            all_dev = row_ok.all()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] scan failed: %s", exc)
            return None

        pin = values.device.type != "cpu"
        try:
            all_finite_host = _staged_copy(all_dev, pin)
            row_ok_h = _staged_copy(row_ok, pin)
            nan_h = _staged_copy(nan_r, pin)
            pos_h = _staged_copy(pos_r, pin)
            neg_h = _staged_copy(neg_r, pin)
            rows_h = _staged_copy(safe_slots, pin)
            event = None
            if pin:
                ev_cls = getattr(torch, values.device.type).Event
                event = ev_cls()
                event.record()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] async D2H failed: %s", exc)
            return None
        return _PendingDraftGate(
            all_finite_host=all_finite_host,
            req_ids=ids,
            skip_req_ids=skip,
            mode="cache",
            event=event,
            row_ok=row_ok_h,
            nan_r=nan_h,
            pos_r=pos_h,
            neg_r=neg_h,
            cache_rows=rows_h,
        )

    def check_deferred(self, *, skip_req_ids: set[str] | None = None) -> list[Incident]:
        """Finish async gates (if any), then drain host-side incidents.

        The wait happens here — on the after-sample drain, at the scheduling
        boundary where the engine would synchronize anyway — never on the
        verify hot path.
        """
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
        """Wait for async gates and enqueue hit alerts.

        The wait happens here — on the after-sample drain, at the scheduling
        boundary where the engine would synchronize anyway — never on the
        verify hot path.
        """
        while self._pending_gates:
            pending = self._pending_gates.popleft()
            try:
                if pending.event is not None:
                    pending.event.synchronize()
                all_finite = bool(pending.all_finite_host.item())
            except Exception as exc:
                logger.warning("[runtime_guard: draft_logits_finite] gate wait failed: %s", exc)
                continue
            if all_finite:
                continue
            skip = set(pending.skip_req_ids) | skip_req_ids
            if pending.mode == "cache":
                alerts = self._build_alerts_cache(pending, skip)
            else:
                alerts = self._build_alerts_flat(pending, skip)
            if alerts:
                self._enqueue_deferred(alerts)

    def _enqueue_deferred(self, alerts: list[Incident]) -> None:
        self._deferred.append(alerts)
        if len(self._deferred) > self._queue_max:
            dropped = self._deferred.popleft()
            dropped_ids = [a.req_id for a in dropped][:8]
            logger.warning(
                "[runtime_guard: draft_logits_finite] alert queue overflow; dropped oldest batch (req_ids=%s, size=%d)",
                dropped_ids,
                len(dropped),
            )

    def _build_alerts_flat(self, pending: _PendingDraftGate, skip: set[str]) -> list[Incident]:
        """Attribute bad flat rows to requests via the cumulative boundaries."""
        if (
            pending.row_finite is None
            or pending.nan_row is None
            or pending.pos_row is None
            or pending.neg_row is None
            or pending.cu_draft is None
        ):
            return []  # flat gates always carry all five; guard for mypy
        # Kind flags are launch-time snapshots already hosted (Minor 3,
        # #24755) — the live tensor is never read during the drain.
        try:
            row_finite = pending.row_finite.tolist()
            nan_row = pending.nan_row.tolist()
            pos_row = pending.pos_row.tolist()
            neg_row = pending.neg_row.tolist()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] row resolve failed: %s", exc)
            return []

        alerts: list[Incident] = []
        seen_req: set[str] = set()
        unresolved: list[int] = []
        for row, finite in enumerate(row_finite):
            if finite:
                continue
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
            kind = _kind_from_flags(nan_row[row], pos_row[row], neg_row[row])
            owner_rows = [
                r for r, fin in enumerate(row_finite) if not fin and self._row_owner(r, pending.cu_draft) == req_idx
            ]
            alerts.append(
                Incident(
                    incident_type=self.incident_type,
                    req_id=req_id,
                    req_idx=req_idx,
                    is_ill=True,
                    ill_type=ILL_TYPE_NAN,
                    detail={
                        "stage": "draft_verify",
                        "bad_rows": owner_rows,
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

    def _build_alerts_cache(self, pending: _PendingDraftGate, skip: set[str]) -> list[Incident]:
        """Build per-request incidents from launch-time snapshot flags."""
        if pending.row_ok is None or pending.nan_r is None or pending.pos_r is None or pending.neg_r is None:
            return []  # cache gates always carry all four; guard for mypy
        # The D2H transfer is already complete here: _resolve_pending_gates
        # synchronized the single launch event before dispatching this gate,
        # mirroring _build_alerts_flat. Read the already-hosted flag
        # snapshots — no further device access, no blocking fallback.
        try:
            row_ok = pending.row_ok.tolist()
            nan_r = pending.nan_r.tolist()
            pos_r = pending.pos_r.tolist()
            neg_r = pending.neg_r.tolist()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] flag resolve failed: %s", exc)
            return []

        alerts: list[Incident] = []
        seen_req: set[str] = set()
        for i, req_id in enumerate(pending.req_ids):
            if i >= len(row_ok):
                break
            if req_id in seen_req or req_id in skip:
                continue
            if row_ok[i]:
                continue
            seen_req.add(req_id)
            kind = _kind_from_flags(nan_r[i], pos_r[i], neg_r[i])
            cache_rows = pending.cache_rows
            alerts.append(
                Incident(
                    incident_type=self.incident_type,
                    req_id=req_id,
                    req_idx=i,
                    is_ill=True,
                    ill_type=ILL_TYPE_NAN,
                    detail={
                        "stage": "draft_verify",
                        "cache_row": int(cache_rows[i]) if cache_rows is not None and i < len(cache_rows) else None,
                        "violation": "non_finite_draft_logits",
                        "finite_kind": kind,
                    },
                )
            )
        return alerts

    @staticmethod
    def _row_owner(row: int, cu_draft: list[int]) -> int | None:
        for i, end in enumerate(cu_draft):
            if row < end:
                return i
        return None
