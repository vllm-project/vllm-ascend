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
  drafted steps, are gated — a NaN in an unused slot or beyond a request's
  draft count never fires. A batch-sharded cache (``row_mapping`` set) is
  not supported by the NPU rejection sampler and is skipped here too.

Same two-phase design as the target side:

1. Launch (verify entry, ``check_all``): device ``isfinite`` reductions +
   a scalar ``all()`` gate, non-blocking D2H, no host sync on the sampling
   path. Stream order pins the reductions to THIS step's data even when
   overlapped scheduling recycles the buffer later.
2. Resolve (after-sample / ``get_output``, ``check_deferred``): wait the
   gate; on a hit, build host ``Incident``s (one per request) with the
   non-finite kind (nan/pos_inf/neg_inf).

Attribution never guesses (A1): without usable metadata (boundaries for
the tensor shape, request slots for the cache shape) the batch is skipped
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


@dataclass
class _PendingDraftGate:
    """Verify-entry gate launch; the drain waits the copy event, not the stream.

    ``mode`` selects the resolve path:

    - ``"flat"``: ``draft_logits`` is a ``[num_rows, vocab]`` tensor; bad
      rows are attributed through ``cu_draft`` boundaries and classified
      from the logits row (may observe post-mutation values, like the
      target side).
    - ``"cache"``: ``DraftLogitsCache`` mode — ``row_ok`` / ``nan_r`` /
      ``pos_r`` / ``neg_r`` are per-request flags reduced at launch on the
      device from the rows and steps the verifier reads. Their host copies
      are enqueued non-blocking next to the gate and guarded by ``event``
      (``None`` on CPU tensors, where copies are synchronous), so the
      after-sample drain waits one event instead of the stream and the
      verify hot path stays free of host synchronization.
    """

    all_finite_host: torch.Tensor
    req_ids: list[str]
    skip_req_ids: set[str]
    mode: str
    event: Any | None = None
    # cache mode: host-side snapshots of the per-request flags, [num_reqs].
    row_ok: torch.Tensor | None = None
    nan_r: torch.Tensor | None = None
    pos_r: torch.Tensor | None = None
    neg_r: torch.Tensor | None = None
    cache_rows: torch.Tensor | None = None
    # flat mode: per-row finite flags + the live logits for kind resolution.
    row_finite: torch.Tensor | None = None
    draft_logits: torch.Tensor | None = None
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


def _kind_from_flags(nan_r: list[bool], pos_r: list[bool], neg_r: list[bool], i: int) -> str:
    """Kind for request ``i`` from launch-time snapshot flags."""
    if nan_r[i]:
        return "nan"
    if pos_r[i]:
        return "pos_inf"
    if neg_r[i]:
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
        (attributed via ``draft_row_slots`` and ``cu_num_logits_dev`` — the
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
                self._pending_gates.popleft()
                logger.warning_once(
                    "[runtime_guard: draft_logits_finite] gate queue overflow; dropped oldest batch",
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
            row_finite = torch.isfinite(draft_logits).all(dim=-1)
            all_dev = row_finite.all()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] scan failed: %s", exc)
            return None

        # Async: D2H the gate without waiting; resolve in check_deferred.
        # The reductions above are queued on the same stream as the draft
        # forward, so they read THIS step's rows even when overlapped
        # scheduling recycles the buffer right after the sampler.
        try:
            all_finite_host = all_dev.detach().to("cpu", non_blocking=True)
        except Exception:
            all_finite_host = all_dev.detach().cpu()
        return _PendingDraftGate(
            all_finite_host=all_finite_host,
            req_ids=ids,
            skip_req_ids=skip,
            mode="flat",
            row_finite=row_finite,
            draft_logits=draft_logits,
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
            # verifier itself consumes.
            slots_t = draft_row_slots[:num_reqs]
            counts_t = cu_num_logits_dev[1 : num_reqs + 1] - cu_num_logits_dev[:num_reqs] - 1
            step_idx = torch.arange(num_steps, device=values.device)
            step_mask = step_idx[None, :] < counts_t[:, None]  # [R, S]

            # Three reductions over the cache (device-side, no values copy);
            # outputs are [num_rows, num_steps] — tiny.
            # ``-inf`` needs all() rather than any(): speculators that prune
            # the vocabulary (DFlash2 top-k init, DSpark reduced-vocab
            # scatter / top-k Markov sampling) legitimately fill unselected
            # vocab entries with -inf, so any() would false-alarm on every
            # verify step. Only a row that is -inf across the whole vocab is
            # a real anomaly; a partial -inf mask row stays clean.
            nan_any = torch.isnan(values).any(dim=-1)
            pos_any = torch.isposinf(values).any(dim=-1)
            neg_all = torch.isneginf(values).all(dim=-1)

            # Gather the scheduled requests' rows and apply the step mask.
            # neg is two-stage: all() over the vocab dim (a step counts as
            # -inf only when its whole vocab row is -inf — partial -inf is
            # the legitimate mask shape), then any() over the drafted steps
            # (any drafted step being a full -inf row is an anomaly).
            nan_r = torch.where(step_mask, nan_any[slots_t], False).any(dim=-1)
            pos_r = torch.where(step_mask, pos_any[slots_t], False).any(dim=-1)
            neg_r = torch.where(step_mask, neg_all[slots_t], False).any(dim=-1)
            row_ok = ~(nan_r | pos_r | neg_r)
            all_dev = row_ok.all()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] scan failed: %s", exc)
            return None

        # Async consumption (upstream async-NaN-reporting pattern): enqueue
        # non-blocking D2H for the gate and the small per-request flags, then
        # record an event. The verify hot path performs no host wait; the
        # after-sample drain waits this single event before reading. On CPU
        # tensors the copies are synchronous and no event is needed.
        on_device = values.device.type != "cpu"
        event: Any | None = None
        try:
            all_finite_host = all_dev.detach().to("cpu", non_blocking=True)
            row_ok_h = row_ok.detach().to("cpu", non_blocking=True)
            nan_h = nan_r.detach().to("cpu", non_blocking=True)
            pos_h = pos_r.detach().to("cpu", non_blocking=True)
            neg_h = neg_r.detach().to("cpu", non_blocking=True)
            rows_h = slots_t.detach().to("cpu", non_blocking=True)
            if on_device:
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
            self._deferred.popleft()
            logger.warning_once(
                "[runtime_guard: draft_logits_finite] alert queue overflow; dropped oldest batch",
            )

    def _build_alerts_flat(self, pending: _PendingDraftGate, skip: set[str]) -> list[Incident]:
        """Attribute bad flat rows to requests via the cumulative boundaries."""
        if pending.row_finite is None or pending.cu_draft is None:
            return []  # flat gates always carry both; guard for mypy
        # One D2H: nonzero search and the row list both run on the host copy.
        try:
            row_finite_cpu = pending.row_finite.cpu()
            bad_rows = (~row_finite_cpu).nonzero(as_tuple=False).flatten().tolist()
            row_finite = row_finite_cpu.tolist()
        except Exception as exc:
            logger.warning("[runtime_guard: draft_logits_finite] row resolve failed: %s", exc)
            return []

        alerts: list[Incident] = []
        seen_req: set[str] = set()
        unresolved: list[int] = []
        # One gather + one D2H for kind classification of all bad rows
        # (Sparkheart review on #24755: avoid one small blocking D2H per row).
        kinds: dict[int, str] = {}
        if bad_rows and pending.draft_logits is not None:
            try:
                idx = torch.as_tensor(bad_rows, dtype=torch.long, device=pending.draft_logits.device)
                bad_rows_host = pending.draft_logits.index_select(0, idx).cpu()
                for j, r in enumerate(bad_rows):
                    kinds[r] = _kind_from_host_row(bad_rows_host[j])
            except Exception as exc:
                logger.warning("[runtime_guard: draft_logits_finite] kind resolve failed: %s", exc)
        for row in bad_rows:
            if row >= len(row_finite) or row_finite[row]:
                continue  # gate race: row went finite, or out of range
            req_idx = None
            for i, end in enumerate(pending.cu_draft or []):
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
            kind = kinds.get(row, "non_finite")
            owner_rows = [r for r in bad_rows if self._row_owner(r, pending.cu_draft or []) == req_idx]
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
        # Consume the async transfer: wait the single launch event (once),
        # then read the already-hosted flag snapshots — no further device
        # access, no blocking fallback.
        try:
            if pending.event is not None:
                pending.event.synchronize()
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
            kind = _kind_from_flags(nan_r, pos_r, neg_r, i)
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
