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

"""Runtime Guard wrapper for rare_chars (garbled / foreign-script detection).

Hot path (intentionally multi-stage so D2H+feed can hide under forward / AsyncOutput)::

    pre-sample stash logits
      → after sample: Triton narrow collect → RareLogprobBatch (+ ready_event)
      → AscendAsyncOutput.get_output → RareLogprobFeedQueue
      → wait collect + D2H → native pack/feed (GIL released)

Guard-local state lives on ``RareCharsSession`` (do not grow without documenting)::

    warmup_failed   process latch; skip stash/collect until enabled off→on
    warmed          table + NativeFeed bound
    row_batch       RareRowBatch (native row arena)
    row_by_req      req_id → row index
    states          per-req Python alert bookkeeping
    _lock           feed / finish / clear across FeedQueue + ActionQueue

Numeric FT_*/IN_* ids: ``detector/rare/rare_enums.py`` parses ``rare_feed_native.c``.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_config.schema import ConfigField, DetectorSchema
from vllm_ascend.observability.runtime_guard.detector.base import ConfigBackedDetector
from vllm_ascend.observability.runtime_guard.detector.rare import (
    CONFIG_RARE,
    RareDetector,
    RareRowBatch,
    build_from_tokenizer,
    register_rare_table,
    resolve_think_end_id,
)
from vllm_ascend.observability.runtime_guard.rank_gate import runner_tp_rank
from vllm_ascend.observability.runtime_guard.state import ILL_TYPE_NONE, Incident

if TYPE_CHECKING:
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

logger = init_logger_ascend(__name__)

_SERVED_TABLE_KEY = "served"


def _load_rare_algo_config() -> tuple[dict[str, Any], str, bool]:
    """Load rare.json once for RareDetector + Guard knobs."""
    with open(CONFIG_RARE, encoding="utf-8") as f:
        cfg = json.load(f)
    think_end = str(cfg.get("think_end", "auto"))
    alert_monitor = bool(cfg.get("alert_monitor", False))
    return cfg, think_end, alert_monitor


# NOTE (review follow-up): the old G3 content fingerprint of rare.json was
# removed from the engine key. It was cached once per session and never
# recomputed, so it could never observe a runtime edit (rare.json is not
# hot-reloadable — it ships with the package); within a session it was a
# constant that no key comparison could distinguish. The real rebind
# triggers are the surviving key parts: corpus_key (tokenizer/table rebuild)
# and think_end_id (config edit). An engine rebuild re-reads rare.json via
# _load_rare_algo_config().


def last_sampled_token_ids(sampled_token_ids: torch.Tensor) -> torch.Tensor:
    """Last valid sampled id per row; empty rows → ``-1``."""
    ids = sampled_token_ids.detach()
    if ids.numel() == 0:
        return ids.reshape(-1).to(dtype=torch.int64)
    if ids.dim() == 1:
        return ids.to(dtype=torch.int64)
    if ids.dim() != 2:
        raise ValueError(f"sampled token ids must be 1-D or 2-D, got shape={tuple(ids.shape)}")
    if ids.shape[-1] == 1:
        return ids.reshape(-1).to(dtype=torch.int64)
    valid = ids >= 0
    lengths = valid.sum(dim=-1)
    last = (lengths - 1).clamp(min=0)
    token_ids = ids.gather(1, last.unsqueeze(1)).reshape(-1).to(dtype=torch.int64)
    return torch.where(lengths > 0, token_ids, torch.full_like(token_ids, -1))


def _as_cu_num_logits_list(cu_num_logits: Any, num_reqs: int) -> list[int] | None:
    """Normalize ``cu_num_logits`` to a host ``list[int]`` of length ``num_reqs + 1``."""
    if cu_num_logits is None:
        return None
    if isinstance(cu_num_logits, torch.Tensor):
        cu = cu_num_logits.detach()
        if cu.device.type != "cpu":
            cu = cu.cpu()
        vals = [int(x) for x in cu.reshape(-1).tolist()]
    else:
        arr = np.asarray(cu_num_logits).reshape(-1)
        vals = [int(x) for x in arr.tolist()]
    if len(vals) != num_reqs + 1:
        return None
    if vals[0] != 0:
        return None
    for i in range(num_reqs):
        if vals[i + 1] < vals[i]:
            return None
    return vals


def align_sampled_token_ids_to_logits(
    sampled_token_ids: torch.Tensor,
    num_logit_rows: int,
    *,
    cu_num_logits: Any | None = None,
) -> tuple[torch.Tensor, int, list[int] | None] | None:
    """Align sampler ids to pre-sample logit rows for rare_chars collect.

    Returns ``(token_ids [num_logit_rows], slots_per_req, cu_num_logits_or_none)``
    or ``None`` when the layout cannot be matched safely.

    Layouts:
    - Non-spec / prefill: ``logits`` rows == ``num_reqs``; use last valid id/row.
    - Fixed-slot MTP: ``logits`` is ``num_reqs * slots`` and ``sampled`` is
      ``[num_reqs, slots]`` → reshape flatten (``slots_per_req = slots``).
    - Adaptive verification: per-request logit spans come from ``cu_num_logits``;
      ``sampled`` stays ``[num_reqs, max_slots]`` with ``-1`` pads. Scatter
      ``sampled[i, :span]`` into ``flat[cu[i]:cu[i+1]]`` (``slots_per_req = 0``).
    """
    if num_logit_rows <= 0:
        return None
    ids = sampled_token_ids.detach()
    if ids.numel() == 0:
        return None
    if ids.dim() == 1:
        flat = ids.to(dtype=torch.int64)
        if flat.numel() != num_logit_rows:
            return None
        return flat, 1, None
    if ids.dim() != 2:
        return None
    num_reqs, slots = int(ids.shape[0]), int(ids.shape[1])
    if slots <= 0 or num_reqs <= 0:
        return None
    # Spec verify (fixed slots): one logit row per (req, draft/bonus) slot.
    if num_logit_rows == num_reqs * slots:
        return ids.reshape(-1).to(dtype=torch.int64), slots, None
    # One logit row per request (non-spec decode, or first token).
    if num_logit_rows == num_reqs:
        return last_sampled_token_ids(ids), 1, None
    # Adaptive / varlen: scatter through cu_num_logits.
    if isinstance(cu_num_logits, torch.Tensor) and cu_num_logits.device.type != "cpu":
        # Review Major 5: the device tensor is the truth when the host mirror
        # is stale (adaptive verification). Converting it here would sync the
        # whole stream on the after-sample path; scatter on device instead.
        # Full validation runs in the feed worker after the D2H (fail-closed).
        cu_dev = cu_num_logits.detach().reshape(-1).to(dtype=torch.int64)
        if int(cu_dev.shape[0]) != num_reqs + 1:
            return None
        try:
            flat = _align_adaptive_on_device(ids, num_reqs, slots, num_logit_rows, cu_dev)
        except Exception:
            # Unsupported device op or device mismatch: fail closed (the
            # caller logs the align miss and skips this step's collect).
            return None
        if flat is None:
            return None
        return flat, 0, cu_dev
    cu = _as_cu_num_logits_list(cu_num_logits, num_reqs)
    if cu is None or cu[-1] != num_logit_rows:
        return None
    flat = torch.full((num_logit_rows,), -1, dtype=torch.int64, device=ids.device)
    ids64 = ids.to(dtype=torch.int64)
    for i in range(num_reqs):
        start = cu[i]
        end = cu[i + 1]
        span = end - start
        if span <= 0:
            continue
        take = min(span, slots)
        flat[start : start + take] = ids64[i, :take]
    return flat, 0, cu


def _align_adaptive_on_device(
    ids: torch.Tensor,
    num_reqs: int,
    slots: int,
    num_logit_rows: int,
    cu_dev: torch.Tensor,
) -> torch.Tensor | None:
    """Scatter adaptive-verification ids onto logit rows with device arithmetic.

    Mirrors the host-loop scatter (``take = min(span, slots)``, ``-1`` pads)
    without reading any ``cu`` value on the host: row assignment comes from
    ``searchsorted`` over the boundaries, position-in-span from a gather
    subtract. Positions outside every span (or beyond the tail boundary)
    stay ``-1``; the feed worker validates the converted ``cu`` list and
    drops the wave fail-closed if the layout was bad.
    """
    if cu_dev.device != ids.device:
        return None
    pos = torch.arange(num_logit_rows, device=cu_dev.device)
    row = torch.searchsorted(cu_dev[1:], pos, right=True).clamp(max=num_reqs - 1)
    start = cu_dev[row]
    span = (cu_dev[1:] - cu_dev[:-1])[row]
    pos_in = pos - start
    valid = (pos_in >= 0) & (pos_in < span) & (pos_in < slots)
    idx = pos_in.clamp(min=0, max=slots - 1)
    ids64 = ids.to(dtype=torch.int64)
    flat_ids = ids64.reshape(-1)
    vals = flat_ids[(row * slots + idx)]
    return torch.where(valid, vals, torch.full_like(vals, -1))


def expand_req_ids_for_logit_rows(
    req_ids: Sequence[str],
    *,
    n_rows: int,
    slots_per_req: int = 1,
    cu_num_logits: Sequence[int] | None = None,
) -> list[str]:
    """Repeat ``req_ids`` to match logit / rare-pair rows."""
    ids = [str(rid) for rid in req_ids]
    if n_rows <= 0 or not ids:
        return []
    if cu_num_logits is not None:
        cu = _as_cu_num_logits_list(cu_num_logits, len(ids))
        if cu is not None and cu[-1] >= n_rows:
            expanded: list[str] = []
            for i, rid in enumerate(ids):
                expanded.extend([rid] * (cu[i + 1] - cu[i]))
            return expanded[:n_rows]
    slots = max(1, int(slots_per_req))
    if slots > 1:
        expanded = []
        for rid in ids:
            expanded.extend([rid] * slots)
        return expanded[:n_rows]
    return ids[:n_rows]


def build_rare_feed_arrays(
    host_logprobs: Any,
    sampled: Any,
    n_req: int,
    *,
    host_token_ids: Any | None = None,
    slots_per_req: int = 1,
    req_ids: Sequence[str] | None = None,
    cu_num_logits: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str] | None]:
    """Host ``(token_ids, top1, sampled_logprobs[, expanded_req_ids])`` for one step.

    When collect stashed MTP / adaptive-expanded pairs, pass aligned
    ``host_token_ids`` plus either fixed ``slots_per_req`` or ``cu_num_logits``
    so every draft/bonus position is fed (``token_id < 0`` rows are filtered
    later in :meth:`RareCharsDetector.feed_precomputed`).
    """
    if isinstance(host_logprobs, torch.Tensor):
        pairs = host_logprobs.detach()
        if pairs.device.type != "cpu":
            pairs = pairs.cpu()
        pairs_np = pairs.numpy()
    else:
        pairs_np = np.asarray(host_logprobs)
    if pairs_np.ndim != 2 or pairs_np.shape[1] < 2:
        raise ValueError(f"rare logprobs must be [rows, 2], got shape={getattr(pairs_np, 'shape', None)}")

    slots = int(slots_per_req)
    n_req_i = int(n_req)
    if n_req_i <= 0 or pairs_np.shape[0] <= 0:
        empty_i = np.zeros(0, np.int64)
        empty_f = np.zeros(0, np.float64)
        return empty_i, empty_f, empty_f, None

    if host_token_ids is not None:
        if isinstance(host_token_ids, torch.Tensor):
            tok_t = host_token_ids.detach()
            if tok_t.device.type != "cpu":
                tok_t = tok_t.cpu()
            tok_np = np.ascontiguousarray(tok_t.numpy(), dtype=np.int64).reshape(-1)
        else:
            tok_np = np.ascontiguousarray(np.asarray(host_token_ids), dtype=np.int64).reshape(-1)
        n = min(int(pairs_np.shape[0]), int(tok_np.shape[0]))
        if cu_num_logits is not None and n_req_i > 0:
            cu = _as_cu_num_logits_list(cu_num_logits, n_req_i)
            if cu is not None:
                n = min(n, int(cu[-1]))
        elif slots > 1 and n_req_i > 0:
            n = min(n, n_req_i * slots)
        if n <= 0:
            empty_i = np.zeros(0, np.int64)
            empty_f = np.zeros(0, np.float64)
            return empty_i, empty_f, empty_f, None
        base = np.ascontiguousarray(pairs_np[:n], dtype=np.float64)
        top1_logprobs = np.empty(n, dtype=np.float64)
        sampled_logprobs = np.empty(n, dtype=np.float64)
        top1_logprobs[:] = base[:, 0]
        sampled_logprobs[:] = base[:, 1]
        expanded: list[str] | None = None
        if req_ids is not None and (slots > 1 or cu_num_logits is not None):
            expanded = expand_req_ids_for_logit_rows(
                list(req_ids)[:n_req_i],
                n_rows=n,
                slots_per_req=max(1, slots),
                cu_num_logits=cu_num_logits,
            )
        elif req_ids is not None:
            expanded = [str(rid) for rid in list(req_ids)[:n]]
        return np.ascontiguousarray(tok_np[:n], dtype=np.int64), top1_logprobs, sampled_logprobs, expanded

    # Legacy 1-row-per-request path (no stashed token ids).
    n = min(n_req_i, int(pairs_np.shape[0]))
    if n <= 0:
        empty_i = np.zeros(0, np.int64)
        empty_f = np.zeros(0, np.float64)
        return empty_i, empty_f, empty_f, None
    base = np.ascontiguousarray(pairs_np[:n], dtype=np.float64)
    top1_logprobs = np.empty(n, dtype=np.float64)
    sampled_logprobs = np.empty(n, dtype=np.float64)
    top1_logprobs[:] = base[:, 0]
    sampled_logprobs[:] = base[:, 1]
    return _last_token_ids(sampled, n), top1_logprobs, sampled_logprobs, None


def _last_token_ids(sampled: Any, n: int) -> np.ndarray:
    if not isinstance(sampled, torch.Tensor):
        sampled = torch.as_tensor(sampled, dtype=torch.int64)
    token_ids = last_sampled_token_ids(sampled)
    if token_ids.device.type != "cpu":
        token_ids = token_ids.detach().cpu()
    return np.ascontiguousarray(token_ids.numpy()[:n], dtype=np.int64)


@dataclass
class RareCharsReqState:
    tokens_seen: int = 0
    alerted: bool = False
    last_reason: str = ""
    recent: list[dict[str, float | int | str]] = field(default_factory=list)


@dataclass
class RareCharsSession:
    """Process-local bind + row-arena lifecycle for ``RareCharsDetector``.

    Transitions::

        idle  --warmup ok-->  ready
        *     --bind/warmup fail-->  failed  (stash/collect/feed skip)
        failed --enabled off (or note_config_disabled)-->  idle  (retry on re-enable)
        ready  --corpus/think_end rebind-->  ready  (row map cleared)
    """

    warmed: bool = False
    warmup_failed: bool = False
    engine: RareDetector | None = None
    # (corpus_key, think_end_id): any change rebinds. rare.json content is
    # not part of the key — it is not hot-reloadable and is re-read on every
    # engine rebuild (see the NOTE near _load_rare_algo_config).
    engine_key: tuple[Any, ...] | None = None
    corpus_key: str | None = None
    # Packaged rare.json ``feed_interval`` (P11 feed coalescing), refreshed at
    # every engine bind. Lives here — not in runtime_config — because the knob
    # ships with the algorithm config (review Major 3, option B).
    feed_interval: int = 1
    row_batch: RareRowBatch | None = None
    row_by_req: dict[str, int] = field(default_factory=dict)
    states: dict[str, RareCharsReqState] = field(default_factory=dict)

    def clear_fail_latch(self) -> None:
        self.warmup_failed = False

    def mark_failed(self) -> None:
        self.warmup_failed = True
        self.warmed = False

    def mark_ready(self) -> None:
        self.warmed = True
        self.warmup_failed = False

    def can_feed(self) -> bool:
        return not self.warmup_failed

    def drop_request(self, req_id: str) -> None:
        row = self.row_by_req.pop(req_id, None)
        batch = self.row_batch
        if batch is not None and batch._id_map is not None:
            batch._native.map_del(batch._id_map, req_id)
        if row is not None and batch is not None:
            if row < len(batch._req_at):
                batch._req_at[row] = None
            batch.release(row)
        self.states.pop(req_id, None)

    def rebind_rows(self, engine: RareDetector, key: tuple[Any, ...]) -> RareRowBatch:
        self.engine = engine
        self.engine_key = key
        # RareRowBatch requires rare_feed_native (built by setuptools Extension).
        self.row_batch = RareRowBatch(engine)
        self.row_by_req.clear()
        # G4: the row arena was replaced, so per-request Python bookkeeping must
        # go too. A stale ``alerted=True`` here would swallow every new alert
        # after the rebind, and entries would accumulate across rebinds.
        self.states.clear()
        return self.row_batch


class RareCharsDetector(ConfigBackedDetector):
    """Shadow detector: emit ``Incident`` reports; does not abort requests."""

    incident_type = "rare_chars"
    section_key = "rare_chars"
    schema = DetectorSchema(
        section_key="rare_chars",
        stage="after_sample",
        help="Detect garbled / foreign-script / illegal UTF-8 via (top1, chosen) logprobs.",
        fields=(
            ConfigField("enabled", False, "bool", help="Master switch"),
            # Review Major 3 (option B): ``feed_interval`` moved to packaged
            # rare.json — the runtime_config detector section is exactly
            # ``enabled`` again, matching the documented surface. The knob is
            # read at engine bind (see feed_interval / _ensure_engine_locked).
        ),
    )

    def __init__(
        self,
        *,
        runtime_config: RuntimeConfig | None = None,
        runner: Any | None = None,
    ) -> None:
        super().__init__(runtime_config=runtime_config, runner=runner, enabled=False)
        self._session = RareCharsSession()
        self._think_end_cfg = "auto"
        self._think_end_id: int | None = None
        self._alert_monitor = False
        # G7: consecutive native feed failure counter (latch at 32).
        self._feed_fail = 0
        # Serializes feed / finish / clear across rare-pair-wait, async output,
        # and ActionQueue threads (native feed releases the GIL).
        self._lock = threading.RLock()
        if runtime_config is not None:
            self.refresh_from_config()

    @property
    def warmup_failed(self) -> bool:
        return bool(self._session.warmup_failed)

    # Compatibility aliases used by feed/finish helpers and unit tests.
    @property
    def _warmed(self) -> bool:
        return self._session.warmed

    @_warmed.setter
    def _warmed(self, value: bool) -> None:
        self._session.warmed = bool(value)

    @property
    def _warmup_failed(self) -> bool:
        return self._session.warmup_failed

    @_warmup_failed.setter
    def _warmup_failed(self, value: bool) -> None:
        self._session.warmup_failed = bool(value)

    @property
    def _engine(self) -> RareDetector | None:
        return self._session.engine

    @property
    def _engine_key(self) -> tuple[str, int | None] | None:
        return self._session.engine_key

    @property
    def _corpus_key(self) -> str | None:
        return self._session.corpus_key

    @_corpus_key.setter
    def _corpus_key(self, value: str | None) -> None:
        self._session.corpus_key = value

    @property
    def feed_interval(self) -> int:
        """Packaged rare.json ``feed_interval``, clamped to >= 1 (default 1).

        Feed coalescing (P11): N > 1 batches N waves into one feed-queue job,
        trading up to N-1 waves of detection latency for less feed-thread CPU
        contention. Read at engine bind; not hot-reloadable (review Major 3).
        """
        try:
            return max(1, int(self._session.feed_interval))
        except Exception:
            return 1

    @property
    def _row_batch(self) -> RareRowBatch | None:
        return self._session.row_batch

    @property
    def _row_by_req(self) -> dict[str, int]:
        return self._session.row_by_req

    # Back-compat for older tests / call sites.
    @property
    def _row_of(self) -> dict[str, int]:
        return self._session.row_by_req

    @property
    def _states(self) -> dict[str, RareCharsReqState]:
        return self._session.states

    def note_config_disabled(self) -> None:
        """Clear the warmup-fail latch when JSON ``enabled`` is false."""
        self._session.clear_fail_latch()

    def note_stream_gap(self, req_ids: Sequence[str]) -> None:
        """Reset UTF-8 decoder state after a skipped feed step (align-miss / drop).

        Incremental UTF-8 assumes a contiguous byte stream. A missed step can
        leave a partial sequence that later fires a false strict ``bad_utf8``.
        """
        if not req_ids:
            return
        with self._lock:
            batch = self._row_batch
            if batch is None:
                return
            for raw in req_ids:
                if not raw:
                    continue
                rid = str(raw)
                row = self._row_by_req.get(rid)
                if row is None:
                    continue
                # Clear only the decoder + look-ahead hold; keep class counts so
                # a single skipped step does not wipe long-running fs/fsw state.
                batch._dec_n[row] = 0
                batch._dec_b[row] = 0
                batch._has_hold[row] = False
                batch._hold_id[row] = -1
                batch._hold_lp1[row] = 0.0
                batch._hold_lpc[row] = 0.0

    def _apply_detector_section(self, section: dict[str, Any]) -> None:
        self._enabled = bool(section.get("enabled", self._enabled))
        if not self._enabled:
            self._session.clear_fail_latch()
        self._apply_detector_values(section.get)

    def _apply_detector_values(self, getter) -> None:
        # Only ``enabled`` is runtime-configurable; algorithm knobs live in rare.json.
        return

    def _mark_warmup_failed(self, exc: BaseException) -> None:
        self._session.mark_failed()
        logger.warning(
            "[runtime_guard: rare_chars] warmup failed; latching off stash/collect until "
            "detector.rare_chars.enabled is turned off then on again: %s",
            exc,
        )

    def _note_feed_failure(self, exc: BaseException) -> None:
        """G7: count consecutive runtime feed failures; latch past 32.

        Warmup failures latch immediately, but a persistent runtime failure
        (native mismatch, corrupted arena) used to spam a warning every step
        while detection silently went inert. Consecutive failures now
        escalate to the same fail-closed latch.
        """
        self._feed_fail += 1
        if self._feed_fail >= 32:
            self._mark_warmup_failed(exc)
        else:
            logger.warning(
                "[runtime_guard: rare_chars] feed failed (%d consecutive): %s",
                self._feed_fail,
                exc,
            )

    def warmup(self, tokenizer: Any | None = None) -> None:
        """Build the rare table from the served tokenizer (model warmup)."""
        self.refresh_from_config()
        if not self._enabled or self._session.warmup_failed:
            return
        try:
            # G6: the slow half (tokenizer load, table build, engine
            # construction incl. npz reads / QuickScorer build) runs outside
            # ``_lock`` so a hot-enable first feed cannot stall
            # clear_finished / finish on the output path for seconds.
            built, engine, corpus_key, think_end_id, think_end_cfg, alert_monitor = self._build_table_unlocked(
                tokenizer
            )
            with self._lock:
                self._install_table_locked(
                    built,
                    engine,
                    corpus_key,
                    think_end_id,
                    think_end_cfg,
                    alert_monitor,
                )
        except Exception as exc:
            with self._lock:
                self._mark_warmup_failed(exc)
            raise

    def _build_table_unlocked(self, tokenizer: Any | None) -> tuple[Any, ...]:
        """Slow, lock-free half of warmup: returns table, engine and knobs."""
        if tokenizer is None:
            from vllm_ascend.observability.runtime_guard.io import load_model_tokenizer

            tokenizer = load_model_tokenizer(self._runner)
        if tokenizer is None:
            raise RuntimeError("rare_chars warmup needs a served tokenizer")
        built = build_from_tokenizer(tokenizer)
        # G3: fingerprint the built table so a rebuild (new tokenizer / edited
        # rare.json) always yields a new corpus key. The old constant key made
        # _ensure_engine_locked silently reuse the stale native engine bound
        # to the previous table's buffers.
        fp = hashlib.blake2b(
            built["rcls"].tobytes() + built["boff"].tobytes() + built["bflat"][: 1 << 20].tobytes(),
            digest_size=8,
        ).hexdigest()
        corpus_key = register_rare_table(f"{_SERVED_TABLE_KEY}:{fp}", built)
        _cfg, think_end_cfg, alert_monitor = _load_rare_algo_config()
        think_end_id = resolve_think_end_id(tokenizer, think_end_cfg)
        engine = RareDetector(corpus_key, _cfg, think_end=think_end_id)
        return built, engine, corpus_key, think_end_id, think_end_cfg, alert_monitor

    def _install_table_locked(
        self,
        built: Any,
        engine: RareDetector,
        corpus_key: str,
        think_end_id: int | None,
        think_end_cfg: str,
        alert_monitor: bool,
    ) -> None:
        """Fast, locked half of warmup: install fields and rebind rows."""
        self._session.corpus_key = corpus_key
        self._think_end_cfg = think_end_cfg
        self._alert_monitor = alert_monitor
        self._think_end_id = think_end_id
        self._session.rebind_rows(engine, self._engine_key_locked())
        logger.info(
            "[runtime_guard: rare_chars] built table vocab=%s partial=%s key=%s",
            len(built["rcls"]),
            int(built["u8"].sum()),
            corpus_key,
        )
        self._session.mark_ready()

    def _engine_key_locked(self) -> tuple[Any, ...]:
        return (self._session.corpus_key, self._think_end_id)

    def clear_finished(self, req_id: str) -> None:
        with self._lock:
            self._session.drop_request(req_id)

    def _ensure_engine_locked(self, algo_cfg: dict[str, Any] | None = None) -> RareDetector:
        if self._session.corpus_key is None:
            raise RuntimeError("rare_chars engine used before warmup (table not registered)")
        key = self._engine_key_locked()
        if self._session.engine is not None and self._session.engine_key == key:
            return self._session.engine
        if algo_cfg is None:
            algo_cfg, self._think_end_cfg, self._alert_monitor = _load_rare_algo_config()
        try:
            self._session.feed_interval = max(1, int(algo_cfg.get("feed_interval", 1)))
        except Exception:
            self._session.feed_interval = 1
        engine = RareDetector(self._session.corpus_key, algo_cfg, think_end=self._think_end_id)
        self._session.rebind_rows(engine, key)
        logger.info(
            "[runtime_guard: rare_chars] loaded rare table=%s think_end=%s alert_monitor=%s",
            self._session.corpus_key,
            self._think_end_id,
            self._alert_monitor,
        )
        return engine

    def feed_precomputed(
        self,
        *,
        req_ids: list[str],
        token_ids: Sequence[int],
        top1_logprobs: Sequence[float],
        chosen_logprobs: Sequence[float],
    ) -> list[Incident]:
        """Feed rare_chars from host pairs. Caller runs this off the sample return path."""
        if not self._precheck():
            return []
        # Review Critical 1: the contract is parallel arrays — req_ids[i] owns
        # token_ids[i] (duplicate ids are the MTP layout). The old
        # n = min(...) shaping silently truncated mismatched inputs to the
        # shortest, which once dropped every token after the first and froze
        # the miss into the golden baseline. A mismatch is a caller bug: fail
        # loudly. Production call sites wrap feed_precomputed in try/except
        # (fail closed, logged) and the two-strike feed-failure latch bounds
        # the damage, so a raise cannot crash the worker or the engine.
        n = len(token_ids)
        if len(req_ids) != n or len(top1_logprobs) != n or len(chosen_logprobs) != n:
            raise ValueError(
                "rare_chars feed_precomputed requires parallel arrays of equal length "
                f"(req_ids[i] owns token_ids[i]): req_ids={len(req_ids)} token_ids={n} "
                f"top1_logprobs={len(top1_logprobs)} chosen_logprobs={len(chosen_logprobs)}"
            )
        if n <= 0:
            return []
        # Hot-enable: tokenizer load + table build must not run under the feed
        # lock (would stall clear_finished / finish on the output path).
        if not self._session.warmed and self._session.can_feed():
            try:
                self.warmup(None)
            except Exception:
                return []
        # P8: array conversion / row filtering / batch-position mapping touch
        # only the call arguments, never detector state. Doing them OUTSIDE
        # the feed lock keeps the lock window at the native critical section
        # (measured ~0.5 ms per batch). With them inside, thread contention
        # stretched the window to ~14 ms, which delayed the config-bus
        # worker's Gloo due-broadcast and surfaced as +11% wall on the
        # non-output rank's end-of-wave bus wait (TP2, Qwen3-8B).
        tok = np.asarray(token_ids[:n], dtype=np.int64)
        top1_a = np.asarray(top1_logprobs[:n], dtype=np.float64)
        chosen_a = np.asarray(chosen_logprobs[:n], dtype=np.float64)
        # Vector filter: one index pass + numpy gather (no per-row Python
        # float()/append into five parallel lists).
        keep_idx = [i for i in range(n) if req_ids[i] and int(tok[i]) >= 0]
        if not keep_idx:
            return []
        keep_ids = [req_ids[i] for i in keep_idx]
        keep_tok = tok[keep_idx]
        keep_top1 = top1_a[keep_idx]
        keep_chosen = chosen_a[keep_idx]
        batch_req_ids = list(getattr(getattr(self._runner, "input_batch", None), "req_ids", None) or [])
        if not batch_req_ids:
            last = getattr(getattr(self._runner, "runtime_guard", None), "_last_input_batch", None)
            batch_req_ids = list(getattr(last, "req_ids", None) or [])
        batch_pos = {rid: i for i, rid in enumerate(batch_req_ids)}
        # Map to batch positions (not expanded logit-row indices) for dump_kv.
        req_idxs = [batch_pos.get(rid, -1) for rid in keep_ids]
        log_leader = runner_tp_rank(self._runner) == 0
        with self._lock:
            if not self._session.can_feed() or not self._session.warmed:
                return []
            try:
                self._ensure_engine_locked()
            except Exception as exc:
                self._mark_warmup_failed(exc)
                return []
            return self._feed_native_locked(
                req_ids=keep_ids,
                req_idxs=req_idxs,
                token_ids=keep_tok,
                top1=keep_top1,
                chosen=keep_chosen,
                log_leader=log_leader,
            )

    def _copy_recent(self, req_state: RareCharsReqState, batch: RareRowBatch, row: int) -> None:
        n = int(batch._recent_len[row])
        req_state.tokens_seen = int(batch._tokens_seen[row])
        tok = batch._recent_tok[row, :n]
        top1 = batch._recent_lp1[row, :n]
        chosen = batch._recent_lpc[row, :n]
        req_state.recent = [
            {"token_id": int(tok[i]), "top1": float(top1[i]), "chosen": float(chosen[i])} for i in range(n)
        ]

    def _batch_req_ids(self) -> list[str]:
        batch_req_ids = list(getattr(getattr(self._runner, "input_batch", None), "req_ids", None) or [])
        if not batch_req_ids:
            last = getattr(getattr(self._runner, "runtime_guard", None), "_last_input_batch", None)
            batch_req_ids = list(getattr(last, "req_ids", None) or [])
        return batch_req_ids

    def _batch_position_of(self, req_id: str) -> int:
        """Position in ``input_batch.req_ids`` for incident attribution, else -1."""
        ids = self._batch_req_ids()
        return ids.index(req_id) if req_id in ids else -1

    def _feed_native_locked(
        self,
        *,
        req_ids: Sequence[str],
        req_idxs: Sequence[int],
        token_ids: Sequence[int],
        top1: Sequence[float],
        chosen: Sequence[float],
        log_leader: bool,
    ) -> list[Incident]:
        batch = self._row_batch
        if batch is None or batch._native is None:
            # G7: a missing native module is a persistent condition — latch
            # off (fail closed) instead of raising into every caller.
            self._mark_warmup_failed(RuntimeError("rare_feed_native.so is not built (required for rare_chars)"))
            return []
        native = batch._native
        n = min(len(req_ids), len(token_ids), len(top1), len(chosen))
        if n <= 0:
            return []
        if batch._id_map is None:
            batch._id_map = native.new_id_map()
        try:
            rows = native.lookup(batch._id_map, req_ids)
        except Exception as exc:
            self._note_feed_failure(exc)
            return []
        if int(rows.shape[0]) != n:
            rows = rows[:n]
        from vllm_ascend.observability.runtime_guard.state import RequestGuardStore

        store = RequestGuardStore.get()
        missing = np.flatnonzero(rows == -1)
        allocated: dict[str, int] = {}
        for raw_i in missing.tolist():
            i = int(raw_i)
            req_id = req_ids[i]
            if not req_id:
                rows[i] = np.int32(-2)
                continue
            # Late feed after force-clear / reap must not resurrect rows.
            if not store.accept_rare_feed(req_id):
                # G8: a late drop used to be silent; keep it observable so a
                # sync-path feed ordering loss is visible in the logs.
                logger.warning_once(
                    "[runtime_guard: rare_chars] late feed for reaped/force-cleared req=%s dropped",
                    req_id,
                )
                rows[i] = np.int32(-2)
                continue
            # MTP: same req_id may appear multiple times in one feed — one row.
            if req_id in allocated:
                rows[i] = np.int32(allocated[req_id])
                continue
            existing = self._row_by_req.get(req_id)
            if existing is not None:
                allocated[req_id] = existing
                native.map_put(batch._id_map, req_id, existing)
                rows[i] = np.int32(existing)
                continue
            row = batch.add()
            self._row_by_req[req_id] = row
            while len(batch._req_at) <= row:
                batch._req_at.append(None)
            batch._req_at[row] = req_id
            native.map_put(batch._id_map, req_id, row)
            allocated[req_id] = row
            rows[i] = np.int32(row)
            if req_id not in self._states:
                self._states[req_id] = RareCharsReqState()
        tok_arr = np.ascontiguousarray(token_ids, np.int64)
        # F3 (finding 3): rows whose token id is outside [0, V) are skipped by
        # native apply_token — a skipped feed step leaves a UTF-8 stream hole,
        # so the affected rows' decoder state must be reset after the feed.
        V = int(getattr(native, "_V", 0) or 0)
        oob_reqs: list[str] = []
        if V > 0:
            oob = np.flatnonzero((tok_arr < 0) | (tok_arr >= V))
            if oob.size:
                oob_reqs = list(dict.fromkeys(req_ids[i] for i in oob.tolist() if 0 <= i < len(req_ids)))
        try:
            hit_rows = native.feed(
                batch,
                rows.astype(np.int64, copy=False),
                tok_arr,
                np.ascontiguousarray(top1, np.float64),
                np.ascontiguousarray(chosen, np.float64),
            )
        except Exception as exc:
            self._note_feed_failure(exc)
            return []
        # G7: any successful call clears the consecutive-failure latch counter.
        self._feed_fail = 0
        if oob_reqs:
            self.note_stream_gap(oob_reqs)
        hit_rows = hit_rows or []
        idx_of: dict[str, int] = {}
        for i in range(n):
            req_id = req_ids[i]
            if req_id:
                idx_of[req_id] = int(req_idxs[i])
        alerts: list[Incident] = []
        for row in hit_rows:
            if row < 0 or row >= len(batch._req_at):
                continue
            req_id = batch._req_at[row]
            if not req_id:
                continue
            req_state = self._states.get(req_id)
            if req_state is None or req_state.alerted:
                continue
            self._copy_recent(req_state, batch, row)
            last = req_state.recent[-1] if req_state.recent else None
            req_idx = idx_of.get(req_id, -1)
            alert = self._incident_from_row(
                req_state,
                strict_result=batch.strict_at(row),
                monitor_result=batch.monitor_at(row),
                req_id=req_id,
                req_idx=req_idx if req_idx >= 0 else None,
                token_id=None if last is None else int(last["token_id"]),
                top1=None if last is None else float(last["top1"]),
                chosen=None if last is None else float(last["chosen"]),
                log_leader=log_leader,
                source="guard_rare_chars",
            )
            if alert is not None:
                batch._done[row] = True
                alerts.append(alert)
        return alerts

    def _incident_from_row(
        self,
        req_state: RareCharsReqState,
        *,
        strict_result,
        monitor_result,
        req_id: str,
        req_idx: int | None,
        token_id: int | None,
        top1: float | None,
        chosen: float | None,
        log_leader: bool,
        source: str,
    ) -> Incident | None:
        result = strict_result
        tier = "strict"
        fired = result is not None and bool(getattr(result, "is_ill", False))
        if (
            not fired
            and self._alert_monitor
            and monitor_result is not None
            and bool(getattr(monitor_result, "is_ill", False))
        ):
            result = monitor_result
            tier = "monitor"
            fired = True
        if not fired:
            return None
        req_state.alerted = True
        req_state.last_reason = str(getattr(result, "reason", "") or "")
        detail = {
            "violation": "rare_chars",
            "reason": req_state.last_reason,
            "fired_at": int(getattr(result, "fired_at", -1)),
            "tokens_seen": req_state.tokens_seen,
            "table": self._corpus_key or _SERVED_TABLE_KEY,
            "recent": list(req_state.recent),
            "source": source,
            "api_logprobs_required": False,
            "tier": tier,
        }
        if token_id is not None:
            detail["token_id"] = int(token_id)
            detail["top1_logprob"] = float(top1 or 0.0)
            detail["chosen_logprob"] = float(chosen or 0.0)
        if log_leader and token_id is not None:
            logger.error(
                "[runtime_guard: rare_chars] req=%s reason=%s fired_at=%s "
                "token_id=%s top1=%.4f chosen=%.4f tokens_seen=%s",
                req_id,
                req_state.last_reason,
                detail["fired_at"],
                token_id,
                float(top1 or 0.0),
                float(chosen or 0.0),
                req_state.tokens_seen,
            )
        elif log_leader:
            logger.error(
                "[runtime_guard: rare_chars] req=%s reason=%s fired_at=%s tokens_seen=%s",
                req_id,
                req_state.last_reason,
                detail["fired_at"],
                req_state.tokens_seen,
            )
        return Incident(
            incident_type=self.incident_type,
            req_id=req_id,
            req_idx=req_idx,
            is_ill=True,
            ill_type=ILL_TYPE_NONE,
            detail=detail,
        )

    def finish_request(self, req_id: str) -> Incident | None:
        """Flush held-back token at request end (look-ahead)."""
        with self._lock:
            req_state = self._states.get(req_id)
            if req_state is None or req_state.alerted:
                return None
            row = self._row_by_req.get(req_id)
            if row is None or self._row_batch is None:
                return None
            try:
                strict_result = self._row_batch.finish_row(row)
                monitor_result = self._row_batch.monitor_at(row)
            except Exception as exc:
                logger.warning("[runtime_guard: rare_chars] finish failed req=%s: %s", req_id, exc)
                return None
            self._copy_recent(req_state, self._row_batch, row)
            # G5: attribute the finish incident to the request's real batch
            # position (0 was wrong under MTP — it pointed at another request).
            req_idx = self._batch_position_of(req_id)
            return self._incident_from_row(
                req_state,
                strict_result=strict_result,
                monitor_result=monitor_result,
                req_id=req_id,
                req_idx=req_idx if req_idx >= 0 else None,
                token_id=None,
                top1=None,
                chosen=None,
                log_leader=runner_tp_rank(self._runner) == 0,
                source="guard_rare_chars_finish",
            )

    def finish_requests(self, req_ids: Sequence[str]) -> list[Incident]:
        """Flush held-back tokens for many requests (look-ahead), batched.

        P9: ``finish_request`` per request held the detector lock ~220 us of
        Python each — four numpy allocations, one GIL-releasing native call,
        an unconditional ``recent`` copy, and an O(batch) position scan — and
        the late-feed reap runs it for every finished request inside one
        feed-queue job (64 reqs ≈ 14 ms under TP). That stretch starved the
        config-bus worker's Gloo due-broadcast on the same interpreter and
        surfaced as +11% wall on the non-output rank's end-of-wave bus wait.
        This path takes the lock once, crosses into the native extension once
        (``finish_rows`` loops all rows inside a single GIL release), and
        copies ``recent`` state / attributes positions only for rows that
        actually alert. Semantics per request match :meth:`finish_request`.
        """
        ids = [str(rid) for rid in req_ids if rid]
        if not ids:
            return []
        # Position mapping reads runner state only, never detector state, so
        # it can run before the lock (same contract as the P8 feed path).
        batch_pos = {rid: i for i, rid in enumerate(self._batch_req_ids())}
        log_leader = runner_tp_rank(self._runner) == 0
        alerts: list[Incident] = []
        with self._lock:
            batch = self._row_batch
            if batch is None:
                return []
            items: list[tuple[str, RareCharsReqState, int]] = []
            seen: set[str] = set()
            for rid in ids:
                if rid in seen:
                    continue
                seen.add(rid)
                req_state = self._states.get(rid)
                if req_state is None or req_state.alerted:
                    continue
                row = self._row_by_req.get(rid)
                if row is None:
                    continue
                items.append((rid, req_state, row))
            if not items:
                return []
            try:
                batch.finish_rows(np.asarray([row for _, _, row in items], np.int64))
            except Exception as exc:
                logger.warning(
                    "[runtime_guard: rare_chars] finish failed reqs=%d: %s",
                    len(items),
                    exc,
                )
                return []
            for rid, req_state, row in items:
                if req_state.alerted:
                    continue
                strict_result = batch.strict_at(row)
                monitor_result = batch.monitor_at(row)
                fired = strict_result is not None and bool(getattr(strict_result, "is_ill", False))
                if (
                    not fired
                    and self._alert_monitor
                    and monitor_result is not None
                    and bool(getattr(monitor_result, "is_ill", False))
                ):
                    fired = True
                if not fired:
                    # P9: the recent-copy and position attribution below feed
                    # only the incident detail; skip them for clean rows.
                    continue
                self._copy_recent(req_state, batch, row)
                # G5: attribute the finish incident to the request's real
                # batch position (0 was wrong under MTP — it pointed at
                # another request).
                req_idx = batch_pos.get(rid, -1)
                alert = self._incident_from_row(
                    req_state,
                    strict_result=strict_result,
                    monitor_result=monitor_result,
                    req_id=rid,
                    req_idx=req_idx if req_idx >= 0 else None,
                    token_id=None,
                    top1=None,
                    chosen=None,
                    log_leader=log_leader,
                    source="guard_rare_chars_finish",
                )
                if alert is not None:
                    alerts.append(alert)
        return alerts
