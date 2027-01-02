#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.observability.runtime_config.schema import ConfigField, DetectorSchema, coerce_list_int
from vllm_ascend.observability.runtime_guard.detector.base import ConfigBackedDetector, resolve_batch_req_ids
from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager, normalize_token_ids
from vllm_ascend.observability.runtime_guard.rank_gate import runner_tp_rank
from vllm_ascend.observability.runtime_guard.state import ILL_TYPE_REPEAT, Incident

if TYPE_CHECKING:
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig

logger = init_logger_ascend(__name__)


def _ids_already_ints(token_ids: Iterable[int]) -> list[int]:
    """Skip ``normalize_token_ids`` when Store already handed ``list[int]``."""
    if isinstance(token_ids, list):
        if not token_ids or isinstance(token_ids[0], int):
            return token_ids
    return normalize_token_ids(token_ids)


@dataclass
class TokenRepeatState:
    """Per-request sliding window for local token re-reading detection."""

    content: deque[int] = field(default_factory=deque)
    scores: deque[int] = field(default_factory=deque)
    freq: dict[int, int] = field(default_factory=dict)
    repeat_sum: int = 0
    content_tokens_seen: int = 0
    consecutive_hits: int = 0


def push_token_repeat(
    state: TokenRepeatState,
    tid: int,
    *,
    window: int,
    ignore: frozenset[int] | set[int],
) -> int:
    """Fold one token into the sliding window; return this step's score.

    Score = how many times ``tid`` already appears in the prior content window
    (ignored tokens score 0 and are not stored). ``repeat_sum`` is the sum of
    the last ``window`` scores.
    """
    if tid in ignore:
        score = 0
    else:
        score = int(state.freq.get(tid, 0))
        state.content.append(tid)
        state.freq[tid] = score + 1
        state.content_tokens_seen += 1
        while len(state.content) > window:
            old = state.content.popleft()
            left = state.freq.get(old, 0) - 1
            if left <= 0:
                state.freq.pop(old, None)
            else:
                state.freq[old] = left

    state.scores.append(score)
    state.repeat_sum += score
    while len(state.scores) > window:
        state.repeat_sum -= state.scores.popleft()
    return score


class TokenRepeatDetector(ConfigBackedDetector):
    """Detect local token re-reading via sliding-window ``repeat_sum``.

    Consumes the cumulative output stream from ``RequestIoSnapshotManager``
    (IO is appended once in after-sample, not in ``check_after_spec``). A
    per-req cursor tracks how far the stream has been folded into the repeat
    window so each id is pushed once.
    """

    incident_type = "token_repeat"
    section_key = "token_repeat"
    schema = DetectorSchema(
        section_key="token_repeat",
        stage="after_sample",
        help="Sliding-window local token re-read (no logprobs).",
        fields=(
            ConfigField("enabled", False, "bool", help="Master switch"),
            ConfigField("window", 32, "int", min_value=1, help="Sliding content window"),
            ConfigField(
                "repeat_sum_threshold",
                64,
                "int",
                min_value=0,
                help="Alert when sum of repeat scores exceeds this",
            ),
            ConfigField(
                "min_tokens",
                32,
                "int",
                min_value=0,
                help="Minimum content tokens before alerting (0 = no warmup)",
            ),
            ConfigField(
                "consecutive_hits",
                1,
                "int",
                min_value=1,
                help=(
                    "Required consecutive over-threshold steps. A step counts"
                    " as over threshold when it contributes new repeat"
                    " evidence: a token in it re-reads window content (score"
                    " > 0) while the sliding-window repeat_sum is over the"
                    " threshold. One vote per step regardless of chunk length,"
                    " so a spec-decode burst cannot satisfy consecutive_hits"
                    " > 1 by itself."
                ),
            ),
            ConfigField(
                "ignore_token_ids",
                [],
                "list_int",
                help="Token ids excluded from window scoring",
            ),
        ),
    )

    def __init__(
        self,
        *,
        runtime_config: RuntimeConfig | None = None,
        runner: Any | None = None,
    ) -> None:
        super().__init__(runtime_config=runtime_config, runner=runner, enabled=False)
        _section = self.schema.defaults_dict()
        self._window = int(_section["window"])
        self._repeat_sum_threshold = int(_section["repeat_sum_threshold"])
        self._min_tokens = int(_section["min_tokens"])
        self._consecutive_hits_thresh = int(_section["consecutive_hits"])
        self._ignore_token_ids: frozenset[int] = frozenset()
        self._states: dict[str, TokenRepeatState] = {}
        # How many cumulative output ids have already been pushed for each req.
        self._consumed_len: dict[str, int] = {}
        self._alerted: set[str] = set()
        if runtime_config is not None:
            self.refresh_from_config()

    def _invalidate_windows(self) -> None:
        # Keep _consumed_len so check_all splits prior history from new tokens.
        # Clear _alerted too so requests re-evaluate under the new config.
        self._states.clear()
        self._alerted.clear()

    def _rebuild_window(self, req_id: str, token_ids: Iterable[int]) -> None:
        state = TokenRepeatState()
        window = self._window
        ignore = self._ignore_token_ids
        for tid in _ids_already_ints(token_ids):
            push_token_repeat(state, int(tid), window=window, ignore=ignore)
        self._states[req_id] = state

    def _apply_detector_values(self, getter: Callable[[str, Any], Any]) -> None:
        new_window = max(1, int(getter("window", self._window)))
        if new_window != self._window:
            self._invalidate_windows()
        self._window = new_window
        self._repeat_sum_threshold = max(0, int(getter("repeat_sum_threshold", self._repeat_sum_threshold)))
        self._min_tokens = max(0, int(getter("min_tokens", self._min_tokens)))
        self._consecutive_hits_thresh = max(1, int(getter("consecutive_hits", self._consecutive_hits_thresh)))
        try:
            ignore = coerce_list_int(getter("ignore_token_ids", []), "ignore_token_ids")
        except ValueError as exc:
            logger.error("[runtime_guard: token_repeat] invalid ignore_token_ids: %s; keeping previous", exc)
            return
        new_ignore = frozenset(ignore)
        if new_ignore != self._ignore_token_ids:
            self._invalidate_windows()
        self._ignore_token_ids = new_ignore

    def clear_finished(self, req_id: str) -> None:
        self._states.pop(req_id, None)
        self._consumed_len.pop(req_id, None)
        self._alerted.discard(req_id)

    def on_disabled(self) -> None:
        self._invalidate_windows()
        self._consumed_len.clear()

    def check_all(
        self,
        sampled_token_ids: list[list[int]] | None,
        req_ids: list[str] | None = None,
        skip_req_ids: set[str] | None = None,
        output_ends: dict[str, int] | None = None,
    ) -> list[Incident]:
        """Fold new cumulative output ids into per-req windows.

        Prefer ``sampled_token_ids=None`` after
        ``DetectorManager.after_sample_hot_path`` / ``check_after_spec`` have
        already written into the IO buffer. When provided (standalone callers /
        unit tests), tokens are appended here first.

        Always advances via Store ``cumulative_output_since`` + ``_consumed_len``
        so a second call does not re-score ids already folded.
        """
        if not self._precheck():
            return []

        runner = self._runner
        log_leader = runner_tp_rank(runner) == 0
        req_ids = resolve_batch_req_ids(runner, req_ids)
        if not req_ids:
            return []

        io_mgr = RequestIoSnapshotManager.get()
        if sampled_token_ids is not None:
            io_mgr.append_batch(req_ids, sampled_token_ids)

        alerts: list[Incident] = []
        for batch_idx, req_id in enumerate(req_ids):
            if not req_id:
                continue
            consumed = self._consumed_len.get(req_id, 0)
            end = output_ends.get(req_id) if output_ends is not None else None
            if output_ends is not None and (end is None or end <= consumed):
                continue
            skipped = req_id in self._alerted or bool(skip_req_ids and req_id in skip_req_ids)
            needs_rebuild = not skipped and consumed > 0 and req_id not in self._states
            # Rebuild from 0: tail replay miscounts content_tokens_seen under
            # ignore_token_ids changes (re-arming min_tokens) and drops
            # prior-window frequencies for repeat_sum; skipped reqs stay O(new).
            start = 0 if needs_rebuild else consumed
            total, fetched_ids = io_mgr.cumulative_output_since(req_id, start, end)
            if consumed > total:
                # Buffer was reset / replaced; restart from current stream.
                consumed = 0
                needs_rebuild = False
                self._states.pop(req_id, None)
                if not skipped and start != 0:
                    total, fetched_ids = io_mgr.cumulative_output_since(req_id, 0, end)
            # Advance cursor even when skipping/alerted so we never re-push.
            self._consumed_len[req_id] = total

            if skipped:
                continue
            if needs_rebuild:
                history_ids = fetched_ids[:consumed]
                new_ids = fetched_ids[consumed:]
                if new_ids:
                    self._rebuild_window(req_id, history_ids)
                elif self._consecutive_hits_thresh == 1:
                    new_ids = history_ids
                else:
                    self._rebuild_window(req_id, history_ids)
                    continue
            else:
                new_ids = fetched_ids
            if not new_ids:
                continue
            alert = self.check_one(
                req_idx=batch_idx,
                req_id=req_id,
                token_ids=new_ids,
                log_leader=log_leader,
            )
            if alert is not None:
                alert.detail["output_token_count"] = total
                alerts.append(alert)
        return alerts

    def check_one(
        self,
        req_idx: int,
        req_id: str,
        token_ids: Iterable[int],
        *,
        log_leader: bool = False,
    ) -> Incident | None:
        ids_list = _ids_already_ints(token_ids)
        if not ids_list:
            # Empty chunk: no new evidence, must not count as a step —
            # neither increment a live streak nor reset it. check_all
            # already skips empty deltas; this guards direct callers.
            # Placed BEFORE state creation so an empty chunk for a new
            # request leaves no orphan state behind.
            return None
        state = self._states.get(req_id)
        if state is None:
            state = TokenRepeatState()
            self._states[req_id] = state
        window = self._window
        thresh = self._repeat_sum_threshold
        ignore = self._ignore_token_ids
        last_score = 0
        # Fold every new id into the window BEFORE the over-threshold verdict.
        # ``consecutive_hits`` counts consecutive over-threshold STEPS (schema
        # help): a step counts as over threshold when it contributes NEW
        # repeat evidence — any token whose own score is positive while the
        # window ``repeat_sum`` is over the threshold (warmed). One vote per
        # step regardless of chunk length, so a spec-decode burst cannot
        # satisfy ``consecutive_hits > 1`` by itself. Scoring against the
        # token's own score (not the raw sum) prevents a dilution step from
        # inheriting the previous step's residue: a burst followed by unique
        # tokens is still credited, while a purely unique step resets.
        max_score = 0
        step_over = False
        for tid in ids_list:
            last_score = push_token_repeat(state, int(tid), window=window, ignore=ignore)
            max_score = max(max_score, last_score)
            if last_score > 0 and state.content_tokens_seen >= self._min_tokens and state.repeat_sum > thresh:
                step_over = True
        warmed = state.content_tokens_seen >= self._min_tokens
        over = warmed and step_over
        if over:
            state.consecutive_hits += 1
        else:
            state.consecutive_hits = 0
        hit = state.consecutive_hits >= self._consecutive_hits_thresh

        if not hit:
            return None

        self._alerted.add(req_id)
        detail = {
            "repeat_sum": state.repeat_sum,
            "repeat_sum_threshold": thresh,
            "window": window,
            "content_tokens_seen": state.content_tokens_seen,
            "last_score": last_score,
            # ``last_score`` is the LAST token's score and can be 0 when a
            # repeat burst is followed by unique tokens; ``chunk_max_score``
            # is the in-chunk maximum and is the step-level signal.
            "chunk_max_score": max_score,
            "consecutive_hits": state.consecutive_hits,
            "chunk_len": len(ids_list),
            "recent_token_ids": ids_list[-min(32, len(ids_list)) :],
        }
        if log_leader:
            logger.error(
                "[runtime_guard: token_repeat] req=%s repeat_sum=%s threshold=%s "
                "window=%s content_seen=%s consecutive=%s",
                req_id,
                state.repeat_sum,
                thresh,
                window,
                state.content_tokens_seen,
                state.consecutive_hits,
            )
        return Incident(
            incident_type=self.incident_type,
            req_id=req_id,
            req_idx=req_idx,
            is_ill=True,
            ill_type=ILL_TYPE_REPEAT,
            detail=detail,
        )
