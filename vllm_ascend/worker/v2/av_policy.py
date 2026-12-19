# SPDX-License-Identifier: Apache-2.0
"""Host-side pricing for variable-length DSpark decode graphs."""

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from statistics import median
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import BatchReqState
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdaptiveVerificationManager

    from vllm_ascend.ascend_config import AdaptiveVerificationConfig


@dataclass
class Prices:
    forward: np.ndarray  # indexed by captured graph
    extra: np.ndarray  # sampling + draft, indexed by admitted draft count


@dataclass
class Window:
    # (padded graph, real logits, target ms, sampler ms, draft/postprocess ms)
    rows: deque[tuple[int, int, float, float, float]] = field(default_factory=lambda: deque(maxlen=64))
    prices: Prices | None = None
    last_step: int = 0
    updates: int = 0

    def fit(self, graphs: np.ndarray, prior: np.ndarray, n: int, width: int) -> Prices | None:
        forward: dict[int, list[float]] = defaultdict(list)
        sampler: dict[int, list[float]] = defaultdict(list)
        for g, q, f, s, _ in self.rows:
            forward[g].append(f)
            sampler[q].append(s)
        # Zero drafts use the ordinary sampler. Do not interpolate across that boundary.
        points = sorted((q, median(v)) for q, v in sampler.items() if q > n and len(v) >= 5)
        if not points:
            return None
        xs, ys = zip(*points)
        sample = np.interp(np.arange(n, n * (width + 1) + 1), xs, ys)
        if len(sampler[n]) >= 5:
            sample[0] = median(sampler[n])

        # Use the median relative drift for unobserved graphs. Bound the correction
        # so that a transient stall cannot permanently price a graph out of use.
        drift = {g: median(v) / prior[g] for g, v in forward.items() if len(v) >= 5}
        fallback = median(drift.values()) if drift else 1.0
        factors = np.clip([drift.get(g, fallback) for g in graphs], 0.5, 1.5)
        target = np.maximum.accumulate(prior[graphs] * factors)
        return Prices(target, sample + median(row[-1] for row in self.rows))


@dataclass
class Budget:
    n: int
    expected: np.ndarray
    prices: Prices
    k: int
    calibrated: bool
    online_k: int | None = None

    def local_choice(self, graphs: np.ndarray) -> int:
        count = self.expected.size
        indices = graphs.searchsorted(self.n + np.arange(count))
        costs = self.prices.forward[indices] + self.prices.extra[:count]
        return int(np.argmax(self.expected / costs))


def joint_choice(plan: Budget | None, graphs: np.ndarray, rank: int, size: int, reduce: Callable) -> int | None:
    """Vote before exchanging curves. Dummy and mixed steps also enter the fixed-size vote."""
    header: NDArray[np.int32] = np.zeros((size, 3), dtype=np.int32)
    if plan is not None:
        header[rank] = (len(graphs), plan.calibrated, plan.n + plan.k)
    reduce(torch.from_numpy(header))
    if plan is None or not np.all(header[:, :2] == header[rank, :2]):
        return None
    low, high = header[:, 2].min(), header[:, 2].max()
    if low == high:
        return None

    # The upstream DP refill admits as many drafts as fit in the selected graph.
    # Price those real rows, including ranks capped by their scheduled drafts.
    k = np.clip(graphs - plan.n, 0, len(plan.expected) - 1)
    payload: NDArray[np.float64] = np.zeros((size, 3, len(graphs)), dtype=np.float64)
    payload[rank, 0] = graphs
    payload[rank, 1] = np.where(graphs >= plan.n, plan.expected[k], 0)
    payload[rank, 2] = plan.prices.forward + plan.prices.extra[k]
    reduce(torch.from_numpy(payload))
    if not np.isfinite(payload).all() or not np.all(payload[:, 0] == graphs) or np.any(payload[:, 2] <= 0):
        return None
    start = int(graphs.searchsorted(low))
    stop = int(graphs.searchsorted(high))
    valid = np.all(payload[:, 1] > 0, axis=0)
    scores = np.where(valid, payload[:, 1].sum(axis=0) / payload[:, 2].max(axis=0), 0)
    best = start + int(scores[start : stop + 1].argmax())
    if scores[best] <= scores[stop]:
        return None
    return int(graphs[best])


class DecodePolicy:
    """Per-runner history. All indices and scores stay on the host."""

    def __init__(self, config: "AdaptiveVerificationConfig", graphs: list[int], event_factory: Callable):
        self.config = config
        self.graphs = np.asarray(graphs)
        self.windows: dict[tuple[int, int], Window] = {}
        self.step = 0
        self.key: tuple[int, int] | None = None
        self.event_factory = event_factory
        self.active: tuple[Any, ...] | None = None
        self.pending: deque[tuple[tuple[int, int], int, int, tuple[Any, ...]]] = deque()
        self.pool: list[tuple[Any, ...]] = []

    def _drain(self, prior: np.ndarray, width: int) -> None:
        while self.pending and self.pending[0][-1][-1].query():
            key, g, q, events = self.pending.popleft()
            self.pool.append(events)
            f, s, d = (a.elapsed_time(b) for a, b in zip(events, events[1:]))
            if not all(0 < t < float("inf") for t in (f, s, d)):
                continue
            window = self.windows.setdefault(key, Window())
            if self.step - window.last_step > 512:
                window = self.windows[key] = Window()
            window.last_step = self.step
            window.rows.append((g, q, f, s, d))
            window.updates += 1
            if window.updates % 8 == 0:
                window.prices = window.fit(self.graphs, prior, key[0], width)

    def plan(self, manager: "AdaptiveVerificationManager", batch: "BatchReqState | None") -> Budget | None:
        self.step += 1
        self.key = None
        self.active = None
        assert manager.cost_tables is not None
        draft, verify = manager.cost_tables
        width = manager.num_speculative_steps
        self._drain(verify, width)
        if batch is None or batch.has_prefill or batch.num_draft_tokens_np is None:
            return None
        drafts = batch.num_draft_tokens_np
        n = len(drafts)
        limit = min(int(drafts.sum()), manager._max_total_logits - n)
        if limit <= 0 or n + limit > self.graphs[-1] or np.any(batch.num_scheduled_tokens - drafts != 1):
            return None
        slots = batch.idx_mapping_np
        confidence = manager._stale_confidences[manager._stale_idx].np[slots]
        if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
            return None
        valid = np.arange(width) < drafts[:, None]
        scores = np.sort(np.cumprod(confidence, axis=1, dtype=np.float64)[valid])[::-1]
        expected = n + np.concatenate(([0.0], np.cumsum(scores[:limit])))
        self.key = (n, max(11, int(manager.req_states.num_computed_tokens_np[slots].mean()).bit_length()))
        window = self.windows.get(self.key)
        prices = window.prices if window and self.step - window.last_step <= 512 else None
        calibrated = prices is not None and self.config.cost_mode == "online"
        static = Prices(verify[self.graphs], np.full(limit + 1, draft[n]))
        plan = Budget(n, expected, prices or static, batch.num_tokens - n, calibrated)
        if prices is not None:
            plan.online_k = plan.local_choice(self.graphs)
            if calibrated:
                plan.k = plan.online_k
            else:
                plan.prices = static
        return plan

    def start(self, graph: int, q: int) -> None:
        if self.key is None or self.config.cost_mode == "static" or len(self.pending) >= 8 or graph not in self.graphs:
            return
        events = self.pool.pop() if self.pool else tuple(self.event_factory() for _ in range(4))
        self.active = events
        self._shape = (self.key, graph, q)
        events[0].record()

    def finish(self) -> None:
        if self.active is not None:
            self.active[-1].record()
            self.pending.append((*self._shape, self.active))
            self.active = None
