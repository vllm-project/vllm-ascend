"""Host LRC history and eviction ordering for single-worker expert paging."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LRCLayerState:
    # One sparse (expert_id, route_count) snapshot per observed token row.
    recent_queue: deque[tuple[tuple[int, int], ...]] = field(default_factory=deque)
    freq: list[int] = field(default_factory=list)
    # Vectorize EMA decay; the remaining fields use sparse scalar updates.
    ema: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    router_score: list[float] = field(default_factory=list)
    last_used: list[int] = field(default_factory=list)
    step: int = 0


class LRCExpertCachePolicy:
    """Keep routing history only; expert transfers remain owned by the binding."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        cache_size: int,
        topk: int,
        recent_window: int = 32,
        ema_beta: float = 0.9,
        recent_weight: float = 1.0,
        ema_weight: float = 0.5,
        router_weight: float = 0.3,
        age_weight: float = 0.01,
    ) -> None:
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if cache_size < 1:
            raise ValueError("cache_size must be >= 1")
        if topk < 1:
            raise ValueError("topk must be >= 1")
        if recent_window < 1:
            raise ValueError("recent_window must be >= 1")
        if not 0.0 <= ema_beta < 1.0:
            raise ValueError("ema_beta must be in [0, 1)")

        self.num_experts = num_experts
        self.cache_size = cache_size
        self.topk = topk
        self.recent_window = recent_window
        self.ema_beta = ema_beta
        self._one_minus_beta = 1.0 - ema_beta
        self.recent_weight = recent_weight
        self.ema_weight = ema_weight
        self.router_weight = router_weight
        self.age_weight = age_weight
        self.layer_states = [self._new_state() for _ in range(num_layers)]

    @property
    def requires_router_scores(self) -> bool:
        return bool(self.router_weight)

    def _new_state(self) -> LRCLayerState:
        return LRCLayerState(
            recent_queue=deque(),
            freq=[0 for _ in range(self.num_experts)],
            ema=np.zeros(self.num_experts, dtype=np.float32),
            router_score=[0.0 for _ in range(self.num_experts)],
            last_used=[-1 for _ in range(self.num_experts)],
        )

    def observe(
        self,
        layer_idx: int,
        topk_ids: Sequence[Sequence[int]],
        router_scores: Sequence[Sequence[float]] | None = None,
    ) -> set[int]:
        """Update per-layer routing statistics and return unique routed ids."""
        state = self.layer_states[layer_idx]
        if router_scores is not None and (
            len(router_scores) != len(topk_ids)
            or any(len(scores) != len(ids) for ids, scores in zip(topk_ids, router_scores))
        ):
            raise ValueError("router scores must have the same shape as topk IDs")
        score_rows = router_scores if router_scores is not None else []
        unique: set[int] = set()

        for row_index, row in enumerate(topk_ids):
            raw_experts = tuple(int(eid) for eid in row)

            # Retain original positions so invalid IDs cannot shift scores.
            valid_routes = [(position, eid) for position, eid in enumerate(raw_experts) if 0 <= eid < self.num_experts]

            experts = tuple(eid for _, eid in valid_routes)
            unique.update(experts)
            state.step += 1

            # Vectorized EMA: decay the whole array once at C level, then add
            # (1-beta) to the few hit experts. This is equivalent to the prior
            # per-expert loop because numpy indexed += does not accumulate
            # duplicate indices, matching the original set()-based hit semantics.
            state.ema *= self.ema_beta
            state.ema[np.array(experts, dtype=np.intp)] += self._one_minus_beta

            counts: dict[int, int] = {}
            for eid in experts:
                counts[eid] = counts.get(eid, 0) + 1
                state.freq[eid] += 1
                state.last_used[eid] = state.step
            state.recent_queue.append(tuple(counts.items()))

            if router_scores is not None:
                score_row = tuple(score_rows[row_index])

                # Index scores by the original route position.
                for position, eid in valid_routes:
                    state.router_score[eid] = float(score_row[position])

            while len(state.recent_queue) > self.recent_window:
                old_counts = state.recent_queue.popleft()
                for old_eid, old_count in old_counts:
                    state.freq[old_eid] -= old_count

        return unique

    def choose_victims(
        self,
        layer_idx: int,
        slot_owner: dict[int, int],
        protected: set[int],
        count: int,
    ) -> list[int]:
        """Return up to ``count`` resident experts ordered coldest first.

        Compute scores in bulk, breaking ties by last-used step and expert ID.
        """
        if count < 0:
            raise ValueError("victim count must be >= 0")
        if count == 0:
            return []

        candidates = [eid for eid in slot_owner.values() if eid not in protected]
        if not candidates:
            return []

        state = self.layer_states[layer_idx]
        last_used = np.asarray(state.last_used, dtype=np.int64)
        age = np.where(last_used < 0, 0, state.step - last_used)
        scores = (
            np.asarray(state.freq, dtype=np.float64) * self.recent_weight
            + state.ema.astype(np.float64) * self.ema_weight
            + np.asarray(state.router_score, dtype=np.float64) * self.router_weight
            - age.astype(np.float64) * self.age_weight
        )

        candidate_ids = np.asarray(candidates, dtype=np.intp)
        candidate_scores = scores[candidate_ids]
        if not np.all(np.isfinite(candidate_scores)):
            # Preserve Python's existing ordering for non-finite scores.
            candidates.sort(key=lambda eid: self._victim_key(layer_idx, eid))
            return candidates[:count]
        if count == 1:
            tied = candidate_ids[candidate_scores == candidate_scores.min()]
            tied = tied[last_used[tied] == last_used[tied].min()]
            return [int(tied.min())]

        order = np.lexsort((candidate_ids, last_used[candidate_ids], candidate_scores))
        return candidate_ids[order[:count]].tolist()

    def hotness(self, layer_idx: int, expert_id: int) -> float:
        state = self.layer_states[layer_idx]
        age = 0 if state.last_used[expert_id] < 0 else state.step - state.last_used[expert_id]
        return float(
            self.recent_weight * state.freq[expert_id]
            + self.ema_weight * float(state.ema[expert_id])
            + self.router_weight * state.router_score[expert_id]
            - self.age_weight * age
        )

    def layer_step(self, layer_idx: int) -> int:
        return self.layer_states[layer_idx].step

    def _victim_key(self, layer_idx: int, expert_id: int) -> tuple[float, int, int]:
        state = self.layer_states[layer_idx]
        return (self.hotness(layer_idx, expert_id), state.last_used[expert_id], expert_id)
