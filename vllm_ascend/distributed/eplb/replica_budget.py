# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Calibrate only the pool size. Runtime routing never comes from the cache."""

import hashlib
import json
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np
from vllm import envs
from vllm.logger import logger

from vllm_ascend.distributed.eplb.online import _score_moves
from vllm_ascend.distributed.eplb.placement import _bcast_rank0


def _limit(layers: int, ranks: int) -> int:
    # The calibration probe tries one additional expert per distinct layer.
    # Leave room for a staging buffer and keep a smaller footprint than STAIR
    # with one redundant expert per layer whenever the model has enough layers.
    return max(1, min((layers + ranks - 1) // ranks, layers - 2))


def select_budget(table: np.ndarray, first: np.ndarray, second: np.ndarray, *, graph: bool = False) -> int:
    """Use each real warmup window to predict the other. Never score a copy on its training data."""
    layers, ranks, _ = table.shape
    empty = table.copy()
    empty[:, :, -1] = -1
    capacities = np.arange(1, _limit(layers, ranks) + 1)
    scores = []
    for train, test in ((first, second), (second, first)):
        proposal = _score_moves(empty, train)
        gain, experts, sources = proposal.gain, proposal.experts, proposal.busiest
        work = test[np.arange(layers)[:, None, None], empty[:, :, :-1]].sum(-1).astype(float)
        peak = work.max(axis=1)
        if peak.sum() <= 0:
            return 1
        # Use the actual held-out load of the proposed expert (not the
        # hottest expert in the held-out window). Break ties deterministically.
        order = np.argsort(-gain.ravel(), kind="stable")
        order = order[gain.ravel()[order] > 0]
        fold = []
        for capacity in capacities:
            # In a captured graph all layers in a bucket share a single address.
            free = np.ones((capacity, ranks), dtype=int) if graph else np.full((1, ranks), capacity)
            placed = set()
            predicted = peak.copy()
            for item in order:
                layer, rank = divmod(int(item), ranks)
                slot = layer % capacity if graph else 0
                if not free[slot, rank] or layer in placed:
                    continue
                placed.add(layer)
                free[slot, rank] -= 1
                half = test[layer, experts[layer, rank]] / 2
                after = work[layer].copy()
                after[sources[layer]] -= half
                after[rank] += half
                predicted[layer] = after.max()
            fold.append(predicted.sum() / peak.sum())
        scores.append(fold)
    # Reject growth if it regresses against one slot on either validation window.
    costs = np.asarray(scores)
    worst = costs.max(axis=0)
    worst[(costs > costs[:, :1]).any(axis=0)] = np.inf
    # Minimize memory within 1% of the best worst-window peak-load sum.
    return int(capacities[np.flatnonzero(worst <= 1.01 * worst.min())[0]])


class WarmupBudget:
    """Rank zero owns the cache. Other ranks only consume a validated integer."""

    def __init__(self, key: str, *, graph: bool = False):
        self.key = key
        self.graph = graph
        self.first: np.ndarray | None = None
        self.finished = False

    @classmethod
    def for_model(
        cls,
        config: Any,
        model: Any,
        phase: str,
        scheme: str,
        layers: int,
        logical: int,
        ep: int,
        *,
        graph: bool = False,
        allow_primary_migration: bool = False,
    ):
        pc = config.parallel_config
        scheduler = getattr(config, "scheduler_config", None)
        transfer = getattr(config, "kv_transfer_config", None)
        identity = (
            "online-budget-graph-v1" if graph else "online-budget-v1",
            model.model,
            getattr(model, "revision", None),
            getattr(model, "served_model_name", None),
            str(getattr(model, "dtype", None)),
            scheme,
            layers,
            logical,
            ep,
            getattr(pc, "tensor_parallel_size", None),
            getattr(pc, "data_parallel_size", None),
            phase,
            getattr(transfer, "kv_role", None),
            pc.eplb_config.window_size,
            pc.eplb_config.step_interval,
            getattr(scheduler, "max_num_batched_tokens", None),
            getattr(scheduler, "max_num_seqs", None),
            getattr(model, "max_model_len", None),
        )
        if allow_primary_migration:
            identity += ("primary-migration",)
        return cls(hashlib.sha256(json.dumps(identity, default=str).encode()).hexdigest(), graph=graph)

    @property
    def path(self) -> Path:
        return Path(envs.VLLM_CACHE_ROOT) / "vllm_ascend" / "cross_layer" / (self.key + ".json")

    def restore(self, group: Any, layers: int) -> int:
        limit = _limit(layers, group.size())
        value = 1
        if group.rank() == 0:
            try:
                with self.path.open("rb") as f:
                    raw = f.read(513)
                    if len(raw) > 512:
                        raise ValueError("oversized warmup budget")
                    record = json.loads(raw)
                chosen = record["budget"]
                if record["key"] != self.key or type(chosen) is not int or not 1 <= chosen <= limit:
                    raise ValueError("incompatible replica budget")
                value = chosen
            except FileNotFoundError:
                pass
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.warning("Ignoring invalid cross-layer warmup cache: %s", exc)
        value = _bcast_rank0(value, group)
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError("Invalid collective replica budget")
        return value

    def observe(self, table: np.ndarray, counts: np.ndarray) -> None:
        if self.finished or not counts.any():
            return
        if self.first is None:
            self.first = counts.copy()
            return
        self.finished = True
        first, self.first = self.first, None
        tmp = None
        try:
            budget = select_budget(table, first, counts, graph=self.graph)
            path = self.path
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
                tmp = Path(file.name)
                json.dump({"key": self.key, "budget": budget}, file)
            tmp.replace(path)
            logger.info("Cross-layer warmup selected %d replica slots per rank for the next startup", budget)
        except (OSError, ValueError, TypeError, IndexError, FloatingPointError) as exc:
            logger.warning("Skipping cross-layer warmup cache update: %s", exc)
        finally:
            if tmp is not None:
                with suppress(OSError):
                    tmp.unlink(missing_ok=True)
