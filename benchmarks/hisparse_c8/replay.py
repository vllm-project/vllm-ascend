# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay a fixed-batch C8 MTP2 decode trace on CPU with NumPy.

Run python replay.py TRACE_ROOT --output RESULTS [--capacity GROUPS].
Each d0t0, d0t1, d1t0 or d1t1 directory holds one independent rank.
The measured trace stages every unique cold group. Replay estimates payload
bytes only, assuming synchronous fills and no KV sharing between requests.
The default budget is 32 groups per remaining management block per layer
after reserving 9 blocks for staging and 5 for metadata and workspace.
Use --capacity 637, 588 or 546 for equal total slots at 96, 104 or 112
concurrent requests respectively (two DP replicas, 12 layers).
"""

import argparse
import csv
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

TOPK = 512
ROWS = 3
WIDTH = TOPK + ROWS
TOKENS_PER_GROUP = 4
GROUPS_PER_PAGE = 32
GROUP_BYTES = 2080  # 1024 K + 1024 V + 32 K scales
POLICIES = ("measured", "lru", "rplru", "global")


class LocalCache:
    """One request and attention layer, oldest group first.

    Adapted from wangbiao0814/vllm-ascend PR #26443, revision 120a6aa0a872,
    benchmarks/compare_hisparse_pr.py::reference. Hits retain queue order.
    """

    def __init__(self, probation: int | None):
        self.probation = probation
        self.queue: list[int] = []
        self.ages: dict[int, int] = {}

    def update(self, want: dict, capacity: int) -> int:
        hits = [g for g in self.queue if g in want]
        refill = [g for g in want if g not in self.ages]
        remaining = [g for g in self.queue if g not in want]
        remaining = remaining[max(0, len(self.queue) + len(refill) - capacity) :]
        if self.probation is None:
            self.queue = remaining + refill + hits
            self.ages = dict.fromkeys(self.queue, 0)
        else:
            # Untouched entries age even on steps without a cold selection.
            self.ages = {g: min(self.ages[g] + 1, self.probation) for g in remaining}
            older = [g for g in remaining if self.ages[g] >= self.probation]
            younger = [g for g in remaining if self.ages[g] < self.probation]
            self.queue = older + refill + younger + hits
            self.ages.update(dict.fromkeys(refill, self.probation))
            self.ages.update(dict.fromkeys(hits, 0))
        return len(hits)


class RankCache:
    """Equal total payload slots for each policy, private to one rank."""

    def __init__(self, batch: int, layers: int, width: int, capacity: int, probation: int):
        self.width = width
        self.capacity = capacity
        self.local = [[(LocalCache(None), LocalCache(probation)) for _ in range(batch)] for _ in range(layers)]
        self.pool: OrderedDict[int, None] = OrderedDict()
        self.pool_capacity = batch * layers * capacity

    def update(self, layer: int, rows: list[dict]) -> np.ndarray:
        """Return [policy, (unique groups, hits, overflow request rows)]."""
        counts = np.zeros((len(POLICIES), 3), dtype=np.int64)
        demand = sum(map(len, rows))
        counts[:, 0] = demand
        for want, (lru, rplru) in zip(rows, self.local[layer]):
            # Charge a full fallback refill and retain prior state on overflow.
            if len(want) > self.capacity:
                counts[1:3, 2] += 1
            else:
                counts[1, 1] += lru.update(want, self.capacity)
                counts[2, 1] += rplru.update(want, self.capacity)

        # Ascend #25353, ckeyever/vllm 5308b5273dd4,
        # vllm/v1/hisparse/global_lru.py::plan_global_hot. One plan per
        # layer, no pending reads. Deferring eviction protects all current
        # hits. First selection determines recency within the plan.
        if demand > self.pool_capacity:
            counts[3, 2] = sum(bool(row) for row in rows)
            return counts
        hits = 0
        for request, want in enumerate(rows):
            base = (layer * len(rows) + request) * self.width
            for group in want:
                key = base + group
                if key in self.pool:
                    hits += 1
                    self.pool.move_to_end(key)
                else:
                    self.pool[key] = None
        while len(self.pool) > self.pool_capacity:
            self.pool.popitem(last=False)
        counts[3, 1] = hits
        return counts


def request_order(path: Path, meta: dict) -> np.ndarray:
    """Validate the three query rows and sort requests by stable ID."""
    shape = (meta["steps"], meta["batch"], ROWS)
    ids = np.fromfile(path / "ids.bin", dtype="<i4").reshape(shape)
    positions = np.fromfile(path / "positions.bin", dtype="<i4").reshape(shape)
    order = ids[:, :, 0].argsort(axis=1)
    stable = np.take_along_axis(ids[:, :, 0], order, axis=1)
    if (
        (ids < 0).any()
        or (ids != ids[:, :, :1]).any()
        or (stable != stable[0]).any()
        or (np.diff(stable[0]) == 0).any()
    ):
        raise ValueError(f"{path}: expected a fixed set of distinct request IDs and three rows per ID")
    advance = np.diff(np.take_along_axis(positions[:, :, 0], order, axis=1), axis=0)
    if (
        positions.min() < 0
        or positions.max() >= meta["max_model_len"]
        or (np.diff(positions, axis=2) != 1).any()
        or ((advance < 1) | (advance > ROWS)).any()
    ):
        raise ValueError(f"{path}: invalid MTP2 positions")
    return order


def cold_groups(topk: np.ndarray, order: np.ndarray, start: int, width: int, limit: int) -> list[dict]:
    """Union across MTP rows per request, retaining first selection order."""
    groups = topk[order]
    # The final three columns are token positions. Only the prefix is grouped.
    groups[..., TOPK:] //= TOKENS_PER_GROUP
    groups = groups.reshape(len(order), -1)
    if groups.max() >= limit or (groups.max(axis=1) < 0).any():
        raise ValueError("empty selection or group outside model context")
    mask = (groups >= start) & (groups < start + width)
    values = (groups[mask] - start).tolist()
    rows = []
    offset = 0
    for count in mask.sum(axis=1).tolist():
        rows.append(dict.fromkeys(values[offset : offset + count]))
        offset += count
    return rows


def replay_rank(path: Path, meta: dict, capacity: int, probation: int) -> np.ndarray:
    steps, batch, layers = meta["steps"], meta["batch"], len(meta["layers"])
    start, width = meta["cold_start"] * GROUPS_PER_PAGE, meta["cold_pages"] * GROUPS_PER_PAGE
    limit = (meta["max_model_len"] + TOKENS_PER_GROUP - 1) // TOKENS_PER_GROUP
    if start < 0 or width <= 0 or start + width > limit or not 0 <= capacity <= width:
        raise ValueError(f"{path}: invalid cold interval or cache capacity")
    if batch <= 0 or layers == 0 or len(set(meta["layers"])) != layers:
        raise ValueError(f"{path}: invalid batch or layer list")
    if meta["query_rows"] != batch * ROWS or meta["topk_width"] != WIDTH:
        raise ValueError(f"{path}: expected three MTP2 rows per request and a width of {WIDTH}")
    order = request_order(path, meta)
    measured = np.load(path / "groups.npy", allow_pickle=False)
    if measured.shape != (steps, layers) or measured.dtype.kind not in "iu" or (measured < 0).any():
        raise ValueError(f"{path}: invalid per-layer refill counters")
    if int(measured.sum()) * GROUP_BYTES != meta["h2d_bytes"]:
        raise ValueError(f"{path}: total H2D bytes disagree with counters")
    topk = np.memmap(path / "topk.bin", mode="r", dtype="<i4").reshape(steps, layers, batch, ROWS, WIDTH)
    cache = RankCache(batch, layers, width, capacity, probation)
    counts = np.empty((steps, layers, len(POLICIES), 3), dtype=np.int64)
    for step in range(steps):
        for layer in range(layers):
            rows = cold_groups(topk[step, layer], order[step], start, width, limit)
            if sum(map(len, rows)) != measured[step, layer]:
                raise ValueError(f"{path}: unique groups disagree with measured refills at step {step}, layer {layer}")
            counts[step, layer] = cache.update(layer, rows)
    return counts


def write_csv(path: Path, windows: dict, layers: list, capacity: int, probation: int, summary: bool) -> None:
    """Follow #25353 DecodeTopKMetrics: sum raw counters before computing ratios."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "window",
                "policy",
                "layer",
                "capacity",
                "probation",
                "rank_steps",
                "refs",
                "hits",
                "misses",
                "overflow",
                "hit_rate",
                "h2d_bytes",
                "mb_per_rank_step",
            )
        )
        for window, (steps, totals) in windows.items():
            if not steps:
                continue
            if summary:
                totals = totals.sum(axis=0, keepdims=True)
            for layer, counts in zip(["all"] if summary else layers, totals):
                for policy, (refs, hits, overflow) in zip(POLICIES, counts):
                    misses = refs - hits
                    size = misses * GROUP_BYTES
                    writer.writerow(
                        (
                            window,
                            policy,
                            layer,
                            capacity,
                            probation,
                            steps,
                            refs,
                            hits,
                            misses,
                            overflow,
                            hits / refs if refs else "",
                            size,
                            size / steps / 1e6,
                        )
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capacity", type=int, help="net persistent groups per request and layer")
    parser.add_argument("--probation", type=int, default=4, help="RPLRU probation steps")
    parser.add_argument("--warmup", type=int, default=32, help="initial steps per rank, retaining state for steady")
    args = parser.parse_args()
    paths = sorted(path for path in args.root.glob("d[01]t[01]") if path.is_dir())
    if not paths or not 0 <= args.probation <= 32767:
        parser.error("expected rank directories and probation in [0, 32767]")
    metadata = [json.loads((path / "meta.json").read_bytes()) for path in paths]
    first = metadata[0]
    capacity = args.capacity
    if capacity is None:
        # Six kernel pages per management block. Divide freed blocks across
        # the 12 layers before assigning persistent slots to each request.
        capacity = (first["cold_pages"] // 6 - 14) * GROUPS_PER_PAGE
    windows: dict[str, tuple[int, np.ndarray]] = {}
    for path, meta in zip(paths, metadata):
        common = ("layers", "batch", "cold_start", "cold_pages", "max_model_len", "prompt_sha256")
        if any(meta.get(key) != first.get(key) for key in common):
            raise ValueError(f"{path}: incompatible rank metadata")
        if not 0 <= args.warmup < meta["steps"]:
            parser.error(f"{path}: warmup must be nonnegative and shorter than the trace")
        counts = replay_rank(path, meta, capacity, args.probation)
        for name, part in (("full", counts), ("warmup", counts[: args.warmup]), ("steady", counts[args.warmup :])):
            total = part.sum(axis=0)
            rank_steps, previous = windows.get(name, (0, np.zeros_like(total)))
            windows[name] = rank_steps + len(part), previous + total
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("summary", "layers"):
        write_csv(args.output / f"{name}.csv", windows, first["layers"], capacity, args.probation, name == "summary")


if __name__ == "__main__":
    main()
