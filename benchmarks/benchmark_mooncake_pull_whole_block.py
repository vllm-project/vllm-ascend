# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Compare the CPU address planner for whole-block MLA pulls.

Pass --baseline pointing to pull_worker.py from the baseline checkout.
Only the production planning methods are loaded. No driver or transport is
initialized, so the benchmark also runs with devices already in use.
"""

from __future__ import annotations

import argparse
import ast
import json
import platform
from collections.abc import Callable
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

WORKER = Path("vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py")
UTILS = Path("vllm_ascend/distributed/kv_transfer/utils/utils.py")
METHODS = {
    "_prepare_block_transfer_ranges",
    "_append_block_transfer_addresses",
    "_append_spec_transfer_addresses",
}


class MLAAttentionSpec:
    """Select the whole-block branch without importing vLLM."""


def load_planner(source: Path, utils: Path) -> type:
    """Load the real planning methods plus the array concatenation helpers."""
    namespace = {
        "np": np,
        "MLAAttentionSpec": MLAAttentionSpec,
        "MambaSpec": type("MambaSpec", (), {}),
        "SlidingWindowMLASpec": type("SlidingWindowMLASpec", (), {}),
        "AscendSFAIndexerCacheSpec": type("AscendSFAIndexerCacheSpec", (), {}),
        "is_circular_kv_cache_spec": lambda spec: False,
    }
    utils_tree = ast.parse(utils.read_text(encoding="utf-8"))
    for node in utils_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {
            "concat_uint64_chunks",
            "as_uint64_transfer_array",
        }:
            exec(compile(ast.Module([node], []), str(utils), "exec"), namespace)
    worker_tree = ast.parse(source.read_text(encoding="utf-8"))
    worker = next(
        node for node in worker_tree.body if isinstance(node, ast.ClassDef) and node.name == "MooncakePullRecvingThread"
    )
    worker.bases = []
    worker.body = [node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name in METHODS]
    exec(compile(ast.Module([worker], []), str(source), "exec"), namespace)
    return namespace[worker.name]


def setup(
    planner: type, layers: int, requests: list[tuple[str, list[int], list[int]]], padded: bool
) -> Callable[[], tuple[np.ndarray, ...]]:
    worker = planner()
    # The isolated MLA fixture uses ordinary paged storage, without NHD or circular layers.
    worker._validate_nhd_tp = lambda layer_name, remote_metadata, remote_tp_size: False
    worker._is_circular_layer = lambda layer_index: False
    worker.layer_names = [f"layer.{i}" for i in range(layers)]
    worker.kv_cache_specs = [MLAAttentionSpec()]
    worker.kv_caches_base_addr = [[(1 << 48) + i * (1 << 36)] for i in range(layers)]
    worker.block_strides = [[8192]] * layers
    worker.block_lens = [[8192]] * layers
    peer = SimpleNamespace(kv_caches_base_addr=[[(1 << 50) + i * (1 << 36)] for i in range(layers)])
    remote = SimpleNamespace(
        metadata_by_pcp_rank={0: SimpleNamespace(metadata_by_tp_rank={0: peer})},
        block_strides=[[9216 if padded else 8192]] * layers,
        block_lens=worker.block_lens,
    )
    entries = {(i, i): requests for i in range(layers)}
    concat = worker._append_spec_transfer_addresses.__globals__["concat_uint64_chunks"]

    def plan() -> tuple[np.ndarray, ...]:
        src, dst, lengths = [], [], []
        worker._append_spec_transfer_addresses(0, 0, 0, 1, 1, 1, entries, remote, src, dst, lengths)
        return tuple(concat(chunks) for chunks in (src, dst, lengths))

    return plan


def measure(plan: Callable[[], tuple[np.ndarray, ...]], iterations: int) -> float:
    start = perf_counter_ns()
    for _ in range(iterations):
        plan()
    return (perf_counter_ns() - start) / (iterations * 1000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=WORKER)
    parser.add_argument("--utils", type=Path, default=UTILS)
    parser.add_argument("--pairs", type=int, default=45)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=4)
    args = parser.parse_args()
    baseline = load_planner(args.baseline, args.utils)
    candidate = load_planner(args.candidate, args.utils)
    rng = np.random.default_rng(20261218)
    results = []
    for layers, batch, blocks in ((1, 1, 8), (1, 16, 32), (36, 1, 8), (36, 4, 8), (36, 16, 32), (60, 32, 64)):
        requests = []
        for i in range(batch):
            ids = np.cumsum(rng.choice([1, 3], blocks, p=[0.8, 0.2])) + i * 512
            requests.append((f"request.{i}", ids.tolist(), (ids + 50000).tolist()))
        for padded in (False, True):
            plans = [setup(planner, layers, requests, padded) for planner in (baseline, candidate)]
            expected, actual = (plan() for plan in plans)
            for expected_column, actual_column in zip(expected, actual):
                np.testing.assert_array_equal(actual_column, expected_column, strict=True)
            for _ in range(5):
                for plan in plans:
                    plan()
            for repeat in range(args.rounds):
                samples: tuple[list[float], list[float]] = ([], [])
                for pair in range(args.pairs):
                    first = (pair + repeat) % 2
                    for index in (first, 1 - first):
                        samples[index].append(measure(plans[index], args.iterations))
                results.append(
                    {
                        "layers": layers,
                        "requests": batch,
                        "blocks_per_request": blocks,
                        "padded": padded,
                        "descriptors": int(expected[0].size),
                        "round": repeat + 1,
                        "baseline_us": samples[0],
                        "candidate_us": samples[1],
                    }
                )
    print(json.dumps({"platform": platform.platform(), "numpy": np.__version__, "results": results}, indent=2))


if __name__ == "__main__":
    main()
