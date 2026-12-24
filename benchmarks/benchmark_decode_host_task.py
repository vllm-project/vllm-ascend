#!/usr/bin/env python3
"""Steady-state callback histogram benchmark for the decode HostTask (op-level).

Captures a FULL-like graph (joined generic torch.Stream) once per plan shape and
replays it N times with warmup; reads the C++ log2 histograms via
decode_host_task.stats() and prints per-phase mean/upper-bound/segments/bytes.
Does not compare bytes (the e2e test does); this is the timing harness for
optimization before/after.

Shapes (rows=1 unless noted; A2 HMA geometry row_bytes 656, hot_block 128,
hot_stride 335,872, attention_block_stride 512, top_k 2048):

* ``steady``: 1 row, 35 pairs, 14 segments (7x2 + 7x3 slots in 14 distinct
  128-slot blocks, random sources over the host pool). Per-callback bytes:
  D2H 16,388 B, H2D 22,960 B. Matches the steady 2200-token C5 hybrid callbacks
  (34-36 pairs, 13-16 segments/callback, ~23 KB H2D/callback).
* ``dense`` (alias ``fresh``): 1 row, 130 pairs in 2 segments (128 + 2: slots
  0..129 cross the block 0/1 padded gap), random sources. D2H 16,388 B,
  H2D 85,280 B. Matches the fresh 31-step profile shape.
* ``batch1`` / ``batch1_64`` / ``batch4``: the previous scattered-plan kinds
  (24 / 64 / 4x32 pairs in random slots), kept for continuity; ``scatter1`` is
  the rows=1, 128-pair scatter control.
* ``empty``: zero-counts plan (signal-only callback path).

Host and plan rotation:

* ``--host mapped`` (default) allocates the host pool with
  ``allocate_mapped_host`` (pinned + AIV-mapped, like production) and sizes it
  with ``--host-rows`` (default 1,048,576 rows). ``--host pageable`` keeps a
  plain pageable tensor for continuity with the old numbers.
* ``--plan-ring N`` (default 512, ``1`` disables rotation) pre-generates N
  distinct plans with random source rows over the whole host pool and cycles
  them per replay. The plan is copied into the device plan tensors before each
  replay on the same stream as the replay, so sources are cold like the model's
  per-step in-place plan instead of being L1/L2-warm from replaying one fixed
  plan 2000 times. The copy is outside the measured callback window. With
  ``--plan-ring 1`` all replays share one hot plan and the wall time excludes
  the rotation copy (stated in the JSON as ``plan_ring``).

Device safety:

* ``--device`` is the *logical* NPU index inside this process. Resolution:
  ``ASCEND_RT_VISIBLE_DEVICES`` set -> default logical 0 (first visible physical
  id); env unset -> default physical 4. Passing ``--device 4`` while the env is
  set to a single id is out of range and is rejected, so env remap and physical
  literals are never combined. Physical device 0 or 1 is refused unless
  ``--allow-device-0-1`` is given (dedicated CI only); the resolved logical and
  physical ids are logged and written to the JSON.

Stats semantics (no claim is valid without these):

* ``mean_us`` comes from the C++ sum counters divided by callbacks (exact).
* p50/p99 values are log2 histogram bucket **upper bounds** (``2**bucket`` ns;
  the true quantile lies in ``(2**(bucket-1), 2**bucket]``) and are keyed
  ``*_upper_bound``. ``hist_segments`` records ``1 + segment_count``, so the
  segment bounds are bounds on ``1 + segments``.
* ``global_max_us`` comes from the cumulative ``total_max_ns`` counters (a
  running max since process start, not a window max). The per-case window max
  is only available as the highest non-empty bucket bound
  (``window_max_upper_bound_us``).
* Shape and counter assertions run after every case and abort the benchmark on
  mismatch: callbacks == replays, empty callbacks, pairs, segments, D2H/H2D
  bytes, handshake signals, batch fallbacks, sync sum, guard skips and errors.
"""

import argparse
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import override_forward_context

from vllm_ascend.hisparse import decode_host_task
from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.host_pool import allocate_mapped_host

ROW_BYTES = 656
BLOCK = 128
HOT_STRIDE = 4 * BLOCK * ROW_BYTES  # 335,872
ATTENTION_STRIDE = 512
TOPK = 2048
MAX_ROWS = 4
BLOCKS = 64
HOT_ROWS = BLOCKS * BLOCK
SENTINEL = 0x5A
# Mirrors kStagingBytesPerSlot in decode_host_task.cpp: one segment is split at
# 399 rows, which no kind below reaches, but the segment reference counts it.
STAGING_PIECE_SLOTS = (256 * 1024) // ROW_BYTES

DEFAULT_HOST_ROWS = 1 << 20
DEFAULT_PLAN_RING = 512
DEFAULT_REPLAYS = 2000
DEFAULT_WARMUP = 50
DEFAULT_KINDS = "steady,dense,batch4,empty"
REPLAY_SYNC_CHUNK = 50
BUCKET_SEMANTICS = (
    "p50/p99/segment bounds are log2 histogram bucket upper bounds (2**bucket; true value in "
    "(2**(bucket-1), 2**bucket]); hist_segments records 1+segment_count"
)


def d2h_bytes_per_callback(rows):
    """Bytes mirrored by the captured D2H plan tasks for one callback."""
    return rows * 4 + 2 * rows * TOPK * 4


def slot_offset(slot):
    return (slot // BLOCK) * HOT_STRIDE + (slot % BLOCK) * ROW_BYTES


def count_segments(destinations):
    """Independent reference count of the segments the callback walk emits."""
    slots = sorted({int(slot) for slot in np.asarray(destinations).reshape(-1)})
    segments = 0
    index = 0
    total = len(slots)
    while index < total:
        segments += 1
        previous = slots[index]
        slots_in_segment = 1
        index += 1
        while index < total:
            next_slot = slots[index]
            if next_slot != previous + 1:
                break
            if slot_offset(next_slot) != slot_offset(previous) + ROW_BYTES:
                break
            if slots_in_segment >= STAGING_PIECE_SLOTS:
                break
            previous = next_slot
            slots_in_segment += 1
            index += 1
    return segments


def _plan_from_rows(source_rows, destination_rows, counts, kind):
    rows = len(counts)
    source = np.zeros((rows, TOPK), dtype=np.int32)
    destination = np.zeros((rows, TOPK), dtype=np.int32)
    for row, count in enumerate(counts):
        source[row, :count] = source_rows[row][:count]
        destination[row, :count] = destination_rows[row][:count]
    pairs = int(sum(counts))
    # Only columns below count are live; the zero-filled tail is stale plan
    # memory and must never be counted as destination slot 0.
    live_destinations = np.concatenate(
        [np.asarray(destination_rows[row])[:count] for row, count in enumerate(counts)]
    ) if counts else np.zeros(0, dtype=np.int32)
    segments = count_segments(live_destinations)
    plan = {
        "kind": kind,
        "rows": rows,
        "counts": [int(count) for count in counts],
        "pairs": pairs,
        "segments": segments,
        "d2h_bytes": d2h_bytes_per_callback(rows),
        "h2d_bytes": pairs * ROW_BYTES,
        "source_np": source,
        "destination_np": destination,
        "counts_np": np.asarray(counts, dtype=np.int32),
    }
    plan["source_torch"] = torch.from_numpy(source)
    plan["destination_torch"] = torch.from_numpy(destination)
    plan["counts_torch"] = torch.from_numpy(plan["counts_np"])
    return plan


def _random_sources(rng, rows, count, host_rows):
    return rng.integers(0, host_rows, size=(rows, count), dtype=np.int32)


def make_plan(kind, seed, host_rows):
    """Build one plan for ``kind``; all source rows are in [0, host_rows)."""
    rng = np.random.default_rng(seed)
    if kind == "empty":
        return _plan_from_rows(
            [np.zeros(TOPK, dtype=np.int32)], [np.zeros(TOPK, dtype=np.int32)], [0], kind
        )
    if kind in ("dense", "fresh"):
        count = 130
        destination = np.arange(count, dtype=np.int32)
        # Random sources over the host pool: the coalesced pack cannot merge
        # adjacent sources, matching the model's 240 ns/row pack behaviour.
        source = _random_sources(rng, 1, count, host_rows)[0]
        plan = _plan_from_rows([source], [destination], [count], kind)
        assert plan["pairs"] == 130 and plan["segments"] == 2, plan
        assert plan["h2d_bytes"] == 85_280 and plan["d2h_bytes"] == 16_388, plan
        return plan
    if kind == "steady":
        count = 35
        block_ids = rng.permutation(BLOCKS)[:14]
        sizes = np.array([2] * 7 + [3] * 7, dtype=np.int32)
        rng.shuffle(sizes)
        destinations = []
        for block, size in zip(block_ids, sizes):
            offset = int(rng.integers(0, BLOCK - int(size) + 1))
            start = int(block) * BLOCK + offset
            destinations.append(np.arange(start, start + int(size), dtype=np.int32))
        destination = np.concatenate(destinations)
        source = _random_sources(rng, 1, count, host_rows)[0]
        plan = _plan_from_rows([source], [destination], [count], kind)
        assert plan["pairs"] == 35 and plan["segments"] == 14, plan
        assert plan["h2d_bytes"] == 22_960 and plan["d2h_bytes"] == 16_388, plan
        return plan
    if kind in ("batch1", "batch1_64", "scatter1"):
        count = {"batch1": 24, "batch1_64": 64, "scatter1": 128}[kind]
        destination = np.sort(rng.choice(HOT_ROWS, size=count, replace=False)).astype(np.int32)
        source = _random_sources(rng, 1, count, host_rows)[0]
        return _plan_from_rows([source], [destination], [count], kind)
    if kind == "batch4":
        rows, per_row = 4, 32
        count = rows * per_row
        destinations = rng.choice(HOT_ROWS, size=count, replace=False).astype(np.int32).reshape(rows, per_row)
        sources = _random_sources(rng, rows, per_row, host_rows)
        return _plan_from_rows(sources, destinations, [per_row] * rows, kind)
    raise SystemExit(f"unknown kind {kind!r}; choose from steady,dense,fresh,batch1,batch1_64,batch4,scatter1,empty")


def resolve_device(requested, allow_device_0_1):
    """Resolve the logical index and its physical id; refuse physical 0/1.

    ``--device`` is always the process-local (logical) index. If the env remap
    is set, logical 0 is the first visible physical device and a request outside
    the visible list is rejected, so ``ASCEND_RT_VISIBLE_DEVICES=4 --device 4``
    cannot silently run a physical-4 literal on top of a remap.
    """
    visible_env = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible_env is not None and visible_env.strip():
        try:
            visible = [int(part) for part in visible_env.split(",") if part.strip()]
        except ValueError as exc:
            raise SystemExit(f"invalid ASCEND_RT_VISIBLE_DEVICES={visible_env!r}: {exc}") from exc
        if not visible:
            raise SystemExit(f"invalid ASCEND_RT_VISIBLE_DEVICES={visible_env!r}: no device ids")
        logical = 0 if requested is None else int(requested)
        if logical < 0 or logical >= len(visible):
            raise SystemExit(
                f"--device {logical} is out of range for ASCEND_RT_VISIBLE_DEVICES={visible_env} "
                f"(logical 0..{len(visible) - 1}); do not combine the env remap with a physical device literal"
            )
        physical = visible[logical]
    else:
        logical = 4 if requested is None else int(requested)
        if logical < 0:
            raise SystemExit(f"--device must be non-negative, got {logical}")
        physical = logical
    if physical in (0, 1) and not allow_device_0_1:
        raise SystemExit(
            f"refusing physical NPU {physical}: devices 0/1 may be held by a serving user model. "
            "Use --device 4 with ASCEND_RT_VISIBLE_DEVICES unset, or ASCEND_RT_VISIBLE_DEVICES=4 "
            "with logical --device 0. Pass --allow-device-0-1 only on a dedicated CI host."
        )
    return logical, physical, visible_env


def histogram_bound_us(hist):
    """Upper bound of the highest non-empty log2 histogram bucket, in us."""
    for bucket in range(len(hist) - 1, -1, -1):
        if hist[bucket] > 0:
            return (1 << bucket) / 1000.0
    return 0.0


def hist_quantile(hist, q):
    """Upper bound of the log2 bucket holding quantile ``q`` (in ns)."""
    total = sum(hist)
    if total <= 0:
        return 0
    target = q * total
    seen = 0
    for bucket, count in enumerate(hist):
        seen += count
        if seen >= target:
            return 1 << bucket
    return 1 << (len(hist) - 1)


def summarize(before, after, plan, replays, wall_s, kind, label, args, device_info, library_sha):
    def d(key):
        return after[key] - before[key]

    callbacks = d("callbacks")
    total_sum = d("total_sum_ns")
    d2h_sum = d("d2h_sum_ns")
    pack_sum = d("pack_sum_ns")
    submit_sum = d("submit_sum_ns")
    sync_sum = d("sync_sum_ns")
    hists = {
        name: [a - b for a, b in zip(after[f"hist_{name}"], before[f"hist_{name}"])]
        for name in ("total", "d2h", "pack", "submit", "sync", "segments")
    }

    def mean(key):
        return round(key / 1000.0, 3) if callbacks else None

    total_mean = total_sum / callbacks / 1000.0 if callbacks else 0.0
    pre_mean = d2h_sum / callbacks / 1000.0 if callbacks else 0.0
    pack_mean = pack_sum / callbacks / 1000.0 if callbacks else 0.0
    submit_mean = submit_sum / callbacks / 1000.0 if callbacks else 0.0
    sync_mean = sync_sum / callbacks / 1000.0 if callbacks else 0.0
    other_mean = total_mean - pre_mean - pack_mean - submit_mean - sync_mean
    out = {
        "label": label,
        "kind": kind,
        "rows": plan["rows"],
        "plan_counts": plan["counts"],
        "host": args.host,
        "host_rows": args.host_rows,
        "plan_ring": args.plan_ring,
        "warmup": args.warmup,
        "replays": replays,
        "device": device_info,
        "library": {"path": str(library_sha[0]), "sha256": library_sha[1]},
        "callbacks": callbacks,
        "empty_callbacks": d("empty_callbacks"),
        "segments": d("segments"),
        "active_pairs": d("active_pairs"),
        "d2h_bytes": d("d2h_bytes"),
        "h2d_bytes": d("h2d_bytes"),
        "segments_per_callback": round(d("segments") / callbacks, 3) if callbacks else None,
        "pairs_per_callback": round(d("active_pairs") / callbacks, 3) if callbacks else None,
        "d2h_bytes_per_callback": round(d("d2h_bytes") / callbacks, 1) if callbacks else None,
        "h2d_bytes_per_callback": round(d("h2d_bytes") / callbacks, 1) if callbacks else None,
        "wall_s": round(wall_s, 4),
        "wall_ms_per_replay": round(1000.0 * wall_s / replays, 4) if replays else None,
        "wall_note": (
            "includes host plan rotation copies and per-chunk synchronize; callback mean is from sum counters"
            if args.plan_ring > 1
            else "static hot plan (--plan-ring 1); no rotation copy; callback mean is from sum counters"
        ),
        "mean_us": {
            "total": round(total_mean, 3),
            "d2h": round(pre_mean, 3),
            "pre": round(pre_mean, 3),
            "pack": round(pack_mean, 3),
            "submit": round(submit_mean, 3),
            "sync": round(sync_mean, 3),
            "other": round(other_mean, 3),
        },
        "bucket_upper_bound_us": {
            "p50": {
                k: round(hist_quantile(hists[k], 0.50) / 1000.0, 2)
                for k in ("total", "d2h", "pack", "submit", "sync")
            },
            "p99": {
                k: round(hist_quantile(hists[k], 0.99) / 1000.0, 2)
                for k in ("total", "d2h", "pack", "submit", "sync")
            },
        },
        "segments_bucket_upper_bound": {
            "p50": hist_quantile(hists["segments"], 0.50),
            "p99": hist_quantile(hists["segments"], 0.99),
            "note": "bounds on 1 + segments",
        },
        "window_max_upper_bound_us": {
            "total": round(histogram_bound_us(hists["total"]), 2),
            "d2h": round(histogram_bound_us(hists["d2h"]), 2),
            "pack": round(histogram_bound_us(hists["pack"]), 2),
            "submit": round(histogram_bound_us(hists["submit"]), 2),
            "sync": round(histogram_bound_us(hists["sync"]), 2),
            "note": "highest non-empty delta histogram bucket, not a sum and not a global max",
        },
        "global_max_us": {
            "total": round(after.get("total_max_ns", 0) / 1000.0, 2),
            "d2h": round(after.get("d2h_max_ns", 0) / 1000.0, 2),
            "pack": round(after.get("pack_max_ns", 0) / 1000.0, 2),
            "submit": round(after.get("submit_max_ns", 0) / 1000.0, 2),
            "sync": round(after.get("sync_max_ns", 0) / 1000.0, 2),
            "note": "cumulative running max since process start (total_max_ns/1000), never a delta",
        },
        "bucket_semantics": BUCKET_SEMANTICS,
        "counters": {
            "handshake_signals": d("handshake_signals"),
            "enqueue_handshake": d("enqueue_handshake"),
            "batch_h2d": d("batch_h2d"),
            "batch_fallbacks": d("batch_fallbacks"),
            "sync_sum_ns": d("sync_sum_ns"),
            "guard_skips": d("guard_skips"),
            "guard_query_errors": d("guard_query_errors"),
            "errors": d("errors"),
            "enqueue_armed": after.get("enqueue_armed", 0),
            "enqueue_budget_rejected": after.get("enqueue_budget_rejected", 0),
            "enqueue_geometry_rejected": after.get("enqueue_geometry_rejected", 0),
            "enqueue_device_mismatch": after.get("enqueue_device_mismatch", 0),
        },
    }
    out["_mean_raw_us"] = {
        "total": total_mean,
        "d2h": pre_mean,
        "pack": pack_mean,
        "submit": submit_mean,
        "sync": sync_mean,
        "other": other_mean,
    }
    return out


def expected_totals(plans, start_index, replays):
    """Sum of the expected per-replay pairs/segments/bytes over the plan ring."""
    ring = len(plans)
    totals = {"pairs": 0, "segments": 0, "h2d_bytes": 0, "d2h_bytes": 0, "empty": 0}
    for offset in range(replays):
        plan = plans[(start_index + offset) % ring]
        totals["pairs"] += plan["pairs"]
        totals["segments"] += plan["segments"]
        totals["h2d_bytes"] += plan["h2d_bytes"]
        totals["d2h_bytes"] += plan["d2h_bytes"]
        totals["empty"] += 1 if plan["pairs"] == 0 else 0
    return totals


def assert_case(result, expected, kind):
    """Shape and counter assertions; raise SystemExit on the first violation."""
    problems = []
    callbacks = result["callbacks"]
    replays = result["replays"]
    if callbacks != replays:
        problems.append(f"callbacks {callbacks} != replays {replays}")
    if result["empty_callbacks"] != expected["empty"]:
        problems.append(f"empty_callbacks {result['empty_callbacks']} != {expected['empty']}")
    if result["active_pairs"] != expected["pairs"]:
        problems.append(f"active_pairs {result['active_pairs']} != expected {expected['pairs']}")
    if result["segments"] != expected["segments"]:
        problems.append(f"segments {result['segments']} != expected {expected['segments']}")
    if result["d2h_bytes"] != expected["d2h_bytes"]:
        problems.append(f"d2h_bytes {result['d2h_bytes']} != expected {expected['d2h_bytes']}")
    if result["h2d_bytes"] != expected["h2d_bytes"]:
        problems.append(f"h2d_bytes {result['h2d_bytes']} != expected {expected['h2d_bytes']}")
    counters = result["counters"]
    if counters["handshake_signals"] != callbacks:
        problems.append(f"handshake_signals {counters['handshake_signals']} != callbacks {callbacks}")
    if counters["batch_fallbacks"] != 0:
        problems.append(f"batch_fallbacks {counters['batch_fallbacks']} != 0")
    if counters["sync_sum_ns"] != 0:
        problems.append(f"sync_sum_ns {counters['sync_sum_ns']} != 0 (handshake arm must not sync per callback)")
    if counters["guard_skips"] != 0:
        problems.append(f"guard_skips {counters['guard_skips']} != 0")
    if counters["guard_query_errors"] != 0:
        problems.append(f"guard_query_errors {counters['guard_query_errors']} != 0")
    if counters["errors"] != 0:
        problems.append(f"errors {counters['errors']} != 0")
    if counters["enqueue_armed"] < 1:
        problems.append(f"enqueue_armed {counters['enqueue_armed']} < 1 (HostTask was not armed)")
    if counters["enqueue_budget_rejected"] != 0:
        problems.append(f"enqueue_budget_rejected {counters['enqueue_budget_rejected']} != 0")
    if counters["enqueue_geometry_rejected"] != 0:
        problems.append(f"enqueue_geometry_rejected {counters['enqueue_geometry_rejected']} != 0")
    if counters["enqueue_device_mismatch"] != 0:
        problems.append(f"enqueue_device_mismatch {counters['enqueue_device_mismatch']} != 0")
    if kind in ("dense", "fresh"):
        if result["pairs_per_callback"] != 130.0 or result["segments_per_callback"] != 2.0:
            problems.append(
                f"dense shape mismatch pairs/cb={result['pairs_per_callback']} "
                f"segs/cb={result['segments_per_callback']}"
            )
    if kind == "steady":
        if result["pairs_per_callback"] != 35.0 or result["segments_per_callback"] != 14.0:
            problems.append(
                f"steady shape mismatch pairs/cb={result['pairs_per_callback']} "
                f"segs/cb={result['segments_per_callback']}"
            )
    if problems:
        raise SystemExit(f"[{kind}] shape/counter assertion failed: " + "; ".join(problems))


def library_identity():
    path = decode_host_task._library_path or (
        Path(decode_host_task.__file__).resolve().parents[1] / decode_host_task._LIBRARY_NAME
    )
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
    return path, digest


def make_ring(kind, ring, base_seed, host_rows):
    return [make_plan(kind, base_seed + index, host_rows) for index in range(ring)]


def replay_loop(graph, src_t, dst_t, cnt_t, plans, start_index, count):
    """Replay ``count`` times, rotating plans on the replay stream.

    With more than one plan the next plan is copied into the captured plan
    tensors on the current stream immediately before ``graph.replay()`` (the
    graph replays on the current stream), so the copy is ordered before the
    graph's D2H mirror tasks without a per-replay synchronize. A synchronize
    every REPLAY_SYNC_CHUNK replays bounds the queue and lets the wall clock and
    the end-of-case stats snapshot drain cleanly.
    """
    ring = len(plans)
    static = ring == 1
    done = 0
    while done < count:
        chunk = min(REPLAY_SYNC_CHUNK - (done % REPLAY_SYNC_CHUNK), count - done)
        for _ in range(chunk):
            plan = plans[(start_index + done) % ring]
            if not static:
                src_t.copy_(plan["source_torch"])
                dst_t.copy_(plan["destination_torch"])
                cnt_t.copy_(plan["counts_torch"])
            graph.replay()
            done += 1
        torch.npu.synchronize()
    return done


def main():
    # The decode HostTask stats reporter logs through vllm.logger at INFO; a
    # standalone benchmark process has no engine logging configured, so enable
    # INFO here to see the [window]/[periodic] lines the model server logs.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replays", type=int, default=DEFAULT_REPLAYS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--kinds", default=DEFAULT_KINDS)
    parser.add_argument("--host", choices=("mapped", "pageable"), default="mapped")
    parser.add_argument("--host-rows", type=int, default=DEFAULT_HOST_ROWS)
    parser.add_argument("--plan-ring", type=int, default=DEFAULT_PLAN_RING)
    parser.add_argument("--device", type=int, default=None, help="logical NPU index (see module docstring)")
    parser.add_argument(
        "--allow-device-0-1",
        action="store_true",
        help="dedicated-CI escape hatch; never use on the shared A2 host where devices 0/1 are held by a model",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if args.replays <= 0:
        raise SystemExit("--replays must be positive")
    if args.warmup < 0:
        raise SystemExit("--warmup must be non-negative")
    if args.plan_ring <= 0:
        raise SystemExit("--plan-ring must be positive")
    if args.host_rows <= 0:
        raise SystemExit("--host-rows must be positive")
    if args.plan_ring > 4096:
        raise SystemExit("--plan-ring is capped at 4096 to bound plan memory")

    logical, physical, visible_env = resolve_device(args.device, args.allow_device_0_1)
    device_info = {
        "logical": logical,
        "physical": physical,
        "ascend_rt_visible_devices": visible_env if visible_env else None,
        "note": "physical id resolved from ASCEND_RT_VISIBLE_DEVICES when set; never combine with physical literals",
    }
    print(
        f"# device: logical={logical} physical={physical} "
        f"ASCEND_RT_VISIBLE_DEVICES={visible_env if visible_env else '<unset>'}",
        flush=True,
    )

    torch.npu.set_device(logical)
    device = torch.device("npu", logical)
    mapping = None
    if args.host == "mapped":
        host = allocate_mapped_host((args.host_rows, ROW_BYTES), torch.uint8)
        host.fill_(0)
        mapping = host._hisparse_registration
    else:
        host = torch.zeros((args.host_rows, ROW_BYTES), dtype=torch.uint8)
        mapping = SimpleNamespace(
            device=device,
            cpu_readable=True,
            address_of=lambda tensor: tensor.data_ptr(),
        )
    library = library_identity()
    print(f"# host={args.host} host_rows={args.host_rows} library={library[0]} sha256={library[1]}", flush=True)
    if not decode_host_task.available():
        raise SystemExit("libgather_row_decode_host_task.so is unavailable; refusing to report a fallback run")
    if decode_host_task.prepare(logical, MAX_ROWS, TOPK) != 1:
        raise SystemExit("decode_host_task.prepare refused; refusing to report a fallback run")

    all_results = []
    seed_base = args.seed
    for kind_index, kind in enumerate(part.strip() for part in args.kinds.split(",") if part.strip()):
        ring = make_ring(kind, args.plan_ring, seed_base + 100_000 * kind_index, args.host_rows)
        first = ring[0]
        rows = first["rows"]
        src_t = torch.zeros((rows, TOPK), dtype=torch.int32, device=device)
        dst_t = torch.zeros((rows, TOPK), dtype=torch.int32, device=device)
        cnt_t = torch.zeros((rows,), dtype=torch.int32, device=device)
        src_t.copy_(first["source_torch"])
        dst_t.copy_(first["destination_torch"])
        cnt_t.copy_(first["counts_torch"])
        torch.npu.synchronize()
        raw = torch.full((BLOCKS * HOT_STRIDE,), SENTINEL, dtype=torch.uint8, device=device)
        hot = torch.as_strided(raw, (BLOCKS, BLOCK, ROW_BYTES), (HOT_STRIDE, ROW_BYTES, 1), 0)
        ops = HiSparseNPUOps(mapping, attention_block_stride=ATTENTION_STRIDE, decode_host_task=True)
        side = torch.Stream(device=f"npu:{logical}")
        graph = torch.npu.NPUGraph()
        ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, additional_kwargs={"capturing": True})
        try:
            with override_forward_context(ctx), side, torch.npu.graph(graph, stream=side):
                ops.hisparse_gather_compact(host, hot, src_t, dst_t, cnt_t)
            if ops.decode_host_task_staged != 1:
                raise SystemExit(
                    f"[{kind}] HostTask was not staged at capture: staged={ops.decode_host_task_staged} "
                    f"fallbacks={dict(ops.decode_host_task_fallbacks)}"
                )
            # Warmup replays cover the callback-thread/ACL-context cold start and
            # advance the plan ring; their stats are excluded from the delta.
            replay_loop(graph, src_t, dst_t, cnt_t, ring, 0, args.warmup)
            torch.npu.synchronize()
            before = decode_host_task.stats()
            start = time.perf_counter()
            replay_loop(graph, src_t, dst_t, cnt_t, ring, args.warmup, args.replays)
            wall = time.perf_counter() - start
            after = decode_host_task.stats()
            result = summarize(before, after, first, args.replays, wall, kind, args.label, args, device_info, library)
            expected = expected_totals(ring, args.warmup, args.replays)
            # Put the expected totals in the JSON before the assertion so a
            # failed run still shows what was expected.
            result["expected"] = expected
            assert_case(result, expected, kind)
        finally:
            torch.npu.synchronize()
            graph.reset()
            torch.npu.synchronize()
            del ops, hot, raw
            del src_t, dst_t, cnt_t
        mean_raw = result.pop("_mean_raw_us")
        result["mean_us_raw"] = {key: round(value, 4) for key, value in mean_raw.items()}
        all_results.append(result)
        print(f"# [{kind}] mean_us(total={mean_raw['total']:.3f} pack={mean_raw['pack']:.3f} "
              f"submit={mean_raw['submit']:.3f} pre={mean_raw['d2h']:.3f} other={mean_raw['other']:.3f}) "
              f"p99_bound={result['bucket_upper_bound_us']['p99']['total']:.2f}us "
              f"global_max={result['global_max_us']['total']:.2f}us", flush=True)
        print(json.dumps(result, indent=1), flush=True)

    payload = {
        "label": args.label,
        "kinds": [part.strip() for part in args.kinds.split(",") if part.strip()],
        "replays": args.replays,
        "warmup": args.warmup,
        "host": args.host,
        "host_rows": args.host_rows,
        "plan_ring": args.plan_ring,
        "device": device_info,
        "library": {"path": str(library[0]), "sha256": library[1]},
        "bucket_semantics": BUCKET_SEMANTICS,
        "cases": all_results,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=1))
        print(f"# wrote {out_path}", flush=True)
    torch.npu.synchronize()
    decode_host_task.release_all_after_shutdown()
    if mapping is not None and hasattr(mapping, "close"):
        mapping.close()


if __name__ == "__main__":
    main()
