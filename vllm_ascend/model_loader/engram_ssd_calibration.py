# SPDX-License-Identifier: Apache-2.0
"""Calibrate one SSD reader pool per TP position for a storage and scheduler configuration."""

import fcntl
import hashlib
import json
import math
from pathlib import Path

from vllm.logger import logger

from vllm_ascend.model_loader.engram_ssd_artifact import _packed_row_bytes, write_json_atomic
from vllm_ascend.model_loader.engram_ssd_budget import pcp_chunk

_MANUAL = frozenset({"threads_per_disk", "queue_depth", "io_cpu_list"})
IO_FIELDS = _MANUAL | frozenset({"io_setup_events"})


def probe_rows(config, hash_columns):
    """Return one participant's single-layer request count for Prefill and Decode."""
    scheduler = config.scheduler_config
    parallel = config.parallel_config
    seqs = scheduler.max_num_seqs
    depth = config.num_scheduled_spec_tokens
    budget = scheduler.max_num_batched_tokens
    positions = 1 + depth
    cols = hash_columns // parallel.tensor_parallel_size
    return {
        "prefill": pcp_chunk(budget, parallel.prefill_context_parallel_size) * cols,
        "decode": min(seqs, budget // positions) * positions * cols,
    }


def reader_io(options, threads=1, depth=64):
    """Apply explicit I/O settings to the preflight or a calibration candidate."""
    qd = options.get("queue_depth", min(depth, options.get("io_setup_events", depth)))
    return dict(
        threads_per_disk=options.get("threads_per_disk", threads),
        queue_depth=qd,
        io_setup_events=options.get("io_setup_events", max(256, qd)),
    )


def _usable(record, key, identity, choices):
    try:
        results = record["candidates"]
        return (
            record["key"] == key
            and record["identity"] == identity
            and [r["settings"] for r in results] == choices
            and record["selected"] == choose_shared(results, identity.get("rows_per_layer"))
        )
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError):
        return False


def choose_shared(results, expected_rows=None):
    """Prefer the smallest measured Decode fill time within the Prefill guard."""
    for result in results:
        measurements = result["measurements"]
        for shape, count in (expected_rows or {}).items():
            if measurements[shape]["rows_per_layer"] != count:
                raise ValueError(f"Engram SSD calibration row count mismatch for {shape}")
        for shape in ("decode", "prefill"):
            time_ms = measurements[shape]["fill_ms"]
            empty = shape == "decode" and measurements[shape].get("rows_per_layer") == 0
            if not math.isfinite(time_ms) or (time_ms != 0 if empty else time_ms <= 0):
                raise ValueError("Invalid shared reader fill measurement")
    limit = 1.25 * min(r["measurements"]["prefill"]["fill_ms"] for r in results)
    eligible = (r for r in results if r["measurements"]["prefill"]["fill_ms"] <= limit)
    if results[0]["measurements"]["decode"].get("rows_per_layer") == 0:
        return min(eligible, key=lambda r: r["measurements"]["prefill"]["fill_ms"])["settings"]
    return min(
        eligible,
        key=lambda r: (
            r["measurements"]["decode"]["fill_ms"],
            r["settings"]["threads_per_disk"],
            r["settings"]["queue_depth"],
        ),
    )["settings"]


def select_persistent(root, identity, choices, measure_all):
    key = hashlib.sha256(json.dumps([identity, choices], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    directory = Path(root).expanduser().resolve() / "io-calibration"
    directory.mkdir(exist_ok=True, parents=True)
    profile = directory / f"{key}.json"
    with (directory / f"{key}.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            record = json.loads(profile.read_text())
        except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
            record = None
        if _usable(record, key, identity, choices):
            logger.info("Reusing Engram SSD I/O calibration %s; selected=%s", profile, record["selected"])
            return record["selected"]
        logger.info(
            "Running Engram SSD I/O calibration %s; group rows per layer=%s", profile, identity.get("rows_per_layer")
        )
        results = [
            dict(settings=settings, measurements=sample)
            for settings, sample in zip(choices, measure_all(choices), strict=True)
        ]
        selected = choose_shared(results, identity.get("rows_per_layer"))
        record = dict(key=key, identity=identity, selected=selected, candidates=results)
        write_json_atomic(profile, record)
        logger.info("Saved Engram SSD I/O calibration %s; selected=%s", profile, selected)
        return selected


def resolve_io(config, root, artifact, manual, hash_columns, layout_for):
    from vllm_ascend.model_loader.engram_ssd_probe import measure_shared_candidates
    from vllm_ascend.model_loader.engram_ssd_topology import discover_topology, shared_cpu_choices

    manifest = json.loads(Path(artifact["manifest"]).read_text())
    row_bytes = _packed_row_bytes(manifest["sources"])
    if manual.keys() >= _MANUAL:
        return manual | reader_io(manual), layout_for(row_bytes)
    groups = config.parallel_config.tensor_parallel_size
    table = artifact["table_paths"][0]
    sizes = [entry["rows"] for entry in manifest["sources"]]
    bases = manifest["layer_row_bases"]
    topo = discover_topology(table)
    allowed = set(topo["allowed_cpus"])
    explicit = manual.get("io_cpu_list")
    if explicit and not set(explicit) <= allowed:
        raise ValueError("Shared Engram reader CPUs are outside allowed affinity")
    aio_limit = int(Path("/proc/sys/fs/aio-max-nr").read_text())
    choices, layouts, pools = [], [], []
    slots = len(explicit) if explicit else len(allowed)
    for default_threads, default_qd in ((2, 64), (4, 128), (8, 128), (16, 128), (16, 1024)):
        io = reader_io(manual, min(default_threads, slots // groups), default_qd)
        count = io["threads_per_disk"] * groups
        if io in pools or not count or count > slots or count * io["io_setup_events"] > aio_limit:
            continue
        pools.append(io)
        try:
            layout = layout_for(row_bytes, io)
        except ValueError:
            continue
        for cpus in [explicit] if explicit is not None else shared_cpu_choices(topo, count):
            choices.append(dict(io, io_cpu_list=cpus))
            layouts.append(layout)
    if not choices:
        raise ValueError("No shared Engram reader fits the CPU affinity, DDR budget and Linux AIO limit")
    peers = layouts[0].participants
    demand = {shape: n * peers for shape, n in probe_rows(config, hash_columns).items()}
    capacity = min(layout.regular_slots for layout in layouts)
    # Compare identical reads within a single shared fill, even when a small DDR budget splits a chunk.
    limit = peers * min(layout.window_rows for layout in layouts)
    rows = {shape: min(count, limit) for shape, count in demand.items()}
    identity = dict(
        revision=2,
        requested_rows_per_layer=demand,
        probe_sha256=hashlib.sha256(Path(__file__).with_name("engram_ssd_probe.py").read_bytes()).hexdigest(),
        topology=topo,
        artifact_version=artifact["artifact_version"],
        table_inode=manifest["table_inode"],
        table_ctime_ns=manifest["table_ctime_ns"],
        sizes=sizes,
        bases=bases,
        row_bytes=row_bytes,
        regular_slots=capacity,
        groups=groups,
        peers=peers,
        rows_per_layer=rows,
        prefill_limit_ratio=1.25,
    )

    def measure_all(settings):
        return measure_shared_candidates(table, sizes, bases, row_bytes, groups, rows, capacity, settings)

    selected = select_persistent(root, identity, choices, measure_all)
    return selected, layouts[choices.index(selected)]
