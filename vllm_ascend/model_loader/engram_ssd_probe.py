# SPDX-License-Identifier: Apache-2.0
"""Measure one shared single-layer fill per TP group against the packed SSD table."""

import importlib.util
import mmap
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from statistics import median

import numpy as np


@cache
def _engine_class():
    # Import just the production ctypes wrapper. Its model package initializer
    # imports NPU model code while we are still resolving the launcher config.
    path = Path(__file__).resolve().parents[1] / "models/deepseek_v41/engram/ssd/engine.py"
    spec = importlib.util.spec_from_file_location("_engram_probe_fill_engine", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Engram SSD reader from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SSDFillEngine


def _shared_inputs(rows, group, shape, trial, base, size, capacity):
    """Use identical addresses and destination slots across candidate readers."""
    rng = np.random.default_rng([group, int(shape == "decode"), trial])
    ids = rng.integers(base, base + size, size=rows, dtype=np.uint64)
    # A fresh shared reserve assigns consecutive slots within each layer/shard.
    # Spread writes across the same 32 physical regions for every candidate.
    slots = np.arange(rows, dtype=np.int32)
    shard_width = capacity // 64
    if (rows + 31) // 32 <= shard_width:
        shard = slots % 32
        slots = shard * shard_width + slots // 32
    rng.shuffle(slots)
    return ids, slots


def measure_shared_candidates(table, sizes, bases, row_bytes, groups, rows, capacity, choices):
    """One real single-layer fill per shape and sample, with interleaved candidate order."""
    engine_class = _engine_class()
    outputs = [{name: [] for name in rows} for _ in choices]
    plane_slots = max(capacity, max(rows.values()))

    def run_group(group, settings, trial, start_gate):
        threads = settings["threads_per_disk"]
        cpus = settings["io_cpu_list"][group * threads : (group + 1) * threads]
        try:
            with engine_class(
                [table],
                layer_rows=sizes,
                layer_bases=bases,
                threads_per_disk=threads,
                qd=settings["queue_depth"],
                io_nr=settings["io_setup_events"],
                row_bytes=row_bytes,
            ) as engine:
                if cpus:
                    engine.bind_workers(cpus)
                result = {}
                with (
                    mmap.mmap(-1, plane_slots * 256) as codes_map,
                    mmap.mmap(-1, plane_slots * (row_bytes - 256)) as scales_map,
                ):
                    codes = np.ndarray((plane_slots, 256), np.uint8, buffer=codes_map)
                    scales = np.ndarray((plane_slots, row_bytes - 256), np.uint8, buffer=scales_map)
                    for shape, count in rows.items():
                        if not count:
                            result[shape] = 0.0
                            continue
                        ids, slots = _shared_inputs(count, group, shape, trial, bases[0], sizes[0], capacity)
                        # Fault destination pages and generate IDs outside the timed interval.
                        codes[slots, 0] = 0
                        scales[slots, 0] = 0
                        start_gate.wait()
                        receipt = engine.fill(ids, slots, codes, scales, layer=0)
                        st = engine.stats()
                        if (
                            receipt["rows"] != count
                            or st["ge_events"] != count
                            or st["fails"]
                            or st["stale_events"]
                            or st["poisoned"]
                        ):
                            raise RuntimeError(
                                f"Incomplete shared {shape} SSD calibration fill: {st}, expected {count}"
                            )
                        result[shape] = receipt["wall_ms"]
                return result
        except threading.BrokenBarrierError:
            # The failed reader supplies the original error to the launcher.
            return None
        except BaseException:
            start_gate.abort()
            raise

    with ThreadPoolExecutor(max_workers=groups) as pool:
        for trial in range(3):
            order = list(range(len(choices)))
            if trial % 2:
                order.reverse()
            elif trial:
                half = len(order) // 2
                order = order[half:] + order[:half]
            # Warm the same SSD addresses once for every competing setting.
            for index, measured in [(order[0], False), *((i, True) for i in order)]:
                gate = threading.Barrier(groups)
                result = list(
                    pool.map(
                        lambda g, index=index, trial=trial, gate=gate: run_group(g, choices[index], trial, gate),
                        range(groups),
                    )
                )
                if measured:
                    for shape in rows:
                        outputs[index][shape].append(max(r[shape] for r in result))
    return [
        {
            shape: dict(rows_per_layer=count, fill_ms=median(times[shape]), samples_ms=times[shape])
            for shape, count in rows.items()
        }
        for times in outputs
    ]
