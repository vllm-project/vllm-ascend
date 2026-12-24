# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Decode in-graph HostTask gather: ``libgather_row_decode_host_task.so`` loader.

The decode swap (``HiSparseNPUOps.hisparse_gather_compact``) can record one ACL
HOST task per ``_swap_rows`` call into the FULL decode graph. On capture the
library also records, on the same copy stream before the HOST task, one D2H
MEMCPY per plan tensor into a pinned per-payload mirror, a device value-write 0
prologue, and (after the HOST task) a captured ``aclrtValueWait`` on a
per-payload device flag. During replay the C++ callback reads the mirrored plan,
walks and packs it on the CPU (``gather_row_decode_work.h``), moves each HMA
address-contiguous segment to the hot cache with one async H2D copy per segment
on a dedicated DMA stream, and writes 1 to the payload flag on that DMA stream
(handshake; staging batch H2D via ``aclrtMemcpyBatchAsync`` up to 1024
descriptors per call, >1 MiB chunks synchronized, a rejected batch falls back to
per-segment ``aclrtMemcpyAsync``); the captured value wait on the copy stream releases the upstream
``_layer_ready_event``/attention after every H2D write without the callback
blocking on DMA completion. Every non-Fatal callback exit path (including an
empty plan) signals the flag. A captured ACL graph external event wait was
measured not to order an out-of-capture callback record on A2/CANN 9.3, and the
value handshake was verified with cleared buffers, per-replay distinct data,
multiple graphs/streams and 100+ replays. If the capture stream rejects the
value tasks, the payload falls back to the callback-side
``aclrtSynchronizeStreamWithTimeout``. Nothing runs on the AI Core for the
gather, and no Python executes during replay.

This module is only the ctypes bridge and the statistics reader. It does not
link torch into the C library: the library links libascendcl/libpthread only and
its ABI (version 1) is self-contained.

Failure contract:
  * the shared library missing/unloadable/ABI mismatch disables the path for
    the ops instance and keeps the Triton kernel (plus one ``warning_once``);
  * a pre-check rejection in the C entry point (geometry/budget) keeps the
    kernel for that layer;
  * any ACL failure while recording (capture query, launch) raises, so a
    half-recorded capture is never silently mixed with Triton;
  * replay errors terminate the worker with ``_Exit(1)`` and a fatal stderr line
    (see ``decode_host_task.cpp``); there is no return channel from a host func.
    With the handshake, a failed H2D submit or failed flag signal is fatal
    (``_Exit``). The captured value wait has no device-side timeout, so each
    handshake payload also carries a captured RECORD_EXTERNAL watchdog marker
    after the wait: a callback arms a host timestamp and a background watchdog
    aborts the process (``FATAL stage=watchdog_wait_stuck``) if the marker stays
    NOT_READY for longer than the configured timeout (default 5000 ms) instead
    of hanging the graph forever. The callback always signals on every non-Fatal
    exit, so a lost signal is detected by the watchdog rather than a silent
    stale read. In the fallback path the callback synchronizes its DMA stream
    with a timeout before returning. ``release_all``/``quiesce`` synchronize
    every DMA stream before freeing staging/mirrors/flags and refuse to free on
    sync failure.
  * the target device is the caller's device index; prepare/enqueue reject a
    current ACL device mismatch (``STATUS_DEVICE_MISMATCH``) so the caller keeps
    the Triton kernel. The Python bridge enters ``torch.npu.device(device)``
    around prepare/enqueue.
"""

from __future__ import annotations

import ctypes
import threading
import time
from pathlib import Path
from typing import Any

import torch
from vllm.logger import logger

_LIBRARY_NAME = "libgather_row_decode_host_task.so"
_ABI_VERSION = 1
_LIBRARY_LOCK = threading.Lock()
_NATIVE: ctypes.CDLL | None = None
_NATIVE_TRIED = False
_library_path: Path | None = None
_REPORT_INTERVAL_S = 30.0
# Compact window line cadence: short enough to localize a late-run penalty
# inside a ~34 s decode (the 30 s aggregate alone covers only part of it), long
# enough that one line per window stays negligible next to the callbacks it
# summarizes. Not user-configurable (no new env/config key).
_WINDOW_INTERVAL_S = 5.0
_REPORTER_LOCK = threading.Lock()
_REPORTER_STOP: threading.Event | None = None
_REPORTER_THREAD: threading.Thread | None = None

# enqueue() results, mirroring decode_host_task.h.
STATUS_ARMED = 1
STATUS_NOT_CAPTURING = 0
STATUS_GEOMETRY_REJECTED = -1
STATUS_BUDGET_REJECTED = -2
STATUS_CAPTURE_QUERY_FAILED = -3
STATUS_REGISTER_FAILED = -4
STATUS_LAUNCH_FAILED = -5
STATUS_DEVICE_MISMATCH = -6

# Fixed int64 statistics layout, mirroring GatherRowDecodeHostTaskStat.
_STAT_FIELDS = (
    "callbacks",
    "empty_callbacks",
    "guard_skips",
    "guard_query_errors",
    "errors",
    "d2h_bytes",
    "h2d_bytes",
    "segments",
    "active_pairs",
    "max_active_pairs",
    "max_segments",
    "enqueue_armed",
    "enqueue_not_capturing",
    "enqueue_geometry_rejected",
    "enqueue_budget_rejected",
    "enqueue_register_failed",
    "enqueue_launch_failed",
    "enqueue_capture_failed",
    "graphs_destroyed",
    "graphs_live",
    "payloads_live",
    "retired_payloads",
    "arenas",
    "pinned_bytes",
    "in_flight",
    "total_sum_ns",
    "total_max_ns",
    "d2h_sum_ns",
    "d2h_max_ns",
    "pack_sum_ns",
    "pack_max_ns",
    "submit_sum_ns",
    "submit_max_ns",
    "sync_sum_ns",
    "sync_max_ns",
    "handshake_signals",
    "enqueue_handshake",
    "enqueue_device_mismatch",
    "batch_h2d",
    "batch_fallbacks",
)
_HIST_FIELDS = (
    "hist_total",
    "hist_d2h",
    "hist_pack",
    "hist_submit",
    "hist_sync",
    "hist_segments",
)
_HIST_BUCKETS = 32
_STAT_COUNT = len(_STAT_FIELDS) + len(_HIST_FIELDS) * _HIST_BUCKETS

# ACL task type enum values used by the diagnostic task_types() helper.
ACL_MODEL_RI_TASK_HOST = 11
_TASK_TYPE_NAMES = {
    0: "default",
    1: "kernel",
    2: "event_record",
    3: "event_wait",
    4: "event_reset",
    5: "value_write",
    6: "value_wait",
    7: "memcpy",
    8: "memcpy_2d",
    9: "memset",
    10: "memcpy_batch",
    11: "host",
    12: "cond",
    13: "notify_record",
    14: "notify_wait",
    15: "simt_kernel",
}


class DecodeHostTaskUnavailable(RuntimeError):
    """``libgather_row_decode_host_task.so`` is missing, unloadable or stale."""


def _bind_prototypes(lib: ctypes.CDLL) -> None:
    ptr, i64, i32, u64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_uint64
    lib.gather_row_decode_host_task_abi_version.argtypes = []
    lib.gather_row_decode_host_task_abi_version.restype = ctypes.c_int
    lib.gather_row_decode_host_task_stat_field_count.argtypes = []
    lib.gather_row_decode_host_task_stat_field_count.restype = ctypes.c_int
    lib.gather_row_decode_host_task_prepare.argtypes = [ctypes.c_int, i64, i64, i32]
    lib.gather_row_decode_host_task_prepare.restype = ctypes.c_int
    lib.gather_row_decode_host_task_enqueue.argtypes = [ptr, ctypes.c_int] + [u64] * 5 + [i64] * 9
    lib.gather_row_decode_host_task_enqueue.restype = ctypes.c_int
    lib.gather_row_decode_host_task_stats.argtypes = [ptr, i64]
    lib.gather_row_decode_host_task_stats.restype = ctypes.c_int
    lib.gather_row_decode_host_task_graph_info.argtypes = [ptr, i64]
    lib.gather_row_decode_host_task_graph_info.restype = ctypes.c_int
    lib.gather_row_decode_host_task_task_types.argtypes = [ptr, i64]
    lib.gather_row_decode_host_task_task_types.restype = ctypes.c_int
    lib.gather_row_decode_host_task_release_all.argtypes = []
    lib.gather_row_decode_host_task_release_all.restype = ctypes.c_int
    lib.gather_row_decode_host_task_quiesce.argtypes = []
    lib.gather_row_decode_host_task_quiesce.restype = ctypes.c_int
    lib.gather_row_decode_host_task_debug_fail_stage.argtypes = [ctypes.c_int]
    lib.gather_row_decode_host_task_debug_fail_stage.restype = ctypes.c_int


def _native_library() -> ctypes.CDLL | None:
    """Load the HostTask library, or None when it was not built."""
    global _NATIVE, _NATIVE_TRIED
    with _LIBRARY_LOCK:
        if _NATIVE_TRIED:
            return _NATIVE
        path = _library_path or (Path(__file__).resolve().parents[1] / _LIBRARY_NAME)
        if not path.is_file():
            _NATIVE_TRIED = True
            return None
        try:
            lib = ctypes.CDLL(str(path))
            _bind_prototypes(lib)
            version = lib.gather_row_decode_host_task_abi_version()
            field_count = lib.gather_row_decode_host_task_stat_field_count()
        except (OSError, AttributeError) as exc:
            raise DecodeHostTaskUnavailable(
                f"{path} is not a usable decode HostTask library ({exc}); build it with "
                "`pip install -e .` (CMake target gather_row_decode_host_task) or with the g++ "
                "line in csrc/attention/gather_row/README.md"
            ) from exc
        if version != _ABI_VERSION or field_count != _STAT_COUNT:
            raise DecodeHostTaskUnavailable(
                f"{path} has decode HostTask ABI version {version}/stats {field_count}, expected "
                f"{_ABI_VERSION}/{_STAT_COUNT}; rebuild it"
            )
        _NATIVE = lib
        _NATIVE_TRIED = True
        return lib


def configure_library(path: str | Path | None = None) -> None:
    """Load the library from ``path`` instead of the packaged copy (tests)."""
    global _library_path, _NATIVE, _NATIVE_TRIED
    with _LIBRARY_LOCK:
        _library_path = None if path is None else Path(path)
        _NATIVE = None
        _NATIVE_TRIED = False


def available() -> bool:
    """Whether the HostTask shared library can be loaded and matches the ABI."""
    try:
        return _native_library() is not None
    except DecodeHostTaskUnavailable:
        return False


def _library_or_raise() -> ctypes.CDLL:
    lib = _native_library()
    if lib is None:
        raise DecodeHostTaskUnavailable(
            "decode HostTask requires libgather_row_decode_host_task.so; build it with "
            "`pip install -e .` (CMake target gather_row_decode_host_task)"
        )
    return lib


def prepare(device_index: int, max_rows: int, topk: int, timeout_ms: int = 0) -> int:
    """Allocate the per-device arenas before graph capture.

    Returns 1 when ready, 0 when unsupported/refused (no live graph may be
    resized), negative on invalid arguments. Must not be called from inside a
    graph capture; the backend calls it while cache ops are created.
    """
    lib = _library_or_raise()
    status = int(lib.gather_row_decode_host_task_prepare(int(device_index), int(max_rows), int(topk), int(timeout_ms)))
    if status == 1:
        start_stats_reporter()
    return status


def enqueue(
    *,
    stream: int,
    device_index: int,
    host_ptr: int,
    hot_ptr: int,
    source_ptr: int,
    destination_ptr: int,
    counts_ptr: int,
    rows: int,
    topk: int,
    row_bytes: int,
    hot_block: int,
    hot_stride_bytes: int,
    hot_rows: int,
    host_rows: int,
    hot_bytes: int,
    attention_block_stride: int,
) -> int:
    """Record one HOST task on ``stream``; returns a ``STATUS_*`` code."""
    lib = _library_or_raise()
    return int(
        lib.gather_row_decode_host_task_enqueue(
            ctypes.c_void_p(int(stream)),
            int(device_index),
            int(host_ptr),
            int(hot_ptr),
            int(source_ptr),
            int(destination_ptr),
            int(counts_ptr),
            int(rows),
            int(topk),
            int(row_bytes),
            int(hot_block),
            int(hot_stride_bytes),
            int(hot_rows),
            int(host_rows),
            int(hot_bytes),
            int(attention_block_stride),
        )
    )


def stats() -> dict[str, Any]:
    """Current cumulative counters and resource values for all devices."""
    lib = _library_or_raise()
    raw = (ctypes.c_int64 * _STAT_COUNT)()
    written = lib.gather_row_decode_host_task_stats(ctypes.cast(raw, ctypes.c_void_p), _STAT_COUNT)
    if written != _STAT_COUNT:
        raise RuntimeError(f"decode HostTask stats returned {written}, expected {_STAT_COUNT}")
    values = [int(value) for value in raw]
    result: dict[str, Any] = {name: values[index] for index, name in enumerate(_STAT_FIELDS)}
    offset = len(_STAT_FIELDS)
    for name in _HIST_FIELDS:
        result[name] = values[offset : offset + _HIST_BUCKETS]
        offset += _HIST_BUCKETS
    return result


def graph_info() -> list[tuple[int, int]]:
    """``(model_ri, payload_count)`` for every live graph."""
    lib = _library_or_raise()
    capacity = 1 + 2 * 64
    out = (ctypes.c_int64 * capacity)()
    written = lib.gather_row_decode_host_task_graph_info(ctypes.cast(out, ctypes.c_void_p), capacity)
    if written < 0:
        return []
    count = int(out[0])
    return [(int(out[1 + 2 * i]), int(out[2 + 2 * i])) for i in range(count)]


def task_types() -> dict[str, int]:
    """Count each ACL task type over all live graphs (diagnostic)."""
    lib = _library_or_raise()
    out = (ctypes.c_int64 * 32)()
    total = lib.gather_row_decode_host_task_task_types(ctypes.cast(out, ctypes.c_void_p), 32)
    if total < 0:
        raise RuntimeError(f"decode HostTask task_types failed: {total}")
    return {_TASK_TYPE_NAMES.get(index, str(index)): int(out[index]) for index in range(32) if int(out[index]) > 0}


def release_all() -> int:
    """Free arenas/pinned buffers once no graph is live and nothing is in flight."""
    lib = _library_or_raise()
    return int(lib.gather_row_decode_host_task_release_all())


def debug_fail_stage(stage: int) -> int:
    """Test hook; never called by production paths."""
    lib = _library_or_raise()
    return int(lib.gather_row_decode_host_task_debug_fail_stage(int(stage)))


def _hist_percentile(hist: list[int], quantile: float) -> int:
    """Approximate nanosecond percentile from the log2 histogram buckets."""
    total = sum(hist)
    if total <= 0:
        return 0
    target = quantile * total
    seen = 0
    for bucket, count in enumerate(hist):
        seen += count
        if seen >= target:
            return 1 << min(bucket, 62)
    return 1 << 62


def _format_stats(values: dict[str, Any]) -> str:
    p50 = _hist_percentile(values["hist_total"], 0.50) / 1000.0
    p99 = _hist_percentile(values["hist_total"], 0.99) / 1000.0
    seg_p99 = _hist_percentile(values["hist_segments"], 0.99)
    return (
        "[hisparse][decode_hosttask] callbacks={callbacks} empty={empty_callbacks} "
        "armed={enqueue_armed} fallbacks(not_capturing={enqueue_not_capturing}, geometry={enqueue_geometry_rejected}, "
        "budget={enqueue_budget_rejected}, register={enqueue_register_failed}, launch={enqueue_launch_failed}, "
        "capture={enqueue_capture_failed}) graphs_live={graphs_live} payloads_live={payloads_live} "
        "destroyed={graphs_destroyed} retired={retired_payloads} arenas={arenas} pinned_bytes={pinned_bytes} "
        "d2h_bytes={d2h_bytes} h2d_bytes={h2d_bytes} segments={segments} max_segments={max_segments} "
        "max_pairs={max_active_pairs} p50_us={p50:.2f}~ p99_us={p99:.2f}~ seg_p99~{seg_p99} "
        "total_us={total_us:.2f} d2h_us={d2h_us:.2f} pack_us={pack_us:.2f} submit_us={submit_us:.2f} "
        "sync_us={sync_us:.2f} handshake(signals={handshake_signals}, armed={enqueue_handshake}) "
        "device_mismatch={enqueue_device_mismatch} "
        "batch(h2d={batch_h2d}, fallbacks={batch_fallbacks}) "
        "guards(skip={guard_skips}, query_err={guard_query_errors}) errors={errors} "
        "quantiles~=log2_histogram_bucket_upper_bounds"
    ).format(
        p50=p50,
        p99=p99,
        seg_p99=seg_p99,
        total_us=values["total_sum_ns"] / 1000.0,
        d2h_us=values["d2h_sum_ns"] / 1000.0,
        pack_us=values["pack_sum_ns"] / 1000.0,
        submit_us=values["submit_sum_ns"] / 1000.0,
        sync_us=values["sync_sum_ns"] / 1000.0,
        **values,
    )


def _stats_delta(current: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """Difference of two ``stats()`` snapshots (counters and histograms)."""
    delta: dict[str, Any] = {key: int(current.get(key, 0)) - int(previous.get(key, 0)) for key in _STAT_FIELDS}
    for key in _HIST_FIELDS:
        current_hist = current.get(key) or [0] * _HIST_BUCKETS
        previous_hist = previous.get(key) or [0] * _HIST_BUCKETS
        delta[key] = [int(current_hist[index]) - int(previous_hist[index]) for index in range(_HIST_BUCKETS)]
    return delta


def _hist_max_upper_bound_ns(hist: list[int]) -> int:
    """Upper bound (ns) of the highest non-empty log2 histogram bucket."""
    if sum(hist) <= 0:
        return 0
    for bucket in range(len(hist) - 1, -1, -1):
        if hist[bucket] > 0:
            return 1 << min(bucket, 62)
    return 0


def _format_stats_delta(
    delta: dict[str, Any], cumulative_callbacks: int = 0, global_max_ns: int | None = None
) -> str:
    """One-line 30 s aggregate summary for a reporting interval.

    ``max_total_us`` used to print the delta of the cumulative ``total_max_ns``
    maximum, so it read ``0.00`` whenever no new global max occurred in the
    interval (easy to misread as "no tail"). It now prints the global running
    maximum from the current ``total_max_ns`` snapshot, and the new
    ``window_max_us~`` field is the highest non-empty delta histogram bucket
    upper bound (the only per-window tail bound the log2 histogram can give).
    ``total_p50_us``/``total_p99_us`` keep their key names for existing log
    parsers; their trailing ``~`` marks them as bucket upper bounds.
    """
    callbacks = int(delta["callbacks"])
    if callbacks <= 0:
        return ""
    if global_max_ns is None:
        # Backward-compatible callers that only pass delta data: the best
        # available global bound is the delta max (still not a window max).
        global_max_ns = delta["total_max_ns"]
    mean = lambda key: delta[key] / callbacks / 1000.0  # noqa: E731
    p50 = _hist_percentile(delta["hist_total"], 0.50) / 1000.0
    p99 = _hist_percentile(delta["hist_total"], 0.99) / 1000.0
    window_max = _hist_max_upper_bound_ns(delta["hist_total"]) / 1000.0
    global_max = int(global_max_ns) / 1000.0
    return (
        "[hisparse][decode_hosttask][periodic] callbacks={callbacks} empty={empty} segments={segments} "
        "pairs={pairs} d2h_bytes={d2h} h2d_bytes={h2d} total_p50_us={p50:.2f}~ total_p99_us={p99:.2f}~ "
        "mean_us(total={total:.2f} pre={pre:.2f} pack={pack:.2f} submit={submit:.2f} sync={sync:.2f}) "
        "hs={hs} enq_hs={enq_hs} dev_mismatch={dev_mm} batch_h2d={batch_h2d} batch_fb={batch_fb} "
        "max_total_us={max_total:.2f} global_max_total_us={global_max:.2f} window_max_us={window_max:.2f}~ "
        "cumulative_callbacks={cum}"
    ).format(
        callbacks=callbacks,
        empty=delta["empty_callbacks"],
        segments=delta["segments"],
        pairs=delta["active_pairs"],
        d2h=delta["d2h_bytes"],
        h2d=delta["h2d_bytes"],
        p50=p50,
        p99=p99,
        total=mean("total_sum_ns"),
        pre=mean("d2h_sum_ns"),
        pack=mean("pack_sum_ns"),
        submit=mean("submit_sum_ns"),
        sync=mean("sync_sum_ns"),
        hs=delta["handshake_signals"],
        enq_hs=delta["enqueue_handshake"],
        dev_mm=delta["enqueue_device_mismatch"],
        batch_h2d=delta["batch_h2d"],
        batch_fb=delta["batch_fallbacks"],
        max_total=global_max,
        global_max=global_max,
        window_max=window_max,
        cum=cumulative_callbacks,
    )


def _format_window(
    delta: dict[str, Any], elapsed_s: float, window_s: float, cumulative_callbacks: int, global_max_ns: int
) -> str:
    """Compact short-window line used to localize late-run callback changes."""
    callbacks = int(delta["callbacks"])
    if callbacks <= 0:
        return ""
    mean = lambda key: delta[key] / callbacks / 1000.0  # noqa: E731
    p50 = _hist_percentile(delta["hist_total"], 0.50) / 1000.0
    p99 = _hist_percentile(delta["hist_total"], 0.99) / 1000.0
    return (
        "[hisparse][decode_hosttask][window] elapsed_s={elapsed:.1f} window_s={window_s:.2f} "
        "callbacks={callbacks} pairs_per_cb={pairs:.1f} segs_per_cb={segs:.1f} "
        "mean_us(total={total:.2f} pre={pre:.2f} pack={pack:.2f} submit={submit:.2f} sync={sync:.2f}) "
        "total_p50_us={p50:.2f}~ total_p99_us={p99:.2f}~ global_max_total_us={global_max:.2f} "
        "cumulative_callbacks={cum}"
    ).format(
        elapsed=elapsed_s,
        window_s=window_s,
        callbacks=callbacks,
        pairs=delta["active_pairs"] / callbacks,
        segs=delta["segments"] / callbacks,
        total=mean("total_sum_ns"),
        pre=mean("d2h_sum_ns"),
        pack=mean("pack_sum_ns"),
        submit=mean("submit_sum_ns"),
        sync=mean("sync_sum_ns"),
        p50=p50,
        p99=p99,
        global_max=int(global_max_ns) / 1000.0,
        cum=cumulative_callbacks,
    )


def _stats_reporter_loop(stop: threading.Event, interval: float, window_interval: float = _WINDOW_INTERVAL_S) -> None:
    """Log 30 s aggregates and compact short windows while the HostTask is armed.

    The loop takes a baseline snapshot at start and wakes every
    ``window_interval`` seconds, so the first window covers the start of decode
    (the old loop's first snapshot was already the first 30 s interval and the
    final 30 s aggregate could miss the start or the tail of a ~34 s decode).
    The 30 s aggregate keeps its previous meaning: the delta between two
    periodic snapshots.
    """
    interval = max(float(interval), 0.001)
    window_interval = max(float(window_interval), 0.001)
    try:
        current = stats()
    except Exception:
        logger.exception("HiSparse decode HostTask periodic stats read failed")
        current = None
    started = time.monotonic()
    previous: dict[str, Any] | None = current
    previous_at = started
    periodic_previous: dict[str, Any] | None = current
    next_periodic = started + interval
    while not stop.wait(window_interval):
        now = time.monotonic()
        try:
            current = stats()
        except Exception:
            logger.exception("HiSparse decode HostTask periodic stats read failed")
            continue
        if previous is None:
            previous = current
            previous_at = now
            periodic_previous = current
            next_periodic = now + interval
            continue
        delta = _stats_delta(current, previous)
        window_s = now - previous_at
        previous = current
        previous_at = now
        if delta["callbacks"] > 0:
            try:
                logger.info(
                    _format_window(
                        delta, now - started, window_s, current["callbacks"], current["total_max_ns"]
                    )
                )
            except Exception:
                logger.exception("HiSparse decode HostTask window stats format failed")
        if now >= next_periodic and periodic_previous is not None:
            periodic_delta = _stats_delta(current, periodic_previous)
            periodic_previous = current
            next_periodic = now + interval
            if periodic_delta["callbacks"] > 0:
                try:
                    logger.info(
                        _format_stats_delta(
                            periodic_delta, current["callbacks"], current["total_max_ns"]
                        )
                    )
                except Exception:
                    logger.exception("HiSparse decode HostTask periodic stats format failed")


def start_stats_reporter(
    interval: float = _REPORT_INTERVAL_S, window_interval: float = _WINDOW_INTERVAL_S
) -> None:
    """Start the daemon periodic stats logger; idempotent, only after prepare."""
    global _REPORTER_STOP, _REPORTER_THREAD
    with _REPORTER_LOCK:
        if _REPORTER_THREAD is not None and _REPORTER_THREAD.is_alive():
            return
        stop = threading.Event()
        thread = threading.Thread(
            target=_stats_reporter_loop,
            args=(stop, float(interval), float(window_interval)),
            name="hisparse-decode-hosttask-stats",
            daemon=True,
        )
        _REPORTER_STOP = stop
        _REPORTER_THREAD = thread
        thread.start()


def stop_stats_reporter() -> None:
    """Stop the periodic logger (called on shutdown before the final log)."""
    global _REPORTER_STOP, _REPORTER_THREAD
    with _REPORTER_LOCK:
        stop = _REPORTER_STOP
        thread = _REPORTER_THREAD
        _REPORTER_STOP = None
        _REPORTER_THREAD = None
    if stop is not None:
        stop.set()
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=2.0)


def log_stats(prefix: str = "") -> None:
    """Log the C++ counters once; safe to call when the path was never enabled."""
    if not available():
        return
    try:
        values = stats()
    except Exception:
        logger.exception("Failed to read HiSparse decode HostTask stats")
        return
    if not values["enqueue_armed"] and not values["callbacks"]:
        return
    logger.info("%s%s", prefix, _format_stats(values))


def quiesce(device: Any = None) -> int:
    """Wait for in-flight device work and report callbacks still running.

    ``unpin_tensor`` runs before the graph is destroyed on shutdown, so the host
    mapping cannot be retired while a replay/callback may still read it. The
    device synchronize drains the replay; the returned count is the C++ callback
    count observed afterwards.

    Return contract (OH-01, fail-closed):
      * ``0``  device drained, no callback in flight;
      * ``>0`` a callback is still in flight after the synchronize; the host
        mapping must not be retired;
      * ``<0`` the device synchronize, the C++ DMA-stream quiesce or the stats
        query failed; the host mapping must not be retired either (the caller
        keeps the registration pinned and may retry).
    """
    npu = getattr(torch, "npu", None)
    is_available = getattr(npu, "is_available", None)
    sync_failed = False
    if npu is not None and is_available is not None and is_available():
        synchronize = getattr(npu, "synchronize", None)
        if synchronize is not None:
            try:
                synchronize(device)
            except TypeError:
                try:
                    synchronize()
                except Exception:
                    logger.exception("HiSparse decode HostTask device synchronize failed")
                    sync_failed = True
            except Exception:
                logger.exception("HiSparse decode HostTask device synchronize failed")
                sync_failed = True
    if not available():
        return -1 if sync_failed else 0
    dma_rc = 1
    try:
        lib = _library_or_raise()
        dma_rc = int(lib.gather_row_decode_host_task_quiesce())
    except Exception:
        logger.exception("HiSparse decode HostTask DMA quiesce failed")
        dma_rc = -1
    try:
        in_flight = int(stats()["in_flight"])
    except Exception:
        logger.exception("Failed to read HiSparse decode HostTask in-flight count")
        return -1
    if in_flight:
        logger.warning(
            "HiSparse decode HostTask reported %d callback(s) still in flight after synchronize; "
            "keeping the arenas alive (host pool must not be retired under a running callback).",
            in_flight,
        )
    if dma_rc < 0:
        logger.error("HiSparse decode HostTask DMA stream failed to synchronize during quiesce.")
    elif dma_rc == 0:
        logger.warning("HiSparse decode HostTask still has a callback in flight after quiesce.")
    if sync_failed or dma_rc < 0:
        return -1
    return in_flight


def release_all_after_shutdown() -> int:
    """Drain, release arenas and log the final counters; call after graph destroy."""
    stop_stats_reporter()
    quiesce()
    if not available():
        return 0
    try:
        rc = release_all()
    except Exception:
        logger.exception("Failed to release HiSparse decode HostTask arenas")
        return 0
    log_stats()
    return rc
