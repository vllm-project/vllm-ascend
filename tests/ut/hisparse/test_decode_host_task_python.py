# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the decode HostTask Python bridge helpers.

Covers the pure-Python pieces added for steady-state observation and the
device-side H2D lifetime: histogram percentile/delta formatting, the periodic
reporter start/stop lifecycle, and ``quiesce`` draining the DMA streams through
the C ABI. No NPU or ACL library is required.
"""

import re
import types

from vllm_ascend.hisparse import decode_host_task


def _zero_stats(**overrides):
    values = {name: 0 for name in decode_host_task._STAT_FIELDS}
    for name in decode_host_task._HIST_FIELDS:
        values[name] = [0] * decode_host_task._HIST_BUCKETS
    values.update(overrides)
    return values


def test_stats_delta_and_interval_format():
    before = _zero_stats(callbacks=10, total_sum_ns=1000)
    after = _zero_stats(
        callbacks=13,
        empty_callbacks=1,
        segments=6,
        active_pairs=9,
        d2h_bytes=300,
        h2d_bytes=900,
        total_sum_ns=4000,
        d2h_sum_ns=100,
        pack_sum_ns=200,
        submit_sum_ns=700,
        sync_sum_ns=0,
        total_max_ns=500,
    )
    after["hist_total"][7] = 3  # 2^7 ns ~ 0.128 us bucket boundary
    delta = decode_host_task._stats_delta(after, before)
    assert delta["callbacks"] == 3
    assert delta["empty_callbacks"] == 1
    assert delta["total_sum_ns"] == 3000
    assert delta["hist_total"][7] == 3
    assert sum(delta["hist_total"]) == 3
    text = decode_host_task._format_stats_delta(delta, cumulative_callbacks=13)
    assert "callbacks=3" in text
    assert "empty=1" in text
    assert "segments=6" in text
    assert "pairs=9" in text
    assert "d2h_bytes=300" in text
    assert "h2d_bytes=900" in text
    assert "mean_us(total=1.00" in text
    assert "submit=0.23" in text
    assert "cumulative_callbacks=13" in text
    # max_total_us is fixed to the global running max, not the delta of the
    # cumulative max; the delta histogram gives the per-window bucket bound.
    assert "max_total_us=0.50" in text
    assert "global_max_total_us=0.50" in text
    assert "window_max_us=0.13~" in text
    # p50/p99 keep their parser-friendly keys and are marked as bucket bounds.
    assert "total_p50_us=0.13~" in text
    assert "total_p99_us=0.13~" in text
    assert re.search(r"total_p50_us=([\d.]+)", text).group(1) == "0.13"
    assert re.search(r"total_p99_us=([\d.]+)", text).group(1) == "0.13"
    assert re.search(r"max_total_us=([\d.]+)", text).group(1) == "0.50"
    # No callbacks in an interval -> nothing to log.
    assert decode_host_task._format_stats_delta(decode_host_task._stats_delta(before, before)) == ""


def test_periodic_global_max_is_nonzero_when_window_delta_max_is_zero():
    """The old max_total_us printed 0.00 when no new global max occurred."""
    before = _zero_stats(callbacks=100, total_sum_ns=5000, total_max_ns=982060)
    after = _zero_stats(callbacks=110, total_sum_ns=5600, total_max_ns=982060)
    delta = decode_host_task._stats_delta(after, before)
    assert delta["total_max_ns"] == 0
    assert delta["hist_total"][10] == 0
    text = decode_host_task._format_stats_delta(delta, cumulative_callbacks=110, global_max_ns=after["total_max_ns"])
    assert "max_total_us=982.06" in text
    assert "global_max_total_us=982.06" in text
    # No sample landed in the interval histogram (empty delta hist), so the
    # per-window bucket bound is 0.00~, clearly distinct from the global max.
    assert "window_max_us=0.00~" in text
    # Explicit global max must win over the delta value when both are passed.
    text = decode_host_task._format_stats_delta(delta, cumulative_callbacks=110, global_max_ns=1234567)
    assert "max_total_us=1234.57" in text
    assert "global_max_total_us=1234.57" in text


def test_window_line_reports_rates_means_and_bounds():
    before = _zero_stats(callbacks=10, total_sum_ns=1000, segments=20, active_pairs=40)
    after = _zero_stats(
        callbacks=14,
        total_sum_ns=5000,
        d2h_sum_ns=400,
        pack_sum_ns=800,
        submit_sum_ns=1600,
        sync_sum_ns=0,
        segments=48,
        active_pairs=108,
        total_max_ns=900,
    )
    after["hist_total"][8] = 4  # 256 ns bucket upper bound
    before["hist_total"][8] = 1
    delta = decode_host_task._stats_delta(after, before)
    text = decode_host_task._format_window(
        delta, elapsed_s=10.0, window_s=5.0, cumulative_callbacks=14, global_max_ns=900
    )
    assert text.startswith("[hisparse][decode_hosttask][window] ")
    assert "elapsed_s=10.0" in text
    assert "window_s=5.00" in text
    assert "callbacks=4" in text
    assert "pairs_per_cb=17.0" in text
    assert "segs_per_cb=7.0" in text
    assert "mean_us(total=1.00 pre=0.10 pack=0.20 submit=0.40 sync=0.00)" in text
    assert "total_p50_us=0.26~" in text
    assert "total_p99_us=0.26~" in text
    assert "global_max_total_us=0.90" in text
    assert "cumulative_callbacks=14" in text
    # No callbacks -> no window line.
    assert decode_host_task._format_window(
        decode_host_task._stats_delta(before, before), 1.0, 1.0, 10, 0
    ) == ""


def test_reporter_loop_emits_window_lines_and_30s_aggregate(monkeypatch):
    """Deterministic loop test: 5 s windows plus the 30 s aggregate."""
    snapshots = [
        _zero_stats(callbacks=0),
        _zero_stats(callbacks=5, total_sum_ns=2500, segments=10, active_pairs=20, total_max_ns=100),
        _zero_stats(
            callbacks=10,
            total_sum_ns=5000,
            segments=20,
            active_pairs=40,
            total_max_ns=500,
        ),
        _zero_stats(
            callbacks=15,
            total_sum_ns=8000,
            segments=30,
            active_pairs=60,
            total_max_ns=500,
        ),
    ]
    reads = {"index": 0}

    def fake_stats():
        index = min(reads["index"], len(snapshots) - 1)
        reads["index"] += 1
        snapshot = snapshots[index]
        # Return copies so the loop cannot mutate the fixtures.
        return {key: (list(value) if isinstance(value, list) else value) for key, value in snapshot.items()}

    class _FakeStop:
        def __init__(self, allowed_waits):
            self.allowed_waits = allowed_waits
            self.waits = 0

        def wait(self, timeout):
            self.waits += 1
            return self.waits > self.allowed_waits

    times = iter([0.0, 5.0, 10.0, 15.0])
    logs = []
    monkeypatch.setattr(decode_host_task, "stats", fake_stats)
    monkeypatch.setattr(decode_host_task.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(
        decode_host_task,
        "logger",
        types.SimpleNamespace(
            debug=lambda *a, **k: None,
            info=lambda message, *a, **k: logs.append(message),
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
            exception=lambda *a, **k: None,
        ),
    )
    decode_host_task._stats_reporter_loop(_FakeStop(3), interval=10.0, window_interval=5.0)
    window_lines = [line for line in logs if "[window]" in line]
    periodic_lines = [line for line in logs if "[periodic]" in line]
    assert len(window_lines) == 3
    assert [re.search(r"elapsed_s=([\d.]+)", line).group(1) for line in window_lines] == ["5.0", "10.0", "15.0"]
    assert "callbacks=5" in window_lines[0] and "cumulative_callbacks=5" in window_lines[0]
    assert "callbacks=5" in window_lines[1] and "cumulative_callbacks=10" in window_lines[1]
    assert "callbacks=5" in window_lines[2] and "cumulative_callbacks=15" in window_lines[2]
    # interval=10 s: one aggregate fires at t=10 and covers the two 5 s windows
    # since the loop's initial snapshot; t=15 is before the next aggregate.
    assert len(periodic_lines) == 1
    assert "callbacks=10" in periodic_lines[0]
    assert "global_max_total_us=0.50" in periodic_lines[0]
    assert "max_total_us=0.50" in periodic_lines[0]
    # The window at t=10 is emitted before the aggregate at t=10.
    assert logs.index(window_lines[1]) < logs.index(periodic_lines[0])


def test_hist_percentile_buckets():
    hist = [0] * decode_host_task._HIST_BUCKETS
    hist[0] = 90  # 1 ns bucket
    hist[10] = 10  # 1024 ns bucket
    assert decode_host_task._hist_percentile(hist, 0.50) == 1
    assert decode_host_task._hist_percentile(hist, 0.95) == 1 << 10
    assert decode_host_task._hist_percentile([0] * 32, 0.5) == 0


def test_prepare_starts_periodic_reporter_only_when_ready(monkeypatch):
    started = []
    monkeypatch.setattr(decode_host_task, "start_stats_reporter", lambda: started.append(True))

    class _Lib:
        def __init__(self, status):
            self.status = status

        def gather_row_decode_host_task_prepare(self, device_index, max_rows, topk, timeout_ms):
            return self.status

    monkeypatch.setattr(decode_host_task, "_library_or_raise", lambda: _Lib(1))
    assert decode_host_task.prepare(0, 4, 8) == 1
    assert started == [True]

    monkeypatch.setattr(decode_host_task, "_library_or_raise", lambda: _Lib(0))
    assert decode_host_task.prepare(0, 4, 8) == 0
    assert started == [True], "a refused prepare must not start the reporter"


def test_quiesce_calls_dma_sync_and_reports_in_flight(monkeypatch):
    calls = []
    monkeypatch.setattr(
        decode_host_task,
        "logger",
        types.SimpleNamespace(
            debug=lambda *a, **k: None,
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
            exception=lambda *a, **k: None,
        ),
    )

    def fake_available():
        return True

    class _Lib:
        def __init__(self, rc):
            self.rc = rc

        def gather_row_decode_host_task_quiesce(self):
            calls.append(self.rc)
            return self.rc

    monkeypatch.setattr(decode_host_task, "available", fake_available)
    monkeypatch.setattr(decode_host_task, "stats", lambda: {"in_flight": 0})
    monkeypatch.setattr(decode_host_task, "_library_or_raise", lambda: _Lib(1))
    assert decode_host_task.quiesce() == 0
    assert calls == [1]

    monkeypatch.setattr(decode_host_task, "_library_or_raise", lambda: _Lib(0))
    monkeypatch.setattr(decode_host_task, "stats", lambda: {"in_flight": 2})
    assert decode_host_task.quiesce() == 2
    assert calls == [1, 0]

    monkeypatch.setattr(decode_host_task, "_library_or_raise", lambda: _Lib(-1))
    monkeypatch.setattr(decode_host_task, "stats", lambda: {"in_flight": 0})
    # OH-01: a failed DMA quiesce is a negative failure, never a silent 0.
    assert decode_host_task.quiesce() < 0
    assert calls == [1, 0, -1]

    # Stats read failure cannot prove the pool is idle -> negative.
    monkeypatch.setattr(decode_host_task, "_library_or_raise", lambda: _Lib(1))

    def _bad_stats():
        raise RuntimeError("stats failed")

    monkeypatch.setattr(decode_host_task, "stats", _bad_stats)
    assert decode_host_task.quiesce() < 0

    # Library quiesce raising is a failure too.
    monkeypatch.setattr(decode_host_task, "stats", lambda: {"in_flight": 0})

    class _RaisingLib:
        def gather_row_decode_host_task_quiesce(self):
            raise RuntimeError("dma quiesce failed")

    monkeypatch.setattr(decode_host_task, "_library_or_raise", lambda: _RaisingLib())
    assert decode_host_task.quiesce() < 0

    # Device synchronize failure cannot prove the device is drained -> negative.
    monkeypatch.setattr(decode_host_task, "_library_or_raise", lambda: _Lib(1))

    def _boom(device=None):
        raise RuntimeError("sync failed")

    monkeypatch.setattr(
        decode_host_task.torch,
        "npu",
        types.SimpleNamespace(is_available=lambda: True, synchronize=_boom),
        raising=False,
    )
    assert decode_host_task.quiesce() < 0


def test_reporter_start_is_idempotent_and_stops():
    decode_host_task.stop_stats_reporter()
    decode_host_task.start_stats_reporter(interval=60.0)
    first = decode_host_task._REPORTER_THREAD
    decode_host_task.start_stats_reporter(interval=60.0)
    assert decode_host_task._REPORTER_THREAD is first
    first_alive = first.is_alive()
    decode_host_task.stop_stats_reporter()
    assert first_alive
    assert decode_host_task._REPORTER_THREAD is None
    assert not first.is_alive()
