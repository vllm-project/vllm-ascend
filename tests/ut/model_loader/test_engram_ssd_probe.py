# SPDX-License-Identifier: Apache-2.0
import errno
import importlib.util
import os
from pathlib import Path
from statistics import median

import pytest


@pytest.fixture
def probe():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/model_loader/engram_ssd_probe.py"
    spec = importlib.util.spec_from_file_location("ssd_probe_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(probe, cpus=(10, 12), **overrides):
    args = dict(
        table="table.bin",
        sizes=[97, 113],
        bases=[0, 128],
        row_bytes=264,
        groups=2,
        rows={"prefill": 7, "decode": 2},
        capacity=128,
        choices=[dict(threads_per_disk=1, queue_depth=q, io_setup_events=4, io_cpu_list=list(cpus)) for q in (2, 4)],
    )
    return probe.measure_shared_candidates(**(args | overrides))


def observe_engines(monkeypatch, probe, *, lose_completion=False):
    engines = []

    class Engine:
        def __init__(self, table_paths, qd, **kwargs):
            self.calls = []
            self.qd = qd
            self.closed = False
            engines.append(self)

        def bind_workers(self, cpus):
            self.cpus = tuple(cpus)

        def fill(self, ids, slots, codes, scales, *, layer):
            assert layer == 0
            assert len(set(slots)) == len(slots) and all(0 <= s < len(codes) for s in slots)
            assert codes.shape == (128, 256) and scales.shape == (128, 8)
            self.calls.append((tuple(ids), tuple(slots)))
            return {"rows": len(ids), "wall_ms": len(ids) * 0.1}

        def stats(self):
            n = len(self.calls[-1][0])
            missing = int(lose_completion and self.cpus == (12,))
            return {"rows": n, "ge_events": n - missing, "fails": 0, "stale_events": 0, "poisoned": 0}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True

    monkeypatch.setattr(probe, "_engine_class", lambda: Engine)
    return engines


def test_concurrent_groups_replay_the_same_single_fill_across_candidates(monkeypatch, probe):
    engines = observe_engines(monkeypatch, probe)
    results = measure(probe)
    for result in results:
        for name, group_rows in (("prefill", 7), ("decode", 2)):
            entry = result[name]
            assert entry["rows_per_layer"] == group_rows
            assert len(entry["samples_ms"]) == 3
            assert entry["fill_ms"] == median(entry["samples_ms"]) > 0
    assert all(e.closed for e in engines)
    for e in engines:
        assert [len(ids) for ids, _ in e.calls] == [7, 2]
        assert all(0 <= row < 97 for ids, _ in e.calls for row in ids)
    streams = {
        (cpus, q): {tuple(e.calls) for e in engines if e.cpus == cpus and e.qd == q}
        for cpus in [(10,), (12,)]
        for q in [2, 4]
    }
    assert streams[(10,), 2] == streams[(10,), 4]
    assert streams[(12,), 2] == streams[(12,), 4]
    assert streams[(10,), 2] != streams[(12,), 2]


def test_missing_native_completion_aborts_peers_and_closes_all(monkeypatch, probe):
    engines = observe_engines(monkeypatch, probe, lose_completion=True)
    with pytest.raises(RuntimeError, match="Incomplete shared"):
        measure(probe)
    assert len(engines) == 2 and all(engine.closed for engine in engines)


@pytest.mark.parametrize("row_bytes", [264, 288])
def test_real_direct_reads_native_completions(tmp_path, probe, row_bytes):
    package = Path(probe.__file__).resolve().parents[1]
    if not (package / "libengram_ssd.so").exists():
        pytest.skip("requires the built Engram native reader")
    packed = tmp_path / "packed.bin"
    packed.write_bytes(bytes(4096 * 32))
    try:
        fd = os.open(packed, os.O_RDONLY | os.O_DIRECT)
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.EOPNOTSUPP):
            pytest.skip("temporary filesystem does not support O_DIRECT")
        raise
    os.close(fd)
    results = measure(probe, table=str(packed), row_bytes=row_bytes, cpus=[], rows={"prefill": 7, "decode": 0})
    for result in results:
        assert result["prefill"]["rows_per_layer"] == 7
        assert all(t > 0 for t in result["prefill"]["samples_ms"])
        assert result["decode"]["samples_ms"] == [0.0] * 3
