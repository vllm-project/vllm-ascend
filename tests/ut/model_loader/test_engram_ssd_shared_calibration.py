# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_ascend.model_loader import engram_ssd_calibration as cal
from vllm_ascend.model_loader import engram_ssd_probe as probe


def test_decode_is_whole_speculative_sequences():
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_scheduled_tokens=12, max_num_batched_tokens=23,
                                                               max_num_seqs=8),
                             parallel_config=SimpleNamespace(tensor_parallel_size=1, prefill_context_parallel_size=1, data_parallel_size=2),
                             num_scheduled_spec_tokens=5, speculative_config=None)
    assert cal.probe_rows(config, 24)["decode"] == 3 * 6 * 24


def test_decode_wins_unless_prefill_exceeds_guard():
    choices = [dict(threads_per_disk=i, queue_depth=128) for i in (4, 8, 16)]
    results = [dict(settings=s, measurements={"decode": {"fill_ms": d}, "prefill": {"fill_ms": p}})
               for s,d,p in zip(choices, [1.0, 1.4, 0.9], [120, 100, 126])]
    assert cal.choose_shared(results) == choices[0]


@pytest.mark.parametrize("cpus", [[], [7, 6]])
def test_partial_manual_affinity_is_preserved(tmp_path, monkeypatch, cpus):
    from vllm_ascend.ascend_config import EngramSSDConfig
    from vllm_ascend.model_loader import engram_ssd_topology

    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32, max_num_seqs=4),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, prefill_context_parallel_size=1, data_parallel_size=2),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=0),
        num_scheduled_spec_tokens=0,
    )
    table = str(tmp_path / "table")
    manifest = tmp_path / "manifest.json"
    source = {"rows": 1000, "weight": {"dtype": "I8"}}
    manifest.write_text(json.dumps(dict(sources=[source, source], layer_row_bases=[0, 1024],
                                        table_inode=42, table_ctime_ns=1)))
    artifact = dict(table_paths=[table], manifest=str(manifest), artifact_version="v1")
    config_fields = dict(threads_per_disk=2, io_cpu_list=cpus)
    worker = EngramSSDConfig(enabled=True, total_host_budget_bytes=2_000_000_000,
                             **config_fields, **artifact)
    monkeypatch.setattr(engram_ssd_topology, "discover_topology", lambda _: {"allowed_cpus": list(range(8))})

    def measure(table, sizes, bases, row_bytes, groups, rows, capacity, choices):
        assert all(c["io_cpu_list"] == cpus and c["threads_per_disk"] == 2 for c in choices)
        assert {c["queue_depth"] for c in choices} == {64, 128, 1024}
        return [{shape: {"rows_per_layer": n, "fill_ms": 1.0} for shape, n in rows.items()}
                for _ in choices]

    monkeypatch.setattr(probe, "measure_shared_candidates", measure)
    def layout_for(row_bytes, io):
        return replace(worker, **io).shared_layout(row_bytes, participants=2, rank_query_rows=768, prefetch_query_rows=768)

    chosen, _ = cal.resolve_io(config, tmp_path, artifact, config_fields, 24, layout_for)
    assert chosen["io_cpu_list"] == cpus


def test_one_open_file_description_per_worker(tmp_path):
    table = tmp_path / "one.bin"
    table.write_bytes(bytes(1 << 20))
    try:
        os.close(os.open(table, os.O_RDONLY | os.O_DIRECT))
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.EOPNOTSUPP):
            pytest.skip("test filesystem does not support O_DIRECT")
        raise
    with probe._engine_class()([str(table)], layer_rows=[1000], layer_bases=[0],
                               threads_per_disk=3, qd=4, io_nr=8):
        fds = sorted(int(p.name) for p in Path("/proc/self/fd").iterdir() if p.resolve() == table)
        assert len(fds) == 3
        for i, fd in enumerate(fds):
            os.lseek(fd, 4096*(i+1), os.SEEK_SET)
        assert [os.lseek(fd, 0, os.SEEK_CUR) for fd in fds] == [4096,8192,12288]
    assert not any(p.resolve() == table for p in Path("/proc/self/fd").iterdir())

def test_calibration_measures_one_serving_window_under_small_ddr(tmp_path, monkeypatch):
    from vllm_ascend.ascend_config import EngramSSDConfig
    from vllm_ascend.model_loader import engram_ssd_topology
    from vllm_ascend.model_loader.engram_ssd_budget import shared_bank_rows

    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=4),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, prefill_context_parallel_size=1, data_parallel_size=8),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=0),
        num_scheduled_spec_tokens=5,
    )
    source = {"rows": 384_000_000, "weight": {"dtype": "I8"}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dict(sources=[source, source], layer_row_bases=[0, 384_000_000],
                                    table_inode=1, table_ctime_ns=1)))
    artifact = dict(table_paths=["table"], manifest=str(path), artifact_version="test")
    options = dict(threads_per_disk=2, io_cpu_list=[])
    worker = EngramSSDConfig(enabled=True, total_host_budget_bytes=128 << 20, **options, **artifact)
    monkeypatch.setattr(engram_ssd_topology, "discover_topology", lambda _: {"allowed_cpus": [0, 1]})
    query, prefetch = shared_bank_rows(config, 24)

    def measure(table, sizes, bases, row_bytes, groups, rows, capacity, choices):
        windows = [replace(worker, **choice).shared_layout(288, participants=8,
                   rank_query_rows=query, prefetch_query_rows=prefetch).window_rows for choice in choices]
        assert rows == {"decode": 4608, "prefill": 8 * min(windows)}
        return [{s: dict(fill_ms=1.0, rows_per_layer=n) for s, n in rows.items()} for _ in choices]

    monkeypatch.setattr(probe, "measure_shared_candidates", measure)
    def layout_for(row_bytes, io):
        return replace(worker, **io).shared_layout(row_bytes, participants=8, rank_query_rows=query, prefetch_query_rows=prefetch)

    cal.resolve_io(config, tmp_path, artifact, options, 24, layout_for)
    stored = json.loads(next((tmp_path / "io-calibration").glob("*.json")).read_text())
    assert stored["identity"]["requested_rows_per_layer"]["prefill"] == 8192 * 24 * 8
