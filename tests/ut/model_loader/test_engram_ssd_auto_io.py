# SPDX-License-Identifier: Apache-2.0
import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.model_loader import engram_ssd_calibration as calibration


def launch(budget, seqs, depth, pcp=1, dp=8, tp=1):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, tensor_parallel_size=tp, data_parallel_size=dp
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=budget, max_num_seqs=seqs, max_num_scheduled_tokens=None
        ),
        num_scheduled_spec_tokens=depth,
        speculative_config=None,
    )


def test_row_counts_use_local_scheduler_and_local_hash_columns():
    assert calibration.probe_rows(launch(8192, 32, 0, pcp=8, dp=1), 24) == dict(prefill=24576, decode=768)
    assert calibration.probe_rows(launch(1024, 4, 5), 24) == dict(prefill=24576, decode=576)
    assert calibration.probe_rows(launch(80, 32, 5, tp=2), 24) == dict(prefill=960, decode=936)



def bench(choices):
    time.sleep(0.01)
    return [
        {shape: {"fill_ms": 2.0, "rows_per_layer": n} for shape, n in (("prefill", 8192), ("decode", 64))}
        for _ in choices
    ]


def test_concurrent_first_start_reuse_and_invalid_record(tmp_path):
    identity = {"revision": 1, "rows_per_layer": {"prefill": 8192, "decode": 64}}
    choices = [dict(threads_per_disk=2, queue_depth=q, io_setup_events=128, io_cpu_list=[]) for q in (64, 128)]
    measure = Mock(side_effect=bench)

    def start():
        return calibration.select_persistent(tmp_path, identity, choices, measure)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(lambda _: start(), range(2)))
    assert first == second == choices[0] and measure.call_count == 1
    (path,) = (tmp_path / "io-calibration").glob("*.json")
    modified = path.stat().st_mtime_ns
    assert start() == first and measure.call_count == 1 and path.stat().st_mtime_ns == modified
    path.write_text("{}")
    assert start() == first and measure.call_count == 2
    record = json.loads(path.read_text())
    assert len(record["candidates"]) == 2 and record["selected"] == first
    calibration.select_persistent(tmp_path, dict(identity, revision=2), choices, measure)
    assert len(list(path.parent.glob("*.json"))) == 2


def test_reader_error_does_not_publish(tmp_path):
    choice = dict(threads_per_disk=2, queue_depth=64, io_setup_events=128, io_cpu_list=[])
    with pytest.raises(OSError, match="read failed"):
        calibration.select_persistent(tmp_path, {}, [choice], Mock(side_effect=OSError("read failed")))
    assert not list((tmp_path / "io-calibration").glob("*.json"))


def test_changed_row_receipt_invalidates_cached_and_fresh_measurements(tmp_path):
    choices = [dict(threads_per_disk=2, queue_depth=64)]
    identity = {"rows_per_layer": {"prefill": 8192, "decode": 64}}
    calibration.select_persistent(tmp_path, identity, choices, bench)
    (profile,) = (tmp_path / "io-calibration").glob("*.json")
    record = json.loads(profile.read_text())
    measurements = record["candidates"][0]["measurements"]
    measurements["decode"]["rows_per_layer"] = 63
    profile.write_text(json.dumps(record))
    repeat = Mock(return_value=[measurements])
    with pytest.raises(ValueError, match="row count mismatch for decode"):
        calibration.select_persistent(tmp_path, identity, choices, repeat)
    repeat.assert_called_once_with(choices)
    assert json.loads(profile.read_text()) == record
