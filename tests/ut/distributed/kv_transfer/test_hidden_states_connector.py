# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for the Ascend hidden-state export worker."""

import os
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (
    ExampleHiddenStatesConnectorMetadata,
    PendingSave,
    extract_from_kv_cache,
)

from vllm_ascend.distributed.kv_transfer import hidden_states_connector as hs
from vllm_ascend.distributed.kv_transfer import register_connector


def test_registration(monkeypatch):
    original = object()
    monkeypatch.setattr(KVConnectorFactory, "_registry", {"ExampleHiddenStatesConnector": original})
    register_connector()
    assert KVConnectorFactory._registry["AscendHiddenStatesConnector"]() is hs.AscendHiddenStatesConnector
    assert KVConnectorFactory._registry["ExampleHiddenStatesConnector"] is original


@pytest.fixture
def cpu_staging(monkeypatch):
    # Limit each slice to three BF16 rows. Record allocations and gathers
    # independently so slicing a full gather afterwards cannot pass this test.
    row_bytes = 2 * 3 * 2
    monkeypatch.setattr(hs, "_STAGING_BYTES", 3 * row_bytes)
    empty = torch.empty
    pinned, gathers, events = [], [], []

    def allocate(*args, **kwargs):
        pin = kwargs.pop("pin_memory", False)
        tensor = empty(*args, **kwargs)
        if pin:
            pinned.append(tensor.nbytes)
        return tensor

    def gather(cache, slots, count):
        gathers.append(slots.numel())
        return extract_from_kv_cache(cache, slots, count)

    def event():
        events.append(Mock())
        return events[-1]

    stream = Mock()
    npu = SimpleNamespace(Event=event, Stream=lambda: stream, stream=nullcontext, device=nullcontext)
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(hs, "extract_from_kv_cache", gather)
    return SimpleNamespace(pinned=pinned, gathers=gathers, events=events, stream=stream)


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4, 6, 7, 12])
def test_bounded_gather_preserves_block_order_and_tail(cpu_staging, count):
    cache = torch.arange(72, dtype=torch.bfloat16).reshape(3, 2, 4, 3)
    blocks = [2, 0, 1]
    expected = cache[blocks].transpose(1, 2).reshape(-1, 2, 3)[:count]
    result = hs._copy_hidden_states(cache, blocks, count)
    assert torch.equal(result, expected)
    assert cpu_staging.gathers == [min(3, count - start) for start in range(0, count, 3)]
    assert len(cpu_staging.pinned) == min(2, len(cpu_staging.gathers))
    assert all(size <= hs._STAGING_BYTES for size in cpu_staging.pinned)
    for event in cpu_staging.events:
        event.record.assert_called_once()
        event.synchronize.assert_called_once()


def test_invalid_geometry_before_allocating(cpu_staging):
    with pytest.raises(ValueError, match="block table"):
        hs._copy_hidden_states(torch.zeros(1, 2, 4, 3), [0], 5)
    with pytest.raises(ValueError, match="row exceeds"):
        hs._copy_hidden_states(torch.zeros(1, 2, 4, 5), [0], 1)
    assert not cpu_staging.pinned
    assert not cpu_staging.gathers


@pytest.fixture
def worker(tmp_path):
    connector = object.__new__(hs.AscendHiddenStatesConnector)
    connector._kv_cache = torch.arange(72, dtype=torch.bfloat16).reshape(3, 2, 4, 3)
    connector._is_tp_rank_zero = True
    connector._req_futures = {}
    connector._accumulated_finished_req_ids = set()
    connector.use_lock = True
    path = str(tmp_path / "out.safetensors")
    connector._lock_fds = {"r": os.open(path + ".lock", os.O_CREAT | os.O_WRONLY, 0o600)}
    pending = PendingSave(req_id="r", filename=path, token_ids=torch.arange(7), block_ids=[2, 0])
    metadata = ExampleHiddenStatesConnectorMetadata(pending_saves=[pending])
    connector.has_connector_metadata = lambda: bool(metadata.pending_saves)
    connector._get_connector_metadata = lambda: metadata
    connector._executor = Mock()
    connector._executor.submit.return_value = Future()
    yield connector, metadata
    for fd in connector._lock_fds.values():
        os.close(fd)


def test_export_holds_blocks_until_file_is_ready(worker, cpu_staging):
    connector, metadata = worker
    pending = metadata.pending_saves[0]
    fd = connector._lock_fds["r"]
    assert connector.get_finished({"r"}) == (None, None)
    metadata.pending_saves.clear()
    assert connector.get_finished(set()) == (None, None)
    os.fstat(fd)
    run, *args = connector._executor.submit.call_args.args
    future = connector._executor.submit.return_value
    future.set_result(run(*args))
    cpu_staging.stream.wait_event.assert_called_once_with(cpu_staging.events[0])
    assert connector.get_finished(set()) == ({"r"}, None)
    assert connector.get_finished(set()) == (None, None)
    assert not connector._req_futures
    with pytest.raises(OSError):
        os.fstat(fd)
    saved = load_file(pending.filename)
    assert torch.equal(saved["token_ids"], pending.token_ids)
    assert torch.equal(saved["hidden_states"], connector._kv_cache[[2, 0]].transpose(1, 2).reshape(-1, 2, 3)[:7])


@pytest.mark.parametrize("cancel", [False, True])
def test_failure_releases_lock_and_surfaces_once(worker, cpu_staging, cancel):
    connector, metadata = worker
    fd = connector._lock_fds["r"]
    assert connector.get_finished({"r"}) == (None, None)
    metadata.pending_saves.clear()
    future = connector._executor.submit.return_value
    if cancel:
        future.cancel()
    else:
        future.set_exception(OSError("write failed"))
    with pytest.raises(CancelledError if cancel else OSError):
        connector.get_finished(set())
    with pytest.raises(OSError):
        os.fstat(fd)
    assert connector.get_finished(set()) == (None, None)
    assert not connector._req_futures


def test_abort_and_non_writer(worker, cpu_staging):
    connector, metadata = worker
    connector._is_tp_rank_zero = False
    assert connector.get_finished({"r"}) == (None, None)
    connector._executor.submit.assert_not_called()
    connector._is_tp_rank_zero = True
    metadata.pending_saves.clear()
    assert connector.get_finished({"r"}) == (None, None)
    assert not connector._lock_fds


def test_queued_export_does_not_gather_or_finish_early(worker, cpu_staging, monkeypatch, tmp_path):
    connector, metadata = worker
    first = metadata.pending_saves[0]
    second = PendingSave(
        req_id="s", filename=str(tmp_path / "second.safetensors"), token_ids=torch.arange(4), block_ids=[1]
    )
    metadata.pending_saves.append(second)
    connector._lock_fds["s"] = os.open(second.filename + ".lock", os.O_CREAT | os.O_WRONLY, 0o600)
    entered, release = Event(), Event()
    save_file = hs.save_file

    def pause_first(tensors, path):
        if path == first.filename:
            entered.set()
            assert release.wait(timeout=10)
        save_file(tensors, path)

    monkeypatch.setattr(hs, "save_file", pause_first)
    with ThreadPoolExecutor(max_workers=1) as pool:
        connector._executor = pool
        try:
            assert connector.get_finished({"r", "s"}) == (None, None)
            metadata.pending_saves.clear()
            assert entered.wait(timeout=10)
            assert connector.get_finished(set()) == (None, None)
            assert cpu_staging.gathers == [3, 3, 1]
        finally:
            release.set()
    assert connector.get_finished(set()) == ({"r", "s"}, None)
    assert connector.get_finished(set()) == (None, None)
    assert torch.equal(load_file(second.filename)["hidden_states"], connector._kv_cache[1].transpose(0, 1))


def test_submission_error_closes_precreated_lock(worker, cpu_staging):
    connector, _ = worker
    fd = connector._lock_fds["r"]
    connector._executor.submit.side_effect = RuntimeError("executor stopped")
    with pytest.raises(RuntimeError, match="executor stopped"):
        connector.get_finished({"r"})
    with pytest.raises(OSError):
        os.fstat(fd)
    assert not connector._req_futures


def test_copy_error_drains_stream_before_releasing_blocks(worker, cpu_staging, monkeypatch):
    connector, metadata = worker
    pending = metadata.pending_saves[0]
    monkeypatch.setattr(hs, "extract_from_kv_cache", Mock(side_effect=RuntimeError("gather failed")))
    with pytest.raises(RuntimeError, match="gather failed"):
        hs._export(connector._kv_cache, pending, Mock())
    cpu_staging.stream.synchronize.assert_called_once()
    assert not os.path.exists(pending.filename)
