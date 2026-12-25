# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ordering, placement and address contracts for Pool PD."""

import sys
from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import cbor2
import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import PoolObject, PoolRange, PoolRangeIndex
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import SharedPoolTransfer
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import _encode_prompt_tokens
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker


@pytest.mark.parametrize("tokens", [[0, 23], [24, 255], [256, 65535], [65536, 2**32 - 1]])
def test_fixed_width_prompt_tokens_preserve_cbor_identity(tokens):
    assert _encode_prompt_tokens(tokens) == b"".join(cbor2.dumps(i, canonical=True) for i in tokens)


@pytest.mark.parametrize("size", [True, 0, 65, 1.5])
def test_reject_invalid_save_group_size(size):
    with pytest.raises(ValueError, match="producer_save_layers"):
        PoolPDWorker(SimpleNamespace(shared_pool=Mock()), extra_config={"producer_save_layers": size})


def test_preemption_joins_pending_prefix_before_reusing_pages():
    worker = PoolPDWorker(SimpleNamespace(shared_pool=Mock()))
    pending = Future()
    pending.set_exception(RuntimeError("publication failed"))
    worker._pending_prefix = ("r", frozenset({"key"}), pending)
    with pytest.raises(RuntimeError, match="publication failed"):
        worker.before_block_reuse(SimpleNamespace(preempted_req_ids={"r"}))
    assert worker._pending_prefix is None


def test_retry_only_unallocated_objects(monkeypatch):
    monkeypatch.setitem(sys.modules, "memcache_hybrid", SimpleNamespace(ReplicateConfig=SimpleNamespace))
    store = Mock()
    store.get_local_service_id.return_value = 5
    ssd = (1 << 64) - 1
    store.batch_alloc.side_effect = [[11, 0, ssd, 0], [23, 0]]
    backend = SimpleNamespace(store=store, ensure_initialized=Mock(), _prefer_local_allocation=True)
    result = MemcacheBackend.batch_alloc(backend, ["a", "b", "c", "d"], [1, 2, 3, 4], 5000)
    assert result == [11, 23, ssd, 0]
    local, fallback = store.batch_alloc.call_args_list
    assert local.args[-1].preferredLocalServiceIDs == [5]
    assert fallback.args == (["b", "d"], [2, 4], 1, 5000)


def test_one_writer_per_replicated_mla_object():
    transfer = SharedPoolTransfer.__new__(SharedPoolTransfer)
    transfer.worker = SimpleNamespace(tp_size=8, tp_rank=0)
    transfer._balance_mla_writes = True
    transfer._mla_candidates = transfer._mla_selected = 0
    layout = SimpleNamespace(mla=True, local_tp=1, store_tp=1, key=lambda _, digest: "model:" + digest)
    assert transfer._rotate_mla(layout)
    selected = set()
    for digest in ("full", "partial_1535", "draft", "next"):
        writers = []
        for rank in range(8):
            layout.writer_rank = rank
            if transfer.owns_mla_digest(layout, digest):
                writers.append(rank)
                assert transfer.owns_mla_digest(layout, digest)
        assert len(writers) == 1
        selected.update(writers)
    assert len(selected) > 1
    layout.mla = False
    assert not transfer._rotate_mla(layout)


def test_coalescing_respects_registration_and_owner():
    io = MemcacheStoreLayoutIO(Mock())
    io.set_coalesced_write_regions({200: 8, 208: 64}, 0)
    session = SimpleNamespace(plans=[SimpleNamespace(block_id=0)], gvas=[1000])
    rows = [(session, 0, i, PoolRange(owner, 200 + i * 4, i * 4, 4)) for i, owner in enumerate(("k", "k", "k", "v"))]
    assert [list(values) for values in io._write_vectors(rows)] == [[1000, 1008, 1012], [200, 208, 212], [8, 4, 4]]


def test_save_group_flushes_remainder_and_guards_all_owners(monkeypatch):
    monkeypatch.setattr(torch.npu, "Event", Mock)
    transfer = SharedPoolTransfer.__new__(SharedPoolTransfer)
    transfer._pending_count = 0
    transfer._pending_owners = set()
    transfer._pending_sessions = ()
    transfer._group_size = 3
    transfer._sender = Mock()
    transfer._hold_for_prefix = None
    transfer._read_done = {}
    transfer.layer_bundles = {"b": ("b", "b2")}
    transfer.saves = []
    transfer.io = Mock()
    session = Mock()
    for owner in ("a", "b", "c", "d"):
        transfer.save_layer(owner, [session])
    assert transfer._sender.add_request.call_count == 1
    transfer._flush_save_group()
    first, last = [call.args[0] for call in transfer._sender.add_request.call_args_list]
    assert first.owners == {"a", "b", "b2", "c"}
    assert last.owners == {"d"}
    previous = Mock(spec=Future)
    previous.done.return_value = False
    transfer._guarded_reads = previous, transfer._read_done
    assert transfer._read_done["b"] is transfer._read_done["b2"] is first.consumed
    assert transfer._read_done["d"] is last.consumed
    first.consumed.set()
    transfer._wait_for_previous_reads("b")
    previous.result.assert_not_called()
    assert not last.consumed.is_set()
    transfer._wait_for_previous_reads("missing")
    previous.result.assert_called_once_with()


@pytest.mark.parametrize("fail", [False, True])
def test_prefix_publication_controls_completion_and_next_send(fail):
    drained = Event()
    sender = Mock()

    def drain():
        if not drained.wait(5):
            raise TimeoutError("test did not release sender")
        if fail:
            raise RuntimeError("send failed")

    sender.drain.side_effect = drain
    io = MemcacheStoreLayoutIO(Mock())
    io._references = {"key": 1}
    io.finish, io.abort = Mock(), Mock()
    session = SimpleNamespace(plans=[SimpleNamespace(key="key", segments=[SimpleNamespace(owner="a")])])
    transfer = SimpleNamespace(
        io=io,
        saves=[(SimpleNamespace(req_id="r", event_id=42), session)],
        loads=[],
        _sender=sender,
        _read_done={"a": Event()},
        _flush_save_group=Mock(),
        _drain_prefetch=Mock(),
        completed_events={},
    )
    worker = PoolPDWorker(SimpleNamespace(shared_pool=transfer))
    worker._overlap_prefix = True
    try:
        assert worker._arm_prefix()
        assert transfer.io._references == {} and io._references == {"key": 1}
        transfer._hold_for_prefix.append("next")
        callback = Mock()
        output = SimpleNamespace(take_kv_transfer_results=callback)
        worker.bind_prefix_output(output)
        io.finish.assert_not_called()
        sender.add_request.assert_not_called()
        assert transfer.completed_events == {}
        drained.set()
        if fail:
            with pytest.raises(RuntimeError, match="send failed"):
                output.take_kv_transfer_results(None)
            with pytest.raises(RuntimeError, match="send failed"):
                worker._join_prefix()
            callback.assert_not_called()
            sender.add_request.assert_not_called()
            assert transfer.completed_events == {}
        else:
            output.take_kv_transfer_results(None)
            worker._join_prefix()
            callback.assert_called_once_with(None)
            io.finish.assert_called_once_with(session)
            assert transfer.completed_events == {42: 1}
            sender.add_request.assert_called_once_with("next")
        io.abort.assert_called_once_with(session)
    finally:
        drained.set()
        if worker._publisher is not None:
            worker._publisher.shutdown(wait=True)


def test_restore_binds_only_indexed_ranges():
    io = MemcacheStoreLayoutIO(Mock())
    io.backend.get.return_value = [0, 0]
    worker = PoolPDWorker(SimpleNamespace(shared_pool=SimpleNamespace(io=io)))
    parts = (PoolRange("k", 1000, 0, 8, 64), PoolRange("v", 2000, 8, 16, 128))
    index = PoolRangeIndex.from_owners(part.owner for part in parts)
    worker._plans = Mock(return_value=[PoolObject("indexed", 24, 5, parts, index), PoolObject("fixed", 24, 5, parts)])
    worker._release_handoff = Mock()
    request = SimpleNamespace(request_id="r", cache_tokens=131071, load_error=None, handoff_schema=None)
    worker._restore(request)
    io.backend.get.assert_called_once_with(["indexed", "fixed"], [[1320, 2640], [1000, 2000]], [[8, 16], [8, 16]])
    worker._release_handoff.assert_called_once_with(request)
