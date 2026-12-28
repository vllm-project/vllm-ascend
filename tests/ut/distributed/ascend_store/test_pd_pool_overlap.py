# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ordering and address contracts for Pool PD."""

from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import cbor2
import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import PoolObject, PoolRange, PoolRangeIndex
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import SharedPoolTransfer
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import _encode_prompt_tokens
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker, _PendingPrefix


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
    worker._pending_prefix = _PendingPrefix(frozenset({"r"}), frozenset({"key"}), frozenset({1}), pending)
    with pytest.raises(RuntimeError, match="publication failed"):
        worker.before_block_reuse(SimpleNamespace(preempted_req_ids={"r"}))
    assert worker._pending_prefix is None


def test_coalescing_respects_registration_and_owner():
    io = MemcacheStoreLayoutIO(Mock())
    io.set_coalesced_write_regions({200: 8, 208: 64}, 0)
    session = SimpleNamespace(plans=[SimpleNamespace(block_id=0)], gvas=[1000])
    rows = [(session, 0, i, PoolRange(owner, 200 + i * 4, i * 4, 4)) for i, owner in enumerate(("k", "k", "k", "v"))]
    assert [list(values) for values in io._write_vectors(rows)] == [[1000, 1008, 1012], [200, 208, 212], [8, 4, 4]]


def test_save_group_flushes_remainder_and_tracks_submitted_owners(monkeypatch):
    monkeypatch.setattr(torch.npu, "Event", Mock)
    transfer = SharedPoolTransfer.__new__(SharedPoolTransfer)
    transfer._pending_count = 0
    transfer._pending_owners = set()
    transfer._pending_sessions = ()
    transfer._group_size = 3
    transfer._sender = Mock()
    transfer._hold_for_prefix = None
    transfer._submitted_owners = set()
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
    assert transfer._submitted_owners == {"a", "b", "b2", "c", "d"}
    first.ready.record.assert_called_once_with()
    last.ready.record.assert_called_once_with()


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
    session = SimpleNamespace(plans=[SimpleNamespace(key="key", block_id=1, segments=[SimpleNamespace(owner="a")])])
    transfer = SimpleNamespace(
        io=io,
        saves=[(SimpleNamespace(req_id="r", event_id=42), session)],
        loads=[],
        _sender=sender,
        _submitted_owners={"a"},
        _flush_save_group=Mock(),
        _drain_prefetch=Mock(),
        completed_events={},
    )
    worker = PoolPDWorker(SimpleNamespace(shared_pool=transfer))
    worker._overlap_prefix = True
    try:
        transfer._submitted_owners = {"other"}
        assert not worker._arm_prefix()
        transfer._submitted_owners = {"a"}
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


@pytest.mark.parametrize("conflict", [None, "key", "block", "load"])
def test_consecutive_prefix_batches(monkeypatch, conflict):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.npu, "Event", Mock)
    t = SharedPoolTransfer.__new__(SharedPoolTransfer)
    t.worker = SimpleNamespace(can_put=True)
    t.step, t.loads, t.saves, t.completed_events = None, [], [], {}
    t.layerwise, t.layer_bundles = True, {}
    t._pending_count, t._pending_owners, t._pending_sessions = 0, set(), ()
    t._sender, t._drain_prefetch = Mock(), Mock()
    t._write_plans = lambda req, seen: (req.plan,)
    t.io = MemcacheStoreLayoutIO(Mock())
    t.io.finish, t.io.abort = Mock(), Mock()
    t.io.backend.batch_is_readable.return_value = [False]
    t.io.backend.batch_alloc.return_value = [1000]
    worker = PoolPDWorker(SimpleNamespace(shared_pool=t, kv_role="kv_producer"))
    worker._enable_overlap = True
    previous = Mock(spec=Future)
    previous.done.return_value = False
    previous.result.return_value = [40]
    worker._pending_prefix = _PendingPrefix(frozenset({"r"}), frozenset({"old"}), frozenset({1}), previous)
    t._hold_for_prefix = []

    def request(rid, key, block):
        plan = PoolObject(key, 8, block, (PoolRange("a", 1000, 0, 8),))
        return SimpleNamespace(
            req_id=rid, plan=plan, can_save=True, published_prompt_end=0, event_id=40 + block, load_spec=None
        )

    first = request("r", "old" if conflict == "key" else "new", 1 if conflict == "block" else 2)
    if conflict == "load":
        first.load_spec = SimpleNamespace(can_load=True)
    pool = SimpleNamespace(requests=[first, request("s", "other", 3)])
    try:
        worker.prepare(SimpleNamespace(pool=pool, tails=[], receives=[], releases=[]))
        if conflict:
            previous.result.assert_called_once_with()
            assert worker._pending_prefix is None
            return
        worker.save_layer("a")
        previous.result.assert_not_called()
        t._sender.add_request.assert_not_called()
        worker.finish()
        previous.result.assert_called_once_with()
        t._sender.add_request.assert_called_once()
        assert worker._pending_prefix.request_ids == {"r", "s"}
        assert worker._pending_prefix.keys == {"new", "other"}
        assert worker._pending_prefix.blocks == {2, 3}
        assert t.completed_events == {40: 1}
        worker.before_block_reuse(SimpleNamespace(finished_req_ids={"s"}, total_num_scheduled_tokens=1))
        assert t.completed_events == {40: 1, 42: 1, 43: 1}
    finally:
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
