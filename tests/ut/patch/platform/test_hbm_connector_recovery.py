# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Recovery ordering across PD transport and a shared pool store."""

import logging
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import make_dataclass, replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import msgspec
import pytest

from .test_hbm_recovery_contract import load_method

SENTINEL = "vllm_ascend/worker/sentinel/npu_worker_sentinel.py"
PD = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py"
BACKEND = "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py"


def test_receive_can_exit_after_device_stop():
    prepare = load_method(SENTINEL, None, "_release_receiver_transfers")
    release = load_method(SENTINEL, None, "release_mooncake_transfer_resources")
    release.__globals__.update(threading=threading, time=time)
    prepare.__globals__.update(release_mooncake_transfer_resources=release)
    pending = queue.Queue()
    pending.put("inflight")
    stopped = threading.Event()

    def transfer():
        stopped.wait()
        pending.get()
        pending.task_done()

    thread = threading.Thread(target=transfer)
    thread.start()
    recv = NS(request_queue=pending, executor=Mock(), engine=object())
    worker = NS(kv_recv_thread=recv, engine=recv.engine, te_rpc_port=123)
    release.__globals__["global_te"] = NS(transfer_engine=worker.engine)
    stopped.set()
    prepare(worker, 1)
    thread.join(timeout=1)
    assert not thread.is_alive()
    assert worker.engine is recv.engine is None
    recv.executor.shutdown.assert_called_once_with(wait=True)


def test_pool_does_not_close_store_with_live_transfer():
    prepare = load_method(SENTINEL, None, "_release_pool_transfers")
    prepare.__globals__["time"] = time
    transfer = Mock()
    transfer.is_alive.return_value = True
    worker = NS(kv_send_thread=transfer, kv_recv_thread=None, m_store=Mock())
    with pytest.raises(RuntimeError, match="did not exit"):
        prepare(worker, 0)
    transfer.stop.assert_called_once()
    worker.m_store.close.assert_not_called()


def test_pool_close_releases_shared_engine_and_rebinds():
    close = load_method(BACKEND, "MooncakeBackend", "close")
    prepare = load_method(SENTINEL, None, "_release_pool_transfers")
    finish = load_method(SENTINEL, None, "_restore_pool_transfers")
    restore = load_method(SENTINEL, "WorkerSentinel", "_restore_kv_connector_after_retry")
    release = load_method(SENTINEL, "WorkerSentinel", "_release_kv_transfer_resources")
    prepare.__globals__["time"] = time
    events = []
    old_engine, new_engine = object(), object()
    store = NS(engine=old_engine, close=lambda: events.append("close_store"))
    backend = NS(store=store, local_seg="old:123", _store_initialized=True, _store_init_lock=threading.Lock())
    backend.close = lambda: close(backend)
    engine_manager = NS(transfer_engine=old_engine, initialization_args=("host", None))

    def release_engine():
        assert backend.store is None
        events.append("release_engine")
        engine_manager.transfer_engine = None
        return [(100, 20)]

    engine_manager.release_engine_and_registrations = release_engine

    def create_engine(*args, **kwargs):
        assert args == ("host", None) and not kwargs
        events.append("create_engine")
        engine_manager.transfer_engine = new_engine

    def initialize_store():
        assert backend.store is None
        backend.store = NS(engine=engine_manager.transfer_engine)
        events.append("create_store")

    engine_manager.get_transfer_engine = create_engine
    engine_manager.register_buffer = lambda *args: events.append("register")
    backend.ensure_initialized = initialize_store
    pool = NS(kv_send_thread=None, kv_recv_thread=None, m_store=backend, kv_caches={})
    pool._registered_buffers = [(100, 20)]
    backend.register_buffer = lambda buffers: events.append("pool_buffers")
    pool._start_kv_transfer_threads = lambda: events.append("pool_threads")
    pool.restore_transfer_resources = lambda: finish(pool)
    pool.release_transfer_resources = lambda timeout: prepare(pool, timeout)
    pd = NS(
        side_channel_host="host",
        release_transfer_resources=lambda timeout: events.append("release_pd"),
        restore_transfer_resources=lambda: events.append("bind_pd"),
    )
    release.__globals__.update(
        global_te=engine_manager,
        _transfer_recovery_handlers=lambda worker: (
            lambda w, timeout: w.release_transfer_resources(timeout),
            lambda w: w.restore_transfer_resources(),
        ),
    )
    restore.__globals__.update(
        global_te=engine_manager,
        get_ip=lambda: "host",
        _transfer_recovery_handlers=release.__globals__["_transfer_recovery_handlers"],
    )
    sentinel = NS(
        _recovery_connector_workers=lambda **kwargs: [pool, pd],
        worker=NS(model_runner=NS()),
        device=NS(index=0),
    )
    release(sentinel, 1)
    assert sentinel._recovery_regions == [(100, 20)]
    restore(sentinel)
    assert backend.store.engine is new_engine
    assert events == [
        "close_store",
        "release_pd",
        "release_engine",
        "create_engine",
        "register",
        "bind_pd",
        "create_store",
        "pool_buffers",
        "pool_threads",
    ]


def test_stopped_pool_drops_previous_save_batch():
    prepare = load_method(SENTINEL, None, "_release_pool_transfers")
    prepare.__globals__["time"] = time
    transfer = Mock()
    transfer.is_alive.return_value = False
    worker = NS(kv_send_thread=transfer, kv_recv_thread=None, m_store=Mock(), _previous_save_batch=object())
    prepare(worker, 1)
    worker.m_store.close.assert_called_once()
    assert worker._previous_save_batch is None
    assert worker.kv_send_thread is None
    assert not worker._transfer_threads_started


V1 = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py"
V2 = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_worker.py"


@pytest.mark.parametrize("path", [PD, V1, V2])
@pytest.mark.parametrize("producer", [False, True])
def test_pd_recovery_rebinds_engine_and_endpoint(path, producer, monkeypatch):
    kind = {PD: "hybrid", V1: "v1", V2: "pull"}[path]
    release = load_method(SENTINEL, None, f"_release_{'pull' if path == V2 else 'receiver'}_transfers")
    restore = load_method(SENTINEL, None, f"_restore_{kind}_transfers")
    tracker_factory = Mock()
    monkeypatch.setitem(sys.modules, path.removesuffix(".py").replace("/", "."), NS(KVCacheTaskTracker=tracker_factory))
    old, new = object(), NS(get_rpc_port=lambda: 456)
    manager = NS(transfer_engine=old)
    helpers = {
        name: load_method(SENTINEL, None, name)
        for name in (
            "release_mooncake_transfer_resources",
            "restore_mooncake_transfer_resources",
            "_restore_receiver_transfers",
        )
    }
    for helper in helpers.values():
        helper.__globals__.update(threading=threading, time=time, global_te=manager)
    for method in (release, restore, helpers["_restore_receiver_transfers"]):
        method.__globals__.update(
            helpers,
            ThreadPoolExecutor=ThreadPoolExecutor,
            MOONCAKE_RECEIVE_MAX_WORKERS=2,
            torch=NS(npu=NS(set_device=lambda _: None)),
            replace=replace,
        )
    recv = (
        None
        if producer
        else NS(
            engine=old,
            request_queue=queue.Queue(),
            executor=ThreadPoolExecutor(1),
            device=0,
            kv_caches={"k": [NS(device=0)]},
            request_task_counts={"old": 1},
            finished_request_markers={"old"},
            pending_reformat={"old": [7]},
            pending_reformat_lock=threading.Lock(),
            proc_not_transfer_request={"old": False},
            proc_not_transfer_request_lock=threading.Lock(),
            failed_recv_requests={"old"},
            invalid_block_ids={7},
            remote_metadata={"old": 1},
            remote_tp_rank_groups={},
            remote_layer_index_pairs={},
            get_and_clear_finished_requests=Mock(),
            get_and_clear_invalid_block_ids=Mock(),
        )
    )
    metadata = make_dataclass("Metadata", [("te_rpc_port", int)], frozen=path == V2)(123)
    worker = NS(
        engine=old,
        kv_recv_thread=recv,
        _recving_thread=recv,
        xfer_handshake_metadata=metadata,
        transfer_metadata=metadata,
        vllm_config=NS(),
        _get_transfer_max_workers=lambda _: 1,
    )
    release(worker, 1)
    assert worker.engine is None
    if recv is not None:
        assert recv.engine is None
    manager.transfer_engine = new
    restore(worker)
    assert worker.engine is new and worker.xfer_handshake_metadata.te_rpc_port == 456
    if path == V2:
        assert metadata.te_rpc_port == 123
    if recv is not None:
        assert recv.engine is new
        if path != V2:
            assert not recv.request_task_counts and not recv.finished_request_markers
            assert not recv.proc_not_transfer_request
            if path == V1:
                assert not recv.pending_reformat
            assert recv.task_tracker is tracker_factory.return_value
            assert recv.failed_recv_requests == (set() if path == V1 else {"old"})
            assert recv.invalid_block_ids == (set() if path == V1 else {7})
        assert recv.executor.submit(lambda: "new request").result(timeout=1) == "new request"
        recv.executor.shutdown()


def test_executor_timeout_does_not_release_live_engine():
    release = load_method(SENTINEL, None, "release_mooncake_transfer_resources")
    old = object()
    release.__globals__.update(threading=threading, time=time, global_te=NS(transfer_engine=old))
    done = threading.Event()
    with ThreadPoolExecutor(1) as executor:
        executor.submit(done.wait)
        recv = NS(engine=old, request_queue=queue.Queue(), executor=executor)
        worker = NS(engine=old)
        try:
            with pytest.raises(RuntimeError, match="executor did not exit"):
                release(worker, recv, 0.01)
            assert worker.engine is old and recv.engine is old
        finally:
            done.set()


@pytest.mark.parametrize("ft", [False, True])
def test_pull_uses_cached_peer_endpoint_with_or_without_ft(ft):
    fetch = load_method(V2, "MooncakePullRecvingThread", "_get_remote_metadata")
    old, new = NS(te_rpc_port=123), NS(te_rpc_port=456)
    receive = Mock(return_value=b"new metadata")
    fetch.__globals__.update(
        zmq=Mock(),
        zmq_ctx=lambda *_: nullcontext(Mock()),
        make_zmq_path=lambda *_: "peer",
        ensure_zmq_send=Mock(),
        ensure_zmq_recv=receive,
    )
    recv = NS(
        remote_metadata={"peer": old},
        remote_metadata_lock=threading.Lock(),
        remote_tp_rank_groups={},
        remote_layer_index_pairs={},
        vllm_config=NS(parallel_config=NS(enable_fault_tolerance=ft)),
        encoder=Mock(),
        decoder=NS(decode=lambda _: new),
        _validate_remote_metadata=Mock(),
        _build_remote_transfer_layout=lambda _: ({}, {}),
    )
    assert fetch(recv, "peer", "host", 1234) is old
    receive.assert_not_called()
    recv.remote_metadata.clear()
    assert fetch(recv, "peer", "host", 1234) is new
    receive.assert_called_once()


def test_recovery_updates_existing_scheduler_metadata_service():
    path = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py"
    update = load_method(path, "MooncakePullConnectorScheduler", "set_xfer_handshake_metadata_from_workers")
    service = NS(update_metadata=Mock())
    scheduler = NS(kv_transfer_config=NS(is_kv_producer=True), _sending_thread=service)
    metadata = {0: NS(te_rpc_port=456)}
    update(scheduler, metadata)
    service.update_metadata.assert_called_once_with(metadata)
    assert scheduler._sending_thread is service


@pytest.mark.parametrize("path", [PD, V1])
def test_producer_handshake_publishes_changed_port(path):
    serve = load_method(path, "KVCacheSendingThread", "run_busy_loop")
    serve.__globals__.update(msgspec=msgspec, logging=logging, GET_META_MSG=b"get_meta_msg")
    producer = NS(metadata={"te_rpc_port": 123})
    query = [b"client", b"", msgspec.msgpack.encode((b"get_meta_msg",))]
    sock = Mock()
    sock.recv_multipart.side_effect = [query, query, SystemExit()]
    ports = []

    def reply(frames):
        ports.append(msgspec.msgpack.decode(frames[-1])["te_rpc_port"])
        producer.metadata["te_rpc_port"] = 456

    sock.send_multipart.side_effect = reply
    with pytest.raises(SystemExit):
        serve(producer, sock)
    assert ports == [123, 456]


def test_scheduler_publishes_new_metadata_as_complete_snapshot():
    path = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_scheduler.py"
    update = load_method(path, "MooncakeMetadataThread", "update_metadata")
    update.__globals__.update(msgspec=msgspec, MooncakeTransferMetadataGroups=dict)
    service = NS(
        engine_id="p",
        host="host",
        port=100,
        pp_size=1,
        pcp_size=1,
        dcp_size=1,
        tp_size=1,
        use_kv_pp=False,
        _merge_metadata_by_pp_rank=lambda value: value,
    )
    update(service, {0: {"te_rpc_port": 123}})
    old = service.encoded_metadata
    update(service, {0: {"te_rpc_port": 456}})
    assert msgspec.msgpack.decode(old)["metadata_by_pp_rank"][0]["te_rpc_port"] == 123
    assert msgspec.msgpack.decode(service.encoded_metadata)["metadata_by_pp_rank"][0]["te_rpc_port"] == 456


@pytest.mark.parametrize(
    "kind,module,name",
    [
        ("hybrid", "kv_p2p.mooncake_hybrid_connector", "MooncakeConnectorWorker"),
        ("v1", "kv_p2p.mooncake_connector", "MooncakeConnectorWorker"),
        ("pull", "kv_p2p.mooncake.pull_worker", "MooncakePullConnectorWorker"),
        ("pool", "kv_pool.ascend_store.pool_worker", "BaseKVPoolWorker"),
    ],
)
def test_recovery_dispatch_preserves_supported_types(kind, module, name, monkeypatch):
    dispatch = load_method(SENTINEL, None, "_transfer_recovery_handlers")
    module = "vllm_ascend.distributed.kv_transfer." + module
    cls = type(name, (), {"__module__": module})
    monkeypatch.setitem(sys.modules, module, NS(**{name: cls}))
    handlers = (object(), object())
    release_kind = "receiver" if kind in ("hybrid", "v1") else kind
    dispatch.__globals__.update(
        {f"_release_{release_kind}_transfers": handlers[0], f"_restore_{kind}_transfers": handlers[1]}
    )
    assert dispatch(object(), require_supported=False) is None
    assert dispatch(cls()) == handlers
    subclass = type("Variant", (cls,), {})
    if kind == "pool":
        assert dispatch(subclass()) == handlers
    else:
        with pytest.raises(RuntimeError, match="unsupported"):
            dispatch(subclass())
    with pytest.raises(RuntimeError, match="unsupported"):
        dispatch(NS())


@pytest.mark.parametrize("ft", [False, True])
@pytest.mark.parametrize("refreshed", [False, True])
def test_failed_pull_invalidates_only_its_snapshot_without_retry(ft, refreshed):
    import numpy as np

    execute = load_method(V2, "MooncakePullRecvingThread", "_execute_tp_transfer_bucket")
    invalidate = load_method(
        "vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py",
        None,
        "invalidate_cached_metadata",
    )
    snapshot = NS(engine_id="peer")
    cached = NS(engine_id="peer") if refreshed else snapshot
    transfer = Mock(return_value=-1)
    post_read = Mock()
    execute.__globals__.update(
        time=time,
        concat_uint64_chunks=lambda _: np.array([1], dtype=np.uint64),
        batch_transfer_sync_read=transfer,
        invalidate_cached_metadata=invalidate,
    )
    recv = NS(
        engine=object(),
        vllm_config=NS(parallel_config=NS(enable_fault_tolerance=ft)),
        remote_metadata={"peer": cached},
        remote_metadata_lock=threading.Lock(),
        _append_spec_transfer_addresses=Mock(return_value=post_read),
    )
    metadata = NS(metadata_by_pcp_rank={0: NS(metadata_by_tp_rank={0: NS(local_ip="host", te_rpc_port=123)})})
    with pytest.raises(RuntimeError, match="KV transfer failed"):
        execute(recv, 0, 0, 0, 1, 1, 1, metadata, {0: {(0, 0): [("R", [1], [2])]}}, snapshot)
    transfer.assert_called_once()
    post_read.assert_not_called()
    if ft and not refreshed:
        assert "peer" not in recv.remote_metadata
    else:
        assert recv.remote_metadata["peer"] is cached


@pytest.mark.parametrize("path", [PD, V1])
def test_abort_clears_producer_tracker_and_ignores_late_done(path):
    clear = load_method(SENTINEL, "WorkerSentinel", "clear_cancelled_transfer_requests")
    complete = load_method(path, "KVCacheTaskTracker", "update_done_task_count")
    tracker = NS(
        done_task_lock=threading.Lock(),
        reqs_to_process={"old"},
        finished_requests={"done"},
        delayed_free_requests={"old": 0},
    )
    sender = NS(task_tracker=tracker, recovery_lock=threading.Lock(), port_send_num={"old": 1})
    sentinel = NS(_recovery_connector_workers=lambda **kwargs: [NS(kv_send_thread=sender)])
    clear(sentinel)
    tracker.update_done_task_count = lambda req_id: complete(tracker, req_id)
    serve = load_method(path, "KVCacheSendingThread", "run_busy_loop")
    serve.__globals__.update(
        msgspec=msgspec, logging=logging, zmq=Mock(), GET_META_MSG=b"get_meta_msg", DONE_RECVING_MSG=b"done_recving_msg"
    )
    sender.metadata = {}
    sender.tp_rank = sender.pp_rank = sender.pcp_rank = 0
    sender.tp_size = sender.pcp_size = 1
    sender.side_channel_port = 123
    sock = Mock()
    sock.recv_multipart.side_effect = [
        [b"client", b"", msgspec.msgpack.encode((b"done_recving_msg", "old", {123: {"num": 2}}))],
        SystemExit(),
    ]
    with pytest.raises(SystemExit):
        serve(sender, sock)
    assert sock.send_multipart.call_args.args[0][-1] == b"ACK"
    assert not tracker.finished_requests and not tracker.reqs_to_process
    assert not tracker.delayed_free_requests and not sender.port_send_num
