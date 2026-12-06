# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Recovery ordering across PD transport and a shared pool store."""

import logging
import queue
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
ENGINE_SOURCE = "vllm_ascend/distributed/kv_transfer/utils/mooncake_transfer_engine.py"

POOL = "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py"
BACKEND = "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py"


def test_receive_can_exit_after_device_stop():
    prepare = load_method(PD, "MooncakeConnectorWorker", "release_transfer_resources")
    release = load_method(ENGINE_SOURCE, None, "release_mooncake_transfer_resources")
    release.__globals__.update(threading=threading, time=time)
    prepare.__globals__.update(release_mooncake_transfer_resources=release, MooncakeConnectorWorker=NS)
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
    prepare = load_method(POOL, "BaseKVPoolWorker", "release_transfer_resources")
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
    prepare = load_method(POOL, "BaseKVPoolWorker", "release_transfer_resources")
    finish = load_method(POOL, "BaseKVPoolWorker", "restore_transfer_resources")
    restore = load_method(SENTINEL, "WorkerSentinel", "_restore_kv_connector_after_retry")
    release = load_method(SENTINEL, "WorkerSentinel", "_release_kv_transfer_resources")
    prepare.__globals__["time"] = time
    events = []
    old_engine, new_engine = object(), object()
    store = NS(engine=old_engine, close=lambda: events.append("close_store"))
    backend = NS(store=store, local_seg="old:123", _store_initialized=True, _store_init_lock=threading.Lock())
    backend.close = lambda: close(backend)
    engine_manager = NS(transfer_engine=old_engine)

    def release_engine():
        assert backend.store is None
        events.append("release_engine")
        engine_manager.transfer_engine = None
        return [(100, 20)]

    engine_manager.release_engine_and_registrations = release_engine

    def create_engine(*args, **kwargs):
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
    release.__globals__["global_te"] = engine_manager
    restore.__globals__.update(global_te=engine_manager, get_ip=lambda: "host")
    sentinel = NS(
        _recovery_connector_workers=lambda: [pool, pd],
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
    prepare = load_method(POOL, "BaseKVPoolWorker", "release_transfer_resources")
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


@pytest.mark.parametrize(
    "path,cls", [(PD, "MooncakeConnectorWorker"), (V1, "MooncakeConnectorWorker"), (V2, "MooncakePullConnectorWorker")]
)
@pytest.mark.parametrize("producer", [False, True])
def test_pd_recovery_rebinds_engine_and_endpoint(path, cls, producer):
    release = load_method(path, cls, "release_transfer_resources")
    restore = load_method(path, cls, "restore_transfer_resources")
    old, new = object(), NS(get_rpc_port=lambda: 456)
    manager = NS(transfer_engine=old)
    helpers = {
        name: load_method(ENGINE_SOURCE, None, name)
        for name in ("release_mooncake_transfer_resources", "restore_mooncake_transfer_resources")
    }
    for helper in helpers.values():
        helper.__globals__.update(threading=threading, time=time, global_te=manager)
    for method in (release, restore):
        method.__globals__.update(
            helpers,
            ThreadPoolExecutor=ThreadPoolExecutor,
            torch=NS(npu=NS(set_device=lambda _: None)),
            KVCacheTaskTracker=Mock(),
            replace=replace,
            MooncakePullConnectorWorker=NS,
            MooncakeConnectorWorker=NS,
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
            request_task_counts={},
            finished_request_markers=set(),
            failed_recv_requests=set(),
            invalid_block_ids=set(),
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
        assert recv.executor.submit(lambda: "new request").result(timeout=1) == "new request"
        recv.executor.shutdown()


def test_executor_timeout_does_not_release_live_engine():
    release = load_method(ENGINE_SOURCE, None, "release_mooncake_transfer_resources")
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
def test_pull_refreshes_cached_peer_endpoint_only_with_ft(ft):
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
        remote_tp_rank_groups={},
        remote_layer_index_pairs={},
        vllm_config=NS(parallel_config=NS(enable_fault_tolerance=ft)),
        encoder=Mock(),
        decoder=NS(decode=lambda _: new),
        _validate_remote_metadata=Mock(),
        _build_remote_transfer_layout=lambda _: ({}, {}),
    )
    assert fetch(recv, "peer", "host", 1234) is (new if ft else old)
    assert receive.call_count == int(ft)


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
