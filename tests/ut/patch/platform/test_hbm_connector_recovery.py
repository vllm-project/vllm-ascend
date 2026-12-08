# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""PD transport recovery ordering and endpoint publication."""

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


@pytest.mark.parametrize(
    "kind,module,name",
    [
        ("hybrid", "kv_p2p.mooncake_hybrid_connector", "MooncakeConnectorWorker"),
        ("v1", "kv_p2p.mooncake_connector", "MooncakeConnectorWorker"),
        ("pull", "kv_p2p.mooncake.pull_worker", "MooncakePullConnectorWorker"),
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
    assert dispatch(cls()) == handlers
    subclass = type("Variant", (cls,), {})
    if kind == "pool":
        assert dispatch(subclass()) == handlers
    else:
        with pytest.raises(RuntimeError, match="unsupported"):
            dispatch(subclass())
    with pytest.raises(RuntimeError, match="unsupported"):
        dispatch(NS())
