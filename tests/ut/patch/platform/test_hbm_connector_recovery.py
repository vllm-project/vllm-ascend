# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Recovery ordering across PD transport and a shared pool store."""

import ast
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

from .test_hbm_recovery_contract import ROOT, load_method

SENTINEL = "vllm_ascend/worker/sentinel/mooncake_recovery.py"
PD = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py"
BACKEND = "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py"
BASE = "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/base.py"


@pytest.mark.parametrize("alive", [False, True])
def test_pool_closes_store_only_after_transfers_exit(alive):
    prepare = load_method(SENTINEL, None, "_release_pool_transfers")
    prepare.__globals__["time"] = time
    transfer = Mock()
    transfer.is_alive.return_value = alive
    worker = NS(kv_send_thread=transfer, kv_recv_thread=None, m_store=Mock(), _previous_save_batch=object())
    if alive:
        with pytest.raises(RuntimeError, match="did not exit"):
            prepare(worker, 0)
        worker.m_store.release_for_recovery.assert_not_called()
    else:
        prepare(worker, 1)
        worker.m_store.release_for_recovery.assert_called_once()
        assert worker._previous_save_batch is worker.kv_send_thread is None
        assert not worker._transfer_threads_started
    transfer.stop.assert_called_once()


def test_normal_shutdown_does_not_native_close_mooncake_store():
    backend_tree = ast.parse((ROOT / BACKEND).read_text())
    backend = next(
        node for node in backend_tree.body if isinstance(node, ast.ClassDef) and node.name == "MooncakeBackend"
    )
    backend_methods = {node.name for node in backend.body if isinstance(node, ast.FunctionDef)}
    assert "release_for_recovery" in backend_methods
    assert "close" not in backend_methods

    base_tree = ast.parse((ROOT / BASE).read_text())
    base = next(node for node in base_tree.body if isinstance(node, ast.ClassDef) and node.name == "Backend")
    release = next(
        node for node in base.body if isinstance(node, ast.FunctionDef) and node.name == "release_for_recovery"
    )
    assert "self.close()" in ast.unparse(release)


def test_pool_close_releases_shared_engine_and_rebinds():
    release = load_method(BACKEND, "MooncakeBackend", "release_for_recovery")
    release_pool = load_method(SENTINEL, None, "_release_pool_transfers")
    restore_pool = load_method(SENTINEL, None, "_restore_pool_transfers")
    release_pool.__globals__["time"] = time
    calls = Mock()
    backend = NS(
        store=calls.store,
        _store_init_lock=threading.Lock(),
        _registered_regions={100: 20},
        _released_regions={100},
    )
    calls.store.close.return_value = None
    backend.release_for_recovery = lambda: release(backend)
    manager = calls.manager
    manager.initialization_args = ("host", None)
    manager.release_engine_and_registrations.return_value = [(100, 20)]

    def create_engine(*args):
        assert backend.store is None  # No store client may retain the old engine.
        manager.transfer_engine = object()

    def initialize_store():
        backend.store = NS(engine=manager.transfer_engine)

    manager.get_transfer_engine.side_effect = create_engine
    backend.ensure_initialized = calls.initialize_store
    calls.initialize_store.side_effect = initialize_store
    backend.register_buffer = calls.register_pool
    pool = NS(kv_send_thread=None, kv_recv_thread=None, m_store=backend, _registered_buffers=[(100, 20)])
    pool._start_kv_transfer_threads = calls.start_pool
    pd = object()
    for name in ("release_kv_transfer_resources", "restore_kv_transfer_resources"):
        method = load_method(SENTINEL, None, name)
        method.__globals__.update(
            global_te=manager,
            clear_cancelled_transfer_requests=calls.clear_old_tasks,
            _transfer_recovery_handlers=lambda worker: (
                (release_pool, restore_pool) if worker is pool else (calls.release_pd, calls.restore_pd)
            ),
        )
        if name.startswith("release"):
            regions = method([pool, pd], 1)
            assert not backend._registered_regions and not backend._released_regions
        else:
            method(NS(), [pool, pd], regions)
    assert backend.store.engine is manager.transfer_engine
    manager.get_transfer_engine.assert_called_once_with("host", None)
    manager.register_buffer.assert_called_once_with([100], [20])
    assert [call[0] for call in calls.mock_calls] == [
        "store.close",
        "release_pd",
        "clear_old_tasks",
        "manager.release_engine_and_registrations",
        "manager.get_transfer_engine",
        "manager.register_buffer",
        "restore_pd",
        "initialize_store",
        "register_pool",
        "start_pool",
    ]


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
            "_reset_receiver_state",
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
        remote_tp_rank_groups={"peer": {}},
        remote_layer_index_pairs={"peer": {}},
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
    metadata = NS(
        layer_dcp_sizes=[1], metadata_by_pcp_rank={0: NS(metadata_by_tp_rank={0: NS(local_ip="host", te_rpc_port=123)})}
    )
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
    clear = load_method(SENTINEL, None, "clear_cancelled_transfer_requests")
    complete = load_method(path, "KVCacheTaskTracker", "update_done_task_count")
    tracker = NS(
        done_task_lock=threading.Lock(),
        reqs_to_process={"old"},
        finished_requests={"done"},
        delayed_free_requests={"old": 0},
    )
    sender = NS(task_tracker=tracker, recovery_lock=threading.Lock(), port_send_num={"old": 1})
    clear([NS(kv_send_thread=sender)])
    tracker.update_done_task_count = lambda req_id: complete(tracker, req_id)
    serve = load_method(path, "KVCacheSendingThread", "run_busy_loop")
    serve.__globals__.update(
        msgspec=msgspec, logging=logging, zmq=Mock(), GET_META_MSG=b"get_meta_msg", DONE_RECVING_MSG=b"done_recving_msg"
    )
    sender.metadata = {"te_rpc_port": 123}
    sender.tp_rank = sender.pp_rank = sender.pcp_rank = 0
    sender.tp_size = sender.pcp_size = 1
    sender.side_channel_port = 123
    sock = Mock()
    query = [b"client", b"", msgspec.msgpack.encode((b"get_meta_msg",))]
    sock.recv_multipart.side_effect = [
        query,
        [b"client", b"", msgspec.msgpack.encode((b"done_recving_msg", "old", {123: {"num": 2}}))],
        query,
        SystemExit(),
    ]
    replies = []

    def reply(frames, **kwargs):
        replies.append(frames[-1])
        sender.metadata["te_rpc_port"] = 456

    sock.send_multipart.side_effect = reply
    with pytest.raises(SystemExit):
        serve(sender, sock)
    assert [msgspec.msgpack.decode(replies[i])["te_rpc_port"] for i in (0, 2)] == [123, 456]
    assert replies[1] == b"ACK"
    assert not tracker.finished_requests and not tracker.reqs_to_process
    assert not tracker.delayed_free_requests and not sender.port_send_num


def test_sfa_override_accepts_pull_metadata_snapshot():
    execute = load_method(
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_sfa/worker.py",
        "MooncakeSFAPullRecvingThread",
        "_execute_tp_transfer_bucket",
    )
    receiver = NS(_create_transfer_targets=Mock(return_value={}), _append_additional_reads=Mock())
    requests: dict[str, object] = {}
    execute(receiver, 0, 0, 0, 1, 1, 1, NS(), {}, metadata_snapshot=NS(), requests=requests)
    assert receiver._append_additional_reads.call_args.args[4] is requests


@pytest.mark.parametrize("enabled,kv_uce", [(False, True), (True, False), (True, True)])
def test_transport_reuse_requires_opt_in_and_kv_uce(enabled, kv_uce):
    release = load_method(
        "vllm_ascend/worker/sentinel/npu_worker_sentinel.py", "WorkerSentinel", "_release_kv_transfer_resources"
    )
    recovery = Mock()
    connectors = [object()]
    recovery.get_connector_workers.return_value = connectors
    release.__globals__["mooncake_recovery"] = recovery
    config = NS(get_from_extra_config=lambda key, default: {"reuse_kv_transport_on_uce": enabled}.get(key, default))
    worker = NS(model_runner=Mock(), vllm_config=NS(kv_transfer_config=config))
    result = release(NS(worker=worker), 5, is_kv_uce=kv_uce)
    if enabled and kv_uce:
        recovery.drain_for_reuse.assert_called_once_with(connectors, 5)
        recovery.release_kv_transfer_resources.assert_not_called()
        assert result == ([], [])
        restore = load_method(SENTINEL, None, "restore_kv_transfer_resources")
        restore(worker.model_runner, *result)
        worker.model_runner.kv_connector.set_disabled.assert_called_once_with(False)
    else:
        recovery.drain_for_reuse.assert_not_called()
        recovery.release_kv_transfer_resources.assert_called_once_with(connectors, 5)


@pytest.mark.parametrize("blocked", [None, "queue", "handler", "store", "unsupported"])
def test_drain_for_reuse_preserves_transport_and_fences_callbacks(blocked):
    drain = load_method(SENTINEL, None, "drain_for_reuse")
    wait = load_method(SENTINEL, None, "_wait_for_idle")
    wait.__globals__["time"] = time
    engine, executor, tracker = object(), object(), NS()
    recv = NS(
        request_queue=queue.Queue(),
        is_alive=lambda: True,
        engine=engine,
        executor=executor,
        active_peer_request_handlers={"peer"} if blocked == "handler" else set(),
        peer_request_queues_lock=threading.Lock(),
        task_tracker=tracker,
        request_task_counts={"old": 1},
        finished_request_markers={"old"},
        proc_not_transfer_request={"old": True},
        proc_not_transfer_request_lock=threading.Lock(),
    )
    if blocked == "queue":
        recv.request_queue.put("pending")
    pd = NS(kv_send_thread=None, kv_recv_thread=recv, engine=engine, te_rpc_port=123)
    sender = Mock(request_queue=queue.Queue())
    del sender.task_tracker
    sender.is_alive.return_value = blocked != "store"
    pool = NS(
        kv_send_thread=sender,
        kv_recv_thread=None,
        m_store=Mock(),
        backend_name="mooncake",
        shared_pool=None,
        use_layerwise=blocked == "unsupported",
        _previous_save_batch=object(),
        _invalid_block_ids_lock=threading.Lock(),
        _failed_requests={"old"},
        _invalid_block_ids={1},
    )
    hybrid_restore, pool_restore = object(), object()
    drain.__globals__.update(
        time=time,
        global_te=NS(transfer_engine=engine),
        _wait_for_idle=wait,
        _reset_receiver_state=load_method(SENTINEL, None, "_reset_receiver_state"),
        _restore_hybrid_transfers=hybrid_restore,
        _restore_pool_transfers=pool_restore,
        _transfer_recovery_handlers=lambda w: (None, pool_restore if w is pool else hybrid_restore),
        clear_cancelled_transfer_requests=load_method(SENTINEL, None, "clear_cancelled_transfer_requests"),
    )
    if blocked:
        with pytest.raises(RuntimeError, match="Timed out|stopped|non-layerwise"):
            drain([pool, pd], 0)
        assert recv.task_tracker is tracker
    else:
        drain([pool, pd], 0)
        assert recv.task_tracker is not tracker
        assert not recv.request_task_counts and not recv.finished_request_markers and not recv.proc_not_transfer_request
        assert pool._previous_save_batch is None and not pool._failed_requests and not pool._invalid_block_ids
        sender.reset_after_drain.assert_called_once_with()
    assert pd.engine is recv.engine is engine and pd.te_rpc_port == 123 and recv.executor is executor
    pool.m_store.release_for_recovery.assert_not_called()
    sender.stop.assert_not_called()
