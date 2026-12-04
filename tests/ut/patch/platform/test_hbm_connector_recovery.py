# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Recovery ordering across PD transport and a shared pool store."""

import queue
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from .test_hbm_recovery_contract import load_method

SENTINEL = "vllm_ascend/worker/sentinel/npu_worker_sentinel.py"
PD = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_hybrid_connector.py"
POOL = "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py"
BACKEND = "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/mooncake_backend.py"


def test_receive_can_exit_after_device_stop():
    prepare = load_method(PD, "MooncakeConnectorWorker", "release_transfer_resources")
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
    prepare.__globals__["time"] = time
    events = []
    old_engine, new_engine = object(), object()
    store = NS(engine=old_engine, close=lambda: events.append("close_store"))
    backend = NS(store=store, local_seg="old:123", _store_initialized=True, _store_init_lock=threading.Lock())
    backend.close = lambda: close(backend)
    engine_manager = NS(transfer_engine=None)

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
    pd = NS(side_channel_host="host", restore_transfer_resources=lambda: events.append("bind_pd"))
    prepare(pool, 1)
    assert backend.store is None
    restore.__globals__.update(global_te=engine_manager, get_ip=lambda: "host")
    sentinel = NS(
        _recovery_regions=[(100, 20)],
        _recovery_connectors=[pool, pd],
        worker=NS(model_runner=NS()),
    )
    restore(sentinel)
    assert backend.store.engine is new_engine
    assert events == [
        "close_store",
        "create_engine",
        "register",
        "bind_pd",
        "create_store",
        "pool_buffers",
        "pool_threads",
    ]


def test_healthy_graph_wait_has_no_recovery_deadline(monkeypatch):
    import sys

    wait = load_method("vllm_ascend/compilation/acl_graph.py", "ACLGraphWrapper", "_synchronize_before_replay")
    stream = NS(query=Mock(side_effect=[False, False, True]))
    check = Mock()
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.worker.sentinel.npu_worker_sentinel", NS(raise_if_worker_faulted=check)
    )
    wait.__globals__.update(
        torch=NS(npu=NS(current_stream=lambda: stream)),
        time=NS(sleep=Mock(), monotonic=Mock(side_effect=AssertionError("No elapsed-time fault inference"))),
        _FT_STREAM_POLL_INTERVAL_SEC=0.001,
    )
    wait(NS(vllm_config=NS(parallel_config=NS(enable_fault_tolerance=True))))
    assert check.call_count == 2
    stream.query.side_effect = [False]
    check.side_effect = RuntimeError("confirmed fault")
    with pytest.raises(RuntimeError, match="confirmed fault"):
        wait(NS(vllm_config=NS(parallel_config=NS(enable_fault_tolerance=True))))
