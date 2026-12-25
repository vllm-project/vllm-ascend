# SPDX-License-Identifier: Apache-2.0
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, call, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker as pw
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector


@pytest.fixture
def dedicated_worker():
    worker = object.__new__(pw.MooncakePullConnectorWorker)
    worker._recving_thread = None
    with patch.object(pw, "global_te") as engine:
        worker.engine = engine.transfer_engine = object()
        engine.registered_buffers = [(32, 128)]
        engine.release_engine_and_registrations.return_value = engine.registered_buffers
        yield worker, engine


@pytest.mark.parametrize("mode", ["request", "batch"])
def test_receive_queue_drained_before_unregister(dedicated_worker, mode, monkeypatch):
    worker, engine = dedicated_worker
    monkeypatch.setattr(pw.torch.npu, "set_device", Mock())
    thread = object.__new__(pw.MooncakePullRecvingThread)
    threading.Thread.__init__(thread, daemon=True)
    thread.device = 0
    thread.engine = worker.engine
    thread.ready_event = threading.Event()
    thread.executor = ThreadPoolExecutor(max_workers=1)
    thread.request_queue = queue.Queue()
    thread._process_next = getattr(thread, "_process_next_" + mode)
    worker._recving_thread = thread

    gate = threading.Event()
    read = thread.executor.submit(gate.wait, 10)

    def unregister():
        assert not thread.is_alive() and read.done() and read.result()

    engine.unregister_buffer.side_effect = unregister
    thread.start()
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert thread.ready_event.wait(3)
            shutdown = pool.submit(worker.close_dedicated_transfer_engine)
            thread.join(3)
            assert not thread.is_alive() and not shutdown.done()
            engine.unregister_buffer.assert_not_called()
        finally:
            gate.set()
        shutdown.result(timeout=3)
    worker.close_dedicated_transfer_engine()
    assert engine.method_calls == [call.unregister_buffer(), call.release_engine_and_registrations()]
    assert worker.engine is None and thread.engine is None and worker._recving_thread is None


def test_other_engine_rejected(dedicated_worker):
    worker, engine = dedicated_worker
    worker.engine = object()
    with pytest.raises(RuntimeError, match="dedicated registered"):
        worker.close_dedicated_transfer_engine()
    engine.unregister_buffer.assert_not_called()
    engine.release_engine_and_registrations.assert_not_called()


def test_unregister_failure_keeps_engine(dedicated_worker):
    worker, engine = dedicated_worker
    engine.unregister_buffer.side_effect = RuntimeError("still registered")
    with pytest.raises(RuntimeError, match="still registered"):
        worker.close_dedicated_transfer_engine()
    assert worker.engine is engine.transfer_engine
    engine.release_engine_and_registrations.assert_not_called()


def test_default_unchanged():
    connector = object.__new__(MooncakePullConnector)
    connector.connector_worker = Mock(spec=pw.MooncakePullConnectorWorker)
    connector.connector_scheduler = None
    connector.kv_transfer_config = Mock(get_from_extra_config={}.get)
    connector.shutdown()
    connector.connector_worker.close_dedicated_transfer_engine.assert_not_called()
