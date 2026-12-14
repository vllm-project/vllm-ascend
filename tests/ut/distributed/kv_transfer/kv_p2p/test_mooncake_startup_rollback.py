"""Startup rollback + thread fatal-error tests for the mooncake connectors."""

import contextlib
import queue
import threading
import types
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p import (
    mooncake_connector as pull_connector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p import (
    mooncake_layerwise_connector as layerwise_connector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.base import worker as base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import threads as layerwise_threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as layerwise_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import threads as pull_threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import worker as pull_worker
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE


def _expire_startup_timeout(monkeypatch):
    clock = MagicMock()
    clock.time.side_effect = [0.0, base_worker.KV_CACHE_THREAD_STARTUP_TIMEOUT_SECONDS + 1.0]
    monkeypatch.setattr(base_worker, "time", clock)


def _make_worker(module):
    if module is pull_worker:
        worker = object.__new__(pull_connector.MooncakeConnectorWorker)
        worker.kv_recv_thread = worker.kv_send_thread = None
    else:
        worker = object.__new__(layerwise_connector.MooncakeLayerwiseConnectorWorker)
        worker.kv_recv_layer_thread = worker.kv_send_layer_thread = None
        worker._registered_engine_buffers = []
    worker._shutdown_lock = threading.Lock()
    worker.engine_id = "test"
    worker._registered_kv_buffers = []
    return worker


def test_startup_timeout_constants_are_five_minutes():
    assert pull_connector.KV_CACHE_THREAD_STARTUP_TIMEOUT_SECONDS == 5 * 60
    assert layerwise_connector.KV_CACHE_THREAD_STARTUP_TIMEOUT_SECONDS == 5 * 60


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker], ids=["pull", "layerwise"])
def test_wait_until_ready_ready_path_does_not_rollback(module):
    worker = _make_worker(module)
    worker.shutdown = MagicMock(wraps=worker.shutdown)
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = True
    ready_event = threading.Event()
    ready_event.set()

    worker._wait_until_ready(thread, ready_event)

    worker.shutdown.assert_not_called()


@pytest.mark.parametrize(
    "module, alive, message",
    [
        pytest.param(pull_worker, False, "KV Cache sending/receiving thread failed to start.", id="pull-exit"),
        pytest.param(layerwise_worker, False, "KV Cache layer thread failed to start.", id="layerwise-exit"),
        pytest.param(pull_worker, True, "Timeout waiting for KV Cache thread to be ready.", id="pull-timeout"),
        pytest.param(
            layerwise_worker, True, "Timeout waiting for KV Cache layer thread to be ready.", id="layerwise-timeout"
        ),
    ],
)
def test_wait_until_ready_failure_rolls_back(monkeypatch, module, alive, message):
    worker = _make_worker(module)
    worker.shutdown = MagicMock(wraps=worker.shutdown)
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = alive
    if alive:
        _expire_startup_timeout(monkeypatch)

    with pytest.raises(RuntimeError) as excinfo:
        worker._wait_until_ready(thread, threading.Event())

    assert str(excinfo.value) == message
    worker.shutdown.assert_called_once_with()


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker], ids=["pull", "layerwise"])
@pytest.mark.parametrize(
    "alive, failed",
    [
        pytest.param(False, False, id="exited"),
        pytest.param(False, True, id="exited-with-error"),
        pytest.param(True, True, id="alive-with-error"),
    ],
)
def test_ready_signal_does_not_hide_thread_failure(module, alive, failed):
    worker = _make_worker(module)
    worker.shutdown = MagicMock(wraps=worker.shutdown)
    worker._rollback_registration = MagicMock()
    error = RuntimeError("transfer loop failed") if failed else None
    thread = MagicMock(fatal_error=error)
    thread.is_alive.return_value = alive
    ready_event = threading.Event()
    ready_event.set()

    with pytest.raises(RuntimeError, match="failed to start") as excinfo:
        worker._wait_until_ready(thread, ready_event)

    assert excinfo.value.__cause__ is error
    worker.shutdown.assert_called_once_with()
    worker._rollback_registration.assert_called_once_with()


def test_pull_get_thread_fatal_error():
    worker = _make_worker(pull_worker)
    assert worker.get_thread_fatal_error() is None

    worker.kv_recv_thread = MagicMock(fatal_error=None)
    worker.kv_send_thread = MagicMock(fatal_error=None)
    assert worker.get_thread_fatal_error() is None

    send_error = RuntimeError("send fatal")
    worker.kv_send_thread = MagicMock(fatal_error=send_error)
    assert worker.get_thread_fatal_error() is send_error

    recv_error = RuntimeError("recv fatal")
    worker.kv_recv_thread = MagicMock(fatal_error=recv_error)
    assert worker.get_thread_fatal_error() is recv_error


def test_layerwise_get_thread_fatal_error():
    worker = _make_worker(layerwise_worker)
    worker.kv_send_layer_thread = types.SimpleNamespace(fatal_error=None)
    assert worker.get_thread_fatal_error() is None

    fatal = RuntimeError("layer fatal")
    worker.kv_recv_layer_thread = types.SimpleNamespace(fatal_error=fatal)
    assert worker.get_thread_fatal_error() is fatal


def test_pull_sending_thread_run_records_fatal_error(monkeypatch):
    monkeypatch.setattr(pull_threads, "pull_handshake_port", lambda **kwargs: 12345)
    monkeypatch.setattr(pull_threads, "make_zmq_path", lambda *args: "tcp://127.0.0.1:12345")
    monkeypatch.setattr(pull_threads, "zmq_ctx", MagicMock(side_effect=RuntimeError("zmq setup failed")))

    thread = pull_connector.KVCacheSendingThread.__new__(pull_connector.KVCacheSendingThread)
    thread.tp_rank = 0
    thread.pp_rank = 0
    thread.pcp_rank = 0
    thread.pcp_size = 1
    thread.side_channel_port = 30000
    thread.side_channel_host = "127.0.0.1"
    thread.tp_size = 1
    thread.ready_event = threading.Event()
    thread.fatal_error = None

    thread.run()

    assert isinstance(thread.fatal_error, RuntimeError)
    assert str(thread.fatal_error) == "zmq setup failed"


def test_layerwise_sending_thread_run_records_fatal_error(monkeypatch):
    monkeypatch.setattr(layerwise_threads, "get_world_group", lambda: types.SimpleNamespace(local_rank=0))
    monkeypatch.setattr(
        layerwise_threads,
        "torch",
        types.SimpleNamespace(
            device=lambda name: name,
            npu=types.SimpleNamespace(set_device=lambda device: None),
        ),
    )

    thread = layerwise_connector.KVCacheSendingLayerThread.__new__(layerwise_connector.KVCacheSendingLayerThread)
    thread._stop_event = threading.Event()
    thread.ready_event = threading.Event()
    thread.send_queue = MagicMock()
    thread.send_queue.get.side_effect = RuntimeError("queue broke")
    thread.send_queue.get_nowait.side_effect = queue.Empty
    thread._handle_request = MagicMock()
    thread.fatal_error = None

    with pytest.raises(RuntimeError) as excinfo:
        thread.run()

    assert str(excinfo.value) == "queue broke"
    assert thread.fatal_error is excinfo.value
    assert thread.ready_event.is_set()
    thread._handle_request.assert_not_called()


def _make_registered_global_te(ptrs=(0x1000, 0x2000)):
    """Real GlobalTE with a fake native engine, registered by this test only."""
    engine = MagicMock()
    engine.register_memory.return_value = 0
    engine.unregister_memory.return_value = 0
    fake_te = GlobalTE()
    fake_te.transfer_engine = engine
    fake_te.register_buffer(list(ptrs), [16] * len(ptrs))
    assert fake_te.registered_buffers == [(ptr, 16) for ptr in ptrs]
    assert not fake_te._unregistered_ptrs
    return fake_te, engine


def test_pull_startup_failure_rolls_back_this_registration(monkeypatch):
    fake_te, engine = _make_registered_global_te()
    unregister_spy = MagicMock(wraps=fake_te.release_buffers)
    monkeypatch.setattr(fake_te, "release_buffers", unregister_spy)
    monkeypatch.setattr(pull_worker, "global_te", fake_te)
    worker = _make_worker(pull_worker)
    worker._registered_kv_buffers = [(0x1000, 16), (0x2000, 16)]
    worker.shutdown = MagicMock(wraps=worker.shutdown)
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = False

    with pytest.raises(RuntimeError, match="failed to start"):
        worker._wait_until_ready(thread, threading.Event())

    worker.shutdown.assert_called_once_with()
    assert worker._registered_kv_buffers == []
    assert not fake_te.registered_buffers
    assert unregister_spy.call_count == 1
    assert engine.unregister_memory.call_args_list == [call(0x1000), call(0x2000)]

    worker._rollback_registered_kv_buffer()  # idempotent: no second unregister
    assert engine.unregister_memory.call_count == 2


def test_pull_rollback_skips_registration_owned_elsewhere(monkeypatch):
    fake_te, engine = _make_registered_global_te()
    monkeypatch.setattr(pull_worker, "global_te", fake_te)
    worker = _make_worker(pull_worker)

    worker._rollback_registered_kv_buffer()
    worker._rollback_registered_kv_buffer()

    engine.unregister_memory.assert_not_called()
    assert fake_te.registered_buffers == [(0x1000, 16), (0x2000, 16)]
    assert not fake_te._unregistered_ptrs


def test_layerwise_startup_failure_rolls_back_this_registration(monkeypatch):
    fake_te, te_engine = _make_registered_global_te((0x5000,))
    unregister_spy = MagicMock(wraps=fake_te.release_buffers)
    monkeypatch.setattr(fake_te, "release_buffers", unregister_spy)
    monkeypatch.setattr(layerwise_worker, "global_te", fake_te)
    engine = MagicMock()
    engine.unregister_memory.return_value = 0
    worker = _make_worker(layerwise_worker)
    worker.engine = engine
    worker._registered_engine_buffers = [0x3000, 0x4000]
    worker._registered_kv_buffers = list(fake_te.registered_buffers)
    worker.shutdown = MagicMock(wraps=worker.shutdown)
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = False

    with pytest.raises(RuntimeError, match="failed to start"):
        worker._wait_until_ready(thread, threading.Event())

    worker.shutdown.assert_called_once_with()
    assert engine.unregister_memory.call_args_list == [call(0x4000), call(0x3000)]
    assert te_engine.unregister_memory.call_args_list == [call(0x5000)]
    assert worker._registered_engine_buffers == []
    assert worker._registered_kv_buffers == []
    assert not fake_te.registered_buffers
    assert unregister_spy.call_count == 1

    worker._rollback_registered_memory()  # idempotent: no second unregister
    assert engine.unregister_memory.call_count == 2
    assert te_engine.unregister_memory.call_count == 1


def test_layerwise_rollback_tolerates_unregister_failures(monkeypatch):
    fake_te, te_engine = _make_registered_global_te((0x5000,))
    monkeypatch.setattr(layerwise_worker, "global_te", fake_te)
    engine = MagicMock()
    engine.unregister_memory.side_effect = [RuntimeError("engine unregister failed"), 1]
    worker = _make_worker(layerwise_worker)
    worker.engine = engine
    worker._registered_engine_buffers = [0x3000, 0x4000]
    worker._registered_kv_buffers = list(fake_te.registered_buffers)

    worker._rollback_registered_memory()  # best effort: logs, never raises

    assert engine.unregister_memory.call_args_list == [call(0x4000), call(0x3000)]
    assert te_engine.unregister_memory.call_args_list == [call(0x5000)]
    assert worker._registered_engine_buffers == [0x3000, 0x4000]
    assert worker._registered_kv_buffers == []
    assert not fake_te.registered_buffers

    engine.unregister_memory.side_effect = None
    engine.unregister_memory.return_value = 0
    worker._rollback_registered_memory()
    assert worker._registered_engine_buffers == []
    assert engine.unregister_memory.call_args_list == [call(0x4000), call(0x3000)] * 2
    te_engine.unregister_memory.assert_called_once_with(0x5000)


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker], ids=["pull-recv", "layerwise-send"])
def test_rollback_runs_after_threads_stop(monkeypatch, module):
    worker = _make_worker(module)
    worker._registered_kv_buffers = [(0x1000, 16), (0x2000, 16)]
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = False
    if module is pull_worker:
        worker.kv_recv_thread = thread
    else:
        worker.kv_send_layer_thread = thread

    teardown = MagicMock()
    thread.stop = teardown.stop
    thread.join = teardown.join
    teardown.release_buffers.return_value = []
    monkeypatch.setattr(module, "global_te", teardown)

    with pytest.raises(RuntimeError, match="failed to start"):
        worker._wait_until_ready(thread, threading.Event())

    # Unregistering disconnects peers, so the transfer thread must be joined first.
    assert teardown.mock_calls == [
        call.stop(),
        call.join(timeout=base_worker.SHUTDOWN_JOIN_TIMEOUT_SECONDS),
        call.release_buffers([(0x1000, 16), (0x2000, 16)]),
    ]


class _TransferThread(threading.Thread):
    """Real start/join semantics with explicit control of transfer completion."""

    def __init__(self):
        super().__init__()
        self.stopped = threading.Event()
        self.release = threading.Event()
        self.executor = MagicMock()
        self.remote_socket_pool = MagicMock()

    def run(self):
        self.release.wait(timeout=5)

    def stop(self):
        self.stopped.set()


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker])
def test_unstarted_thread_allows_registration_rollback(monkeypatch, module):
    registry, engine = _make_registered_global_te()
    monkeypatch.setattr(module, "global_te", registry)
    thread = _TransferThread()
    worker = _make_worker(module)
    if module is pull_worker:
        worker.kv_recv_thread = thread
    else:
        worker.kv_recv_layer_thread = thread
        del worker.kv_send_layer_thread  # Startup failed before creating the send thread.
        worker._registered_engine_buffers = [0x3000]
        worker.engine = engine
    worker._registered_kv_buffers = list(registry.registered_buffers)

    # A failed Thread.start leaves ident unset and join() raises. Creating
    # a separate thread for executor cleanup would also fail in this case.
    with patch.object(threading.Thread, "start", side_effect=RuntimeError("can't start new thread")):
        with pytest.raises(RuntimeError, match="can't start new thread"):
            worker._start_transfer_thread(thread)
        worker.shutdown()
        worker._rollback_registration()
    assert not registry.registered_buffers
    if module is pull_worker:
        thread.executor.shutdown.assert_called_once_with(wait=True)
        thread.remote_socket_pool.close.assert_called_once_with()
    else:
        assert not worker._registered_engine_buffers
    with pytest.raises(RuntimeError, match="after shutdown"):
        worker._start_transfer_thread(thread)
    assert thread.ident is None


def test_concurrent_shutdown_blocks_startup_rollback_until_join(monkeypatch):
    registry, engine = _make_registered_global_te()
    monkeypatch.setattr(pull_worker, "global_te", registry)
    worker = _make_worker(pull_worker)
    worker._registered_kv_buffers = list(registry.registered_buffers)
    transfer = _TransferThread()
    worker.kv_send_thread = transfer
    worker._start_transfer_thread(transfer)
    shutdown = threading.Thread(target=worker.shutdown)
    attempted, returned = threading.Event(), threading.Event()

    def startup_cleanup():
        attempted.set()
        worker.shutdown()
        worker._rollback_registration()
        returned.set()

    cleanup = threading.Thread(target=startup_cleanup)
    shutdown.start()
    try:
        assert transfer.stopped.wait(2)
        cleanup.start()
        assert attempted.wait(2)
        assert not returned.wait(0.05)
        engine.unregister_memory.assert_not_called()
    finally:
        transfer.release.set()
        shutdown.join(timeout=2)
        if cleanup.ident is not None:
            cleanup.join(timeout=2)
    assert not transfer.is_alive()
    assert returned.is_set()
    assert not registry.registered_buffers


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker], ids=["pull", "layerwise"])
@pytest.mark.parametrize("owned", [True, False], ids=["own-registration", "foreign-registration"])
def test_claim_kv_buffer_registration(monkeypatch, module, owned):
    worker = _make_worker(module)
    regions = types.SimpleNamespace(ptrs=[0x1000, 0x2000], lengths=[16, 32])
    claimed = [(0x1000, 16), (0x2000, 32)] if owned else []
    registry = MagicMock()
    registry.register_buffer.side_effect = [owned, False]
    monkeypatch.setattr(base_worker, "global_te", registry)

    worker._claim_kv_buffer_registration(regions)
    assert worker._registered_kv_buffers == claimed
    registry.register_buffer.assert_called_once_with([0x1000, 0x2000], [16, 32])

    # A repeated claim must preserve the original ownership.
    worker._claim_kv_buffer_registration(regions)
    assert worker._registered_kv_buffers == claimed
    assert registry.register_buffer.call_count == 2


def test_layerwise_create_kv_buffer_failure_records_only_successful_registrations(monkeypatch):
    engine = MagicMock()
    engine.register_memory.side_effect = [0, 1]
    engine.unregister_memory.return_value = 0
    fake_global_te = MagicMock()
    fake_global_te.release_buffers.return_value = []
    monkeypatch.setattr(layerwise_worker, "global_te", fake_global_te)
    worker = _make_worker(layerwise_worker)
    worker.engine = engine
    worker.pd_head_ratio = 1
    worker.enable_kv_quant = False
    worker.enable_c8_quant = False
    worker._registered_kv_buffers = [(0x1000, 16), (0x2000, 16)]
    # Native registration requires 2 MiB aligned addresses.
    worker.k_buffer = MagicMock(data_ptr=lambda: 0x200000, numel=lambda: 8, element_size=lambda: 2)
    worker.v_buffer = MagicMock(data_ptr=lambda: 0x400000, numel=lambda: 8, element_size=lambda: 2)

    with pytest.raises(RuntimeError, match="memory registration failed"):
        worker.create_kv_buffer((object(), object()))

    assert engine.register_memory.call_args_list == [call(0x200000, 16), call(0x400000, 16)]
    assert worker._registered_engine_buffers == [0x200000]

    worker._rollback_registered_memory()

    assert engine.unregister_memory.call_args_list == [call(0x200000)]
    assert fake_global_te.release_buffers.call_count == 1
    assert worker._registered_engine_buffers == []
    assert worker._registered_kv_buffers == []


def test_layerwise_post_registration_failure_rolls_back_and_shuts_down(monkeypatch):
    """The layerwise startup guard covers create_kv_buffer and the steps after it."""
    teardown = MagicMock()
    teardown.close_resources.return_value = True
    fake_global_te = MagicMock()
    fake_global_te.release_buffers = teardown.release_buffers
    fake_global_te.release_buffers.return_value = []
    fake_global_te.register_buffer.return_value = True
    monkeypatch.setattr(layerwise_worker, "global_te", fake_global_te)
    # The shared startup claim lives in base/worker.py and reads that module's
    # global_te; the rollback still uses the layerwise worker module.
    monkeypatch.setattr(base_worker, "global_te", fake_global_te)
    monkeypatch.setattr(
        layerwise_worker,
        "collect_storage_merged_register_regions",
        lambda kv_caches: types.SimpleNamespace(ptrs=[0x200000], lengths=[16]),
    )
    monkeypatch.setattr(layerwise_worker, "validate_register_region_count", lambda regions: None)

    worker = _make_worker(layerwise_worker)
    worker.shutdown = MagicMock(wraps=worker.shutdown)
    worker._close_shutdown_resources = teardown.close_resources
    worker.kv_cache_config = types.SimpleNamespace(
        kv_cache_groups=[types.SimpleNamespace(layer_names=["layer0"], kv_cache_spec=object())],
        kv_cache_tensors=[],
        num_blocks=1,
    )
    worker.pd_head_ratio = 1
    worker.enable_kv_quant = True
    worker.enable_c8_quant = False
    worker.use_attn_mamba_hybrid = False
    worker.attn_resharding_group_idx = set()
    worker.kernel_block_size_scale = [1]
    worker.layer_metadata = {}
    worker.sparse_sfa_c8_layers = set()
    worker.create_kv_buffer = MagicMock(side_effect=RuntimeError("engine register failed"))

    with pytest.raises(RuntimeError, match="engine register failed"):
        worker.register_kv_caches({"layer0": torch.empty((1, 8), dtype=torch.float16, device="cpu")})

    fake_global_te.register_buffer.assert_called_once_with([0x200000], [16])
    worker.shutdown.assert_called_once_with()
    assert worker._registered_kv_buffers == []
    # The startup guard stops the threads before it unregisters native memory.
    assert teardown.mock_calls == [call.close_resources(), call.release_buffers([(0x200000, 16)])]


def _make_recv_layer_thread():
    with patch.object(layerwise_threads, "get_ip", return_value="127.0.0.1"):
        return layerwise_connector.KVCacheRecvingLayerThread(
            tp_rank=0,
            side_channel_port=30000,
            tp_size=1,
            pd_head_ratio=1,
            local_engine_id="decoder",
            metadata=layerwise_connector.MooncakeAgentMetadata(te_rpc_port=0, layer_metadata={}),
            ready_event=threading.Event(),
        )


def test_layerwise_recv_thread_setup_failure_records_fatal_error(monkeypatch):
    monkeypatch.setattr(layerwise_threads, "zmq_ctx", MagicMock(side_effect=RuntimeError("zmq setup failed")))
    thread = _make_recv_layer_thread()

    thread.run()

    assert isinstance(thread.fatal_error, RuntimeError)
    assert str(thread.fatal_error) == "zmq setup failed"
    assert not thread.ready_event.is_set()

    worker = _make_worker(layerwise_worker)
    worker.kv_recv_layer_thread = thread
    assert worker.get_thread_fatal_error() is thread.fatal_error


@pytest.fixture
def recv_socket(monkeypatch):
    sock = MagicMock()
    monkeypatch.setattr(layerwise_threads, "zmq_ctx", lambda *args: contextlib.nullcontext(sock))
    return sock


def test_layerwise_recv_thread_transport_failure_is_fatal(recv_socket):
    recv_socket.poll.side_effect = RuntimeError("poll broke")
    thread = _make_recv_layer_thread()

    thread.run()

    assert isinstance(thread.fatal_error, RuntimeError)
    assert str(thread.fatal_error) == "poll broke"
    assert thread.ready_event.is_set()


def test_layerwise_recv_thread_send_failure_is_fatal(recv_socket):
    encoded_done = layerwise_connector.msgspec.msgpack.Encoder().encode(
        (layerwise_connector.DONE_SENDING_MSG, "req-send", 1, "path1")
    )
    recv_socket.poll.side_effect = [1, RuntimeError("did not attempt to ACK the first notification")]
    recv_socket.recv_multipart.return_value = [b"identity", b"", encoded_done]
    recv_socket.send_multipart.side_effect = RuntimeError("send broke")
    thread = _make_recv_layer_thread()

    thread.run()

    assert isinstance(thread.fatal_error, RuntimeError)
    assert str(thread.fatal_error) == "send broke"
    assert thread.done_requests == {"req-send"}
    recv_socket.send_multipart.assert_called_once_with((b"identity", b"", b"ACK"))


def test_layerwise_recv_thread_decode_error_is_not_fatal(recv_socket):
    thread = _make_recv_layer_thread()

    def poll(timeout):
        if recv_socket.poll.call_count == 1:
            return 1
        thread.stop()
        return 0

    recv_socket.poll.side_effect = poll
    recv_socket.recv_multipart.return_value = [b"identity", b"", b"\xc1"]

    thread.run()

    assert thread._stop_event.is_set()
    assert recv_socket.poll.call_count == 2
    recv_socket.recv_multipart.assert_called_once_with()
    recv_socket.send_multipart.assert_not_called()
    assert thread.fatal_error is None


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker], ids=["pull", "layerwise"])
def test_live_transfer_thread_prevents_native_registration_rollback(monkeypatch, module):
    worker = _make_worker(module)
    worker.engine = MagicMock()
    worker._registered_kv_buffers = [(0x1000, 16)]
    worker._registered_engine_buffers = [0x2000]
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = True
    worker._transfer_threads = lambda: (thread, None)
    worker._close_shutdown_resources = MagicMock()
    fake_global_te = MagicMock()
    monkeypatch.setattr(module, "global_te", fake_global_te)

    worker.shutdown()
    worker._rollback_registration()

    thread.stop.assert_called_once_with()
    thread.join.assert_called_once()
    worker._close_shutdown_resources.assert_not_called()
    fake_global_te.release_buffers.assert_not_called()
    worker.engine.unregister_memory.assert_not_called()
    assert worker._registered_kv_buffers == [(0x1000, 16)]
    assert worker._registered_engine_buffers == [0x2000]


def _make_shutdown_connector(module, thread, registry, engine):
    worker = _make_worker(module)
    if module is pull_worker:
        connector = object.__new__(pull_connector.MooncakeConnector)
        worker.kv_recv_thread = thread
        close = thread.remote_socket_pool.close
    else:
        connector = object.__new__(layerwise_connector.MooncakeLayerwiseConnector)
        worker.kv_recv_layer_thread = thread
        worker.engine = engine
        worker._registered_engine_buffers = [0x2000]
        socket = MagicMock()
        worker.remote_socket_contexts = {socket: MagicMock()}
        close = socket.close
    worker._registered_kv_buffers = list(registry.registered_buffers)
    connector.connector_worker = worker
    connector.connector_scheduler = None
    return connector, worker, close


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker])
@pytest.mark.parametrize("join_fails", [False, True], ids=["timeout", "join-error"])
@pytest.mark.parametrize("startup_failure", [False, True], ids=["connector", "worker-rollback"])
def test_shutdown_retries_incomplete_join(monkeypatch, module, join_fails, startup_failure):
    registry, engine = _make_registered_global_te((0x1000,))
    monkeypatch.setattr(module, "global_te", registry)
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = True
    if join_fails:
        thread.join.side_effect = RuntimeError("join failed")
    connector, worker, close = _make_shutdown_connector(module, thread, registry, engine)
    if startup_failure:
        _expire_startup_timeout(monkeypatch)
        with pytest.raises(RuntimeError, match="Timeout waiting"):
            worker._wait_until_ready(thread, threading.Event())
    else:
        connector.shutdown()

    thread.join.assert_called_once_with(timeout=base_worker.SHUTDOWN_JOIN_TIMEOUT_SECONDS)
    close.assert_not_called()
    thread.executor.shutdown.assert_not_called()
    engine.unregister_memory.assert_not_called()
    with pytest.raises(RuntimeError, match="after shutdown"):
        worker._start_transfer_thread(MagicMock())

    thread.join.side_effect = None
    thread.is_alive.return_value = False
    shutdown = worker.shutdown if startup_failure else connector.shutdown
    for _ in range(2):
        shutdown()
        assert worker.shutdown_complete
        close.assert_called_once()
        if module is pull_worker:
            thread.executor.shutdown.assert_called_once_with(wait=True)
        if startup_failure:
            expected = [call(0x2000), call(0x1000)] if module is layerwise_worker else [call(0x1000)]
            assert engine.unregister_memory.call_args_list == expected
            assert not registry.registered_buffers
        else:
            assert connector._shutdown_complete
            engine.unregister_memory.assert_not_called()


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker])
def test_registration_cannot_replace_thread_after_incomplete_shutdown(monkeypatch, module):
    registry, engine = _make_registered_global_te((0x1000,))
    monkeypatch.setattr(module, "global_te", registry)
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = True
    connector, worker, close = _make_shutdown_connector(module, thread, registry, engine)
    connector.shutdown()
    with pytest.raises(RuntimeError, match="after shutdown"):
        connector.register_kv_caches({})
    assert worker._transfer_threads()[0] is thread
    engine.unregister_memory.assert_not_called()
    close.assert_not_called()


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker])
def test_shutdown_retries_only_failed_startup_registrations(monkeypatch, module):
    registry, engine = _make_registered_global_te((0x1000, 0x3000))
    monkeypatch.setattr(module, "global_te", registry)
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = False
    connector, worker, close = _make_shutdown_connector(module, thread, registry, engine)
    # Fail the extra layerwise buffer and the first KV buffer exactly once.
    extra = [call(0x2000)] if module is layerwise_worker else []
    engine.unregister_memory.side_effect = [-1] * len(extra) + [-1, 0] + [0] * (1 + len(extra))
    with pytest.raises(RuntimeError, match="failed to start"):
        worker._wait_until_ready(thread, threading.Event())
    assert registry.registered_buffers == [(0x1000, 16)]
    connector.shutdown()
    connector.shutdown()
    close.assert_called_once()
    assert engine.unregister_memory.call_args_list == extra + [call(0x1000), call(0x3000)] + extra + [call(0x1000)]
    assert not registry.registered_buffers
    assert connector._shutdown_complete


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker])
def test_shutdown_during_native_registration_keeps_cache_until_rollback(monkeypatch, module):
    registry, engine = GlobalTE(), MagicMock()
    registry.transfer_engine = engine
    engine.unregister_memory.return_value = 0
    monkeypatch.setattr(base_worker, "global_te", registry)
    monkeypatch.setattr(module, "global_te", registry)
    worker = _make_worker(module)
    entered, resume = threading.Event(), threading.Event()
    caches = {"layer0": torch.empty(4, device="cpu")}
    cache_ref = weakref.ref(caches["layer0"])
    ptr = caches["layer0"].data_ptr()

    def block_registration(address, length):
        entered.set()
        assert resume.wait(3)
        assert cache_ref() is not None
        return 0

    def register(views):
        worker._claim_kv_buffer_registration(types.SimpleNamespace(ptrs=[ptr], lengths=[16]))
        assert views["layer0"] is cache_ref()

    engine.register_memory.side_effect = block_registration
    worker._register_kv_caches = register
    with ThreadPoolExecutor(max_workers=1) as pool:
        startup = pool.submit(worker.register_kv_caches, caches)
        try:
            assert entered.wait(2)
            worker.shutdown()
            caches.clear()
            assert not worker.shutdown_complete
            assert cache_ref() is not None
            engine.unregister_memory.assert_not_called()
        finally:
            resume.set()
        with pytest.raises(RuntimeError, match="shutdown"):
            startup.result(timeout=2)
    assert worker.shutdown_complete
    assert not registry.registered_buffers
    engine.unregister_memory.assert_called_once_with(ptr)
    assert not worker.kv_caches


@pytest.mark.parametrize("module", [pull_worker, layerwise_worker], ids=["pull", "layerwise"])
def test_connector_finishes_cleanup_after_single_shutdown(monkeypatch, module):
    registry, engine = _make_registered_global_te((0x1000,))
    monkeypatch.setattr(module, "global_te", registry)
    monkeypatch.setattr(base_worker, "SHUTDOWN_JOIN_TIMEOUT_SECONDS", 0.01)
    thread = _TransferThread()
    connector, worker, close = _make_shutdown_connector(module, thread, registry, engine)
    closed = threading.Event()
    close.side_effect = lambda **kwargs: closed.set()
    runner_caches = {"layer0": torch.empty(4, device="cpu")}
    cache_ref = weakref.ref(runner_caches["layer0"])
    worker._register_kv_caches = lambda views: None
    worker.register_kv_caches(runner_caches)
    with pytest.raises(RuntimeError, match="already started"):
        worker.register_kv_caches({})

    worker._start_transfer_thread(thread)
    try:
        connector.shutdown()
        del connector  # Upstream drops its only reference without retrying shutdown.
        runner_caches.clear()
        assert cache_ref() is not None
        assert worker.kv_caches["layer0"] is cache_ref()
        assert thread.stopped.is_set()
        assert thread.is_alive()
        thread.executor.shutdown.assert_not_called()
        close.assert_not_called()
    finally:
        thread.release.set()
        thread.join(timeout=2)

    assert not thread.is_alive()
    assert closed.wait(timeout=2)
    # The close notification precedes completion of the shutdown critical section.
    with worker._shutdown_lock:
        assert worker.shutdown_complete
        assert cache_ref() is None
    close.assert_called_once()
    if module is pull_worker:
        thread.executor.shutdown.assert_called_once_with(wait=True)
    engine.unregister_memory.assert_not_called()
