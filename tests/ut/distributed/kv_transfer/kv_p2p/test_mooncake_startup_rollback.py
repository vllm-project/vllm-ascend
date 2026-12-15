"""Shared startup, rollback and shutdown contracts for pull and layerwise workers."""

import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p import (
    mooncake_connector as pull_connector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p import (
    mooncake_layerwise_connector as layerwise_connector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.base import worker as base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as layerwise_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import worker as pull_worker
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE


def _expire_startup_timeout(monkeypatch):
    clock = Mock()
    clock.time.side_effect = [0.0, base_worker.KV_CACHE_THREAD_STARTUP_TIMEOUT_SECONDS + 1.0]
    monkeypatch.setattr(base_worker, "time", clock)


@pytest.fixture(params=[pull_worker, layerwise_worker], ids=["pull", "layerwise"])
def module(request):
    return request.param


def _make_worker(module, recv=None, send=None):
    if module is pull_worker:
        worker = object.__new__(pull_connector.MooncakeConnectorWorker)
        worker.kv_recv_thread, worker.kv_send_thread = recv, send
    else:
        worker = object.__new__(layerwise_connector.MooncakeLayerwiseConnectorWorker)
        worker.kv_recv_layer_thread, worker.kv_send_layer_thread = recv, send
        worker._registered_engine_buffers = []
    worker._shutdown_lock = threading.Lock()
    worker.engine_id = "test"
    worker._registered_kv_buffers = []
    return worker


def test_startup_timeout_constants_are_five_minutes():
    assert pull_connector.KV_CACHE_THREAD_STARTUP_TIMEOUT_SECONDS == 5 * 60
    assert layerwise_connector.KV_CACHE_THREAD_STARTUP_TIMEOUT_SECONDS == 5 * 60


@pytest.fixture
def worker(module):
    worker = _make_worker(module)
    worker.shutdown = Mock(wraps=worker.shutdown)
    return worker


def test_wait_until_ready_ready_path_does_not_rollback(worker):
    thread = Mock(fatal_error=None, is_alive=lambda: True)
    ready_event = threading.Event()
    ready_event.set()

    worker._wait_until_ready(thread, ready_event)

    worker.shutdown.assert_not_called()


@pytest.mark.parametrize(
    "module, alive, message",
    [
        (pull_worker, False, "KV Cache sending/receiving thread failed to start."),
        (layerwise_worker, False, "KV Cache layer thread failed to start."),
        (pull_worker, True, "Timeout waiting for KV Cache thread to be ready."),
        (layerwise_worker, True, "Timeout waiting for KV Cache layer thread to be ready."),
    ],
    ids=["pull-exit", "layerwise-exit", "pull-timeout", "layerwise-timeout"],
)
def test_wait_until_ready_failure_rolls_back(monkeypatch, worker, alive, message):
    thread = Mock(fatal_error=None, is_alive=lambda: alive)
    if alive:
        _expire_startup_timeout(monkeypatch)

    with pytest.raises(RuntimeError) as excinfo:
        worker._wait_until_ready(thread, threading.Event())

    assert str(excinfo.value) == message
    worker.shutdown.assert_called_once_with()


@pytest.mark.parametrize(
    "alive, failed",
    [
        pytest.param(False, False, id="exited"),
        pytest.param(False, True, id="exited-with-error"),
        pytest.param(True, True, id="alive-with-error"),
    ],
)
def test_ready_signal_does_not_hide_thread_failure(worker, alive, failed):
    worker._rollback_registration = Mock()
    error = RuntimeError("transfer loop failed") if failed else None
    thread = Mock(fatal_error=error, is_alive=lambda: alive)
    ready_event = threading.Event()
    ready_event.set()

    with pytest.raises(RuntimeError, match="failed to start") as excinfo:
        worker._wait_until_ready(thread, ready_event)

    assert excinfo.value.__cause__ is error
    worker.shutdown.assert_called_once_with()
    worker._rollback_registration.assert_called_once_with()


def test_get_thread_fatal_error_prefers_receiver(module):
    assert _make_worker(module).get_thread_fatal_error() is None
    send = SimpleNamespace(fatal_error=None)
    assert _make_worker(module, send=send).get_thread_fatal_error() is None
    recv = SimpleNamespace(fatal_error=None)
    worker = _make_worker(module, recv, send)
    assert worker.get_thread_fatal_error() is None

    send.fatal_error = RuntimeError("send fatal")
    assert worker.get_thread_fatal_error() is send.fatal_error
    recv.fatal_error = RuntimeError("recv fatal")
    assert worker.get_thread_fatal_error() is recv.fatal_error
    send.fatal_error = None
    assert worker.get_thread_fatal_error() is recv.fatal_error


@pytest.fixture
def registry(monkeypatch):
    """Share one real GlobalTE across claim and rollback, isolated per test."""
    registry = GlobalTE()
    registry.transfer_engine = Mock(register_memory=Mock(return_value=0), unregister_memory=Mock(return_value=0))
    for owner in (base_worker, pull_worker, layerwise_worker):
        monkeypatch.setattr(owner, "global_te", registry)
    return registry


def _register(registry, ptrs=(0x1000, 0x2000)):
    registry.register_buffer(list(ptrs), [16] * len(ptrs))
    assert registry.registered_buffers == [(ptr, 16) for ptr in ptrs]
    assert not registry._unregistered_ptrs
    return list(registry.registered_buffers)


def test_partial_registration_failure_keeps_regions_for_worker_retry(module, registry):
    worker = _make_worker(module)
    worker.engine = engine = registry.transfer_engine
    engine.register_memory.side_effect = lambda ptr, size: -1 if ptr == 0x3000 else 0
    engine.unregister_memory.side_effect = [-1, 0]

    with pytest.raises(RuntimeError, match="registration failed"):
        worker._claim_kv_buffer_registration(SimpleNamespace(ptrs=[0x2000, 0x3000], lengths=[16, 16]))
    assert worker._registered_kv_buffers == [(0x2000, 16)]
    worker._rollback_registration()
    worker._rollback_registration()
    assert worker._registered_kv_buffers == []
    assert registry.registered_buffers == []
    assert engine.unregister_memory.call_args_list == [call(0x2000), call(0x2000)]


def test_startup_failure_rolls_back_this_registration(module, registry, worker):
    ptrs = (0x1000, 0x2000) if module is pull_worker else (0x5000,)
    worker._registered_kv_buffers = _register(registry, ptrs)
    if module is layerwise_worker:
        worker.engine = Mock(unregister_memory=Mock(return_value=0))
        worker._registered_engine_buffers = [0x3000, 0x4000]

    thread = Mock(fatal_error=None, is_alive=lambda: False)
    with (
        patch.object(registry, "release_buffers", wraps=registry.release_buffers) as release,
        pytest.raises(RuntimeError, match="failed to start"),
    ):
        worker._wait_until_ready(thread, threading.Event())

    worker.shutdown.assert_called_once_with()
    assert worker._registered_kv_buffers == []
    assert not registry.registered_buffers
    release.assert_called_once_with([(ptr, 16) for ptr in ptrs])
    assert registry.transfer_engine.unregister_memory.call_args_list == [call(ptr) for ptr in ptrs]
    if module is layerwise_worker:
        assert worker._registered_engine_buffers == []
        assert worker.engine.unregister_memory.call_args_list == [call(0x4000), call(0x3000)]

    worker._rollback_registration()  # Idempotent: no second unregister.
    assert registry.transfer_engine.unregister_memory.call_count == len(ptrs)
    if module is layerwise_worker:
        assert worker.engine.unregister_memory.call_count == 2


def test_pull_rollback_skips_registration_owned_elsewhere(registry):
    _register(registry)
    worker = _make_worker(pull_worker)

    worker._rollback_registered_kv_buffer()
    worker._rollback_registered_kv_buffer()

    registry.transfer_engine.unregister_memory.assert_not_called()
    assert registry.registered_buffers == [(0x1000, 16), (0x2000, 16)]
    assert not registry._unregistered_ptrs


def test_layerwise_rollback_tolerates_unregister_failures(registry):
    worker = _make_worker(layerwise_worker)
    worker.engine = engine = Mock()
    engine.unregister_memory.side_effect = [RuntimeError("engine unregister failed"), 1]
    worker._registered_engine_buffers = [0x3000, 0x4000]
    worker._registered_kv_buffers = _register(registry, (0x5000,))

    worker._rollback_registered_memory()  # Best effort: logs, never raises.

    assert engine.unregister_memory.call_args_list == [call(0x4000), call(0x3000)]
    registry.transfer_engine.unregister_memory.assert_called_once_with(0x5000)
    assert worker._registered_engine_buffers == [0x3000, 0x4000]
    assert worker._registered_kv_buffers == []
    assert not registry.registered_buffers

    engine.unregister_memory.side_effect = None
    engine.unregister_memory.return_value = 0
    worker._rollback_registered_memory()
    assert worker._registered_engine_buffers == []
    assert engine.unregister_memory.call_args_list == [call(0x4000), call(0x3000)] * 2
    registry.transfer_engine.unregister_memory.assert_called_once_with(0x5000)


def test_rollback_runs_after_threads_stop(monkeypatch, module):
    teardown = Mock()
    thread = Mock(fatal_error=None, is_alive=lambda: False, stop=teardown.stop, join=teardown.join)
    worker = _make_worker(module, recv=thread) if module is pull_worker else _make_worker(module, send=thread)
    worker._registered_kv_buffers = [(0x1000, 16), (0x2000, 16)]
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
        self.executor = Mock()
        self.remote_socket_pool = Mock()

    def run(self):
        self.release.wait(timeout=5)

    def stop(self):
        self.stopped.set()


def test_unstarted_thread_allows_registration_rollback(module, registry):
    thread = _TransferThread()
    worker = _make_worker(module, recv=thread)
    worker._registered_kv_buffers = _register(registry)
    if module is layerwise_worker:
        del worker.kv_send_layer_thread  # Startup failed before creating the send thread.
        worker._registered_engine_buffers = [0x3000]
        worker.engine = registry.transfer_engine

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


def test_concurrent_shutdown_blocks_startup_rollback_until_join(registry):
    transfer = _TransferThread()
    worker = _make_worker(pull_worker, send=transfer)
    worker._registered_kv_buffers = _register(registry)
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
        registry.transfer_engine.unregister_memory.assert_not_called()
    finally:
        transfer.release.set()
        shutdown.join(timeout=2)
        if cleanup.ident is not None:
            cleanup.join(timeout=2)
    assert not transfer.is_alive()
    assert returned.is_set()
    assert not registry.registered_buffers


@pytest.mark.parametrize("owned", [True, False], ids=["own-registration", "foreign-registration"])
def test_claim_kv_buffer_registration(monkeypatch, module, owned):
    worker = _make_worker(module)
    regions = SimpleNamespace(ptrs=[0x1000, 0x2000], lengths=[16, 32])
    claimed = [(0x1000, 16), (0x2000, 32)] if owned else []
    registry = Mock()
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
    engine = Mock()
    engine.register_memory.side_effect = [0, 1]
    engine.unregister_memory.return_value = 0
    fake_global_te = Mock()
    fake_global_te.release_buffers.return_value = []
    monkeypatch.setattr(layerwise_worker, "global_te", fake_global_te)
    worker = _make_worker(layerwise_worker)
    worker.engine = engine
    worker.pd_head_ratio = 1
    worker.enable_kv_quant = False
    worker.enable_c8_quant = False
    worker._registered_kv_buffers = [(0x1000, 16), (0x2000, 16)]
    # Native registration requires 2 MiB aligned addresses.
    worker.k_buffer = Mock(data_ptr=lambda: 0x200000, numel=lambda: 8, element_size=lambda: 2)
    worker.v_buffer = Mock(data_ptr=lambda: 0x400000, numel=lambda: 8, element_size=lambda: 2)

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
    teardown = Mock()
    teardown.close_resources.return_value = True
    teardown.release_buffers.return_value = []
    teardown.register_buffer.return_value = True
    monkeypatch.setattr(layerwise_worker, "global_te", teardown)
    monkeypatch.setattr(base_worker, "global_te", teardown)
    monkeypatch.setattr(
        layerwise_worker,
        "collect_storage_merged_register_regions",
        lambda kv_caches: SimpleNamespace(ptrs=[0x200000], lengths=[16]),
    )
    monkeypatch.setattr(layerwise_worker, "validate_register_region_count", lambda regions: None)

    worker = _make_worker(layerwise_worker)
    worker.shutdown = Mock(wraps=worker.shutdown)
    worker._close_shutdown_resources = teardown.close_resources
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=["layer0"], kv_cache_spec=object())],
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
    worker.create_kv_buffer = Mock(side_effect=RuntimeError("engine register failed"))

    with pytest.raises(RuntimeError, match="engine register failed"):
        worker.register_kv_caches({"layer0": torch.empty((1, 8), dtype=torch.float16, device="cpu")})

    worker.shutdown.assert_called_once_with()
    assert worker._registered_kv_buffers == []
    # The startup guard stops the threads before it unregisters native memory.
    assert teardown.mock_calls == [
        call.register_buffer([0x200000], [16]),
        call.close_resources(),
        call.release_buffers([(0x200000, 16)]),
    ]


def test_live_transfer_thread_prevents_native_registration_rollback(monkeypatch, module):
    thread = Mock(fatal_error=None, is_alive=lambda: True)
    worker = _make_worker(module, recv=thread)
    worker.engine = Mock()
    worker._registered_kv_buffers = [(0x1000, 16)]
    worker._registered_engine_buffers = [0x2000]
    worker._close_shutdown_resources = Mock()
    fake_global_te = Mock()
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


def _make_shutdown_connector(module, thread, registry, ptrs=(0x1000,)):
    worker = _make_worker(module, recv=thread)
    if module is pull_worker:
        connector = object.__new__(pull_connector.MooncakeConnector)
        close = thread.remote_socket_pool.close
    else:
        connector = object.__new__(layerwise_connector.MooncakeLayerwiseConnector)
        worker.engine = registry.transfer_engine
        worker._registered_engine_buffers = [0x2000]
        socket = Mock()
        worker.remote_socket_contexts = {socket: Mock()}
        close = socket.close
    worker._registered_kv_buffers = _register(registry, ptrs)
    connector.connector_worker = worker
    connector.connector_scheduler = None
    return connector, worker, close


@pytest.mark.parametrize("join_fails", [False, True], ids=["timeout", "join-error"])
@pytest.mark.parametrize("startup_failure", [False, True], ids=["connector", "worker-rollback"])
def test_shutdown_retries_incomplete_join(monkeypatch, module, registry, join_fails, startup_failure):
    engine = registry.transfer_engine
    thread = Mock(fatal_error=None, is_alive=Mock(return_value=True))
    if join_fails:
        thread.join.side_effect = RuntimeError("join failed")
    connector, worker, close = _make_shutdown_connector(module, thread, registry)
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
        worker._start_transfer_thread(Mock())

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


def test_registration_cannot_replace_thread_after_incomplete_shutdown(module, registry):
    engine = registry.transfer_engine
    thread = Mock(fatal_error=None, is_alive=lambda: True)
    connector, worker, close = _make_shutdown_connector(module, thread, registry)
    connector.shutdown()
    with pytest.raises(RuntimeError, match="after shutdown"):
        connector.register_kv_caches({})
    assert worker._transfer_threads()[0] is thread
    engine.unregister_memory.assert_not_called()
    close.assert_not_called()


def test_shutdown_retries_only_failed_startup_registrations(module, registry):
    engine = registry.transfer_engine
    thread = Mock(fatal_error=None, is_alive=lambda: False)
    connector, worker, close = _make_shutdown_connector(module, thread, registry, (0x1000, 0x3000))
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


def test_shutdown_during_native_registration_keeps_cache_until_rollback(module, registry):
    engine = registry.transfer_engine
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
        worker._claim_kv_buffer_registration(SimpleNamespace(ptrs=[ptr], lengths=[16]))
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


def test_connector_finishes_cleanup_after_single_shutdown(monkeypatch, module, registry):
    engine = registry.transfer_engine
    monkeypatch.setattr(base_worker, "SHUTDOWN_JOIN_TIMEOUT_SECONDS", 0.01)
    thread = _TransferThread()
    connector, worker, close = _make_shutdown_connector(module, thread, registry)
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


def test_worker_shutdown_stops_threads_and_resources(module):
    resources = Mock()
    for thread in (resources.recv, resources.send):
        thread.fatal_error = None
        thread.is_alive = lambda: False
    worker = _make_worker(module, resources.recv, resources.send)
    worker.shutdown()
    worker.shutdown()

    # Stop both threads before joining either or releasing the executor and pool.
    expected = [
        call.recv.stop(),
        call.send.stop(),
        call.recv.join(timeout=base_worker.SHUTDOWN_JOIN_TIMEOUT_SECONDS),
        call.send.join(timeout=base_worker.SHUTDOWN_JOIN_TIMEOUT_SECONDS),
    ]
    if module is pull_worker:
        expected.extend([call.recv.executor.shutdown(wait=True), call.recv.remote_socket_pool.close()])
    assert resources.mock_calls == expected


def test_worker_shutdown_without_threads_is_safe(module):
    worker = _make_worker(module)
    worker.shutdown()
    worker.shutdown()
    assert worker.shutdown_complete


def test_worker_shutdown_tolerates_failures(module):
    recv = Mock(fatal_error=None, is_alive=lambda: False)
    send = Mock(fatal_error=None, is_alive=lambda: False)
    recv.join.side_effect = RuntimeError("join failed")
    send.stop.side_effect = RuntimeError("stop failed")
    if module is pull_worker:
        send.fatal_error = RuntimeError("send failed")
    worker = _make_worker(module, recv, send)

    worker.shutdown()

    assert worker.get_thread_fatal_error() is send.fatal_error
    send.stop.assert_called_once_with()
    recv.join.assert_called_once_with(timeout=base_worker.SHUTDOWN_JOIN_TIMEOUT_SECONDS)
    send.join.assert_called_once_with(timeout=base_worker.SHUTDOWN_JOIN_TIMEOUT_SECONDS)
    assert worker._shutdown_started and not worker.shutdown_complete
    assert not worker._can_rollback_registration()
    if module is pull_worker:
        recv.executor.shutdown.assert_not_called()
        recv.remote_socket_pool.close.assert_not_called()


@pytest.mark.parametrize(
    "connector_cls, role, delegates",
    [
        (pull_connector.MooncakeConnector, "worker", True),
        (pull_connector.MooncakeConnector, "scheduler", False),
        (layerwise_connector.MooncakeLayerwiseConnector, "worker", True),
        (layerwise_connector.MooncakeLayerwiseConnector, "scheduler", True),
        (layerwise_connector.MooncakeLayerwiseConnector, "neither", False),
    ],
)
def test_connector_shutdown_delegates_by_role(connector_cls, role, delegates):
    connector = object.__new__(connector_cls)
    resource = Mock(shutdown_complete=True)
    connector.connector_scheduler = resource if role == "scheduler" else None
    connector.connector_worker = resource if role == "worker" else None

    connector.shutdown()
    connector.shutdown()

    assert connector._shutdown_complete
    if delegates:
        resource.shutdown.assert_called_once_with()
    else:
        resource.shutdown.assert_not_called()


@pytest.mark.parametrize(
    "thread_cls",
    [
        pull_connector.KVCacheSendingThread,
        layerwise_connector.KVCacheSendingLayerThread,
        layerwise_connector.KVCacheRecvingLayerThread,
    ],
)
def test_transfer_thread_stop_is_idempotent(thread_cls):
    thread = object.__new__(thread_cls)
    thread._stop_event = threading.Event()
    for _ in range(2):
        thread.stop()
        assert thread._stop_event.is_set()
