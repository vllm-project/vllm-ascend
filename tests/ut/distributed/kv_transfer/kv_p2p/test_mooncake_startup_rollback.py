"""Shared startup, rollback and shutdown contracts for pull and layerwise workers."""

import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_connector as pull_connector
from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_layerwise_connector as layerwise_connector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_d2rh_connector import MooncakeD2RHConnectorV1
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.base import worker as base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as layerwise_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import worker as pull_worker
from vllm_ascend.distributed.kv_transfer.utils import mooncake_transfer_engine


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
    worker._shutdown_lock = threading.Lock()
    worker.engine_id = "test"
    worker._registered_kv_buffers = []
    return worker


def _register_with_thread(worker, thread, ready=False):
    event = threading.Event()
    if ready:
        event.set()
    worker._register_kv_caches = lambda views: worker._wait_until_ready(thread, event)
    worker.register_kv_caches({})


def test_wait_until_ready_accepts_live_thread(module):
    worker = _make_worker(module)
    _register_with_thread(worker, SimpleNamespace(fatal_error=None, is_alive=lambda: True), ready=True)
    assert not worker.shutdown_complete


@pytest.mark.parametrize(
    "ready, alive, failed", [(False, False, False), (True, False, False), (True, False, True), (True, True, True)]
)
def test_failed_startup_rolls_back_after_join(module, registry, ready, alive, failed):
    error = RuntimeError("transfer loop failed") if failed else None
    teardown = Mock()
    thread = SimpleNamespace(
        fatal_error=error,
        is_alive=lambda: alive and not teardown.join.called,
        stop=teardown.stop,
        join=teardown.join,
    )
    worker = _make_worker(module, send=thread)
    worker._registered_kv_buffers = _register(registry)
    expected = [call.unregister(0x1000), call.unregister(0x2000)]
    if module is layerwise_worker:
        _create_layerwise_buffers(worker, registry)
        expected[:0] = [call.unregister(worker.v_buffer.data_ptr()), call.unregister(worker.k_buffer.data_ptr())]

    # Native unregister disconnects peers, so both stop and join must precede it.
    teardown.attach_mock(registry.transfer_engine.unregister_memory, "unregister")
    with pytest.raises(RuntimeError, match="failed to start") as raised:
        _register_with_thread(worker, thread, ready)
    assert raised.value.__cause__ is error
    assert worker.shutdown_complete
    assert not registry.registered_buffers
    worker.shutdown()
    assert teardown.mock_calls == [call.stop(), call.join(timeout=base_worker.SHUTDOWN_JOIN_TIMEOUT_SECONDS), *expected]


def test_get_thread_fatal_error_prefers_receiver(module):
    recv = SimpleNamespace(fatal_error=None)
    send = SimpleNamespace(fatal_error=RuntimeError("send fatal"))
    worker = _make_worker(module, recv, send)
    assert worker.get_thread_fatal_error() is send.fatal_error
    recv.fatal_error = RuntimeError("recv fatal")
    assert worker.get_thread_fatal_error() is recv.fatal_error


@pytest.fixture
def registry(monkeypatch):
    """Share one real GlobalTE across claim and rollback, isolated per test."""
    registry = mooncake_transfer_engine.GlobalTE()
    registry.transfer_engine = Mock(register_memory=Mock(return_value=0), unregister_memory=Mock(return_value=0))
    for owner in (base_worker, pull_worker, layerwise_worker, mooncake_transfer_engine):
        monkeypatch.setattr(owner, "global_te", registry)
    return registry


def _register(registry, ptrs=(0x1000, 0x2000), *, private=()):
    registry.register_buffer(list(ptrs), [16] * len(ptrs))
    for ptr in private:
        registry.register_private_buffer(ptr, 16)
    return [(ptr, 16) for ptr in (*reversed(private), *ptrs)]


def _create_layerwise_buffers(worker, registry):
    worker.engine = registry.transfer_engine
    worker.pd_head_ratio = 1
    worker.enable_kv_quant = True
    worker.enable_c8_quant = False
    # Quantized K and FP16 V have different registration lengths.
    cache = torch.empty(8, dtype=torch.float16, device="cpu")
    worker.create_kv_buffer((cache, cache))


def test_partial_registration_failure_keeps_regions_for_worker_retry(module, registry):
    worker = _make_worker(module)
    engine = registry.transfer_engine
    engine.register_memory.side_effect = [0, -1]
    engine.unregister_memory.side_effect = [-1, 0]

    regions = SimpleNamespace(ptrs=[0x2000, 0x3000], lengths=[16, 16])
    worker._register_kv_caches = lambda views: worker._claim_kv_buffer_registration(regions)
    with pytest.raises(RuntimeError, match="registration failed"):
        worker.register_kv_caches({})
    assert registry.registered_buffers == []
    assert engine.unregister_memory.call_args_list == [call(0x2000), call(0x2000)]


def test_rollback_only_releases_original_claim(module, registry):
    owner, sibling = _make_worker(module), _make_worker(module)
    regions = SimpleNamespace(ptrs=[0x1000, 0x2000], lengths=[16, 32])
    owner._claim_kv_buffer_registration(regions)
    owner._claim_kv_buffer_registration(regions)
    sibling._claim_kv_buffer_registration(regions)
    stopped = SimpleNamespace(is_alive=lambda: False)
    with pytest.raises(RuntimeError, match="failed to start"):
        _register_with_thread(sibling, stopped)
    registry.transfer_engine.unregister_memory.assert_not_called()
    assert registry.registered_buffers == [(0x1000, 16), (0x2000, 32)]

    with pytest.raises(RuntimeError, match="failed to start"):
        _register_with_thread(owner, stopped)
    owner.shutdown()
    assert not registry.registered_buffers
    assert registry.transfer_engine.unregister_memory.call_args_list == [call(0x1000), call(0x2000)]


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
    worker._registered_kv_buffers = _register(registry, private=(0x3000,) if module is layerwise_worker else ())
    if module is layerwise_worker:
        del worker.kv_send_layer_thread  # Startup failed before creating the send thread.

    # A failed Thread.start leaves ident unset and join() raises. Creating
    # a separate thread for executor cleanup would also fail in this case.
    with patch.object(threading.Thread, "start", side_effect=RuntimeError("can't start new thread")):
        worker._register_kv_caches = lambda views: worker._start_transfer_thread(thread)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            worker.register_kv_caches({})
    assert not registry.registered_buffers
    if module is pull_worker:
        thread.executor.shutdown.assert_called_once_with(wait=True)
        thread.remote_socket_pool.close.assert_called_once_with()
    else:
        assert not worker._registered_kv_buffers
    with pytest.raises(RuntimeError, match="after shutdown"):
        worker._start_transfer_thread(thread)
    assert thread.ident is None


def test_concurrent_shutdown_blocks_startup_rollback_until_join(registry):
    transfer = _TransferThread()
    worker = _make_worker(pull_worker, send=transfer)
    worker._registered_kv_buffers = _register(registry)
    attempted = threading.Event()

    def register(views):
        worker._start_transfer_thread(transfer)
        raise RuntimeError("startup failed")

    def shutdown():
        attempted.set()
        worker.shutdown()

    worker._register_kv_caches = register
    with ThreadPoolExecutor(max_workers=2) as pool:
        startup = pool.submit(worker.register_kv_caches, {})
        try:
            assert transfer.stopped.wait(2)
            cleanup = pool.submit(shutdown)
            assert attempted.wait(2)
            assert not cleanup.done()
            registry.transfer_engine.unregister_memory.assert_not_called()
        finally:
            transfer.release.set()
        with pytest.raises(RuntimeError, match="startup failed"):
            startup.result(timeout=2)
        cleanup.result(timeout=2)
    assert not transfer.is_alive()
    assert not registry.registered_buffers


@pytest.mark.parametrize("shared", [False, True])
def test_layerwise_registration_failure_rolls_back_only_owned_regions(registry, shared):
    """Fail V registration after K succeeds, then fail the first K cleanup."""
    worker = _make_worker(layerwise_worker)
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
    cache = torch.empty((1, 8), dtype=torch.float16, device="cpu")
    engine = registry.transfer_engine
    if shared:
        sibling, _ = _make_shutdown_connector(pull_worker, Mock(), registry, (cache.data_ptr(),))
    engine.register_memory.side_effect = [0, 1, 0] if shared else [0, 0, 1]
    engine.unregister_memory.side_effect = [-1, 0, 0]
    with pytest.raises(RuntimeError, match="memory registration failed"):
        worker.register_kv_caches({"layer0": (cache, cache)})

    key, value = worker.k_buffer.data_ptr(), worker.v_buffer.data_ptr()
    assert engine.register_memory.call_args_list == [call(cache.data_ptr(), 16), call(key, 8), call(value, 16)]
    assert not worker.shutdown_complete
    if shared:
        with pytest.raises(RuntimeError, match="rollback is incomplete"):
            sibling.unregister_kv_caches()
    worker.shutdown()
    assert worker.shutdown_complete
    if shared:
        assert registry.registered_buffers == [(cache.data_ptr(), 16)]
        sibling.unregister_kv_caches()
        sibling.restore_kv_caches()
        engine.register_memory.assert_called_with(cache.data_ptr(), 16)
        assert engine.unregister_memory.call_args_list == [call(key), call(key), call(cache.data_ptr())]
    else:
        assert not registry.registered_buffers
        assert engine.unregister_memory.call_args_list == [call(key), call(cache.data_ptr()), call(key)]


def test_layerwise_scratch_buffers_resume_partial_sleep_and_wake(registry):
    connector = object.__new__(layerwise_connector.MooncakeLayerwiseConnector)
    worker = connector.connector_worker = _make_worker(layerwise_worker)
    worker._registered_kv_buffers = _register(registry, (0x1000,))
    _create_layerwise_buffers(worker, registry)
    key, value = worker.k_buffer.data_ptr(), worker.v_buffer.data_ptr()
    engine = registry.transfer_engine
    engine.reset_mock()
    engine.unregister_memory.side_effect = [0, 0, -1, 0]
    with pytest.raises(RuntimeError, match="unregistration failed"):
        connector.unregister_kv_caches()
    connector.unregister_kv_caches()
    assert engine.unregister_memory.call_args_list == [call(0x1000), call(key), call(value), call(value)]

    engine.register_memory.side_effect = [0, -1, 0, 0]
    with pytest.raises(RuntimeError, match="re-registration failed"):
        connector.restore_kv_caches()
    connector.restore_kv_caches()
    assert engine.register_memory.call_args_list == [call(0x1000, 16), call(key, 8), call(key, 8), call(value, 16)]
    connector.restore_kv_caches()
    assert engine.register_memory.call_count == 4


@pytest.mark.parametrize("asleep", [False, True])
def test_layerwise_shutdown_never_replays_retired_scratch(registry, asleep):
    sibling, _ = _make_shutdown_connector(pull_worker, Mock(), registry)
    worker = _make_worker(layerwise_worker)
    _create_layerwise_buffers(worker, registry)
    scratch = [weakref.ref(worker.k_buffer), weakref.ref(worker.v_buffer)]
    engine = registry.transfer_engine
    if asleep:
        sibling.unregister_kv_caches()
    engine.reset_mock()

    worker.shutdown()
    assert worker.shutdown_complete
    del worker
    # Unregistering at shutdown would disconnect an active sibling's peers.
    engine.unregister_memory.assert_not_called()
    assert registry.registered_buffers == [(0x1000, 16)]
    assert all((ref() is None) == asleep for ref in scratch)
    if not asleep:
        engine.unregister_memory.side_effect = [0, 0, -1, 0]
        with pytest.raises(RuntimeError, match="unregistration failed"):
            sibling.unregister_kv_caches()
        assert scratch[0]() is None and scratch[1]() is not None
    sibling.unregister_kv_caches()
    assert all(ref() is None for ref in scratch)
    assert engine.unregister_memory.call_count == (0 if asleep else 4)
    sibling.restore_kv_caches()
    engine.register_memory.assert_called_once_with(0x1000, 16)


def _make_shutdown_connector(module, thread, registry, ptrs=(0x1000,)):
    worker = _make_worker(module, recv=thread)
    if module is pull_worker:
        connector = object.__new__(pull_connector.MooncakeConnector)
    else:
        connector = object.__new__(layerwise_connector.MooncakeLayerwiseConnector)
    worker.engine = registry.transfer_engine
    worker._registered_kv_buffers = _register(registry, ptrs, private=(0x2000,) if module is layerwise_worker else ())
    connector.connector_worker = worker
    connector.connector_scheduler = None
    return connector, worker


@pytest.mark.parametrize("join_fails", [False, True], ids=["timeout", "join-error"])
@pytest.mark.parametrize("startup_failure", [False, True], ids=["connector", "worker-rollback"])
def test_shutdown_retries_incomplete_join(monkeypatch, module, registry, join_fails, startup_failure):
    engine = registry.transfer_engine
    thread = Mock(fatal_error=None, is_alive=Mock(return_value=True))
    if join_fails:
        thread.join.side_effect = RuntimeError("join failed")
    connector, worker = _make_shutdown_connector(module, thread, registry)
    if startup_failure:
        monkeypatch.setattr(base_worker, "KV_CACHE_THREAD_STARTUP_TIMEOUT_SECONDS", -1)
        with pytest.raises(RuntimeError, match="Timeout waiting"):
            _register_with_thread(worker, thread)
    else:
        connector.shutdown()

    assert not worker.shutdown_complete
    if module is pull_worker:
        thread.remote_socket_pool.close.assert_not_called()
        thread.executor.shutdown.assert_not_called()
    engine.unregister_memory.assert_not_called()
    with pytest.raises(RuntimeError, match="after shutdown"):
        worker._start_transfer_thread(Mock())
    with pytest.raises(RuntimeError, match="after shutdown"):
        connector.register_kv_caches({})

    thread.join.side_effect = None
    thread.is_alive.return_value = False
    shutdown = worker.shutdown if startup_failure else connector.shutdown
    shutdown()
    shutdown()
    assert worker.shutdown_complete
    if module is pull_worker:
        thread.remote_socket_pool.close.assert_called_once_with()
        thread.executor.shutdown.assert_called_once_with(wait=True)
    if startup_failure:
        expected = [call(0x2000), call(0x1000)] if module is layerwise_worker else [call(0x1000)]
        assert engine.unregister_memory.call_args_list == expected
        assert not registry.registered_buffers
    else:
        engine.unregister_memory.assert_not_called()


def test_shutdown_retries_only_failed_startup_registrations(module, registry):
    engine = registry.transfer_engine
    thread = Mock(fatal_error=None, is_alive=lambda: False)
    connector, worker = _make_shutdown_connector(module, thread, registry, (0x1000, 0x3000))
    # The second shared region succeeds and must be skipped on retry.
    if module is layerwise_worker:
        engine.unregister_memory.side_effect = [RuntimeError("unregister failed"), -1, 0, 0, 0]
        failed = [0x2000, 0x1000]
    else:
        engine.unregister_memory.side_effect = [-1, 0, 0]
        failed = [0x1000]
    with pytest.raises(RuntimeError, match="failed to start"):
        _register_with_thread(worker, thread)
    assert not worker.shutdown_complete
    assert {ptr for ptr, _ in registry.registered_buffers} == set(failed)
    connector.shutdown()
    connector.shutdown()
    if module is pull_worker:
        thread.remote_socket_pool.close.assert_called_once_with()
    assert engine.unregister_memory.call_args_list == [call(ptr) for ptr in (*failed, 0x3000, *failed)]
    assert not registry.registered_buffers
    assert worker.shutdown_complete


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
    connector, worker = _make_shutdown_connector(module, thread, registry)
    released = threading.Event()
    runner_caches = {"layer0": torch.empty(4, device="cpu")}
    cache_ref = weakref.ref(runner_caches["layer0"], lambda _: released.set())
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
        if module is pull_worker:
            thread.executor.shutdown.assert_not_called()
            thread.remote_socket_pool.close.assert_not_called()
    finally:
        thread.release.set()
        thread.join(timeout=2)

    assert not thread.is_alive()
    assert released.wait(timeout=2)
    # Cache release happens inside the shutdown critical section.
    with worker._shutdown_lock:
        assert worker.shutdown_complete
        assert cache_ref() is None
    if module is pull_worker:
        thread.remote_socket_pool.close.assert_called_once_with()
        thread.executor.shutdown.assert_called_once_with(wait=True)
    engine.unregister_memory.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
def test_worker_shutdown_stops_both_threads_before_joining(module, fail):
    resources = Mock()
    for thread in (resources.recv, resources.send):
        thread.fatal_error = None
        thread.is_alive = lambda: False
    if fail:
        resources.send.stop.side_effect = RuntimeError("stop failed")
        resources.recv.join.side_effect = RuntimeError("join failed")
        resources.send.fatal_error = RuntimeError("send failed")
    worker = _make_worker(module, resources.recv, resources.send)
    worker.shutdown()

    assert worker.shutdown_complete == (not fail)
    expected = [
        call.recv.stop(),
        call.send.stop(),
        call.recv.join(timeout=base_worker.SHUTDOWN_JOIN_TIMEOUT_SECONDS),
        call.send.join(timeout=base_worker.SHUTDOWN_JOIN_TIMEOUT_SECONDS),
    ]
    if module is pull_worker and not fail:
        expected.extend([call.recv.executor.shutdown(wait=True), call.recv.remote_socket_pool.close()])
    assert resources.mock_calls == expected


@pytest.mark.parametrize(
    "connector_cls, role, delegates",
    [
        (pull_connector.MooncakeConnector, "worker", True),
        (pull_connector.MooncakeConnector, "scheduler", False),
        # D2RH skips the pull connector initializer and relies on class defaults.
        (MooncakeD2RHConnectorV1, "worker", True),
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
