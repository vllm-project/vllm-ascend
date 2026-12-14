# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import ctypes
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend, mooncake_staging
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import BatchResultShapeError
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor, MemoryLocation
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ChunkedTokenDatabase,
    KeyMetadata,
    LoadSpec,
    ReqMeta,
)


def make_backend(store, staging=None):
    backend = MooncakeBackend.__new__(MooncakeBackend)
    backend.store = store
    backend._host_staging = staging
    backend._store_init_lock = threading.Lock()
    backend._store_initialized = True
    backend._device_regions = {}
    backend._released_regions = set()
    return backend


def test_backend_recovery_releases_non_staged_store():
    sdk = Mock()
    sdk.close.return_value = 0
    backend = make_backend(sdk)
    backend.local_seg = "pool:1234"

    backend.close()
    sdk.close.assert_not_called()

    backend.release_for_recovery()
    backend.release_for_recovery()

    sdk.close.assert_called_once_with()
    assert backend.store is None
    assert backend.local_seg is None
    assert not backend._store_initialized


@pytest.mark.parametrize("retired", [False, True])
def test_backend_recovery_only_releases_active_staging(retired):
    staging = Mock(transfers_disabled=retired)
    backend = make_backend(Mock(), staging)

    if retired:
        with pytest.raises(RuntimeError, match="retired"):
            backend.release_for_recovery()
        staging.shutdown.assert_not_called()
        assert backend._host_staging is staging
    else:
        backend.release_for_recovery()
        staging.shutdown.assert_called_once_with()
        assert backend._host_staging is None


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(mooncake_staging, "_HOST_STAGING_BYTES", 16)
    host = ctypes.create_string_buffer(b"...............................")
    device = ctypes.create_string_buffer(8)
    host_ptr = ctypes.addressof(host)
    device_ptr = ctypes.addressof(device)
    sdk = Mock()
    sdk.register_buffer.return_value = 0
    sdk.unregister_buffer.return_value = 0
    bulk = mooncake_staging.MooncakeHostStaging(sdk, sdk.close)
    try:
        bulk.register(
            [
                BufferDescriptor(address=host_ptr, size_bytes=ctypes.sizeof(host), memory_location=MemoryLocation.HOST),
                BufferDescriptor(address=device_ptr, size_bytes=ctypes.sizeof(device)),
            ]
        )
        assert sdk.register_buffer.call_args_list == [
            call(bulk._send.base, 16),
            call(bulk._recv.base, 16),
            call(device_ptr, ctypes.sizeof(device)),
        ]
        yield bulk, sdk, host, device
    finally:
        retired = sdk.close.called
        bulk.shutdown(registration_failed=True)
        if retired:
            sdk.unregister_buffer.assert_not_called()
        else:
            assert sdk.unregister_buffer.call_args_list == [
                call(device_ptr),
                call(bulk._recv.base),
                call(bulk._send.base),
            ]


def test_host_put_packs_payload_without_copying_gaps_and_reuses_bounded_buffer(registered):
    bulk, sdk, host, _ = registered
    host.raw = b"abcdefghijklmnopqrstuvwx0123456."
    host_ptr = ctypes.addressof(host)
    seen = []

    def save(keys, addrs, sizes, config):
        seen.append((keys, [b"".join(ctypes.string_at(a, n) for a, n in zip(p, s)) for p, s in zip(addrs, sizes)]))
        return [0] * len(keys)

    sdk.batch_put_from_multi_buffers.side_effect = save
    assert bulk.put(
        ["a", "b"],
        [[host_ptr, host_ptr + 8], [host_ptr + 18]],
        [[4, 6], [10]],
        None,
        memory_location=MemoryLocation.HOST,
    )
    assert seen == [(["a"], [b"abcdijklmn"]), (["b"], [b"stuvwx0123"])]


def test_get_preserves_key_order_and_does_not_publish_short_host_read(registered):
    bulk, sdk, host, device = registered
    host_ptr = ctypes.addressof(host)
    device_ptr = ctypes.addressof(device)

    def load(keys, addrs, sizes):
        for ptrs, lengths in zip(addrs, sizes):
            for ptr, length in zip(ptrs, lengths):
                ctypes.memset(ptr, ord("k"), length)
        return [4 if key == "short" else sum(parts) for key, parts in zip(keys, sizes)]

    sdk.batch_get_into_multi_buffers.side_effect = load
    assert bulk.get(
        ["short", "good"],
        [[host_ptr], [host_ptr + 8]],
        [[8], [8]],
        memory_location=MemoryLocation.HOST,
    ) == [-1, 0]
    assert bulk.get(["index"], [[device_ptr]], [[8]], memory_location=MemoryLocation.DEVICE) == [0]
    assert host.raw[:16] == b"........kkkkkkkk"
    assert device.raw == b"kkkkkkkk"


def test_get_rejects_malformed_sdk_results(registered):
    bulk, sdk, host, _ = registered
    sdk.batch_get_into_multi_buffers.return_value = []
    with pytest.raises(mooncake_staging.MooncakeStoreUnavailableError, match="0 results for 1") as error:
        bulk.get(["bad"], [[ctypes.addressof(host)]], [[8]], memory_location=MemoryLocation.HOST)
    assert isinstance(error.value.__cause__, BatchResultShapeError)
    assert host.raw[:8] == b"........"
    sdk.close.assert_called_once_with()


@pytest.mark.parametrize("memory_location", [MemoryLocation.HOST, MemoryLocation.DEVICE])
@pytest.mark.parametrize("failed_op", ["get", "put"])
def test_unconfirmed_batch_drains_store_before_returning_and_blocks_reuse(registered, memory_location, failed_op):
    bulk, sdk, host, device = registered
    assert not bulk.transfers_disabled
    buffer = host if memory_location is MemoryLocation.HOST else device
    args = (["key"], [[ctypes.addressof(buffer)]], [[8]])
    in_sdk = threading.Event()
    finish_sdk = threading.Event()

    def complete_other_batch(*_):
        in_sdk.set()
        assert finish_sdk.wait(timeout=5)
        return [0] if failed_op == "get" else [8]

    def get():
        return bulk.get(*args, memory_location=memory_location)

    def put():
        return bulk.put(*args, None, memory_location=memory_location)

    if failed_op == "get":
        sdk.batch_get_into_multi_buffers.return_value = [-800]
        sdk.batch_put_from_multi_buffers.side_effect = complete_other_batch
        failed, other = get, put
    else:
        sdk.batch_put_from_multi_buffers.return_value = [-800]
        sdk.batch_get_into_multi_buffers.side_effect = complete_other_batch
        failed, other = put, get

    def close_store():
        assert finish_sdk.is_set()
        assert not bulk._send.buffer.closed and not bulk._recv.buffer.closed

    sdk.close.side_effect = close_store
    with ThreadPoolExecutor(max_workers=2) as executor:
        other_future = executor.submit(other)
        try:
            assert in_sdk.wait(timeout=5)
            failed_future = executor.submit(failed)
            with pytest.raises(TimeoutError):
                failed_future.result(timeout=0.1)
            sdk.close.assert_not_called()
        finally:
            finish_sdk.set()
        with pytest.raises(RuntimeError, match="completion unconfirmed"):
            failed_future.result(timeout=5)
        assert other_future.result(timeout=5) in ([True], [0])
    sdk.close.assert_called_once_with()
    assert bulk.transfers_disabled
    assert bulk.exists(["key"]) == [0]
    for op in (get, put):
        with pytest.raises(RuntimeError, match="disabled"):
            op()
    assert sdk.batch_get_into_multi_buffers.call_count == sdk.batch_put_from_multi_buffers.call_count == 1


def test_retired_store_rejects_new_calls_while_native_close_waits(registered, monkeypatch):
    staging, sdk, host, device = registered
    close_started = threading.Event()
    finish_close = threading.Event()

    def close_store():
        close_started.set()
        assert finish_close.wait(timeout=5)

    sdk.close.side_effect = close_store
    sdk.batch_get_into_multi_buffers.return_value = [-800]
    memmove = Mock()
    monkeypatch.setattr(ctypes, "memmove", memmove)

    def try_host_put():
        with pytest.raises(RuntimeError, match="Store disabled"):
            staging.put(["save"], [[ctypes.addressof(host)]], [[8]], None, memory_location=MemoryLocation.HOST)

    with ThreadPoolExecutor(max_workers=3) as executor:
        failed_get = executor.submit(
            staging.get, ["load"], [[ctypes.addressof(device)]], [[8]], memory_location=MemoryLocation.DEVICE
        )
        try:
            assert close_started.wait(timeout=5)
            assert executor.submit(staging.exists, ["probe"]).result(timeout=2) == [0]
            executor.submit(try_host_put).result(timeout=2)
            assert not failed_get.done()
        finally:
            finish_close.set()
        with pytest.raises(RuntimeError, match="completion unconfirmed"):
            failed_get.result(timeout=5)

    sdk.batch_is_exist.assert_not_called()
    sdk.batch_put_from_multi_buffers.assert_not_called()
    sdk.close.assert_called_once_with()
    memmove.assert_not_called()


def test_backend_close_waits_for_timeout_shutdown_and_host_copy(registered, monkeypatch):
    staging, sdk, host, device = registered
    backend = make_backend(sdk, staging)
    staging._close_store = backend._close_store
    copy_started, finish_copy = threading.Event(), threading.Event()
    close_started, finish_close = threading.Event(), threading.Event()

    def copy_host_data(*_):
        copy_started.set()
        assert finish_copy.wait(timeout=5)
        assert not staging._recv.buffer.closed

    def close_store():
        close_started.set()
        assert finish_close.wait(timeout=5)

    monkeypatch.setattr(ctypes, "memmove", copy_host_data)
    sdk.batch_get_into_multi_buffers.side_effect = [[8], [-800]]
    sdk.close.side_effect = close_store
    with ThreadPoolExecutor(max_workers=3) as executor:
        host_get = executor.submit(
            backend.get, ["host"], [[ctypes.addressof(host)]], [[8]], memory_location=MemoryLocation.HOST
        )
        try:
            assert copy_started.wait(timeout=5)
            failed_get = executor.submit(
                backend.get, ["device"], [[ctypes.addressof(device)]], [[8]], memory_location=MemoryLocation.DEVICE
            )
            assert close_started.wait(timeout=5)
            shutdown = executor.submit(backend.close)
            with pytest.raises(TimeoutError):
                shutdown.result(timeout=0.1)
            sdk.close.assert_called_once_with()
            assert not staging._recv.buffer.closed

            finish_close.set()
            assert failed_get.result(timeout=5) is None
            with pytest.raises(TimeoutError):
                shutdown.result(timeout=0.1)
            assert not staging._recv.buffer.closed
        finally:
            finish_copy.set()
            finish_close.set()
        assert host_get.result(timeout=5) == [0]
        shutdown.result(timeout=5)

    assert staging._recv.buffer.closed and staging._send.buffer.closed
    assert backend.transfers_disabled
    assert backend.exists(["key"]) == [0]
    backend.close()
    sdk.close.assert_called_once_with()


def test_explicit_shutdown_waits_for_in_flight_timeout_without_deregistering(registered, monkeypatch):
    staging, sdk, _, device = registered
    get_started, finish_get, shutdown_waiting = threading.Event(), threading.Event(), threading.Event()
    wait_for = staging._store_state_changed.wait_for

    def get(*_):
        get_started.set()
        assert finish_get.wait(timeout=5)
        return [-800]

    def wait_for_active_calls(predicate):
        shutdown_waiting.set()
        return wait_for(predicate)

    sdk.batch_get_into_multi_buffers.side_effect = get
    monkeypatch.setattr(staging._store_state_changed, "wait_for", wait_for_active_calls)
    with ThreadPoolExecutor(max_workers=2) as executor:
        transfer = executor.submit(
            staging.get, ["key"], [[ctypes.addressof(device)]], [[8]], memory_location=MemoryLocation.DEVICE
        )
        try:
            assert get_started.wait(timeout=5)
            shutdown = executor.submit(staging.shutdown)
            assert shutdown_waiting.wait(timeout=5)
            assert staging.exists(["next"]) == [0]
            sdk.close.assert_not_called()
            sdk.unregister_buffer.assert_not_called()
        finally:
            finish_get.set()
        with pytest.raises(RuntimeError, match="completion unconfirmed"):
            transfer.result(timeout=5)
        shutdown.result(timeout=5)

    sdk.close.assert_called_once_with()
    sdk.unregister_buffer.assert_not_called()
    assert staging._recv.buffer.closed and staging._send.buffer.closed


def test_concurrent_shutdown_reports_failure_and_preserves_mappings_for_retry(monkeypatch):
    monkeypatch.setattr(mooncake_staging, "_HOST_STAGING_BYTES", 16)
    sdk = Mock()
    sdk.register_buffer.return_value = sdk.unregister_buffer.return_value = 0
    staging = mooncake_staging.MooncakeHostStaging(sdk, sdk.close)
    staging.register([BufferDescriptor(address=100, size_bytes=16, memory_location=MemoryLocation.HOST)])
    close_started, finish_close, shutdown_waiting = threading.Event(), threading.Event(), threading.Event()
    wait_for = staging._store_state_changed.wait_for

    def fail_close():
        close_started.set()
        assert finish_close.wait(timeout=5)
        raise RuntimeError("SDK close failed")

    def wait_for_shutdown(predicate):
        shutdown_waiting.set()
        return wait_for(predicate)

    sdk.close.side_effect = fail_close
    with ThreadPoolExecutor(max_workers=2) as executor:
        owner = executor.submit(staging.shutdown)
        try:
            assert close_started.wait(timeout=5)
            monkeypatch.setattr(staging._store_state_changed, "wait_for", wait_for_shutdown)
            waiter = executor.submit(staging.shutdown)
            assert shutdown_waiting.wait(timeout=5)
        finally:
            finish_close.set()
        with pytest.raises(RuntimeError, match="SDK close failed"):
            owner.result(timeout=5)
        with pytest.raises(RuntimeError):
            waiter.result(timeout=5)

    sdk.close.assert_called_once_with()
    assert sdk.unregister_buffer.call_count == 2
    assert not staging._recv.buffer.closed and not staging._send.buffer.closed
    assert staging.exists(["next"]) == [0]
    sdk.close.side_effect = None
    staging.shutdown()
    assert sdk.close.call_count == 2
    assert sdk.unregister_buffer.call_count == 2
    assert staging._recv.buffer.closed and staging._send.buffer.closed


def test_forward_after_timeout_preserves_failed_receipt_without_reinitializing_store(monkeypatch):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector

    monkeypatch.setattr(mooncake_staging, "_HOST_STAGING_BYTES", 16)
    sdk = Mock()
    sdk.close.return_value = 0
    sdk.batch_get_into_multi_buffers.return_value = [-800]
    backend = make_backend(sdk)
    setup_store = Mock(side_effect=AssertionError("a retired Store must not be reopened"))
    monkeypatch.setattr(backend, "_setup_store", setup_store)
    staging = mooncake_staging.MooncakeHostStaging(sdk, backend._close_store)
    device = ctypes.create_string_buffer(8)
    sdk.register_buffer.return_value = 0
    staging.register([BufferDescriptor(address=100, size_bytes=32, memory_location=MemoryLocation.HOST)])
    backend._host_staging = staging
    connector = Mock()
    connector.connector_worker.m_store = backend
    connector.connector_worker.get_finished.return_value = (set(), set())
    connector.connector_worker.get_failed_requests.side_effect = [{"failed"}, set()]
    try:
        assert backend.get(["page"], [[ctypes.addressof(device)]], [[8]], memory_location=MemoryLocation.DEVICE) is None
        assert backend.store is None
        assert backend.transfers_disabled
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

        worker = KVPoolWorker.__new__(KVPoolWorker)
        worker.m_store = backend
        worker.kv_send_thread = None
        worker._transfer_layout = object()
        assert worker.build_connector_worker_meta().transfers_disabled
        connector.get_finished.side_effect = lambda ids: AscendStoreConnector.get_finished(connector, ids)
        for failed in ({"failed"}, set()):
            connector._current_step_has_real_forward = True
            result = AscendStoreConnector.get_transfer_results(connector, set())
            assert result.failed_recving == failed
            assert backend.exists(["new-page"]) == [0]
        setup_store.assert_not_called()
        sdk.close.assert_called_once_with()
    finally:
        staging.shutdown(registration_failed=True)


def test_retired_store_fails_queued_reads_without_stopping_receiver(registered, monkeypatch):
    staging, sdk, host, device = registered
    backend = make_backend(sdk, staging)
    monkeypatch.setattr(backend, "set_device", Mock())
    monkeypatch.setattr(backend, "_build_replicate_config", Mock(return_value=object()))
    db = ChunkedTokenDatabase([KeyMetadata("m", 0, 0, 0, group) for group in (0, 1)], [16, 16], None)
    db.set_group_buffers(
        {0: [ctypes.addressof(host)], 1: [ctypes.addressof(device)]}, {0: [8], 1: [8]}, {0: [8], 1: [8]}
    )
    receiver = KVCacheStoreRecvingThread(backend, db, 16, tp_rank=0, host_memory_group_ids=frozenset({0}))
    draining = threading.Event()
    release_shutdown = threading.Event()
    completions = {name: threading.Event() for name in ("current", "queued", "after")}

    def close_store():
        draining.set()
        assert release_shutdown.wait(5)

    def add_request(name):
        receiver.add_request(
            ReqMeta(
                req_id=name,
                token_len_chunk=16,
                block_ids_by_group=[[1], [1]],
                kv_cache_group_ids=[0, 1],
                block_hashes=[b"h0"],
                load_spec=LoadSpec(0, 16, can_load=True, token_len=16),
            )
        )

    finish_failed = receiver._finish_failed_receives

    def record_completion(requests):
        finish_failed(requests)
        for request in requests:
            completions[request.req_id].set()

    sdk.close.side_effect = close_store
    sdk.batch_get_into_multi_buffers.return_value = [-800]
    monkeypatch.setattr(receiver, "_finish_failed_receives", record_completion)
    receiver.start()
    try:
        add_request("current")
        assert draining.wait(5)
        add_request("queued")
        assert backend.put(["page"], [[ctypes.addressof(host)]], [[8]], memory_location=MemoryLocation.HOST) is False
        assert not completions["current"].is_set()
        release_shutdown.set()
        assert completions["queued"].wait(5)
        add_request("after")
        assert completions["after"].wait(5)
        assert receiver.is_alive()
        receiver.raise_if_failed()
        request_ids = set(completions)
        assert receiver.get_and_clear_receive_results(request_ids, set()) == (request_ids, request_ids)
        sdk.batch_get_into_multi_buffers.assert_called_once()
        sdk.batch_put_from_multi_buffers.assert_not_called()
        sdk.close.assert_called_once_with()
    finally:
        release_shutdown.set()
        receiver.stop()
        receiver.join(timeout=5)


def test_missing_object_does_not_disable_store(registered):
    bulk, sdk, host, _ = registered
    sdk.batch_get_into_multi_buffers.return_value = [-704]
    assert bulk.get(["missing"], [[ctypes.addressof(host)]], [[8]], memory_location=MemoryLocation.HOST) == [-704]
    assert not bulk.transfers_disabled
    sdk.close.assert_not_called()


def test_failed_store_close_terminates_worker_before_reporting_completion(monkeypatch):
    sdk = Mock()
    sdk.batch_get_into_multi_buffers.return_value = [-800]
    sdk.close.side_effect = RuntimeError("could not close Store")
    terminate_worker = Mock(side_effect=SystemExit(1))
    monkeypatch.setattr(mooncake_staging.os, "_exit", terminate_worker)
    staging = mooncake_staging.MooncakeHostStaging(sdk, sdk.close)
    sdk.register_buffer.return_value = 0
    staging.register([BufferDescriptor(address=100, size_bytes=32, memory_location=MemoryLocation.HOST)])
    device_buffer = ctypes.create_string_buffer(8)

    try:
        with pytest.raises(SystemExit) as exit_status:
            staging.get(["key"], [[ctypes.addressof(device_buffer)]], [[8]], memory_location=MemoryLocation.DEVICE)
        assert exit_status.value.code == 1
        terminate_worker.assert_called_once_with(1)
        assert not staging._recv.buffer.closed
    finally:
        # The real worker exits on this branch. The patched exit leaves the test process alive.
        staging._release_buffers()


def test_unknown_memory_location_rejected_before_copy_or_sdk(registered, monkeypatch):
    bulk, sdk, host, _ = registered
    memmove = Mock()
    monkeypatch.setattr(ctypes, "memmove", memmove)
    args = (["bad"], [[ctypes.addressof(host)]], [[8]])
    with pytest.raises(ValueError, match="PUT memory location"):
        bulk.put(*args, None, memory_location="host")
    with pytest.raises(ValueError, match="GET memory location"):
        bulk.get(*args, memory_location="host")
    memmove.assert_not_called()
    sdk.batch_put_from_multi_buffers.assert_not_called()
    sdk.batch_get_into_multi_buffers.assert_not_called()


@pytest.mark.parametrize(("offset", "size", "message"), [(28, 8, "outside"), (0, 18, "capacity")])
def test_invalid_host_geometry_never_reaches_sdk(registered, offset, size, message):
    bulk, sdk, host, _ = registered
    with pytest.raises(ValueError, match=message):
        bulk.get(["bad"], [[ctypes.addressof(host) + offset]], [[size]], memory_location=MemoryLocation.HOST)
    sdk.batch_get_into_multi_buffers.assert_not_called()


@pytest.mark.parametrize(
    ("async_flag", "ssd_offload", "ssd_prefetch"),
    [("", False, False), ("0", False, False), (None, True, False), (None, False, True)],
)
def test_mixed_registration_rejects_unsupported_store_modes(monkeypatch, async_flag, ssd_offload, ssd_prefetch):
    backend = make_backend(Mock())
    backend._use_store_independent_te = True
    backend.config = SimpleNamespace(enable_ssd_offload=ssd_offload, enable_ssd_prefetch=ssd_prefetch)
    initialize = Mock()
    monkeypatch.setattr(backend, "ensure_initialized", initialize)
    monkeypatch.delenv("ASCEND_USE_ASYNC_TRANSFER", raising=False)
    if async_flag is not None:
        monkeypatch.setenv("ASCEND_USE_ASYNC_TRANSFER", async_flag)
    message = "synchronous Ascend Direct" if async_flag is not None else "DDR Store"

    with pytest.raises(ValueError, match=message):
        backend.register_buffer([BufferDescriptor(address=100, size_bytes=32, memory_location=MemoryLocation.HOST)])
    initialize.assert_not_called()
    backend.store.register_buffer.assert_not_called()


@pytest.mark.parametrize(
    "missing_method",
    [
        "close",
        "register_buffer",
        "unregister_buffer",
        "batch_put_from_multi_buffers",
        "batch_get_into_multi_buffers",
        "batch_is_exist",
        "remove_all",
    ],
)
def test_mixed_registration_rejects_incomplete_sdk_before_allocating_staging(monkeypatch, missing_method):
    sdk = Mock()
    setattr(sdk, missing_method, None)
    backend = make_backend(sdk)
    backend._use_store_independent_te = True
    backend.config = SimpleNamespace(enable_ssd_offload=False, enable_ssd_prefetch=False)
    monkeypatch.delenv("ASCEND_USE_ASYNC_TRANSFER", raising=False)

    allocate_staging = Mock()
    monkeypatch.setattr(mooncake_backend, "MooncakeHostStaging", allocate_staging)
    with pytest.raises(RuntimeError, match=f"Store methods: {missing_method}"):
        backend.register_buffer([BufferDescriptor(address=100, size_bytes=32, memory_location=MemoryLocation.HOST)])
    allocate_staging.assert_not_called()
    assert backend._host_staging is None


@pytest.fixture
def routing_backend(request, monkeypatch):
    if request.param:
        staging, sdk, host, device = request.getfixturevalue("registered")
    else:
        staging, host = None, None
        sdk, device = Mock(), ctypes.create_string_buffer(8)
    backend = make_backend(sdk, staging)
    backend._lazy_init = False
    monkeypatch.setattr(backend, "_build_replicate_config", Mock(return_value=object()))
    sdk.batch_put_from_multi_buffers.return_value = [0]
    sdk.batch_get_into_multi_buffers.return_value = [8]
    return backend, host, device


@pytest.mark.parametrize(
    ("routing_backend", "memory_location"),
    [
        pytest.param(True, MemoryLocation.HOST, id="mixed-host"),
        pytest.param(True, MemoryLocation.DEVICE, id="mixed-indexer"),
        pytest.param(False, MemoryLocation.DEVICE, id="device-only"),
    ],
    indirect=["routing_backend"],
)
def test_backend_routes_buffers(routing_backend, memory_location):
    backend, host, device = routing_backend
    uses_host_staging = memory_location is MemoryLocation.HOST
    address = ctypes.addressof(host if uses_host_staging else device)
    assert backend.put(["key"], [[address]], [[8]], memory_location=memory_location) == [True]
    put_address = backend.store.batch_put_from_multi_buffers.call_args.args[1][0][0]
    assert (put_address != address) is uses_host_staging
    assert backend.get(["key"], [[address]], [[8]], memory_location=memory_location) == [0]
    get_address = backend.store.batch_get_into_multi_buffers.call_args.args[1][0][0]
    assert (get_address != address) is uses_host_staging


@pytest.mark.parametrize(
    ("routing_backend", "memory_location", "error", "message"),
    [
        pytest.param(True, None, ValueError, "requires an explicit memory location", id="mixed-unspecified"),
        pytest.param(False, MemoryLocation.HOST, RuntimeError, "Host buffers have not been registered", id="no-host"),
    ],
    indirect=["routing_backend"],
)
def test_backend_rejects_inconsistent_memory_location(routing_backend, memory_location, error, message):
    backend, _, device = routing_backend
    for operation in (backend.put, backend.get):
        with pytest.raises(error, match=message):
            operation(["key"], [[ctypes.addressof(device)]], [[8]], memory_location=memory_location)
    backend.store.batch_put_from_multi_buffers.assert_not_called()
    backend.store.batch_get_into_multi_buffers.assert_not_called()


def test_host_get_completes_while_host_put_waits_in_sdk(registered):
    bulk, sdk, host, _ = registered
    entered, release = threading.Event(), threading.Event()
    host_ptr = ctypes.addressof(host)

    def put(keys, addrs, sizes, config):
        assert ctypes.string_at(addrs[0][0], 8) == b"........"
        entered.set()
        assert release.wait(5)
        assert ctypes.string_at(addrs[0][0], 8) == b"........"
        return [0]

    def get(keys, addrs, sizes):
        ctypes.memset(addrs[0][0], ord("k"), 8)
        return [8]

    sdk.batch_put_from_multi_buffers.side_effect = put
    sdk.batch_get_into_multi_buffers.side_effect = get
    with ThreadPoolExecutor(2) as executor:
        sending = executor.submit(bulk.put, ["send"], [[host_ptr]], [[8]], None, memory_location=MemoryLocation.HOST)
        try:
            assert entered.wait(5)
            receiving = executor.submit(
                bulk.get, ["recv"], [[host_ptr + 8]], [[8]], memory_location=MemoryLocation.HOST
            )
            assert receiving.result(timeout=3) == [0]
            assert host.raw[:16] == b"........kkkkkkkk"
        finally:
            release.set()
        assert sending.result(timeout=3) == [True]
    assert bulk._send.base != bulk._recv.base


@pytest.mark.parametrize("operation", ["get", "put"])
@pytest.mark.parametrize("parts", [[16], [8, 8], [17], [8, 9]])
def test_host_key_capacity_is_checked_before_sdk(registered, operation, parts):
    bulk, sdk, host, _ = registered
    ptr = ctypes.addressof(host)
    addrs = [ptr + sum(parts[:i]) for i in range(len(parts))]
    sdk.batch_get_into_multi_buffers.return_value = [sum(parts)]
    sdk.batch_put_from_multi_buffers.return_value = [0]

    def transfer():
        if operation == "get":
            return bulk.get(["boundary"], [addrs], [parts], memory_location=MemoryLocation.HOST)
        return bulk.put(["boundary"], [addrs], [parts], None, memory_location=MemoryLocation.HOST)

    if sum(parts) <= 16:
        assert transfer() == ([0] if operation == "get" else [True])
    else:
        with pytest.raises(ValueError, match="staging capacity"):
            transfer()
        sdk.batch_get_into_multi_buffers.assert_not_called()
        sdk.batch_put_from_multi_buffers.assert_not_called()


def test_invalid_later_host_key_does_not_issue_earlier_batch(registered):
    bulk, sdk, host, _ = registered
    ptr = ctypes.addressof(host)
    with pytest.raises(ValueError, match="staging capacity"):
        bulk.get(["first", "bad"], [[ptr], [ptr]], [[8], [17]], memory_location=MemoryLocation.HOST)
    sdk.batch_get_into_multi_buffers.assert_not_called()


def test_staging_pages_are_faulted_and_zeroed_before_registration(monkeypatch):
    monkeypatch.setattr(mooncake_staging, "_HOST_STAGING_BYTES", 16)
    sdk = Mock()
    sdk.unregister_buffer.return_value = 0
    bulk = mooncake_staging.MooncakeHostStaging(sdk, sdk.close)

    def register(ptr, size):
        assert ctypes.string_at(ptr, size) == bytes(size)
        return 0

    sdk.register_buffer.side_effect = register
    try:
        bulk.register([BufferDescriptor(address=100, size_bytes=32, memory_location=MemoryLocation.HOST)])
    finally:
        bulk.shutdown(registration_failed=True)
    sdk.close.assert_called_once_with()


@pytest.mark.parametrize(
    ("device_sizes", "unregister_status", "close_status"),
    [
        pytest.param((64, 128), 0, 0, id="roll-back-registered-device"),
        pytest.param((8,), -1, 0, id="close-after-deregister-failure"),
        pytest.param((8,), -1, -1, id="retry-after-close-failure"),
    ],
)
def test_registration_rollback_keeps_mappings_until_store_closes(
    monkeypatch, device_sizes, unregister_status, close_status
):
    monkeypatch.setattr(mooncake_staging, "_HOST_STAGING_BYTES", 16)
    monkeypatch.delenv("ASCEND_USE_ASYNC_TRANSFER", raising=False)
    sdk = Mock()
    device_buffers = [
        BufferDescriptor(address=address, size_bytes=size)
        for address, size in zip((200, 300)[: len(device_sizes)], device_sizes, strict=True)
    ]
    sdk.unregister_buffer.side_effect = [0] * (len(device_buffers) - 1) + [unregister_status, 0, 0]
    backend = make_backend(sdk)
    backend._use_store_independent_te = True
    backend.config = SimpleNamespace(enable_ssd_offload=False, enable_ssd_prefetch=False)
    staging_at_close = []

    def fail_device_registration(ptr, size):
        assert backend.exists(["key"]) == [0]
        assert backend.get(["key"], [[200]], [[8]], memory_location=MemoryLocation.DEVICE) is None
        sdk.batch_get_into_multi_buffers.assert_not_called()
        return -600 if ptr == device_buffers[-1].address else 0

    def close_store():
        staging = backend._host_staging
        assert not staging._send.buffer.closed and not staging._recv.buffer.closed
        staging_at_close.append(staging)
        return close_status if len(staging_at_close) == 1 else 0

    sdk.register_buffer.side_effect = fail_device_registration
    sdk.close.side_effect = close_store
    with pytest.raises(RuntimeError, match="registration failed.*-600"):
        backend.register_buffer(
            [
                BufferDescriptor(address=100, size_bytes=32, memory_location=MemoryLocation.HOST),
                *device_buffers,
            ]
        )

    sdk.close.assert_called_once_with()
    sdk.batch_is_exist.assert_not_called()
    sdk.batch_get_into_multi_buffers.assert_not_called()
    (staging,) = staging_at_close
    assert sdk.register_buffer.call_args_list == [
        call(staging._send.base, 16),
        call(staging._recv.base, 16),
        *(call(buffer.address, buffer.size_bytes) for buffer in device_buffers),
    ]
    unregister_calls = [
        *(call(buffer.address) for buffer in reversed(device_buffers[:-1])),
        call(staging._recv.base),
        call(staging._send.base),
    ]
    assert sdk.unregister_buffer.call_args_list == unregister_calls
    if close_status == 0:
        assert staging._send.buffer.closed and staging._recv.buffer.closed
        assert backend.store is None and backend._host_staging is None
        assert not backend._store_initialized
    else:
        assert not staging._send.buffer.closed and not staging._recv.buffer.closed
        assert backend.store is sdk and backend._host_staging is staging
        assert backend.transfers_disabled
        backend.close()
        assert sdk.close.call_count == 2
        assert sdk.unregister_buffer.call_args_list == [*unregister_calls, call(staging._recv.base)]
        assert staging._send.buffer.closed and staging._recv.buffer.closed
        assert backend.store is None
