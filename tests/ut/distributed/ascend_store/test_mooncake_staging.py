# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import ctypes
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend, mooncake_staging
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor, MemoryLocation


def make_backend(store, staging=None):
    backend = MooncakeBackend.__new__(MooncakeBackend)
    backend.store = store
    backend._host_staging = staging
    backend._store_init_lock = threading.Lock()
    backend._store_initialized = True
    backend._device_regions = {}
    backend._released_regions = set()
    return backend


@pytest.mark.parametrize("operation", ["put", "get"])
def test_ordinary_backend_does_not_swallow_missing_store(operation):
    backend = make_backend(None)
    backend._lazy_init = False
    with pytest.raises(AssertionError):
        getattr(backend, operation)(["key"], [[100]], [[8]])


def test_device_only_registration_bypasses_host_staging(monkeypatch):
    sdk = Mock()
    sdk.register_buffer.return_value = 0
    backend = make_backend(sdk)
    backend._use_store_independent_te = True
    staging = Mock()
    monkeypatch.setattr(mooncake_backend, "MooncakeHostStaging", staging)

    backend.register_buffer([BufferDescriptor(address=100, size_bytes=32)])

    staging.assert_not_called()
    assert backend._host_staging is None
    sdk.register_buffer.assert_called_once_with(100, 32)
    assert backend._device_regions == {100: 32}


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


@pytest.mark.parametrize("method", ["release_for_recovery", "close"])
def test_backend_releases_staging_once(method):
    staging = Mock()
    backend = make_backend(Mock(), staging)
    backend.store.close.return_value = 0
    staging.shutdown.side_effect = backend._close_store
    getattr(backend, method)()
    staging.shutdown.assert_called_once_with()
    assert backend._host_staging is None
    backend.close()
    staging.shutdown.assert_called_once_with()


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
        bulk.shutdown()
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
    )
    assert seen == [(["a"], [b"abcdijklmn"]), (["b"], [b"stuvwx0123"])]


def test_get_preserves_key_order_and_does_not_publish_short_host_read(registered):
    bulk, sdk, host, _ = registered
    host_ptr = ctypes.addressof(host)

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
    ) == [-1, 0]
    assert host.raw[:16] == b"........kkkkkkkk"


@pytest.mark.parametrize("operation", ["get", "put"])
@pytest.mark.parametrize("result", [[-800], [-1], [], [0, 0], None, TimeoutError(), RuntimeError("submit failed")])
def test_unconfirmed_transfer_exits_before_reuse(registered, monkeypatch, operation, result):
    bulk, sdk, target, _ = registered
    ptr = ctypes.addressof(target)
    before = target.raw
    method = sdk.batch_get_into_multi_buffers if operation == "get" else sdk.batch_put_from_multi_buffers
    if isinstance(result, Exception):
        method.side_effect = result
    else:
        method.return_value = result
    exit_worker = Mock(side_effect=SystemExit(1))
    monkeypatch.setattr(mooncake_staging, "os", SimpleNamespace(_exit=exit_worker))
    with pytest.raises(SystemExit):
        if operation == "get":
            bulk.get(["key"], [[ptr]], [[8]])
        else:
            bulk.put(["key"], [[ptr]], [[8]], None)
    exit_worker.assert_called_once_with(1)
    assert target.raw == before
    sdk.close.assert_not_called()
    sdk.unregister_buffer.assert_not_called()


@pytest.mark.parametrize("location", [MemoryLocation.HOST, MemoryLocation.DEVICE])
@pytest.mark.parametrize("operation", ["get", "put"])
def test_shutdown_waits_for_transfers_and_blocks_new_calls(registered, location, operation):
    bulk, sdk, host, device = registered
    backend = make_backend(sdk, bulk)
    backend._lazy_init = False
    backend._build_replicate_config = Mock(return_value=None)
    ptr = ctypes.addressof(host if location is MemoryLocation.HOST else device)
    entered, release, closing = threading.Event(), threading.Event(), threading.Event()

    def submit(*args):
        entered.set()
        release.wait(5)
        return [8 if operation == "get" else 0]

    def transfer():
        if operation == "get":
            return backend.get(["key"], [[ptr]], [[8]], memory_location=location)
        return backend.put(["key"], [[ptr]], [[8]], None, memory_location=location)

    def shutdown():
        closing.set()
        bulk.shutdown()

    sdk.batch_get_into_multi_buffers.side_effect = submit
    sdk.batch_put_from_multi_buffers.side_effect = submit
    with ThreadPoolExecutor(3) as executor:
        pending = executor.submit(transfer)
        assert entered.wait(5)
        closing_calls = [executor.submit(shutdown) for _ in range(2)]
        try:
            assert closing.wait(5)
            sdk.unregister_buffer.assert_not_called()
            assert not bulk._recv.buffer.closed and not bulk._send.buffer.closed
        finally:
            release.set()
        assert pending.result(timeout=5) == ([0] if operation == "get" else [True])
        for task in closing_calls:
            task.result(timeout=5)
    sdk.close.assert_called_once_with()
    assert transfer() is (None if operation == "get" else False)


def test_missing_object_does_not_disable_store(registered):
    bulk, sdk, host, _ = registered
    sdk.batch_get_into_multi_buffers.return_value = [-704]
    assert bulk.get(["missing"], [[ctypes.addressof(host)]], [[8]]) == [-704]
    sdk.batch_get_into_multi_buffers.return_value = [8]
    assert bulk.get(["next"], [[ctypes.addressof(host)]], [[8]]) == [0]
    sdk.close.assert_not_called()


def test_confirmed_put_failure_allows_retry(registered):
    bulk, sdk, host, _ = registered
    sdk.batch_put_from_multi_buffers.side_effect = [[-600], [0]]
    for expected in [False, True]:
        assert bulk.put(["key"], [[ctypes.addressof(host)]], [[8]], None) == [expected]


@pytest.mark.parametrize("operation", ["put", "get"])
@pytest.mark.parametrize("short_list", ["keys", "addrs", "sizes"])
def test_host_batch_length_mismatch_precedes_copy_and_submit(registered, monkeypatch, operation, short_list):
    bulk, sdk, host, _ = registered
    ptr = ctypes.addressof(host)
    # Two keys require separate batches. Validate both before submitting the first.
    args = {"keys": ["a", "b"], "addrs": [[ptr], [ptr + 16]], "sizes": [[16], [16]]}
    args[short_list].pop()
    copy_key = Mock()
    monkeypatch.setattr(bulk, "_copy_key", copy_key)
    with pytest.raises(ValueError):
        if operation == "put":
            bulk.put(**args, config=None)
        else:
            bulk.get(**args)
    copy_key.assert_not_called()
    sdk.batch_put_from_multi_buffers.assert_not_called()
    sdk.batch_get_into_multi_buffers.assert_not_called()


@pytest.mark.parametrize("operation", ["put", "get"])
@pytest.mark.parametrize(("offsets", "sizes"), [([], []), ([0], [4, 4]), ([0, 4], [4])])
def test_invalid_key_parts_fail_before_first_batch(registered, monkeypatch, operation, offsets, sizes):
    bulk, sdk, host, _ = registered
    ptr = ctypes.addressof(host)
    # Even when the first key fills the buffer, validate the next key before any transfer.
    args = (["first", "invalid"], [[ptr], [ptr + 16 + offset for offset in offsets]], [[16], sizes])
    copy_key = Mock()
    monkeypatch.setattr(bulk, "_copy_key", copy_key)
    with pytest.raises(ValueError):
        if operation == "put":
            bulk.put(*args, config=None)
        else:
            bulk.get(*args)
    copy_key.assert_not_called()
    sdk.batch_put_from_multi_buffers.assert_not_called()
    sdk.batch_get_into_multi_buffers.assert_not_called()


def test_unknown_memory_location_rejected_before_copy_or_sdk(registered, monkeypatch):
    bulk, sdk, host, _ = registered
    backend = make_backend(sdk, bulk)
    memmove = Mock()
    monkeypatch.setattr(ctypes, "memmove", memmove)
    args = (["bad"], [[ctypes.addressof(host)]], [[8]])
    with pytest.raises(ValueError, match="PUT memory location"):
        backend.put(*args, memory_location="host")
    with pytest.raises(ValueError, match="GET memory location"):
        backend.get(*args, memory_location="host")
    memmove.assert_not_called()
    sdk.batch_put_from_multi_buffers.assert_not_called()
    sdk.batch_get_into_multi_buffers.assert_not_called()


@pytest.mark.parametrize(("offset", "size", "message"), [(28, 8, "outside"), (0, 18, "capacity")])
def test_invalid_host_geometry_never_reaches_sdk(registered, offset, size, message):
    bulk, sdk, host, _ = registered
    with pytest.raises(ValueError, match=message):
        bulk.get(["bad"], [[ctypes.addressof(host) + offset]], [[size]])
    sdk.batch_get_into_multi_buffers.assert_not_called()


@pytest.mark.parametrize(
    ("store_owned", "ssd_offload", "ssd_prefetch", "error", "message"),
    [
        (False, False, False, RuntimeError, "Store-owned transfer engine"),
        (True, True, False, ValueError, "DDR Store"),
        (True, False, True, ValueError, "DDR Store"),
    ],
)
def test_mixed_registration_rejects_unsupported_store_modes(
    monkeypatch, store_owned, ssd_offload, ssd_prefetch, error, message
):
    backend = make_backend(Mock())
    backend._use_store_independent_te = store_owned
    backend.config = SimpleNamespace(enable_ssd_offload=ssd_offload, enable_ssd_prefetch=ssd_prefetch)
    initialize = Mock()
    monkeypatch.setattr(backend, "ensure_initialized", initialize)

    with pytest.raises(error, match=message):
        backend.register_buffer([BufferDescriptor(address=100, size_bytes=32, memory_location=MemoryLocation.HOST)])
    initialize.assert_not_called()
    backend.store.register_buffer.assert_not_called()


def test_staging_reuses_store_lookup_and_reset(registered):
    staging, sdk, _, _ = registered
    backend = make_backend(sdk, staging)
    backend._lazy_init = False
    backend._prefetch_conf = mooncake_backend.SsdPrefetchConf.disabled()
    sdk.batch_is_exist.return_value = [1, 0]
    assert backend.exists(["a", "b"]) == [1, 0]
    sdk.batch_is_exist.assert_called_once_with(["a", "b"])
    sdk.remove_all.return_value = 2
    backend.remove_all()
    sdk.remove_all.assert_called_once_with(force=True)
    sdk.remove_all.return_value = -1
    with pytest.raises(RuntimeError, match="remove_all failed"):
        backend.remove_all()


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


@pytest.mark.parametrize("routing_backend", [True], indirect=True)
@pytest.mark.parametrize("result", [[-800], [-1], [], [0, 0], None, TimeoutError(), RuntimeError("submit failed")])
def test_indexer_reuses_device_failure_handling(routing_backend, result):
    backend, _, device = routing_backend
    args = (["index"], [[ctypes.addressof(device)]], [[8]])
    sdk = backend.store
    sdk.batch_put_from_multi_buffers.side_effect = [result, [0]]
    sdk.batch_get_into_multi_buffers.side_effect = [result, [8]]
    expected = [rc >= 0 for rc in result] if isinstance(result, list) else False
    assert backend.put(*args, memory_location=MemoryLocation.DEVICE) == expected
    expected_get = result if isinstance(result, list) and len(result) == 1 else None
    assert backend.get(*args, memory_location=MemoryLocation.DEVICE) == expected_get
    assert backend.put(*args, memory_location=MemoryLocation.DEVICE) == [True]
    assert backend.get(*args, memory_location=MemoryLocation.DEVICE) == [0]


@pytest.mark.parametrize("routing_backend", [True, False], indirect=True)
@pytest.mark.parametrize("count", [0, 4, 8])
def test_indexer_checks_length_without_changing_ordinary_get(routing_backend, count):
    backend, host, device = routing_backend
    backend.store.batch_get_into_multi_buffers.return_value = [count]
    result = backend.get(["index"], [[ctypes.addressof(device)]], [[8]], memory_location=MemoryLocation.DEVICE)
    assert result == ([-1] if host is not None and count != 8 else [0])


@pytest.mark.parametrize(
    ("routing_backend", "memory_location", "error", "message"),
    [
        pytest.param(
            True,
            None,
            ValueError,
            r"Unsupported Mooncake (PUT|GET) memory location: None",
            id="mixed-unspecified",
        ),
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


@pytest.mark.parametrize("method", ["close", "release_for_recovery"])
@pytest.mark.parametrize("close_status", [0, -1])
def test_shutdown_error_keeps_staging_only_if_store_is_live(method, close_status):
    sdk, staging = Mock(), Mock()
    backend = make_backend(sdk, staging)
    sdk.close.return_value = close_status

    def shutdown():
        backend._close_store()
        raise RuntimeError("unregister failed")

    staging.shutdown.side_effect = shutdown
    with pytest.raises(RuntimeError, match="close failed" if close_status else "unregister failed"):
        getattr(backend, method)()
    assert backend._host_staging is (staging if close_status else None)
    assert backend.store is (sdk if close_status else None)


def test_host_get_completes_while_host_put_waits_in_sdk(registered):
    bulk, sdk, host, _ = registered
    backend = make_backend(sdk, bulk)
    backend._build_replicate_config = Mock(return_value=None)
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
        sending = executor.submit(
            backend.put, ["send"], [[host_ptr]], [[8]], memory_location=MemoryLocation.HOST
        )
        try:
            assert entered.wait(5)
            receiving = executor.submit(
                backend.get, ["recv"], [[host_ptr + 8]], [[8]], memory_location=MemoryLocation.HOST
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
            return bulk.get(["boundary"], [addrs], [parts])
        return bulk.put(["boundary"], [addrs], [parts], None)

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
        bulk.get(["first", "bad"], [[ptr], [ptr]], [[8], [17]])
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
        bulk.shutdown()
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
        assert not staging.ready
        backend.close()
        assert sdk.close.call_count == 2
        assert sdk.unregister_buffer.call_args_list == [*unregister_calls, call(staging._recv.base)]
        assert staging._send.buffer.closed and staging._recv.buffer.closed
        assert backend.store is None
