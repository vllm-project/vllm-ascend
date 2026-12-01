# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import time

import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO
from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import HandoffProtection, acknowledge_handoff

from .test_shared_io import MemoryBackend, plan


def setup_hold(tp=2, start=False):
    backend = MemoryBackend()
    io = MemcacheStoreLayoutIO(backend)
    source = ctypes.create_string_buffer(b"abcdefgh", 8)
    session = io.begin([plan(source)], writing=True)
    io.copy(session)
    io.finish(session)
    manager = HandoffProtection(io, tp, start=start)
    return backend, io, manager


def protect(manager, token="a" * 32):
    manager.protect(token, ("shared-key",), time.monotonic() + 60, 90000)


def test_requires_every_consumer_and_does_not_delete_objects():
    backend, io, manager = setup_hold()
    protect(manager)
    acknowledge_handoff(backend, "a" * 32, 0, 2, 2)
    manager.reap()
    assert "shared-key" in backend.leases
    acknowledge_handoff(backend, "a" * 32, 1, 2, 2)
    manager.reap()
    assert not manager.holds and "shared-key" not in backend.leases
    assert backend.batch_is_readable(["shared-key"]) == [True]
    manager.reap()  # Duplicate/late ACK cannot remove another request's lease.


def test_shared_keys_retain_other_handoff_and_local_reader():
    backend, io, manager = setup_hold(tp=1)
    protect(manager)
    protect(manager, "b" * 32)
    destination = ctypes.create_string_buffer(8)
    read = io.begin([plan(destination)], writing=False)
    acknowledge_handoff(backend, "a" * 32, 0, 1, 1)
    manager.reap()
    assert "shared-key" in backend.leases and len(manager.holds) == 1
    acknowledge_handoff(backend, "b" * 32, 0, 1, 1)
    manager.reap()
    assert "shared-key" in backend.leases
    io.copy(read)
    io.finish(read)
    assert "shared-key" not in backend.leases and destination.raw == b"abcdefgh"


def test_ttl_without_ack_and_shutdown(monkeypatch):
    backend, io, manager = setup_hold()
    protect(manager)
    monkeypatch.setattr(time, "monotonic", lambda: 10**12)
    manager.reap()
    assert not manager.holds and "shared-key" not in backend.leases
    protect(manager, "b" * 32)
    manager.close()
    assert not manager.holds and "shared-key" not in backend.leases


def test_idle_producer_releases_without_prepare_step():
    backend, io, manager = setup_hold(start=True)
    try:
        protect(manager)
        for rank in range(2):
            acknowledge_handoff(backend, "a" * 32, rank, 2, 2)
        deadline = time.monotonic() + 3
        while manager.holds and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not manager.holds and "shared-key" not in backend.leases
    finally:
        manager.close()


def test_divisible_tp_and_stale_ack_isolation():
    backend, io, manager = setup_hold(tp=4)
    protect(manager)
    acknowledge_handoff(backend, "b" * 32, 0, 1, 4)
    manager.reap()
    assert manager.holds
    acknowledge_handoff(backend, "a" * 32, 0, 2, 4)
    manager.reap()
    assert manager.holds
    acknowledge_handoff(backend, "a" * 32, 1, 2, 4)
    manager.reap()
    assert not manager.holds


def test_ack_failure_keeps_ttl_protection(monkeypatch):
    backend, io, manager = setup_hold()
    protect(manager)
    monkeypatch.setattr(backend, "batch_alloc", lambda *args: [0])
    acknowledge_handoff(backend, "a" * 32, 0, 2, 2)
    manager.reap()
    assert manager.holds and "shared-key" in backend.leases


def test_no_ack_after_failed_native_restore(monkeypatch):
    from types import SimpleNamespace
    from vllm_ascend.distributed.kv_transfer.pd_pool import worker as module
    backend, io, manager = setup_hold()
    protect(manager)
    io.copy = lambda _: (_ for _ in ()).throw(RuntimeError("copy failed"))
    worker = module.PoolPDWorker(SimpleNamespace(shared_pool=SimpleNamespace(io=io)))
    monkeypatch.setattr(worker, "_plans", lambda *args, **kwargs: (plan(ctypes.create_string_buffer(8)),))
    notify = []
    monkeypatch.setattr(module, "acknowledge_handoff", lambda *args: notify.append(args))
    with pytest.raises(RuntimeError, match="copy failed"):
        worker._restore(SimpleNamespace(load_error=None, handoff_id="a" * 32))
    assert not notify and manager.holds
