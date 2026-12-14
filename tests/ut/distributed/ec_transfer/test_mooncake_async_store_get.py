from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import pytest
import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import TensorSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.loading import (
    StoreLoadSpec,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.store_client import EmbeddingStoreError

from tests.ut.distributed.ec_transfer.test_mooncake_store_client import _client
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import store_client as client_module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.async_store_get import AsyncStoreGetExecutor
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import AscendDeferredStoreBackend


@pytest.fixture
def pool_get():
    import ctypes

    client, pool, native = _client(512)
    source = torch.arange(8, dtype=torch.float32).view(2, 4)
    spec = TensorSpec(tuple(source.shape), str(source.dtype), source.nbytes)
    blob = client_module._encode_mooncake_tensor_metadata(source) + source.numpy().tobytes()
    native.batch_is_exist.side_effect = lambda keys: [1] * len(keys)
    received = []

    def get(keys, addresses, sizes):
        received.extend(keys)
        for address in addresses:
            assert pool.tensor.data_ptr() <= address < pool.tensor.data_ptr() + pool.capacity
            ctypes.memmove(address, blob, min(len(blob), sizes[0]))
        return list(sizes)

    native.batch_get_into.side_effect = get
    backend = AscendDeferredStoreBackend(client, "namespace", max_pending_items=8, max_pending_bytes=4096)
    executor = AsyncStoreGetExecutor(enabled=True, device="npu:0")
    empty = torch.empty
    with patch.object(torch, "empty", side_effect=lambda *a, **kw: empty(*a, **{**kw, "device": "cpu"})):
        yield executor, backend, client, pool, native, source, spec, received
    if client._poisoned:
        with pytest.raises(EmbeddingStoreError):
            executor.close()
        with pytest.raises(EmbeddingStoreError):
            backend.shutdown()
    else:
        executor.close()
        backend.shutdown()


def test_pool_get_publishes_once_after_copy_and_retains_direct_send_lease(pool_get):
    executor, backend, client, pool, native, source, spec, received = pool_get
    copy_started, copy_done = Event(), Event()
    send: Future[None] = Future()
    sent = []

    def on_payloads(payloads):
        sent.extend(payloads.values())
        return [send]

    def synchronize():
        copy_started.set()
        assert copy_done.wait(3)

    stream = type("CopyStream", (), {"synchronize": staticmethod(synchronize)})()
    with patch.object(client, "_copy_stream", stream):
        loads = {str(i): StoreLoadSpec(key, spec, 0) for i, key in enumerate(("image", "other"))}
        executor.dispatch(backend, loads, on_payloads=on_payloads)
        try:
            assert copy_started.wait(3)
            cache, bound = {}, []
            assert executor.poll(cache, lambda *args: bound.append(args)) == ({}, set())
            assert cache == {} and bound == []
            assert len(sent) == 2
            assert all(
                pool.tensor.data_ptr() <= tensor.data_ptr() < pool.tensor.data_ptr() + pool.capacity for tensor in sent
            )
        finally:
            copy_done.set()
        executor._pending["0"][1].result(timeout=3)
        assert executor.poll(cache, lambda *args: bound.append(args)) == ({}, {"0", "1"})
        assert all(torch.equal(cache[key], source) for key in ("image", "other"))
        assert bound == [(cache[key], key) for key in ("image", "other")]
        assert executor.poll(cache) == ({}, set())
        assert pool._allocator._free != [(0, pool.capacity)]
        send.set_result(None)
        assert pool._allocator._free == [(0, pool.capacity)]
        assert client._read_buffer is None
        native.register_buffer.assert_not_called()


@pytest.mark.parametrize("read_limit,batch_sizes", [(4096, [2, 1]), (64, [1, 1, 1])])
def test_fifo_batches_obey_read_limit_and_aligned_pool_capacity(pool_get, read_limit, batch_sizes):
    executor, backend, client, pool, native, source, spec, received = pool_get
    client._read_buffer_bytes = read_limit
    loads = {str(i): StoreLoadSpec(key, spec, 0) for i, key in enumerate(("a", "b", "c"))}
    sent_batches = []

    def send(payloads):
        sent_batches.append(list(payloads))
        return []

    executor.dispatch(backend, loads, on_payloads=send)
    # Repeated metadata must reuse the pending loads, never issue another GET.
    executor.dispatch(backend, loads, on_payloads=send)
    for _, future in executor._pending.values():
        future.result(timeout=3)
    assert [len(call.args[0]) for call in native.batch_get_into.call_args_list] == batch_sizes
    assert [len(call.args[0]) for call in native.batch_is_exist.call_args_list] == batch_sizes
    assert [len(batch) for batch in sent_batches] == batch_sizes
    assert received == ["namespace@id:a", "namespace@id:b", "namespace@id:c"]
    cache = {}
    assert executor.poll(cache) == ({}, set(loads))
    assert set(cache) == {"a", "b", "c"}
    assert all(torch.equal(tensor, source) for tensor in cache.values())
    assert executor.poll(cache) == ({}, set())
    assert pool._allocator._free == [(0, pool.capacity)]


def test_batched_get_keeps_per_image_hints_and_partial_miss_results(pool_get):
    executor, backend, client, pool, native, source, spec, received = pool_get
    original_get = native.batch_get_into.side_effect

    def get(keys, addresses, sizes):
        results = original_get(keys, addresses, sizes)
        return [size if key.endswith(":a") else -704 for key, size in zip(keys, results)]

    native.batch_get_into.side_effect = get
    loads = {str(i): StoreLoadSpec(key, spec, 0) for i, key in enumerate(("a", "b", "c"))}
    executor.dispatch(backend, loads, lookup_hints={"a": True, "c": False})
    for _, future in executor._pending.values():
        future.result(timeout=3)
    native.batch_is_exist.assert_called_once_with(["namespace@id:b"])
    native.batch_get_into.assert_called_once()
    assert received == ["namespace@id:a", "namespace@id:b"]
    cache = {}
    assert executor.poll(cache) == ({"1": False, "2": False}, {"0"})
    assert set(cache) == {"a"} and torch.equal(cache["a"], source)
    assert pool._allocator._free == [(0, pool.capacity)]


def test_completed_batch_publishes_while_next_batch_waits_for_direct_readers(pool_get):
    executor, backend, client, pool, native, source, spec, received = pool_get
    send: Future[None] = Future()
    waiting = Event()
    original_wait = pool._space_available.wait

    def wait():
        waiting.set()
        return original_wait()

    loads = {str(i): StoreLoadSpec(key, spec, 0) for i, key in enumerate(("a", "b", "c"))}
    with patch.object(pool._space_available, "wait", side_effect=wait), ThreadPoolExecutor(1) as publisher:
        executor.dispatch(backend, loads, on_payloads=lambda _: [send])
        try:
            assert waiting.wait(3)
            assert received == ["namespace@id:a", "namespace@id:b"]
            cache = {}
            assert executor.poll(cache) == ({}, {"0", "1"})
            assert all(torch.equal(tensor, source) for tensor in cache.values())
            assert pool._allocator._free == []
            assert publisher.submit(client.batch_exists, ["put-lookup"]).result(timeout=3) == [True]
        finally:
            send.set_result(None)
        executor._pending["2"][1].result(timeout=3)
    assert received == ["namespace@id:a", "namespace@id:b", "namespace@id:c"]
    assert executor.poll(cache) == ({}, {"2"})
    assert set(cache) == {"a", "b", "c"}
    assert pool._allocator._free == [(0, pool.capacity)]


@pytest.mark.parametrize("status", [-704, -900])
def test_pool_get_safe_rejection_releases_but_unknown_completion_retains(pool_get, status):
    executor, backend, client, pool, native, source, spec, received = pool_get
    native.batch_get_into.side_effect = lambda keys, addresses, sizes: [status] * len(keys)
    executor.dispatch(
        backend,
        {"0": StoreLoadSpec("image", spec, 0), "1": StoreLoadSpec("other", spec, 0)},
        lookup_hints={"image": True, "other": True},
    )
    future = executor._pending["0"][1]
    if status == -900:
        with pytest.raises(EmbeddingStoreError):
            future.result(timeout=3)
        with pytest.raises(EmbeddingStoreError):
            executor.poll({})
        assert client._poisoned and pool._poisoned
        assert client._unsafe_owners
        assert client.pending_get_leases() == 1
    else:
        future.result(timeout=3)
        assert executor.poll({}) == ({"0": False, "1": False}, set())
        assert client.pending_get_leases() == 0
        assert pool._allocator._free == [(0, pool.capacity)]
    native.batch_is_exist.assert_not_called()
