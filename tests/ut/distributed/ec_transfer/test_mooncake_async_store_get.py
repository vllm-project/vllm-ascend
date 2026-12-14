from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

import pytest
import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import TensorSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.loading import (
    EncoderCacheAllocator,
    StoreLoadSpec,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.store_client import EmbeddingStoreError
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.request import Request

from tests.ut.distributed.ec_transfer.test_mooncake_store_client import _client
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import store_client as client_module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.async_store_get import AsyncStoreGetExecutor
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.scheduler import _PoolStoreLoadScheduler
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


@pytest.mark.parametrize("read_limit", [512, 8192])
def test_oversized_get_does_not_drop_neighbors_or_block_fifo(pool_get, read_limit):
    executor, backend, client, pool, native, source, spec, received = pool_get
    large = TensorSpec((1024,), "torch.float32", 4096)
    client._read_buffer_bytes = read_limit
    executor.dispatch(
        backend,
        {"0": StoreLoadSpec("a", spec, 0), "1": StoreLoadSpec("large", large, 0), "2": StoreLoadSpec("c", spec, 0)},
    )
    for _, future in executor._pending.values():
        future.result(timeout=3)
    assert received == ["namespace@id:a", "namespace@id:c"]
    cache = {}
    assert executor.poll(cache) == ({"1": False}, {"0", "2"})
    assert all(torch.equal(tensor, source) for tensor in cache.values())
    assert pool._allocator._free == [(0, pool.capacity)]


def test_fifo_pool_wait_does_not_block_put_lookup_or_allow_small_read_to_pass(pool_get):
    executor, backend, client, pool, native, source, spec, received = pool_get
    held = pool.reserve_bytes([512], torch.device("cpu"))
    waiting = Event()
    original_wait = pool._space_available.wait

    def wait():
        waiting.set()
        return original_wait()

    small = TensorSpec((1, 4), "torch.float32", 16)
    with patch.object(pool._space_available, "wait", side_effect=wait), ThreadPoolExecutor(1) as publisher:
        executor.dispatch(backend, {"0": StoreLoadSpec("large", spec, 0), "1": StoreLoadSpec("small", small, 0)})
        try:
            assert waiting.wait(3)
            assert received == []
            assert publisher.submit(client.batch_exists, ["lookup-needed-by-put"]).result(timeout=3) == [True]
            assert executor.poll({}) == ({}, set())
        finally:
            pool.release(held)
        for _, future in executor._pending.values():
            future.result(timeout=3)
    assert received == ["namespace@id:large", "namespace@id:small"]
    # The small object's header intentionally disagrees with the requested spec:
    # a confirmed corrupt object is a miss, not a false successful copy.
    cache = {}
    assert executor.poll(cache) == ({"1": False}, {"0"})
    assert torch.equal(cache["large"], source)
    assert client._read_buffer is None


@pytest.mark.parametrize("cancel", [False, True])
def test_pool_group_deduplicates_shared_reads_and_keeps_completed_siblings(cancel):
    controller = _PoolStoreLoadScheduler(512, 16)
    manager = EncoderCacheManager(6)
    allocator = EncoderCacheAllocator(manager, 6)
    spec = TensorSpec((2, 4), "torch.float32", 32)
    requests = {}

    def ensure(name, keys):
        request = Request(
            name,
            [1] * (2 * len(keys)),
            SamplingParams(max_tokens=1),
            None,
            mm_features=[
                MultiModalFeatureSpec(
                    data=None, modality="image", identifier=key, mm_position=PlaceholderRange(offset=2 * i, length=2)
                )
                for i, key in enumerate(keys)
            ],
        )
        requests[name] = request
        indices = {key: i for i, key in enumerate(keys)}
        return controller.ensure(
            name, dict.fromkeys(keys, spec), lambda missing: allocator(request, [indices[key] for key in missing], 0)
        )

    assert not ensure("r1", ["a"])
    assert not ensure("r2", ["b"])
    assert not ensure("r3", ["a", "b"])
    starts = controller.metadata()
    assert [s.identifier for s in starts.values()] == ["a", "b"]
    assert manager.num_free_slots == 2
    a, b = starts
    controller.complete({}, {a})
    assert "a" not in manager.freeable
    if cancel:
        controller.request_finished("r3")
        assert "a" in manager.freeable
    controller.complete({}, {b})
    assert manager.num_freeable_slots == 6
    assert not controller.has_pending()
    assert manager.get_cached_num_encoder_embeds(requests["r1"], 0) == 2


def test_oversized_pool_group_rejects_whole_new_reservation():
    controller = _PoolStoreLoadScheduler(512, 16)
    manager = EncoderCacheManager(2)
    allocator = EncoderCacheAllocator(manager, 4)
    features = [
        MultiModalFeatureSpec(
            data=None, modality="image", identifier=key, mm_position=PlaceholderRange(offset=i * 2, length=2)
        )
        for i, key in enumerate(("a", "b"))
    ]
    request = Request("large", [1] * 4, SamplingParams(max_tokens=1), None, mm_features=features)
    spec = TensorSpec((2, 4), "torch.float32", 32)
    assert controller.ensure("large", dict.fromkeys(("a", "b"), spec), lambda keys: allocator(request, [0, 1], 0))
    assert controller.metadata() == {}
    assert manager.num_free_slots == manager.num_freeable_slots == 2


@pytest.mark.parametrize("action", ["reset", "close"])
def test_downstream_executor_drains_before_reset_or_close(pool_get, action):
    executor, backend, client, pool, native, source, spec, received = pool_get
    started, released, draining = Event(), Event(), Event()
    original_get = native.batch_get_into.side_effect

    def get(*args):
        started.set()
        assert released.wait(3)
        return original_get(*args)

    native.batch_get_into.side_effect = get
    executor.dispatch(backend, {"0": StoreLoadSpec("image", spec, 0), "1": StoreLoadSpec("other", spec, 0)})
    assert started.wait(3)
    with ThreadPoolExecutor(1) as resetter:

        def drain():
            draining.set()
            getattr(executor, action)()

        result = resetter.submit(drain)
        try:
            assert draining.wait(3)
            assert not result.done()
        finally:
            released.set()
        result.result(timeout=3)
    assert executor._pending == {}
    assert pool._allocator._free == [(0, pool.capacity)]
    assert executor.poll({}) == ({}, set())


@pytest.mark.parametrize("status", [-10, -704, -900])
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
