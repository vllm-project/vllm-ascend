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
        executor.dispatch(backend, {"0": StoreLoadSpec("image", spec, 0)}, on_payloads=on_payloads)
        try:
            assert copy_started.wait(3)
            cache, bound = {}, []
            assert executor.poll(cache, lambda *args: bound.append(args)) == ({}, set())
            assert cache == {} and bound == []
            assert len(sent) == 1
            assert pool.tensor.data_ptr() <= sent[0].data_ptr() < pool.tensor.data_ptr() + pool.capacity
        finally:
            copy_done.set()
        executor._pending["0"][1].result(timeout=3)
        assert executor.poll(cache, lambda *args: bound.append(args)) == ({}, {"0"})
        assert torch.equal(cache["image"], source)
        assert bound == [(cache["image"], "image")]
        assert executor.poll(cache) == ({}, set())
        assert pool._allocator._free != [(0, pool.capacity)]
        send.set_result(None)
        assert pool._allocator._free == [(0, pool.capacity)]
        assert client._read_buffer is None
        native.register_buffer.assert_not_called()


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
    executor.dispatch(backend, {"0": StoreLoadSpec("image", spec, 0)})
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
    executor.dispatch(backend, {"0": StoreLoadSpec("image", spec, 0)}, lookup_hints={"image": True})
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
        assert executor.poll({}) == ({"0": False}, set())
        assert client.pending_get_leases() == 0
        assert pool._allocator._free == [(0, pool.capacity)]
    native.batch_is_exist.assert_not_called()
