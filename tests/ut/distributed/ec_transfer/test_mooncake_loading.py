from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.data import TensorSpec
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.loading import (
    StoreLoadSpec,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.store_client import EmbeddingStoreError

from tests.ut.distributed.ec_transfer.test_mooncake_store_client import _client
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import store_client as client_module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.loading import AscendStoreLoadWorker
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import AscendMooncakeEmbeddingStoreBackend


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
    backend = AscendMooncakeEmbeddingStoreBackend(client, "namespace", max_pending_bytes=4096)
    executor = AscendStoreLoadWorker(client, "namespace")
    empty = torch.empty
    with patch.object(torch, "empty", side_effect=lambda *a, **kw: empty(*a, **{**kw, "device": "cpu"})):
        yield executor, backend, client, pool, native, source, spec, received
    if client._poisoned:
        with pytest.raises(EmbeddingStoreError):
            executor.shutdown()
        with pytest.raises(EmbeddingStoreError):
            backend.shutdown()
    else:
        executor.shutdown()
        backend.shutdown()


def test_core_progress_publishes_only_after_copy_and_retains_direct_readers(pool_get):
    loader, backend, client, pool, native, source, spec, received = pool_get
    copy_started, copy_done = Event(), Event()
    send: Future[None] = Future()
    sent = []

    def on_payloads(payloads):
        sent.extend(payloads.values())
        return [send]

    loader._on_payloads = lambda identifier: on_payloads

    def synchronize():
        copy_started.set()
        assert copy_done.wait(3)

    stream = type("CopyStream", (), {"synchronize": staticmethod(synchronize)})()
    with patch.object(client, "_copy_stream", stream):
        load = StoreLoadSpec("image", spec, 0)
        loader.submit("0", load, "npu:0")
        loader.submit("0", load, "npu:0")
        try:
            assert copy_started.wait(3)
            cache, bound = {}, []
            assert loader.progress(cache, lambda *args: bound.append(args)) == ({}, set())
            assert cache == {} and bound == []
            assert len(sent) == 1
            assert pool.tensor.data_ptr() <= sent[0].data_ptr() < pool.tensor.data_ptr() + pool.capacity
        finally:
            copy_done.set()
        loader._loads["0"][1].result(timeout=3)
        assert loader.progress(cache, lambda *args: bound.append(args)) == ({}, {"0"})
        assert torch.equal(cache["image"], source)
        assert bound == [(cache["image"], "image")]
        assert loader.progress(cache) == ({}, set())
        assert pool._allocator._free != [(0, pool.capacity)]
        send.set_result(None)
        assert pool._allocator._free == [(0, pool.capacity)]
        native.batch_get_into.assert_called_once()
        native.batch_is_exist.assert_not_called()
        assert client._read_buffer is None
        native.register_buffer.assert_not_called()


def test_core_progress_can_publish_later_image_while_first_is_pending(pool_get):
    loader, backend, client, pool, native, source, spec, received = pool_get
    entered, finish = Event(), Event()
    original_load = loader.load

    def load(item, device):
        if item.identifier == "a":
            entered.set()
            assert finish.wait(3)
        return original_load(item, device)

    with patch.object(loader, "load", side_effect=load):
        loader.submit("0", StoreLoadSpec("a", spec, 0), "npu:0")
        loader.submit("1", StoreLoadSpec("b", spec, 0), "npu:0")
        try:
            assert entered.wait(3)
            loader._loads["1"][1].result(timeout=3)
            cache = {}
            assert loader.progress(cache) == ({}, {"1"})
            assert set(cache) == {"b"} and torch.equal(cache["b"], source)
        finally:
            finish.set()
        loader._loads["0"][1].result(timeout=3)
    assert loader.progress(cache) == ({}, {"0"})
    assert set(cache) == {"a", "b"}
    assert [len(call.args[0]) for call in native.batch_get_into.call_args_list] == [1, 1]
    native.batch_is_exist.assert_not_called()


def test_per_image_get_waits_for_pool_readers_without_holding_native_lock(pool_get):
    loader, backend, client, pool, native, source, spec, received = pool_get
    send: Future[None] = Future()
    waiting = Event()
    original_wait = pool._space_available.wait

    def wait():
        waiting.set()
        return original_wait()

    loader._on_payloads = lambda identifier: lambda payloads: [send]
    with patch.object(pool._space_available, "wait", side_effect=wait), ThreadPoolExecutor(1) as publisher:
        for i, key in enumerate(("a", "b", "c")):
            loader.submit(str(i), StoreLoadSpec(key, spec, 0), "npu:0")
        try:
            assert waiting.wait(3)
            assert publisher.submit(client.batch_exists, ["put-lookup"]).result(timeout=3) == [True]
        finally:
            send.set_result(None)
        for _, future in loader._loads.values():
            future.result(timeout=3)
    cache = {}
    assert loader.progress(cache) == ({}, {"0", "1", "2"})
    assert all(torch.equal(tensor, source) for tensor in cache.values())
    assert sorted(received) == ["namespace@id:a", "namespace@id:b", "namespace@id:c"]
    assert pool._allocator._free == [(0, pool.capacity)]


@pytest.mark.parametrize("status", [-704, -900])
def test_core_loader_reports_safe_miss_but_retains_unknown_completion(pool_get, status):
    loader, backend, client, pool, native, source, spec, received = pool_get
    native.batch_get_into.side_effect = lambda keys, addresses, sizes: [status] * len(keys)
    copy_stream = client._copy_stream = MagicMock()
    loader.submit("0", StoreLoadSpec("image", spec, 0), "npu:0")
    future = loader._loads["0"][1]
    if status == -900:
        with pytest.raises(EmbeddingStoreError):
            future.result(timeout=3)
        with pytest.raises(EmbeddingStoreError):
            loader.progress({})
        assert client._poisoned and pool._poisoned and client._unsafe_owners
        assert pool._allocator._free != [(0, pool.capacity)]
    else:
        future.result(timeout=3)
        assert loader.progress({}) == ({"0": False}, set())
        assert pool._allocator._free == [(0, pool.capacity)]
    native.batch_is_exist.assert_not_called()
    copy_stream.synchronize.assert_not_called()
