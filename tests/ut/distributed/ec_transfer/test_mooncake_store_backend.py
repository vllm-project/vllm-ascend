from threading import Event
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.store_client import EmbeddingStoreOperationError

from tests.ut.distributed.ec_transfer.test_mooncake_store_client import _client
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import store_backend as module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import AscendMooncakeEmbeddingStoreBackend


def test_core_deferred_put_queries_once_and_releases_shared_readers():
    client = MagicMock()
    client.batch_exists.return_value = [True, False]
    client.put_registered_tensors.return_value = [0]
    backend = AscendMooncakeEmbeddingStoreBackend(client, "namespace", max_pending_bytes=1024)
    backend.prepare_saves(dict.fromkeys(("first", "second")))
    first, second = torch.ones(1, 32), torch.zeros(1, 32)
    backend.save_output("first", first)
    backend.save_output("second", second)
    assert set(backend._deferred) == {"first", "second"}
    client.batch_exists.assert_not_called()
    retired = []

    def retain(indices):
        assert indices == [0, 1]
        return retired.append

    try:
        backend.submit_deferred(["first", "second"], [first, second], retain=retain, pool_region_bytes=[256, 256])
        backend._executor.submit(lambda: None).result(timeout=3)
        backend.reap()
        client.batch_exists.assert_called_once_with(["namespace@id:first", "namespace@id:second"])
        client.put_registered_tensors.assert_called_once_with([("namespace@id:second", second)])
        assert retired == [True]
        assert backend._pending == {} and backend._deferred == set()
        assert backend._pending_bytes == backend._put_pool_bytes == 0
    finally:
        backend.shutdown()


@pytest.mark.parametrize("mode,offload,expected", [("embedded", True, True), ("remote", True, False)])
def test_store_setup_passes_native_ssd_flag_only_to_embedded_owner(mode, offload, expected):
    config = MagicMock(mode=mode, enable_offload=offload, tenant_id=module.DEFAULT_TENANT_ID)
    store = MagicMock()
    store.setup.return_value = 0
    module._setup_store_engine(store, config, "host", "shared")
    assert store.setup.call_args.kwargs.get("enable_ssd_offload", False) is expected


def test_core_limits_skip_unstaged_put_and_refund_publication_budgets():
    client, pool, store = _client(512)
    store.batch_is_exist.return_value = [0]
    backend = AscendMooncakeEmbeddingStoreBackend(
        client, "ns", max_pending_bytes=4096, max_pending_items=2, max_put_pool_bytes=256
    )
    backend.prepare_saves(dict.fromkeys(("a", "b", "c")))
    first, second = torch.ones(1, 8), torch.zeros(1, 8)
    backend.save_output("a", first)
    backend.save_output("b", second)
    backend.save_output("c", torch.ones(8))
    assert set(backend._pending) == {"a", "b"}
    staged = pool.stage_with_headers([first, second], [client.prepare_put_header(t) for t in (first, second)])
    started, release = Event(), Event()

    def put_staged(keys, *_):
        started.set()
        assert release.wait(3)
        assert keys == ["ns@id:a"]
        return [0]

    store.batch_put_from_multi_buffers.side_effect = put_staged
    retained, retired = [], []

    def retain(indices):
        retained.extend(indices)
        lease = pool.retain(staged, indices)

        def release_lease(safe):
            retired.append(safe)
            assert safe
            pool.release(lease)

        return release_lease

    try:
        backend.submit_deferred(["a", "b"], staged.tensors, retain=retain, pool_region_bytes=[256, 256])
        assert started.wait(3)
        assert retained == [0] and backend._put_pool_bytes == 256
        assert backend._deferred == {"b"}
        backend.submit_deferred(["b"])
        rejected = backend._pending["b"][0]
        pool.release(staged)
        release.set()
        backend._executor.submit(lambda: None).result(timeout=3)
        assert isinstance(rejected.exception(), EmbeddingStoreOperationError)
        assert "fallback is disabled" in str(rejected.exception())
        backend.reap()
        assert backend._put_pool_bytes == 0 and retired == [True]
        assert not backend._pending and not backend._deferred and not backend._pending_storages
        assert backend._pending_bytes == 0 and pool._allocator._free == [(0, pool.capacity)]
        store.batch_put_from_multi_buffers.assert_called_once()
    finally:
        release.set()
        backend._executor.submit(lambda: None).result(timeout=3)
        pool.release(staged)
        backend.shutdown()


def test_rejected_fallback_cannot_block_queued_shared_put():
    client, pool, store = _client(256)
    backend = AscendMooncakeEmbeddingStoreBackend(client, "ns", max_pending_bytes=4096)
    first, second = torch.ones(1, 8), torch.zeros(1, 8)
    staged = pool.stage_with_headers([first], [client.prepare_put_header(first)])
    backend.prepare_saves(dict.fromkeys(("shared", "fallback")))
    backend.save_output("shared", first)
    backend.save_output("fallback", second)
    entered, proceed = Event(), Event()

    def exists(keys):
        if keys == ["ns@id:fallback"]:
            entered.set()
            assert proceed.wait(3)
        return [0] * len(keys)

    def retain(indices):
        lease = pool.retain(staged, indices)

        def release(safe):
            assert safe
            pool.release(lease)

        return release

    store.batch_is_exist.side_effect = exists
    store.batch_put_from_multi_buffers.return_value = [0]
    try:
        backend.submit_deferred(["fallback"])
        assert entered.wait(3)
        rejected = backend._pending["fallback"][0]
        backend.submit_deferred(["shared"], staged.tensors, retain=retain, pool_region_bytes=[256])
        published = backend._pending["shared"][0]
        pool.release(staged)
        assert pool._allocator._free == []
        proceed.set()
        backend._executor.submit(lambda: None).result(timeout=3)
        assert isinstance(rejected.exception(), EmbeddingStoreOperationError)
        assert published.result() is None
        backend.reap()
        assert not backend._pending and backend._pending_bytes == backend._put_pool_bytes == 0
        assert pool._allocator._free == [(0, pool.capacity)]
        assert store.batch_put_from_multi_buffers.call_args.args[0] == ["ns@id:shared"]
    finally:
        proceed.set()
        pool.release(staged)
        backend.shutdown()


def test_shutdown_rejects_deferred_original_put_without_borrowing_pool():
    client, pool, store = _client(256)
    store.batch_is_exist.return_value = [0]
    source = torch.ones(1, 8)
    staged = pool.stage_with_headers([source], [client.prepare_put_header(source)])
    backend = AscendMooncakeEmbeddingStoreBackend(client, "ns", max_pending_bytes=4096)
    backend.prepare_saves({"image": None})
    backend.save_output("image", source)
    rejected = backend._pending["image"][0]
    try:
        with patch.object(pool, "stage_with_headers", side_effect=AssertionError("shutdown must not stage")):
            backend.shutdown()
        assert isinstance(rejected.exception(), EmbeddingStoreOperationError)
        assert not backend._pending and not backend._deferred and not backend._pending_storages
        assert backend._pending_bytes == backend._put_pool_bytes == 0 and backend._fatal_error is None
        assert staged.regions and pool._allocator._free == []
        store.batch_put_from_multi_buffers.assert_not_called()
    finally:
        pool.release(staged)
        backend.shutdown()
