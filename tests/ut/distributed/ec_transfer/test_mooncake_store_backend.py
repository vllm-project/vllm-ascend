from threading import Event
from unittest.mock import patch

import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.store_client import EmbeddingStoreOperationError

from tests.ut.distributed.ec_transfer.test_mooncake_store_client import _client
from tests.ut.distributed.ec_transfer.test_mooncake_store_client import mock_npu_control_calls as mock_npu_control_calls
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import AscendMooncakeEmbeddingStoreBackend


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
