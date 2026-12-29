from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import MagicMock, patch

import pytest
import torch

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


def test_core_limits_refund_pool_and_fallback_preserves_original_tensor():
    client = MagicMock()
    client.batch_exists.return_value = [False]
    client.exists.return_value = False
    backend = AscendMooncakeEmbeddingStoreBackend(
        client, "ns", max_pending_bytes=4096, max_pending_items=2, max_put_pool_bytes=256
    )
    backend.prepare_saves(dict.fromkeys(("a", "b", "c")))
    first, second = torch.ones(8), torch.zeros(8)
    backend.save_output("a", first)
    backend.save_output("b", second)
    backend.save_output("c", torch.ones(8))
    assert set(backend._pending) == {"a", "b"}
    started, release, fallback_started, fallback_done = Event(), Event(), Event(), Event()

    def put_staged(items):
        started.set()
        assert release.wait(3)
        assert items == [("ns@id:a", first)]
        return [0]

    def put_original(key, tensor):
        fallback_started.set()
        assert fallback_done.wait(3)
        assert key == "ns@id:b" and tensor is second

    client.put_registered_tensors.side_effect = put_staged
    client.put_tensor.side_effect = put_original
    retained, retired = [], []

    def retain(indices):
        retained.extend(indices)
        return retired.append

    try:
        backend.submit_deferred(["a", "b"], [first, second], retain=retain, pool_region_bytes=[256, 256])
        assert started.wait(3)
        assert retained == [0] and backend._put_pool_bytes == 256
        assert backend._deferred == {"b"}
        backend.submit_deferred(["b"])
        release.set()
        assert fallback_started.wait(3)
        backend.reap()
        assert backend._put_pool_bytes == 0 and retired == [True]
        assert set(backend._pending) == {"b"}
        assert backend._pending_bytes == second.untyped_storage().nbytes()
    finally:
        release.set()
        fallback_done.set()
        backend._executor.submit(lambda: None).result(timeout=3)
        backend.reap()
        assert backend._pending_bytes == backend._put_pool_bytes == 0
        backend.shutdown()


def test_core_admission_cannot_publish_before_npu_event_is_bound():
    client, tensor, event = MagicMock(), MagicMock(), MagicMock()
    backing = torch.ones(8)
    tensor.device.type = "npu"
    tensor.is_contiguous.return_value = True
    tensor.untyped_storage.return_value = backing.untyped_storage()
    client.exists.return_value = False
    backend = AscendMooncakeEmbeddingStoreBackend(client, "ns", max_pending_bytes=4096)
    backend.prepare_saves({"image": None})
    entered, finish, attempted = Event(), Event(), Event()

    def record(*_):
        entered.set()
        assert finish.wait(3)

    def publish():
        attempted.set()
        backend.submit_deferred(["image"])

    def put(key, value):
        event.synchronize.assert_called_once()
        assert value is tensor

    event.record.side_effect = record
    client.put_tensor.side_effect = put
    try:
        with patch.object(torch.npu, "Event", return_value=event), ThreadPoolExecutor(2) as threads:
            admission = threads.submit(backend.save_output, "image", tensor)
            try:
                assert entered.wait(3)
                publication = threads.submit(publish)
                assert attempted.wait(3)
                assert not publication.done()
                client.put_tensor.assert_not_called()
            finally:
                finish.set()
            admission.result(timeout=3)
            publication.result(timeout=3)
        backend._executor.submit(lambda: None).result(timeout=3)
        backend.reap()
        assert not backend._pending and backend._pending_bytes == 0
        client.put_tensor.assert_called_once_with("ns@id:image", tensor)
    finally:
        finish.set()
        backend.shutdown()
