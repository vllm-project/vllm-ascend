# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import store_backend
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.scheduler import (
    AscendECMooncakeScheduler,
    store_transport,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.store_backend import (
    AscendDeferredStoreBackend,
    make_embedding_key,
)
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.worker import AscendECMooncakeWorker


def test_mode():
    extra: dict[str, str | bool] = {}
    config = NS(ec_transfer_config=NS(ec_connector_extra_config=extra))
    assert not store_transport(config)
    extra["transfer_mode"] = "store"
    assert store_transport(config)
    extra["cross_encoder_cache"] = True
    with pytest.raises(ValueError):
        store_transport(config)
    extra["transfer_mode"] = "invalid"
    with pytest.raises(ValueError):
        store_transport(config)


@pytest.mark.parametrize("depth,width", [(0, 2048), (3, 4096)])
def test_consumer_spec(depth, width):
    s = object.__new__(AscendECMooncakeScheduler)
    s._store_transport = s._is_consumer = True
    vision = NS(out_hidden_size=width, deepstack_visual_indexes=list(range(depth)))
    s._model_config = NS(dtype=torch.bfloat16, hf_config=NS(vision_config=vision))
    s._store_candidates = []
    req = NS(request_id="r", mm_features=[NS(identifier="a")], get_num_encoder_embeds=lambda i: 32)
    s.update_state_after_alloc(req, 0)
    spec = s._store_candidates[0][2]
    assert spec.shape == (32, width * (1 + depth))
    assert spec.nbytes == 64 * width * (1 + depth)


@pytest.mark.parametrize("hit", [True, False])
def test_publish(hit):
    client = MagicMock()
    client.exists.return_value = hit
    backend = AscendDeferredStoreBackend(client, "ns", max_pending_items=2, max_pending_bytes=1024)
    tensor = torch.ones(8, 4)
    backend.publish("a", tensor)
    backend.shutdown()
    if hit:
        client.put_tensor.assert_not_called()
    else:
        client.put_tensor.assert_called_once_with(make_embedding_key("ns", "a"), tensor)


def test_get_timeout():
    worker = object.__new__(AscendECMooncakeWorker)
    worker._store_transport = worker.is_consumer = worker._consumer_rank_resolved = worker._is_receiving_rank = True
    worker._store_timeout = 0
    worker._buffer_device = "cpu"
    worker._output_store = MagicMock()
    worker._output_store.resolve_inputs.return_value = set()
    with pytest.raises(TimeoutError):
        worker.start_load_caches(NS(store_candidates={"x": object()}), {})


def test_store_producer_placeholder_metadata():
    scheduler = object.__new__(AscendECMooncakeScheduler)
    scheduler._store_transport = scheduler._is_producer = True
    scheduler._metadata_resolver = MagicMock()
    scheduler._metadata_resolver.fields_for.return_value = {"image_grid_thw"}
    image = NS(identifier="img", modality="image", data=MagicMock())
    image.data.get_data.return_value = {"image_grid_thw": torch.tensor([1, 40, 40]), "pixel_values": [123]}
    request = NS(mm_features=[image, image])
    assert scheduler.request_finished(request) == (
        False,
        {"img": {"modality": "image", "item_indices": [0, 1], "metadata": {"image_grid_thw": [1, 40, 40]}}},
    )
    image.data = None
    assert scheduler.request_finished(NS(mm_features=[image])) == (
        False,
        {"img": {"modality": "image", "item_indices": [0], "metadata": {}}},
    )
    assert scheduler.request_finished(NS(mm_features=[])) == (False, None)
    scheduler._is_producer = False
    assert scheduler.request_finished(request) == (False, None)


@pytest.mark.parametrize("value", [True, False, 0, -1, "10", None, float("nan"), float("inf"), 10**400])
def test_invalid_store_timeout(value):
    with pytest.raises(ValueError, match="store_timeout_s"):
        AscendECMooncakeWorker._validate_store_timeout(value)


@pytest.mark.parametrize("value", [10, 0.001])
def test_valid_store_timeout(value):
    assert AscendECMooncakeWorker._validate_store_timeout(value) == value


@pytest.mark.parametrize("items,budget", [(1, 1024), (2, 32), (None, 32)])
def test_publish_waits_for_capacity(monkeypatch, items, budget):
    client = MagicMock()
    client.exists.return_value = False
    release, waiting = Event(), Event()
    original_wait = store_backend.wait

    def put(key, tensor):
        if key == make_embedding_key("ns", "a"):
            assert release.wait(10)

    def observe_wait(*args, **kwargs):
        waiting.set()
        return original_wait(*args, **kwargs)

    client.put_tensor.side_effect = put
    monkeypatch.setattr(store_backend, "wait", observe_wait)
    backend = AscendDeferredStoreBackend(client, "ns", max_pending_items=items, max_pending_bytes=budget)
    first, second = torch.ones(8), torch.zeros(8)
    try:
        backend.publish("a", first)
        backend.publish("a", first)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(backend.publish, "b", second)
            try:
                assert waiting.wait(5)
                assert not future.done()
                assert backend._pending_lock.acquire(timeout=1)
                try:
                    assert list(backend._pending) == ["a"]
                    assert backend._pending_bytes == 32
                finally:
                    backend._pending_lock.release()
            finally:
                release.set()
            future.result(timeout=5)
    finally:
        release.set()
        backend.shutdown()
    assert [call.args[0] for call in client.put_tensor.call_args_list] == [
        make_embedding_key("ns", key) for key in ("a", "b")
    ]
    assert backend._pending_bytes == 0


def test_publish_rejects_oversized_storage():
    backend = AscendDeferredStoreBackend(MagicMock(), "ns", max_pending_items=1, max_pending_bytes=16)
    try:
        with pytest.raises(store_backend.EmbeddingStoreError, match="exceeds pending budget"):
            backend.publish("a", torch.ones(8)[:1])
    finally:
        backend.shutdown()


def test_required_put_error_reaches_publisher():
    client = MagicMock()
    client.exists.return_value = False
    client.put_tensor.side_effect = OSError("PUT failed")
    backend = AscendDeferredStoreBackend(client, "ns", max_pending_items=1, max_pending_bytes=1024)
    try:
        backend.publish("a", torch.ones(8))
        with pytest.raises(OSError, match="PUT failed"):
            backend.publish("b", torch.zeros(8))
    finally:
        backend.shutdown()
    client.put_tensor.assert_called_once()
