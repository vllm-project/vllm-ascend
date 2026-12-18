# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config.ec_transfer import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake_store import connector
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake_store.backend import EMooncakeBackend


@pytest.mark.parametrize("tp_size,threshold", [(1, 0), (2, 0), (2, 512), (4, 512)])
def test_encoder_scheduler_uses_rpc_only_for_vision_sp(tp_size, threshold):
    config = SimpleNamespace(
        ec_transfer_config=ECTransferConfig(ec_connector="EMoonCakeStoreConnector", ec_role="ec_producer"),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        is_mm_encoder_only=True,
        model_config=Mock(),
    )
    with (
        patch.object(connector, "PlaceholderMetadataResolver"),
        patch.object(connector, "get_vision_sp_min_tokens", return_value=threshold),
        patch.object(connector, "get_tp_group") as group,
        patch.object(connector, "EMooncakeBackend") as backend,
    ):
        scheduler = connector.EMoonCakeStoreConnector(config, ECConnectorRole.SCHEDULER)
        group.assert_not_called()
        if threshold:
            backend.assert_called_once_with(config.parallel_config, contribute_memory=False)
        else:
            backend.assert_called_once_with(config.parallel_config)
        backend.return_value.exist_single.return_value = True
        assert scheduler.has_cache_item("image")
        backend.return_value.exist_single.assert_called_once_with("image")
        backend.return_value.register_buffer_single.assert_not_called()


@pytest.mark.parametrize("tp_size,threshold", [(1, 0), (2, 512), (4, 512)])
def test_only_one_worker_queues_the_complete_embedding(tp_size, threshold):
    config = SimpleNamespace(
        ec_transfer_config=ECTransferConfig(ec_connector="EMoonCakeStoreConnector", ec_role="ec_producer"),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
        is_mm_encoder_only=True,
    )
    tensor = torch.ones((4, 8), dtype=torch.bfloat16)
    staging = torch.zeros_like(tensor)
    model_stream, copy_stream = Mock(), Mock()
    with (
        patch.object(torch, "npu", create=True) as npu,
        patch.object(connector, "get_vision_sp_min_tokens", return_value=threshold),
        patch.object(connector, "get_tp_group") as group,
        patch.object(connector, "EMooncakeBackend") as backend,
        patch.object(connector, "ThreadPoolExecutor") as executor,
        patch.object(connector.EMoonCakeStoreConnector, "aligned_empty_tensor", return_value=(staging, None)),
    ):
        npu.current_stream.side_effect = [model_stream, copy_stream]
        store = backend.return_value
        store.exist_single.return_value = False
        copies = []
        copy_stream.wait_event.side_effect = lambda _: copies.append(staging.clone())
        copy_stream.synchronize.side_effect = lambda: copies.append(staging.clone())
        store.put_tensor_single.side_effect = lambda *_: copies.append(len(copies))
        for rank in reversed(range(tp_size)):
            group.return_value = SimpleNamespace(world_size=tp_size, rank_in_group=rank)
            worker = connector.EMoonCakeStoreConnector(config, ECConnectorRole.WORKER)
            worker.save_caches({"image": tensor}, "image")
            if rank:
                worker.start_load_caches({})
                assert worker.get_finished({"request"}) == (None, None)
                assert worker.build_connector_worker_meta() is None
                backend.assert_not_called()
                executor.assert_not_called()
            else:
                with patch.object(worker.send_queue, "join") as drain:
                    assert worker.get_finished(set()) == (None, None)
                    drain.assert_called_once_with()
                    config.is_mm_encoder_only = False
                    worker.get_finished(set())
                    drain.assert_called_once_with()
            worker.shutdown()
            worker.shutdown()
        # Run the queued callback deterministically through the shutdown sentinel.
        executor.return_value.submit.call_args.args[0]()
        assert worker.send_queue.empty() and worker.send_queue.unfinished_tasks == 0
        npu.set_device.assert_called_once_with(staging.device)
        npu.Event.return_value.record.assert_called_once_with(model_stream)
        copy_stream.wait_event.assert_called_once_with(npu.Event.return_value)
        assert torch.equal(copies[0], torch.zeros_like(tensor))
        assert torch.equal(copies[1], tensor) and copies[2] == 2
        store.put_tensor_single.assert_called_once_with(
            "image", staging.data_ptr(), tensor.numel() * tensor.element_size()
        )
    if not threshold:
        group.assert_not_called()
    backend.return_value.register_buffer_single.assert_called_once()
    executor.return_value.submit.assert_called_once()
    executor.return_value.shutdown.assert_called_once_with(wait=True)


@pytest.mark.parametrize(
    ("method", "operation", "result"),
    [("put_tensor_single", "put_from", -1), ("get_tensor_single", "get_into", 15)],
)
def test_transfer_error_is_reported(method, operation, result):
    backend = Mock()
    getattr(backend.store, operation).return_value = result
    with pytest.raises(RuntimeError):
        getattr(EMooncakeBackend, method)(backend, "key", 1024, 16)


def test_producer_returns_all_image_positions_without_pixels():
    config = Mock()
    config.ec_transfer_config.is_ec_producer = True
    with (
        patch.object(connector, "EMooncakeBackend"),
        patch.object(connector, "PlaceholderMetadataResolver") as resolver,
    ):
        scheduler = connector.EMoonCakeStoreConnector(config, ECConnectorRole.SCHEDULER)
    resolver.return_value.fields_for.return_value = {"image_grid_thw"}
    image = Mock(identifier="image-key", modality="image")
    image.data.get_data.return_value = {"image_grid_thw": [1, 40, 40], "pixel_values": [123]}
    request = Mock(mm_features=[image, image])

    assert scheduler.request_finished(request) == (
        False,
        {"image-key": {"modality": "image", "item_indices": [0, 1], "metadata": {"image_grid_thw": [1, 40, 40]}}},
    )
    image.data = None
    assert scheduler.request_finished(Mock(mm_features=[image])) == (
        False,
        {"image-key": {"modality": "image", "item_indices": [0], "metadata": {}}},
    )
    assert scheduler.request_finished(Mock(mm_features=[])) == (False, None)


def test_consumer_skips_producer_metadata():
    config = Mock()
    config.ec_transfer_config.is_ec_producer = False
    with (
        patch.object(connector, "EMooncakeBackend"),
        patch.object(connector, "PlaceholderMetadataResolver") as resolver,
    ):
        scheduler = connector.EMoonCakeStoreConnector(config, ECConnectorRole.SCHEDULER)
    resolver.assert_not_called()
    assert scheduler.request_finished(Mock(mm_features=[Mock()])) == (False, None)


def test_transfer_success():
    backend = Mock()
    backend.store.put_from.return_value = 0
    backend.store.get_into.return_value = 16
    EMooncakeBackend.put_tensor_single(backend, "key", 1024, 16)
    EMooncakeBackend.get_tensor_single(backend, "key", 1024, 16)
    backend.store.get_into.assert_called_once_with("key", 1024, 16)
