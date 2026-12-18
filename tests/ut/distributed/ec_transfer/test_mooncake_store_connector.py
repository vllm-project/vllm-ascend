# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock, patch

import pytest
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake_store import connector
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake_store.backend import EMooncakeBackend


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
