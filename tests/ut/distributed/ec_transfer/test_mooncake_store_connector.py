# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest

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


def test_transfer_success():
    backend = Mock()
    backend.store.put_from.return_value = 0
    backend.store.get_into.return_value = 16
    EMooncakeBackend.put_tensor_single(backend, "key", 1024, 16)
    EMooncakeBackend.get_tensor_single(backend, "key", 1024, 16)
    backend.store.get_into.assert_called_once_with("key", 1024, 16)
