# SPDX-License-Identifier: Apache-2.0
"""Unit tests for configurable Mooncake transport protocol and RDMA device selection."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE


def _make_fake_mooncake_module(ret_value: int = 0):
    engine = MagicMock()
    engine.initialize.return_value = ret_value
    engine.batch_transfer_sync_write_arrays = MagicMock()
    engine.batch_transfer_sync_read_arrays = MagicMock()
    cls = MagicMock(return_value=engine)
    return SimpleNamespace(TransferEngine=cls), engine


def test_global_te_defaults_to_ascend_protocol():
    fake_mod, engine = _make_fake_mooncake_module()
    te = GlobalTE()
    with patch.dict(sys.modules, {"mooncake.engine": fake_mod}):
        result = te.get_transfer_engine("10.0.0.1", device_name="3")
    assert result is engine
    engine.initialize.assert_called_once_with("10.0.0.1", "P2PHANDSHAKE", "ascend", "3")


def test_global_te_passes_explicit_rdma_protocol_and_device_name():
    fake_mod, engine = _make_fake_mooncake_module()
    te = GlobalTE()
    with patch.dict(sys.modules, {"mooncake.engine": fake_mod}):
        result = te.get_transfer_engine("10.0.0.1", device_name="mlx5_0", protocol="rdma")
    assert result is engine
    engine.initialize.assert_called_once_with("10.0.0.1", "P2PHANDSHAKE", "rdma", "mlx5_0")


def test_global_te_rejects_empty_protocol():
    te = GlobalTE()
    with pytest.raises(ValueError, match="non-empty string"):
        te.get_transfer_engine("10.0.0.1", device_name=None, protocol="")


def test_base_worker_get_transfer_engine_routes_protocol_and_rdma_device():
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker

    class DummyKVTransferConfig:
        def __init__(self, extra: dict):
            self.kv_connector_extra_config = extra

        def get_from_extra_config(self, key, default):
            return self.kv_connector_extra_config.get(key, default)

    worker = base_worker.MooncakeBaseConnectorWorker.__new__(base_worker.MooncakeBaseConnectorWorker)
    worker.side_channel_host = "10.0.0.2"

    # Default "ascend" preserves legacy two-argument call shape.
    worker.kv_transfer_config = DummyKVTransferConfig({})
    mock_te = MagicMock()
    with patch.object(base_worker, "global_te", mock_te):
        worker._get_transfer_engine("7")
    mock_te.get_transfer_engine.assert_called_once_with("10.0.0.2", device_name="7")

    # Explicit "rdma" forwards protocol and RDMA NIC device name.
    worker.kv_transfer_config = DummyKVTransferConfig({"mooncake_protocol": "rdma", "rdma_device_name": "mlx5_1"})
    mock_te = MagicMock()
    with patch.object(base_worker, "global_te", mock_te):
        worker._get_transfer_engine("mlx5_1")
    mock_te.get_transfer_engine.assert_called_once_with("10.0.0.2", device_name="mlx5_1", protocol="rdma")
