# SPDX-License-Identifier: Apache-2.0
"""Component selection happens before constructors can start background work."""

from unittest.mock import MagicMock, call, patch

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import connector as module


def test_pull_subclass_constructs_only_its_selected_component():
    scheduler = MagicMock()
    worker = MagicMock()

    class SpecializedConnector(module.MooncakePullConnector):
        def _create_scheduler(self, config, caches):
            scheduler(config, caches)
            return scheduler

        def _create_worker(self, config, caches):
            worker(config, caches)
            return worker

    def initialize_base(self, *_args):
        self.engine_id = "engine"
        self.connector_scheduler = None
        self.connector_worker = None

    config, caches = MagicMock(), MagicMock()
    with (
        patch.object(module.MooncakeBaseConnector, "__init__", initialize_base),
        patch.object(module, "MooncakePullConnectorScheduler") as ordinary_scheduler,
        patch.object(module, "MooncakePullConnectorWorker") as ordinary_worker,
    ):
        selected_scheduler = SpecializedConnector(config, KVConnectorRole.SCHEDULER, caches)
        selected_worker = SpecializedConnector(config, KVConnectorRole.WORKER, caches)
    assert selected_scheduler.connector_scheduler is scheduler
    assert selected_worker.connector_worker is worker
    scheduler.assert_called_once_with(config, caches)
    worker.assert_called_once_with(config, caches)
    ordinary_scheduler.assert_not_called()
    ordinary_worker.assert_not_called()


def test_default_engine_factory_preserves_host_and_device():
    worker = object.__new__(base_worker.MooncakeBaseConnectorWorker)
    worker.side_channel_host = "127.0.0.1"
    worker.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_consumer")
    with patch.object(base_worker, "global_te") as registry:
        assert worker._get_transfer_engine("3") is registry.get_transfer_engine.return_value
    registry.get_transfer_engine.assert_called_once_with("127.0.0.1", device_name="3", local_comm_res_path=None)


def test_default_registration_uses_the_managed_registry():
    worker = object.__new__(base_worker.MooncakeBaseConnectorWorker)
    with patch.object(base_worker, "global_te") as registry:
        worker._register_transfer_buffers([1000], [128])
        worker._register_transfer_buffers([], [])
    assert registry.register_buffer.call_args_list == [call([1000], [128]), call([], [])]
