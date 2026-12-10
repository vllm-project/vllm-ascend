# SPDX-License-Identifier: Apache-2.0
"""Component selection happens before constructors can start background work."""

from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker, dsv41_encoder_only
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import connector as module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector import MooncakeSFACompatibleConnector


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
    with patch.object(base_worker, "global_te") as registry:
        assert worker._get_transfer_engine("3") is registry.get_transfer_engine.return_value
    registry.get_transfer_engine.assert_called_once_with("127.0.0.1", device_name="3")


@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer"])
def test_v2_encoder_only_selects_the_specialized_components(kv_role):
    def initialize_base(self, *_args):
        self.engine_id = "engine"
        self.connector_scheduler = None
        self.connector_worker = None

    transfer = SimpleNamespace(kv_connector="MooncakeConnectorV2", kv_role=kv_role, kv_connector_extra_config={})
    config = SimpleNamespace(additional_config={"dsv41_encoder_only_prefill": True}, kv_transfer_config=transfer)
    caches = object()
    with (
        patch.object(module.MooncakeBaseConnector, "__init__", initialize_base),
        patch.object(dsv41_encoder_only, "DeepseekV41EncoderOnlyPrefillScheduler") as scheduler_cls,
        patch.object(dsv41_encoder_only, "DeepseekV41EncoderOnlyPullWorker") as worker_cls,
    ):
        scheduler_connector = MooncakeSFACompatibleConnector(config, KVConnectorRole.SCHEDULER, caches)
        worker_connector = MooncakeSFACompatibleConnector(config, KVConnectorRole.WORKER, caches)

    assert scheduler_connector.supports_dsv41_encoder_only_prefill
    assert worker_connector.supports_dsv41_encoder_only_prefill
    assert scheduler_connector.connector_scheduler is scheduler_cls.return_value
    assert scheduler_connector.connector_worker is None
    assert worker_connector.connector_scheduler is None
    assert worker_connector.connector_worker is worker_cls.return_value
    scheduler_cls.assert_called_once_with(config, "engine", caches)
    worker_cls.assert_called_once_with(config, "engine", caches)


@pytest.mark.parametrize("extra", [{"use_layerwise": True}, {"transfer_backend": "memfabric"}])
def test_v2_encoder_only_requires_direct_pull(extra):
    transfer = SimpleNamespace(kv_connector="MooncakeConnectorV2", kv_connector_extra_config=extra)
    config = SimpleNamespace(additional_config={"dsv41_encoder_only_prefill": True}, kv_transfer_config=transfer)
    with pytest.raises(ValueError, match="requires Direct Mooncake Pull"):
        MooncakeSFACompatibleConnector(config, KVConnectorRole.SCHEDULER, object())


def test_default_registration_uses_the_managed_registry():
    worker = object.__new__(base_worker.MooncakeBaseConnectorWorker)
    with patch.object(base_worker, "global_te") as registry:
        worker._register_transfer_buffers([1000], [128])
        worker._register_transfer_buffers([], [])
    assert registry.register_buffer.call_args_list == [call([1000], [128]), call([], [])]
