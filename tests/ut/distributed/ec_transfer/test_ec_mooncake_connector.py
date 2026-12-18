from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.config.ec_transfer import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.ec_transfer.ec_connector.mooncake.config import MooncakeECConfig
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
    ECMooncakeConnectorMetadata,
    ECMooncakeWorkerMetadata,
)

from vllm_ascend.distributed import ec_transfer as ec_transfer_module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import connector as connector_module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.connector import AscendECMooncakeConnector


@pytest.mark.parametrize("registered", [False, True])
def test_register_connector_replaces_only_existing_mooncake_entry(registered):
    # Isolate replacement of the upstream entry from the independent Store registration.
    registry = {"ECMooncakeConnector": object} if registered else {}
    registry["EMoonCakeStoreConnector"] = object
    with (
        patch.object(ec_transfer_module, "_replace_cpu_connector", return_value=True),
        patch("importlib.import_module") as import_module_mock,
        patch.object(ECConnectorFactory, "_registry", registry),
        patch.object(ECConnectorFactory, "register_connector") as register,
    ):
        ec_transfer_module.register_connector()
    import_module_mock.assert_not_called()
    if registered:
        assert "ECMooncakeConnector" not in registry
        register.assert_called_once_with(
            "ECMooncakeConnector",
            "vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.connector",
            "AscendECMooncakeConnector",
        )
    else:
        register.assert_not_called()


@pytest.mark.parametrize("ec_role", ["ec_producer", "ec_consumer"])
@pytest.mark.parametrize(
    "role,factory_name,active,inactive",
    [
        (ECConnectorRole.WORKER, "AscendECMooncakeWorker", "_worker", "_scheduler"),
        (ECConnectorRole.SCHEDULER, "AscendECMooncakeScheduler", "_scheduler", "_worker"),
    ],
)
def test_connector_constructs_only_the_requested_ascend_role(ec_role, role, factory_name, active, inactive):
    config = SimpleNamespace(
        additional_config={},
        ec_transfer_config=ECTransferConfig(ec_connector="ECMooncakeConnector", ec_role=ec_role),
    )
    expected = object()
    with (
        patch.object(connector_module.ECConnectorBase, "__init__", return_value=None) as base_init,
        patch.object(connector_module, factory_name, return_value=expected) as factory,
    ):
        connector = AscendECMooncakeConnector(config, role)
    base_init.assert_called_once_with(connector, vllm_config=config, role=role)
    factory.assert_called_once_with(config)
    assert getattr(connector, active) is expected
    assert getattr(connector, inactive) is None


def _vision_sp_config():
    return SimpleNamespace(
        ec_transfer_config=ECTransferConfig(ec_connector="ECMooncakeConnector", ec_role="ec_producer"),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1, data_parallel_index=0
        ),
    )


@pytest.mark.parametrize("tp_size", [2, 4])
def test_vision_sp_only_rank_zero_publishes_and_acknowledges(tp_size):
    config = _vision_sp_config()
    config.parallel_config.tensor_parallel_size = tp_size
    cache = {"image": object()}
    metadata = ECMooncakeConnectorMetadata()
    pending = ECMooncakeWorkerMetadata(pending_saves=True)
    with (
        patch.object(connector_module, "get_vision_sp_min_tokens", return_value=1024),
        patch.object(connector_module, "get_tp_group") as group,
        patch.object(connector_module, "AscendECMooncakeScheduler") as scheduler,
        patch.object(connector_module, "AscendECMooncakeWorker") as worker,
    ):
        AscendECMooncakeConnector(config, ECConnectorRole.SCHEDULER)
        group.assert_not_called()
        worker.return_value.get_finished.return_value = ({"request"}, None)
        worker.return_value.build_connector_worker_meta.return_value = pending
        for rank in reversed(range(tp_size)):
            group.return_value = SimpleNamespace(world_size=tp_size, rank_in_group=rank)
            connector = AscendECMooncakeConnector(config, ECConnectorRole.WORKER)
            assert connector._vllm_config is config
            connector.start_worker_services()
            connector.bind_connector_metadata(metadata)
            connector.start_save_caches(encoder_cache=cache)
            connector.save_caches(cache, "image")
            assert connector.get_finished({"request"}) == ((None, None) if rank else ({"request"}, None))
            assert connector.build_connector_worker_meta() is (None if rank else pending)
            connector.clear_connector_metadata()
            connector.reset()
            connector.shutdown()
            if rank:
                worker.assert_not_called()

    for factory in (scheduler, worker):
        factory.assert_called_once()
        delegate_config = factory.call_args.args[0]
        assert delegate_config.parallel_config.tensor_parallel_size == 1
        assert MooncakeECConfig.from_vllm_config(delegate_config).is_producer
        assert delegate_config.ec_transfer_config is config.ec_transfer_config
    assert config.parallel_config.tensor_parallel_size == tp_size
    worker.return_value.start_services.assert_called_once()
    worker.return_value.start_save_caches.assert_called_once_with(metadata, encoder_cache=cache)
    worker.return_value.save_caches.assert_called_once_with(cache, "image")
    worker.return_value.close.assert_called_once()


@pytest.mark.parametrize("size,rank", [(1, 0), (2, -1), (2, 2)])
def test_vision_sp_rejects_inconsistent_encoder_tp_group(size, rank):
    with (
        patch.object(connector_module, "get_vision_sp_min_tokens", return_value=1024),
        patch.object(
            connector_module, "get_tp_group", return_value=SimpleNamespace(world_size=size, rank_in_group=rank)
        ),
        pytest.raises(RuntimeError, match="encoder TP group"),
    ):
        AscendECMooncakeConnector(_vision_sp_config(), ECConnectorRole.WORKER)
