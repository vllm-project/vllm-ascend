from unittest.mock import patch

from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory

from vllm_ascend.distributed import ec_transfer as ec_transfer_module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake import connector as connector_module
from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.connector import AscendECMooncakeConnector


def test_real_factory_resolves_ascend_worker_with_core_store_scheduler():
    from vllm.config import ECTransferConfig

    from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.scheduler import AscendECMooncakeScheduler

    with patch.object(ECConnectorFactory, "_registry", dict(ECConnectorFactory._registry)):
        ec_transfer_module._replace_mooncake_connector()
        config = ECTransferConfig(ec_connector="ECMooncakeConnector", ec_role="ec_producer")
        assert ECConnectorFactory.get_connector_class(config) is AscendECMooncakeConnector
        assert connector_module.AscendECMooncakeScheduler is AscendECMooncakeScheduler
