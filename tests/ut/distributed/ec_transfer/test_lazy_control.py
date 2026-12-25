# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler, worker

from vllm_ascend.distributed.ec_transfer.ec_connector.mooncake.lazy_control import (
    LazyControlClient,
    init_with_lazy_control,
)


@pytest.mark.parametrize("cls,module", [(scheduler.ECMooncakeScheduler, scheduler), (worker.ECMooncakeWorker, worker)])
@pytest.mark.parametrize("first_use", [False, True])
def test_upstream_control_init(cls, module, first_use):
    config = MagicMock(cross_encoder_cache=False, is_producer=False, is_consumer=True, control_timeout_ms=250)
    obj = object.__new__(cls)
    with (
        patch.object(module, "ensure_mooncake_available"),
        patch.object(module.MooncakeECConfig, "from_vllm_config", return_value=config),
        patch.object(module, "ControlClient") as factory,
        patch.object(worker, "get_ip", return_value="127.0.0.1"),
    ):
        init_with_lazy_control(obj.__init__, SimpleNamespace(model_config=MagicMock()))
        assert module.ControlClient is factory
        factory.assert_not_called()
        client = obj._control_client
        if module is scheduler:
            assert obj._event_inbox._client is client
        if first_use:
            client.discover_shards("peer")
            client.request("peer", {"op": "event_port"})
            factory.assert_called_once_with(250)
            factory.return_value.discover_shards.assert_called_once_with("peer")
            factory.return_value.request.assert_called_once_with("peer", {"op": "event_port"})
        client.close()
        client.close()
        if first_use:
            factory.return_value.close.assert_called_once_with()
        else:
            factory.assert_not_called()
        with pytest.raises(RuntimeError, match="closed"):
            client.discover_shards("peer")
        obj._control_executor.shutdown()
        if module is worker:
            obj._io_executor.shutdown()
        else:
            obj._event_inbox.close()


def test_concurrent_first_use():
    factory = MagicMock()
    client = LazyControlClient(factory, 100)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: client.request(str(i), {}), range(32)))
    factory.assert_called_once_with(100)
    assert factory.return_value.request.call_count == 32
    client.close()
