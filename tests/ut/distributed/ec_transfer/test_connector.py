# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory

from vllm_ascend.distributed.ec_transfer.ec_connector.cpu.connector import (
    AscendECCPUConnector,
)


@pytest.fixture
def connector_class():
    def resolve(kind):
        if kind == "cpu":
            return AscendECCPUConnector
        if "ECTieringConnector" not in ECConnectorFactory._registry:
            pytest.skip("Paired vLLM does not provide ECTieringConnector")
        from vllm_ascend.distributed.ec_transfer.ec_connector.tiering.connector import AscendECTieringConnector

        return AscendECTieringConnector

    return resolve


def tiering_config(extra=None):
    return SimpleNamespace(
        use_v2_model_runner=True,
        ec_transfer_config=SimpleNamespace(
            ec_connector_extra_config={} if extra is None else extra,
            is_ec_producer=True,
            is_ec_consumer=True,
        ),
    )


def test_make_worker_uses_ascend_backend(monkeypatch):
    import vllm_ascend.distributed.ec_transfer.ec_connector.cpu.worker as worker_mod

    config = object()
    expected = object()
    monkeypatch.setattr(worker_mod, "AscendECCPUWorker", lambda cfg: expected)
    connector = AscendECCPUConnector.__new__(AscendECCPUConnector)

    assert connector._make_worker(config) is expected


def test_tiering_scheduler_role_reuses_upstream_without_worker(monkeypatch, connector_class):
    AscendECTieringConnector = connector_class("tiering")
    import vllm.distributed.ec_transfer.ec_connector.tiering.scheduler as scheduler_mod

    expected = Mock()
    factory = Mock(return_value=expected)
    monkeypatch.setattr(scheduler_mod, "ECTieringScheduler", factory)
    worker = Mock(side_effect=AssertionError("scheduler constructed NPU worker"))
    monkeypatch.setattr(AscendECTieringConnector, "_make_worker", worker)
    config = tiering_config()
    connector = AscendECTieringConnector(config, ECConnectorRole.SCHEDULER)
    factory.assert_called_once_with(config)
    assert connector.connector_scheduler is expected
    assert connector.connector_worker is None
    request = object()
    connector.on_new_request(request)
    expected.on_new_request.assert_called_once_with(request)


def test_tiering_worker_role_uses_existing_ascend_worker(monkeypatch, connector_class):
    AscendECTieringConnector = connector_class("tiering")
    import vllm_ascend.distributed.ec_transfer.ec_connector.cpu.worker as worker_mod

    expected = SimpleNamespace()
    factory = Mock(return_value=expected)
    monkeypatch.setattr(worker_mod, "AscendECCPUWorker", factory)
    monkeypatch.setattr(
        AscendECTieringConnector, "_make_scheduler", Mock(side_effect=AssertionError("worker built FS"))
    )
    config = tiering_config()
    connector = AscendECTieringConnector(config, ECConnectorRole.WORKER)
    factory.assert_called_once_with(config)
    assert connector.connector_worker is expected
    assert connector.connector_scheduler is None


@pytest.mark.parametrize("kind", ["cpu", "tiering"])
@pytest.mark.parametrize("value", [True, False])
def test_offload_rejects_nixl_key(connector_class, kind, value):
    connector = connector_class(kind)
    with pytest.raises(ValueError, match="does not support ec_enable_nixl"):
        connector(tiering_config({"ec_enable_nixl": value}), ECConnectorRole.SCHEDULER)


@pytest.mark.parametrize("kind", ["cpu", "tiering"])
def test_offload_requires_ec_config(connector_class, kind):
    connector = connector_class(kind)
    with pytest.raises(ValueError, match="ec_transfer_config must be configured"):
        connector(SimpleNamespace(ec_transfer_config=None), ECConnectorRole.SCHEDULER)
