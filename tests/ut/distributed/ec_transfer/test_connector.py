# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole

from vllm_ascend.distributed.ec_transfer.ec_connector.cpu.connector import (
    AscendECCPUConnector,
)


@pytest.fixture
def connector_class():
    def resolve(kind):
        if kind == "cpu":
            return AscendECCPUConnector
        if find_spec("vllm.distributed.ec_transfer.ec_connector.tiering") is None:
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


def test_tiering_worker_role_uses_existing_ascend_worker(monkeypatch, connector_class):
    AscendECTieringConnector = connector_class("tiering")
    import vllm_ascend.distributed.ec_transfer.ec_connector.cpu.worker as worker_mod

    expected = SimpleNamespace()
    factory = Mock(return_value=expected)
    monkeypatch.setattr(worker_mod, "AscendECCPUWorker", factory)
    config = tiering_config()
    connector = AscendECTieringConnector(config, ECConnectorRole.WORKER)
    factory.assert_called_once_with(config)
    assert connector.connector_worker is expected
    assert connector.connector_scheduler is None


@pytest.mark.parametrize("kind", ["cpu", "tiering"])
@pytest.mark.parametrize(
    ("extra", "enabled"),
    [
        ({"ec_enable_nixl": False}, False),
        ({"ec_enable_p2p": True}, True),
        ({"ec_enable_nixl": True}, True),
        ({"ec_enable_p2p": False, "ec_enable_nixl": True}, False),
        ({"ec_enable_p2p": True, "ec_enable_nixl": False}, True),
        ({"ec_enable_nixl": "false"}, False),
        ({"ec_enable_p2p": " YeS "}, True),
        ({"ec_enable_p2p": "0"}, False),
    ],
)
def test_offload_validates_effective_p2p_setting(monkeypatch, connector_class, kind, extra, enabled):
    connector = connector_class(kind)
    config = tiering_config(extra)
    worker_factory = Mock(return_value=object())
    monkeypatch.setattr(connector, "_make_worker", worker_factory)
    if enabled:
        with pytest.raises(ValueError, match="does not support P2P transfers"):
            connector(config, ECConnectorRole.WORKER)
        worker_factory.assert_not_called()
    else:
        instance = connector(config, ECConnectorRole.WORKER)
        worker_factory.assert_called_once_with(config)
        assert instance.connector_worker is worker_factory.return_value


def test_cpu_scheduler_respects_explicit_p2p_disable(monkeypatch):
    from vllm.distributed.ec_transfer.ec_connector.cpu import scheduler

    ec_config = ECTransferConfig(
        ec_connector="ECCPUConnector",
        ec_role="ec_both",
        ec_connector_extra_config={"ec_enable_p2p": False, "ec_enable_nixl": True},
    )
    config = SimpleNamespace(
        ec_transfer_config=ec_config,
        ec_events_config=None,
        is_mm_encoder_only=False,
        model_config=SimpleNamespace(dtype=torch.float32),
        parallel_config=SimpleNamespace(
            distributed_executor_backend="uni",
            use_ray=False,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
    )
    monkeypatch.setattr(scheduler, "create_ec_shared_region", lambda cfg: SimpleNamespace(num_blocks=1))
    setup_nixl = Mock()
    monkeypatch.setattr(scheduler.ECCPUScheduler, "_setup_nixl", setup_nixl)

    connector = AscendECCPUConnector(config, ECConnectorRole.SCHEDULER)

    assert isinstance(connector.connector_scheduler, scheduler.ECCPUScheduler)
    setup_nixl.assert_not_called()
    assert config.ec_transfer_config.ec_connector_extra_config == {"ec_enable_p2p": False, "ec_enable_nixl": True}


@pytest.mark.parametrize("kind", ["cpu", "tiering"])
def test_offload_requires_ec_config(connector_class, kind):
    connector = connector_class(kind)
    with pytest.raises(ValueError, match="ec_transfer_config must be configured"):
        connector(SimpleNamespace(ec_transfer_config=None), ECConnectorRole.SCHEDULER)
