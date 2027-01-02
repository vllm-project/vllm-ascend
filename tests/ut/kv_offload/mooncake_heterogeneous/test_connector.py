# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Facade tests for the heterogeneous connector.

The facade lives in ``mooncake/connector.py`` beside the pull and push facades
and only selects a role implementation, so these tests pin that dispatch, the
few defaults it overrides, and the lazy factory hooks that keep the
heterogeneous body out of the core package's import graph.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import (
    MooncakeBaseConnector,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.connector import (
    MooncakeHeterogeneousConnector,
)

from .helpers import make_vllm_config


def patch_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the shared facade initializer."""

    def initialize_base(self, vllm_config, role, kv_cache_config):
        self.vllm_config = vllm_config
        self.engine_id = vllm_config.kv_transfer_config.engine_id
        self.kv_transfer_config = vllm_config.kv_transfer_config
        self.kv_cache_config = kv_cache_config
        self.connector_scheduler = None
        self.connector_worker = None

    monkeypatch.setattr(MooncakeBaseConnector, "__init__", initialize_base)


@pytest.mark.parametrize(
    "role,hook,attribute",
    [
        (KVConnectorRole.SCHEDULER, "_create_scheduler", "connector_scheduler"),
        (KVConnectorRole.WORKER, "_create_worker", "connector_worker"),
    ],
)
def test_role_dispatch_creates_only_its_side(
    monkeypatch: pytest.MonkeyPatch, role: KVConnectorRole, hook: str, attribute: str
) -> None:
    patch_base(monkeypatch)
    sentinel = MagicMock()
    monkeypatch.setattr(MooncakeHeterogeneousConnector, hook, lambda *args: sentinel)

    connector = MooncakeHeterogeneousConnector(make_vllm_config(), role, MagicMock())

    assert getattr(connector, attribute) is sentinel


def test_factory_hooks_come_from_the_heterogeneous_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """The body must stay importable only through the lazy hooks."""
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.scheduler import (
        MooncakeHeterogeneousConnectorScheduler,
    )
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous.worker import (
        MooncakeHeterogeneousConnectorWorker,
    )

    patch_base(monkeypatch)
    monkeypatch.setattr(
        MooncakeHeterogeneousConnector,
        "_create_scheduler",
        lambda self, vllm_config, kv_cache_config: MooncakeHeterogeneousConnectorScheduler,
    )
    monkeypatch.setattr(
        MooncakeHeterogeneousConnector,
        "_create_worker",
        lambda self, vllm_config, kv_cache_config: MooncakeHeterogeneousConnectorWorker,
    )

    scheduler_side = MooncakeHeterogeneousConnector(make_vllm_config(), KVConnectorRole.SCHEDULER, MagicMock())
    worker_side = MooncakeHeterogeneousConnector(make_vllm_config(), KVConnectorRole.WORKER, MagicMock())

    assert scheduler_side.connector_scheduler is MooncakeHeterogeneousConnectorScheduler
    assert worker_side.connector_worker is MooncakeHeterogeneousConnectorWorker


def test_decode_role_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_base(monkeypatch)

    with pytest.raises(ValueError, match="prefill \\(kv_producer\\) side only"):
        MooncakeHeterogeneousConnector(make_vllm_config(is_producer=False), KVConnectorRole.SCHEDULER, MagicMock())


def test_unknown_role_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_base(monkeypatch)

    with pytest.raises(ValueError, match="Unsupported KVConnectorRole"):
        MooncakeHeterogeneousConnector(make_vllm_config(), "not-a-role", MagicMock())


def test_layout_is_left_to_the_model_runner() -> None:
    # The connector rewrites the layout while transferring, so forcing HND here
    # would change the NPU cache layout for no benefit.
    assert MooncakeHeterogeneousConnector.get_required_kvcache_layout(make_vllm_config()) is None


def test_piecewise_graph_split_is_not_required() -> None:
    assert MooncakeHeterogeneousConnector.requires_piecewise_for_cudagraph({}) is False


def test_shutdown_stops_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_base(monkeypatch)
    worker = MagicMock()
    monkeypatch.setattr(MooncakeHeterogeneousConnector, "_create_worker", lambda *args: worker)
    connector = MooncakeHeterogeneousConnector(make_vllm_config(), KVConnectorRole.WORKER, MagicMock())

    connector.shutdown()

    worker.shutdown.assert_called_once_with()
