# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


def _load_ucm_connector_module(monkeypatch: pytest.MonkeyPatch):
    """Import UCMConnectorV1 with a lightweight stub for the optional ucm package."""
    fake_ucm_cls = MagicMock(name="UCMConnector")
    ucm_mod = types.ModuleType("ucm")
    ucm_integration = types.ModuleType("ucm.integration")
    ucm_vllm = types.ModuleType("ucm.integration.vllm")
    ucm_conn = types.ModuleType("ucm.integration.vllm.ucm_connector")
    ucm_conn.UCMConnector = fake_ucm_cls

    monkeypatch.setitem(sys.modules, "ucm", ucm_mod)
    monkeypatch.setitem(sys.modules, "ucm.integration", ucm_integration)
    monkeypatch.setitem(sys.modules, "ucm.integration.vllm", ucm_vllm)
    monkeypatch.setitem(sys.modules, "ucm.integration.vllm.ucm_connector", ucm_conn)
    monkeypatch.delitem(
        sys.modules,
        "vllm_ascend.distributed.kv_transfer.kv_pool.ucm_connector.connector",
        raising=False,
    )

    import importlib

    mod = importlib.import_module("vllm_ascend.distributed.kv_transfer.kv_pool.ucm_connector.connector")
    return mod, fake_ucm_cls


def test_init_requires_kv_transfer_config(monkeypatch: pytest.MonkeyPatch) -> None:
    mod, _ = _load_ucm_connector_module(monkeypatch)
    vllm_config = SimpleNamespace(kv_transfer_config=None)

    with pytest.raises(AssertionError):
        mod.UCMConnectorV1(vllm_config=vllm_config, role=MagicMock(), kv_cache_config=MagicMock())


def test_get_ucm_delegate_prefers_explicit_dispatcher_method_else_inner_connector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod, _ = _load_ucm_connector_module(monkeypatch)

    class BaseDispatcher:
        def shutdown(self) -> str:
            return "base-noop"

    class ConcreteDispatcher(BaseDispatcher):
        def explicit_hook(self) -> str:
            return "dispatcher"

    inner = SimpleNamespace(
        shutdown=MagicMock(return_value="inner-shutdown"),
        handle_preemptions=MagicMock(),
        set_host_xfer_buffer_ops=MagicMock(),
    )
    dispatcher = ConcreteDispatcher()
    dispatcher.connector = inner

    wrapper = mod.UCMConnectorV1.__new__(mod.UCMConnectorV1)
    wrapper._ucm_engine = dispatcher

    # Explicit method on dispatcher class stays on dispatcher.
    assert wrapper._get_ucm_delegate_for("explicit_hook") is dispatcher
    # Inherited base no-op falls through to the inner connector.
    assert wrapper._get_ucm_delegate_for("shutdown") is inner
    assert wrapper._get_ucm_delegate_for("handle_preemptions") is inner

    wrapper.shutdown()
    inner.shutdown.assert_called_once_with()

    op = MagicMock()
    wrapper.set_host_xfer_buffer_ops(op)
    inner.set_host_xfer_buffer_ops.assert_called_once_with(op)

    meta = MagicMock()
    wrapper.handle_preemptions(meta)
    inner.handle_preemptions.assert_called_once_with(meta)


def test_get_ucm_delegate_falls_back_when_inner_connector_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod, _ = _load_ucm_connector_module(monkeypatch)

    class DispatcherWithoutInner:
        connector = None
        non_callable = 42

    dispatcher = DispatcherWithoutInner()
    wrapper = mod.UCMConnectorV1.__new__(mod.UCMConnectorV1)
    wrapper._ucm_engine = dispatcher

    assert wrapper._get_ucm_delegate_for("shutdown") is dispatcher
    assert wrapper._call_ucm_reserved_hook("shutdown") is None
    assert wrapper._call_ucm_reserved_hook("non_callable") is None
