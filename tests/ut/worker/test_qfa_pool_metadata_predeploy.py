# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Gate coverage for the QFA INT8 metadata pre-deploy (KV pool ordering guard)."""

import inspect
import sys
import types
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.worker import worker as worker_mod

MODULE = "vllm_ascend.attention.attention_int8_gqa"


@pytest.fixture
def deploy(monkeypatch):
    """Stub the QFA attention module so the gate is testable without flashinfer."""
    module = types.ModuleType(MODULE)
    mock = MagicMock(return_value=True)
    cast(Any, module).deploy_qfa_int8_metadata_package = mock
    monkeypatch.setitem(sys.modules, MODULE, module)
    return mock


def _connector(name, extra=None):
    return SimpleNamespace(kv_connector=name, kv_connector_extra_config=dict(extra or {}))


def _ascend_store(backend="memcache"):
    """AscendStore store: the backend key decides whether the SDK store is built."""
    return _connector("AscendStoreConnector", {} if backend is None else {"backend": backend})


def _multi(*children):
    """MultiConnector: the store lives in a child, never in the top-level config."""
    return _connector("MultiConnector", {"connectors": list(children)})


def _config(transfer_config, cache_dtype="int8"):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        quant_config=SimpleNamespace(enable_qfa_int8_quant=True),
        kv_transfer_config=transfer_config,
    )


def test_int8_without_qfa_does_not_deploy(deploy):
    # GLM C8 and other int8 KV paths: the package is not theirs to deploy, and
    # deploying it first would break their own first custom AICPU load.
    config = _config(_ascend_store())
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=False):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None
    deploy.assert_not_called()


def test_no_pool_does_not_deploy(deploy):
    # No KV transfer config at all: the store ordering problem cannot happen.
    config = _config(None)
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None
    deploy.assert_not_called()


def test_other_connectors_do_not_deploy(deploy):
    config = _config(_connector("MooncakeConnectorV1"))
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None
    deploy.assert_not_called()


def test_ascend_store_on_memcache_deploys_on_the_worker_device(deploy):
    # The reproduced configuration: AscendStore pool, memcache backend.
    config = _config(_ascend_store())
    device = torch.device("npu", 3)
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config, device) is True
    deploy.assert_called_once_with(config, device)


@pytest.mark.parametrize("child_style", ["object", "dict"])
def test_multi_connector_child_on_memcache_deploys(deploy, child_style):
    # The store only exists inside the MultiConnector child; a top-level gate
    # that reads kv_connector_extra_config here would silently skip the deploy
    # and bring the graph-capture hang back.
    child = _ascend_store()
    if child_style == "dict":
        child = {"kv_connector": child.kv_connector, "kv_connector_extra_config": child.kv_connector_extra_config}
    config = _config(_multi(child))
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config) is True
    deploy.assert_called_once_with(config, None)


def test_multi_connector_child_on_mooncake_does_not_deploy(deploy):
    config = _config(_multi(_connector("MooncakeConnectorV1"), _ascend_store(backend="mooncake")))
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None
    deploy.assert_not_called()


@pytest.mark.parametrize("backend", ["mooncake", "yuanrong"])
def test_non_memcache_backends_do_not_deploy(deploy, backend):
    # These backends never create the memcache SDK store, so there is no
    # ordering problem to guard and no reason to touch their AICPU state.
    config = _config(_ascend_store(backend=backend))
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None
    deploy.assert_not_called()


def test_missing_backend_uses_the_mooncake_default(deploy):
    config = _config(_ascend_store(backend=None))
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None
    deploy.assert_not_called()


def test_mooncake_connector_store_name_is_not_gated(deploy):
    # MooncakeConnectorStoreV1 has not been validated on hardware; only the
    # AscendStoreConnector name is part of the predicate.
    config = _config(_connector("MooncakeConnectorStoreV1", {"backend": "memcache"}))
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None
    deploy.assert_not_called()


def test_config_without_cache_dtype_is_not_gated(deploy):
    # Hand-written stand-ins and trimmed configs may omit cache_dtype entirely
    # (tests/ut/worker/test_worker_v1.py builds one); reading it through getattr
    # keeps the guard from raising on a config that is not an int8 KV run.
    config = SimpleNamespace(
        cache_config=SimpleNamespace(hash_block_size=16, cache_hit_alignment_tokens=16),
        quant_config=SimpleNamespace(enable_qfa_int8_quant=True),
        kv_transfer_config=_ascend_store(),
    )
    assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None
    deploy.assert_not_called()


def test_bf16_cache_dtype_is_not_gated(deploy):
    config = _config(_ascend_store(), cache_dtype="bf16")
    assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None
    deploy.assert_not_called()


def test_int8_without_a_pool_does_not_deploy_through_the_real_gate(deploy):
    # No patched predicate here: the dtype pre-check and is_qfa_int8_kv_quant()
    # both pass, so the pool predicate is what short-circuits.
    config = _config(None)
    assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None
    deploy.assert_not_called()


def test_deploy_result_is_propagated(deploy):
    deploy.return_value = False
    config = _config(_ascend_store())
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config) is False


def test_not_applicable_is_propagated(deploy):
    deploy.return_value = None
    config = _config(_ascend_store())
    with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
        assert worker_mod._predeploy_qfa_metadata_if_needed(config) is None


def test_failed_predeploy_stops_initialization(deploy):
    # Continuing would park graph capture on the runtime that just refused to
    # load the package, so the worker must stop while the cause is still known.
    deploy.return_value = False
    config = _config(_ascend_store())
    with (
        patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True),
        pytest.raises(RuntimeError) as excinfo,
    ):
        worker_mod._require_qfa_metadata_predeployed(config, torch.device("cpu", 3))
    assert "#15896" in str(excinfo.value)
    assert "cpu:3" in str(excinfo.value)


def test_successful_or_unneeded_predeploy_does_not_raise(deploy):
    config = _config(_ascend_store())
    for result in (True, None):
        deploy.return_value = result
        with patch.object(worker_mod, "is_qfa_int8_kv_quant", return_value=True):
            assert worker_mod._require_qfa_metadata_predeployed(config, torch.device("cpu", 0)) is None


def test_predeploy_runs_before_the_pool_store_is_created():
    # The guard only helps if it precedes store creation in the same method;
    # assert the source order so a refactor cannot silently invert it.
    source = inspect.getsource(worker_mod.NPUWorker.initialize_from_config)
    # Drop comments: the guard's own comment names the store call, which would
    # otherwise match before the real call below.
    code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))
    deploy_at = code.index("_require_qfa_metadata_predeployed(self.vllm_config")
    store_at = code.index("ensure_kv_transfer_initialized(")
    assert deploy_at < store_at
