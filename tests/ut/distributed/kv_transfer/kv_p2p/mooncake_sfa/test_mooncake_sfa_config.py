# SPDX-License-Identifier: Apache-2.0
"""The V2/SFA combination has one Host owner and an explicit runner/backend."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import vllm.envs
from pydantic import ValidationError

from vllm_ascend import ascend_config
from vllm_ascend.ascend_config import SparseKVOffloadConfig
from vllm_ascend.distributed.kv_transfer import ascend_multi_connector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa import connector as sfa_connector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.config import validate_mooncake_sfa_config


def config():
    return SimpleNamespace(
        additional_config={},
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnectorV2",
            kv_connector_extra_config={},
            is_kv_consumer=True,
            has_connector=lambda _name: False,
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        speculative_config=None,
    )


def resolve_config(vllm_config, settings):
    sparse = SparseKVOffloadConfig.from_additional_config(vllm_config, settings)
    validate_mooncake_sfa_config(vllm_config, sparse)
    return sparse


@pytest.fixture(autouse=True)
def v2_a3(monkeypatch):
    monkeypatch.setattr(ascend_config, "is_950", lambda: False)


def test_v2_consumer_selects_existing_lim_copy_backend():
    resolved = resolve_config(config(), {"enabled": True})
    assert resolved.enabled and resolved.use_fused_copy_sfa


@pytest.mark.parametrize("consumer", [False, True])
def test_pull_alias_rejects_sparse_offload_with_v2_migration_message(consumer):
    cfg = config()
    cfg.kv_transfer_config.kv_connector = "MooncakePullConnector"
    cfg.kv_transfer_config.is_kv_consumer = consumer
    with pytest.raises(ValueError, match="kv_connector='MooncakeConnectorV2'"):
        resolve_config(cfg, {"enabled": True, "keep_device_kv_cache": not consumer})


@pytest.mark.parametrize("settings", [{}, {"enabled": False}])
def test_pull_alias_without_sparse_offload_remains_supported(settings):
    cfg = config()
    cfg.kv_transfer_config.kv_connector = "MooncakePullConnector"
    assert not resolve_config(cfg, settings).enabled


def test_accepts_v2_only_upstream_without_runner_selection_fields(monkeypatch):
    monkeypatch.delitem(vllm.envs.environment_variables, "VLLM_USE_V2_MODEL_RUNNER", raising=False)
    resolved = resolve_config(config(), {"enabled": True})
    assert resolved.enabled and resolved.use_fused_copy_sfa


def test_rejects_unadapted_overlap_backend():
    with pytest.raises(ValueError, match="LIM \\+ Copy-SFA"):
        resolve_config(config(), {"enabled": True, "use_fused_overlap": True})


def test_rejects_dspark_before_uninitialized_remote_prompt_can_be_used():
    cfg = config()
    cfg.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=1)
    with pytest.raises(ValueError, match="DSpark remote prompt protocol"):
        resolve_config(cfg, {"enabled": True})


@pytest.mark.parametrize("connector", ["MooncakeConnectorV2", "MooncakePullConnector"])
def test_rejects_multiconnector_without_sparse_handoff_forwarding(connector):
    cfg = config()
    cfg.kv_transfer_config.kv_connector = "MultiConnector"
    cfg.kv_transfer_config.has_connector = lambda name: name == connector
    with pytest.raises(ValueError, match="direct connector"):
        resolve_config(cfg, {"enabled": True})


@pytest.mark.parametrize("keep_device_kv_cache", [False, True])
def test_consumer_rejects_recompute_without_a_failed_pd_recovery_handoff(keep_device_kv_cache):
    cfg = config()
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    with pytest.raises(ValueError, match="kv_load_failure_policy='fail'"):
        resolve_config(cfg, {"enabled": True, "keep_device_kv_cache": keep_device_kv_cache})


@pytest.mark.parametrize("keep_device_kv_cache", [False, True])
@pytest.mark.parametrize("failure_policy", [None, "fail"])
def test_consumer_accepts_default_and_explicit_fail_policy(keep_device_kv_cache, failure_policy):
    cfg = config()
    if failure_policy is not None:
        cfg.kv_transfer_config.kv_load_failure_policy = failure_policy
    resolved = resolve_config(cfg, {"enabled": True, "keep_device_kv_cache": keep_device_kv_cache})
    assert resolved.keep_device_kv_cache == keep_device_kv_cache


def test_producer_colocate_debug_does_not_require_a_receive_failure_policy():
    cfg = config()
    cfg.kv_transfer_config.is_kv_consumer = False
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    resolved = resolve_config(cfg, {"enabled": True, "keep_device_kv_cache": True})
    assert resolved.keep_device_kv_cache


@pytest.mark.parametrize("connector", ["SfaRemoteD2HConnector", "MultiConnector"])
def test_existing_sfa_configuration_is_unchanged(connector):
    cfg = config()
    cfg.kv_transfer_config.kv_connector = connector
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    cfg.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=1)
    resolved = resolve_config(cfg, {"enabled": True})
    assert resolved.enabled


@pytest.fixture
def isolated_selection(monkeypatch):
    """Selection must preserve the process config until a connector initializes."""
    previous = SimpleNamespace(ascend_compilation_config=object(), eplb_config=object())
    previous_vllm_config = object()
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", previous)
    monkeypatch.setattr(ascend_config, "_INIT_VLLM_CONFIG", previous_vllm_config)
    initialize = MagicMock(side_effect=AssertionError("Selection initialized shared Ascend config"))
    monkeypatch.setattr(ascend_config, "init_ascend_config", initialize)
    # Also intercept the pre-fix imported alias, so this regression fails
    # before it can initialize unrelated components.
    monkeypatch.setattr(sfa_connector, "init_ascend_config", initialize, raising=False)
    yield initialize
    initialize.assert_not_called()
    assert ascend_config._ASCEND_CONFIG is previous
    assert ascend_config._INIT_VLLM_CONFIG is previous_vllm_config


@pytest.mark.parametrize("connector", ["MooncakeConnectorV2", "MooncakePullConnector"])
@pytest.mark.parametrize("role", ["SCHEDULER", "WORKER"])
@pytest.mark.parametrize(
    "additional",
    [
        None,
        {},
        {"sparse_kv_offload_config": {"enabled": False}},
        {"sparse_kv_offload_config": {"enabled": "false"}, "refresh": True},
        {"rl_config": {"enabled": True}},
    ],
)
def test_ordinary_selection_preserves_global_config(monkeypatch, isolated_selection, connector, role, additional):
    cfg = config()
    cfg.additional_config = deepcopy(additional)
    cfg.kv_transfer_config.kv_connector = connector
    expected = object()
    constructor = MagicMock(return_value=expected)
    monkeypatch.setattr(sfa_connector, connector, constructor)
    selected_role = getattr(sfa_connector.KVConnectorRole, role)
    cache_config = object()
    selected = sfa_connector.MooncakeSFACompatibleConnector(cfg, selected_role, cache_config)
    assert selected is expected
    constructor.assert_called_once_with(cfg, selected_role, cache_config)
    assert cfg.additional_config == additional


@pytest.mark.parametrize("connector", ["MooncakeConnectorV2", "MooncakePullConnector"])
@pytest.mark.parametrize("settings", [{}, {"enabled": False}, {"enabled": "false"}])
def test_multi_selection_preserves_global_config(monkeypatch, isolated_selection, connector, settings):
    cfg = config()
    cfg.additional_config = {"sparse_kv_offload_config": settings, "refresh": True}
    cfg.kv_transfer_config.kv_connector = "MultiConnector"
    cfg.kv_transfer_config.has_connector = lambda name: name == connector
    child = config()
    child.kv_transfer_config.kv_connector = connector
    child.additional_config = deepcopy(cfg.additional_config)
    facade = sfa_connector.MooncakeSFACompatibleConnector
    children = [(facade, child)]
    expand = MagicMock(return_value=children)
    monkeypatch.setattr(
        ascend_multi_connector.MultiConnector,
        "_get_connector_classes_and_configs",
        classmethod(lambda _cls, value: expand(value)),
    )
    ordinary_class = object()
    select = MagicMock(return_value=ordinary_class)
    monkeypatch.setattr(sfa_connector.MooncakeConnectorV2, "_get_connector_cls", select)
    selected = ascend_multi_connector.AscendMultiConnector._get_connector_classes_and_configs(cfg)
    expand.assert_called_once_with(cfg)
    assert selected == [(ordinary_class if connector == "MooncakeConnectorV2" else facade, child)]


@pytest.mark.parametrize("enabled", [True, "true"])
def test_enabled_selection_keeps_typed_parsing_without_global_initialization(isolated_selection, enabled):
    cfg = config()
    cfg.additional_config = {"sparse_kv_offload_config": {"enabled": enabled}}
    assert sfa_connector.MooncakeSFACompatibleConnector._uses_sparse_offload(cfg)


@pytest.mark.parametrize(
    "connector,settings,message",
    [
        ("MooncakeConnectorV2", {"enabled": True, "use_fused_overlap": True}, "LIM \\+ Copy-SFA"),
        ("MooncakePullConnector", {"enabled": True}, "kv_connector='MooncakeConnectorV2'"),
        ("MultiConnector", {"enabled": True}, "direct connector"),
        ("MooncakeConnectorV2", {"enabled": False, "topk_buffer_size": 0}, "topk_buffer_size"),
        ("MooncakeConnectorV2", [], "must be a dict"),
    ],
)
def test_selection_retains_sparse_config_validation(isolated_selection, connector, settings, message):
    cfg = config()
    cfg.kv_transfer_config.kv_connector = connector
    cfg.kv_transfer_config.has_connector = lambda name: name == "MooncakeConnectorV2"
    cfg.additional_config = {"sparse_kv_offload_config": settings}
    with pytest.raises(ValueError, match=message):
        sfa_connector.MooncakeSFACompatibleConnector._uses_sparse_offload(cfg)


def test_decode_pipeline_parallel_remains_rejected():
    vllm_config = config()
    vllm_config.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline parallel"):
        SparseKVOffloadConfig.from_additional_config(vllm_config, {"enabled": True})


def test_producer_role_remains_rejected_without_keep_device_kv_cache():
    vllm_config = config()
    vllm_config.kv_transfer_config.is_kv_consumer = False
    with pytest.raises(ValidationError, match="PD disaggregate"):
        SparseKVOffloadConfig.from_additional_config(vllm_config, {"enabled": True})


@pytest.mark.parametrize("store_port_base", [0, -1, 65536])
def test_store_port_base_out_of_range_is_rejected(store_port_base):
    with pytest.raises(ValueError, match="store_port_base"):
        SparseKVOffloadConfig.from_additional_config(config(), {"enabled": True, "store_port_base": store_port_base})
