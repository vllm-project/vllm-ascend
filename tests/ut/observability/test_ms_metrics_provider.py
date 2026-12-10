# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import importlib.util
import logging
import sys
from dataclasses import dataclass
from importlib.metadata import EntryPoint
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest
import yaml

_REPOSITORY_ROOT = Path(__file__).parents[3]
_PACKAGE_ROOT = _REPOSITORY_ROOT / "vllm_ascend" / "observability" / "ms_metrics"
_HANDLER_PACKAGE = "vllm_ascend.observability.ms_metrics.handlers"
_COMMON_MODULE = f"{_HANDLER_PACKAGE}.common"


def _load_all_provider_configs(config_paths):
    configs = []
    for config_path in config_paths:
        configs.extend(yaml.safe_load(Path(config_path).read_text(encoding="utf-8")))
    return configs


def _load_source(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, _PACKAGE_ROOT / filename)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_provider_api(monkeypatch, **attributes):
    package = ModuleType("ms_service_metric")
    provider_api = ModuleType("ms_service_metric.provider_api")
    for name, value in attributes.items():
        setattr(provider_api, name, value)
    monkeypatch.setitem(sys.modules, "ms_service_metric", package)
    monkeypatch.setitem(sys.modules, "ms_service_metric.provider_api", provider_api)


def _load_feature_handlers(monkeypatch, module_name: str, feature: str):
    """Load ``handlers/<feature>.py`` freshly with ``handlers/common.py`` seeded.

    The common module is registered under its real absolute name so the
    feature module's import resolves without importing the whole package.
    """
    common = _load_source(f"{module_name}_common", "handlers/common.py")
    common.set_metric_level("basic")
    monkeypatch.setitem(sys.modules, _COMMON_MODULE, common)
    return _load_source(module_name, f"handlers/{feature}.py")


def test_get_metric_provider_returns_packaged_yaml(monkeypatch):
    @dataclass
    class FakeMetricProvider:
        name: str
        config_paths: tuple[str, ...]
        priority: int
        owned_symbol_prefixes: tuple[str, ...]
        framework_package: str | None = None
        handler_module_prefixes: tuple[str, ...] = ()
        ownership_mode: str = "overlay"

    _install_provider_api(monkeypatch, MetricProvider=FakeMetricProvider)
    provider_module = _load_source("test_vllm_ascend_metric_provider", "provider.py")

    provider = provider_module.get_metric_provider()

    assert provider.name == "vllm-ascend"
    assert provider.framework_package == "vllm_ascend"
    assert provider.ownership_mode == "overlay"
    assert provider.owned_symbol_prefixes == ("vllm_ascend.",)
    assert provider.handler_module_prefixes == ("vllm_ascend.observability.ms_metrics.",)
    assert provider.config_paths == tuple(sorted(provider.config_paths))
    packaged_configs = {Path(path).name for path in provider.config_paths}
    # Derive the expectation from the source tree instead of a hardcoded list:
    # every packaged config exists in the config directory and vice versa, so
    # provider branches never edit this shared assertion.
    expected_configs = {path.name for path in (_PACKAGE_ROOT / "config").glob("*.yaml")}
    assert packaged_configs == expected_configs
    assert all(Path(path).is_file() for path in provider.config_paths)
    config = _load_all_provider_configs(provider.config_paths)
    # Assert per-file and namespace invariants instead of exact totals: every
    # packaged yaml declares metrics, and every symbol stays inside the owned
    # namespace. Exact counts make each provider branch collide with every
    # other branch on the same line.
    for config_path in provider.config_paths:
        assert _load_all_provider_configs([config_path]), f"Empty metric config: {config_path}"
    assert all(item["symbol"].startswith("vllm_ascend.") for item in config)
    assert all("id" not in item for item in config)
    # An entry without a handler uses the framework's default handler; an
    # entry with one has to name a provider built-in or an Ascend handler.
    assert all(
        "handler" not in item
        or item["handler"].startswith(
            (
                "ms_service_metric.provider_handlers:",
                "vllm_ascend.observability.ms_metrics.handlers:",
            )
        )
        for item in config
    )


def test_setup_registers_provider_entry_point_and_yaml_package_data():
    setup_path = _REPOSITORY_ROOT / "setup.py"
    syntax_tree = ast.parse(setup_path.read_text(encoding="utf-8"))
    setup_call = next(
        node
        for node in ast.walk(syntax_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup"
    )
    keywords = {keyword.arg: keyword.value for keyword in setup_call.keywords}
    entry_points = ast.literal_eval(keywords["entry_points"])
    package_data = ast.literal_eval(keywords["package_data"])

    assert entry_points["ms_service_metric.providers"] == [
        "vllm-ascend = vllm_ascend.observability.ms_metrics:get_metric_provider"
    ]
    assert package_data["vllm_ascend.observability.ms_metrics"] == ["config/*.yaml"]


def test_provider_entry_point_loads_without_metric_core(monkeypatch):
    package = ModuleType("vllm_ascend")
    package.__path__ = [str(_REPOSITORY_ROOT / "vllm_ascend")]
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    monkeypatch.delitem(sys.modules, "ms_service_metric", raising=False)
    monkeypatch.delitem(sys.modules, "ms_service_metric.provider_api", raising=False)

    entry_point = EntryPoint(
        name="vllm-ascend",
        value="vllm_ascend.observability.ms_metrics:get_metric_provider",
        group="ms_service_metric.providers",
    )

    assert callable(entry_point.load())


def test_feature_handlers_import_without_metric_core(monkeypatch):
    """Every feature handler stays importable when the provider is absent.

    ``handlers/common.py`` is the only module that imports ms_service_metric,
    and a per-step call site reaches feature handlers through it. If that
    import raised, CPython would retry it -- and re-walk sys.meta_path -- on
    every step, because failed imports are never cached. Degrading instead
    keeps the import a single sys.modules hit and the recording dark.
    """
    monkeypatch.delitem(sys.modules, "ms_service_metric", raising=False)
    monkeypatch.delitem(sys.modules, "ms_service_metric.provider_api", raising=False)

    common = _load_source("no_core_common", "handlers/common.py")
    assert common.PROVIDER_AVAILABLE is False
    assert common.get_metric_recorder() is None
    # Feature modules read these members while building their module-level
    # specs, so a stand-in without them turns ImportError into AttributeError.
    assert (common.MetricType.COUNTER, common.MetricType.GAUGE, common.MetricType.HISTOGRAM) == (
        "counter",
        "gauge",
        "histogram",
    )
    monkeypatch.setitem(sys.modules, _COMMON_MODULE, common)

    # Feature modules must load with no provider at all: they touch
    # MetricType members while building their module-level specs.
    async_scheduling = _load_source("no_core_async_scheduling", "handlers/async_scheduling.py")
    assert common.metric_enabled(async_scheduling._SEQ_LENS_SPEC) is False
    assert common.metric_enabled(async_scheduling._D2H_SYNC_SPEC) is False
    assert _load_source("no_core_schedule_execute", "handlers/schedule_execute.py") is not None
    assert _load_source("no_core_kv_transfer", "handlers/kv_transfer.py") is not None

    # The wrapped call must still run the original and return its result.
    sync_calls = []

    def fake_sync(runner):
        sync_calls.append("sync")
        return "value"

    assert async_scheduling.async_scheduling_d2h_sync_handler(fake_sync, object()) == "value"
    assert sync_calls == ["sync"]

    runner = Mock()
    assert async_scheduling.async_scheduling_seq_lens_update_handler(lambda runner, seqs: "ok", runner, 3) == "ok"


def test_provider_yaml_custom_handlers_resolve(monkeypatch):
    """Every configured custom handler resolves to a callable in the package.

    Reads the packaged YAML instead of hardcoding names: dropping a transfer
    entry or misspelling a handler name would silently remove the metrics,
    and both must fail here.
    """
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=Mock(),
    )
    package = ModuleType("vllm_ascend")
    package.__path__ = [str(_REPOSITORY_ROOT / "vllm_ascend")]
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    # Purge the package and every feature submodule (derived from the tree, so
    # new handler files need no edit here) before importing the package fresh.
    module_names = [
        "vllm_ascend.observability",
        "vllm_ascend.observability.ms_metrics",
        "vllm_ascend.observability.ms_metrics.provider",
        _HANDLER_PACKAGE,
    ]
    module_names.extend(f"{_HANDLER_PACKAGE}.{path.stem}" for path in sorted((_PACKAGE_ROOT / "handlers").glob("*.py")))
    for module_name in module_names:
        monkeypatch.delitem(sys.modules, module_name, raising=False)

    handler_module = __import__(_HANDLER_PACKAGE, fromlist=["__unused__"])

    config = yaml.safe_load((_PACKAGE_ROOT / "config" / "eplb_metrics.yaml").read_text(encoding="utf-8"))
    assert config
    transfer = next(item for item in config if item["symbol"].endswith("AscendHixlEplbCommunicator.execute"))
    assert transfer["handler"] == "vllm_ascend.observability.ms_metrics.handlers:eplb_transfer_execute_handler"
    for item in config:
        handler = item.get("handler", "")
        if handler.startswith("vllm_ascend.observability.ms_metrics.handlers:"):
            assert callable(getattr(handler_module, handler.split(":", 1)[1]))


def test_provider_yaml_symbols_exist_in_current_vllm_ascend_source():
    """Every configured symbol must resolve in the current source tree.

    This is the maintenance contract for symbol hooks: the ms framework
    mounts handlers by qualified name, so renaming or refactoring a hooked
    callable -- including private methods such as
    ``NPUModelRunner._sync_num_computed_tokens`` -- silently drops the
    metric unless the yaml entry travels with the rename. This test fails
    first; a failure here means "update the yaml entry, or drop it
    deliberately", never "rename the method and hope".
    """
    config_paths = sorted((_PACKAGE_ROOT / "config").glob("*.yaml"))
    assert config_paths
    config = _load_all_provider_configs(config_paths)

    for item in config:
        module_name, attribute_path = item["symbol"].split(":", 1)
        source_path = _REPOSITORY_ROOT / Path(*module_name.split(".")).with_suffix(".py")
        assert source_path.is_file(), f"Missing symbol module: {item['symbol']}"

        syntax_tree = ast.parse(source_path.read_text(encoding="utf-8"))
        function_nodes = (ast.FunctionDef, ast.AsyncFunctionDef)
        if "." not in attribute_path:
            # Module-level function symbol (e.g. module:function).
            assert any(isinstance(node, function_nodes) and node.name == attribute_path for node in syntax_tree.body), (
                f"Missing symbol function: {item['symbol']}"
            )
            continue
        owner_name, method_name = attribute_path.split(".", 1)
        owner = next(
            (node for node in syntax_tree.body if isinstance(node, ast.ClassDef) and node.name == owner_name),
            None,
        )
        assert owner is not None, f"Missing symbol owner: {item['symbol']}"
        assert any(isinstance(node, function_nodes) and node.name == method_name for node in owner.body), (
            f"Missing symbol method: {item['symbol']}"
        )


def test_record_metric_skips_specs_above_active_level_and_registers_on_raise(monkeypatch):
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"}),
        get_metric_recorder=lambda: metrics,
    )
    common = _load_source("test_metric_level_common", "handlers/common.py")
    common.set_metric_level("basic")
    low = common.MetricSpec("low", "gauge", ())
    high = common.MetricSpec("high", "gauge", ("layer",), level=common.METRIC_LEVEL_DETAIL)
    recorders: dict[str, object] = {}

    assert common.register_metrics((low, high), recorders, "group") is metrics
    assert metrics.get_or_create_metric.call_count == 1
    common.record_metric(metrics, high, 1.0, {"layer": "0"})
    metrics.record_metric.assert_not_called()
    common.record_metric(metrics, low, 1.0, {})
    metrics.record_metric.assert_called_once_with("low", value=1.0, labels={})

    common.set_metric_level("detail")
    common.register_metrics((low, high), recorders, "group")
    assert metrics.get_or_create_metric.call_count == 3
    common.record_metric(metrics, high, 2.0, {"layer": "0"})
    assert metrics.record_metric.call_count == 2

    common.set_metric_level("basic")
    common.record_metric(metrics, high, 3.0, {"layer": "0"})
    common.record_metric(metrics, low, 3.0, {})
    common.record_metric(None, low, 3.0, {})
    assert metrics.record_metric.call_count == 3


def test_register_metrics_reregisters_on_recorder_swap(monkeypatch):
    """The per-feature cache registers once per (recorder, level) pair.

    This is the guarantee the EPLB handlers rely on across many hooked calls:
    the same recorder never registers twice, while a replaced recorder
    registers its own series exactly once.
    """
    metrics = Mock()
    current = [metrics]
    _install_provider_api(
        monkeypatch,
        MetricType=type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"}),
        get_metric_recorder=lambda: current[0],
    )
    common = _load_source("test_register_recorder_swap_common", "handlers/common.py")
    common.set_metric_level("basic")
    spec = common.MetricSpec("m", "gauge", ())
    recorders: dict[str, object] = {}

    assert common.register_metrics((spec,), recorders, "group") is metrics
    assert common.register_metrics((spec,), recorders, "group") is metrics
    assert metrics.get_or_create_metric.call_count == 1

    replacement = Mock()
    current[0] = replacement
    assert common.register_metrics((spec,), recorders, "group") is replacement
    assert replacement.get_or_create_metric.call_count == 1
    assert metrics.get_or_create_metric.call_count == 1


def test_set_metric_level_rejects_unknown_value(monkeypatch):
    _install_provider_api(
        monkeypatch,
        MetricType=type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"}),
        get_metric_recorder=lambda: None,
    )
    common = _load_source("test_metric_level_reject", "handlers/common.py")

    with pytest.raises(ValueError):
        common.set_metric_level("nope")
    with pytest.raises(ValueError):
        common.set_metric_level(2)
    with pytest.raises(ValueError):
        common.set_metric_level("off")


def test_symbol_hook_handlers_honor_level_and_labels(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_schedule_execute_symbol_hooks", "schedule_execute")
    common = sys.modules[_COMMON_MODULE]
    common.set_metric_level("basic")

    assert handlers.sample_tokens_handler(lambda runner, grammar: "sampled", object(), None) == "sampled"
    metrics.record_metric.assert_not_called()

    lifecycle = _load_feature_handlers(monkeypatch, "test_rl_lifecycle_symbol_hooks", "rl_lifecycle")
    sys.modules[_COMMON_MODULE].set_metric_level("basic")
    assert lifecycle.sleep_handler(lambda worker, level: "slept", object(), 2) == "slept"
    assert metrics.record_metric.call_args.kwargs["labels"] == {"level": "2"}
    assert metrics.record_metric.call_args.args[0] == "lifecycle:sleep:duration_ms"


def test_kv_transfer_finished_handler_counts_finished_recving(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_transfer_finished_results", "kv_transfer")
    connector = type("MooncakeConnector", (), {})()
    results = type("TransferResults", (), {"finished_recving": {"a", "b", "c"}, "failed_recving": set()})()

    assert handlers.kv_transfer_finished_handler(lambda current: results, connector) is results
    metrics.record_metric.assert_called_once_with(
        "kv:xfer_finished_total",
        value=3.0,
        labels={"connector": "mooncake"},
    )

    metrics.reset_mock()
    empty = type("TransferResults", (), {"finished_recving": set(), "failed_recving": set()})()
    handlers.kv_transfer_finished_handler(lambda current: empty, connector)
    metrics.record_metric.assert_not_called()


def test_kv_transfer_outcome_handler_counts_each_request_once(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_transfer_outcome_once", "kv_transfer")
    scheduler = type("MooncakePullConnectorScheduler", (), {})()
    output = type("KVConnectorOutput", (), {"finished_recving": {"a", "b"}, "failed_recving": set()})()

    assert handlers.kv_transfer_outcome_handler(lambda current, out: "ok", scheduler, output) == "ok"
    metrics.record_metric.assert_called_once_with(
        "kv:xfer_finished_total",
        value=2.0,
        labels={"connector": "mooncake"},
    )


def test_kv_transfer_outcome_handler_separates_failed_receives(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_transfer_outcome_failed", "kv_transfer")
    scheduler = type("MooncakePushConnectorScheduler", (), {})()
    output = type(
        "KVConnectorOutput",
        (),
        {"finished_recving": {"a", "b"}, "failed_recving": {"b"}},
    )()

    handlers.kv_transfer_outcome_handler(lambda current, out: None, scheduler, output)
    recorded = {call.args[0]: call.kwargs["value"] for call in metrics.record_metric.call_args_list}
    assert recorded == {"kv:xfer_finished_total": 2.0, "kv:xfer_failed_total": 1.0}

    metrics.reset_mock()
    empty = type("KVConnectorOutput", (), {"finished_recving": set(), "failed_recving": set()})()
    handlers.kv_transfer_outcome_handler(lambda current, out: None, scheduler, empty)
    metrics.record_metric.assert_not_called()


def test_kv_transfer_invalid_blocks_handler_counts_blocks(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_transfer_invalid_blocks", "kv_transfer")
    connector = type("UCMConnectorV1", (), {})()

    assert handlers.kv_transfer_invalid_blocks_handler(lambda current: {7, 8}, connector) == {7, 8}
    metrics.record_metric.assert_called_once_with(
        "kv:invalid_blocks_total",
        value=2.0,
        labels={"connector": "ucm"},
    )

    metrics.reset_mock()
    handlers.kv_transfer_invalid_blocks_handler(lambda current: set(), connector)
    metrics.record_metric.assert_not_called()


def test_kv_transfer_remote_waiting_handler_reports_pending_before_drain(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_transfer_remote_waiting", "kv_transfer")
    scheduler = type("MooncakePullConnectorScheduler", (), {"_reqs_need_recv": {"a", "b"}})()

    def build_connector_meta(current):
        # build_connector_meta drains the pending collection before returning.
        current._reqs_need_recv.clear()
        return "meta"

    assert handlers.kv_transfer_remote_waiting_handler(build_connector_meta, scheduler) == "meta"
    metrics.record_metric.assert_called_once_with(
        "kv:remote_kv_waiting_requests",
        value=2.0,
        labels={"connector": "mooncake"},
    )

    metrics.reset_mock()
    scheduler._reqs_need_recv = set()
    handlers.kv_transfer_remote_waiting_handler(lambda current: "meta", scheduler)
    metrics.record_metric.assert_called_once_with(
        "kv:remote_kv_waiting_requests",
        value=0.0,
        labels={"connector": "mooncake"},
    )


def test_kv_transfer_remote_waiting_handler_keeps_inflight_across_steps(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_transfer_remote_waiting_inflight", "kv_transfer")
    scheduler = type(
        "MooncakePullConnectorScheduler",
        (),
        {
            "_reqs_need_recv": {"req"},
            "_reqs_recv_info": {"req": ("host", 1, "remote-req")},
        },
    )()

    def build_connector_meta(current):
        # Dispatch drains the pending queue while the READ is still in flight.
        current._reqs_need_recv.clear()
        return "meta"

    assert handlers.kv_transfer_remote_waiting_handler(build_connector_meta, scheduler) == "meta"
    metrics.record_metric.assert_called_once_with(
        "kv:remote_kv_waiting_requests",
        value=1.0,
        labels={"connector": "mooncake"},
    )

    # Next step: nothing is queued, but the transfer has not completed yet, so
    # the in-flight registration keeps the gauge above zero.
    metrics.reset_mock()
    handlers.kv_transfer_remote_waiting_handler(lambda current: "meta", scheduler)
    metrics.record_metric.assert_called_once_with(
        "kv:remote_kv_waiting_requests",
        value=1.0,
        labels={"connector": "mooncake"},
    )

    # Completion drops the in-flight registration and the gauge returns to zero.
    metrics.reset_mock()
    scheduler._reqs_recv_info.clear()
    handlers.kv_transfer_remote_waiting_handler(lambda current: "meta", scheduler)
    metrics.record_metric.assert_called_once_with(
        "kv:remote_kv_waiting_requests",
        value=0.0,
        labels={"connector": "mooncake"},
    )


def test_kv_transfer_remote_waiting_handler_falls_back_to_async_loading(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_transfer_remote_waiting_fallback", "kv_transfer")
    scheduler = type("BaseKVPoolScheduler", (), {"_async_loading_req_ids": {"req"}})()

    assert handlers.kv_transfer_remote_waiting_handler(lambda current: "meta", scheduler) == "meta"
    metrics.record_metric.assert_called_once_with(
        "kv:remote_kv_waiting_requests",
        value=1.0,
        labels={"connector": "ascend_store"},
    )


def test_kv_transfer_remote_waiting_handler_skips_missing_collections(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_transfer_remote_waiting_missing", "kv_transfer")
    scheduler = type("MooncakeConnectorScheduler", (), {})()

    assert handlers.kv_transfer_remote_waiting_handler(lambda current: "meta", scheduler) == "meta"
    metrics.record_metric.assert_not_called()


def test_custom_handlers_are_not_factory_created_from_yaml_metrics():
    """A custom handler entry must not declare a yaml ``metrics`` block.

    ``ms_service_metric`` treats ``handler`` + ``metrics`` as a factory
    contract: it calls ``handler(metrics_config, ...)`` and falls back to a
    pass-through hook on ``TypeError``, so the metric would silently
    disappear while "Hooked symbol" logs still claim success. Every
    ``vllm_ascend.*`` custom entry must declare only ``symbol`` and
    ``handler``; provider built-ins that follow the factory convention are
    the only entries allowed to keep a ``metrics`` block.

    An entry without a handler is the framework's default handler, which
    follows the factory convention as well, so it has to declare a
    ``metrics`` block. It must not declare a ``labels`` block: a label asks
    the default handler for the locals of the hooked function, and the
    framework captures those by injecting bytecode into the function. The
    injection inserts its exit hook before ``RETURN_VALUE``; Python 3.12 -
    the version of the deployment images - emits ``RETURN_CONST`` instead, so
    the exit hook is never inserted and the counter stays at zero. Use
    ``ms_service_metric.provider_handlers:phase_all_handler`` for an entry
    that needs a label.
    """
    provider_handler_prefix = "ms_service_metric.provider_handlers:"
    custom_handler_prefix = "vllm_ascend.observability.ms_metrics.handlers:"

    config_paths = sorted((_PACKAGE_ROOT / "config").glob("*.yaml"))
    config = _load_all_provider_configs(config_paths)
    assert config, "no provider yaml entries found"

    for item in config:
        handler = item.get("handler", "")
        if handler.startswith(custom_handler_prefix):
            assert "metrics" not in item, (
                f"custom handler entry declares a metrics block and would be "
                f"factory-created (then silently fall back to a pass-through "
                f"hook): {item}"
            )
        elif handler.startswith(provider_handler_prefix):
            # Provider built-ins follow the factory convention; nothing to
            # assert here beyond the prefix check already done above.
            pass
        else:
            assert item.get("metrics"), (
                f"entry without a handler uses the framework default handler, which needs a metrics block: {item}"
            )
            assert not any("labels" in metric for metric in item["metrics"]), (
                f"entry without a handler declares a label and would be recorded "
                f"through the locals-capturing path, which does not close the "
                f"sample on Python 3.12: {item}"
            )


# ---------------------------------------------------------------------------
# EPLB V2 load balance (AscendEplbState._sync_load_pass)
# ---------------------------------------------------------------------------


def _install_ep_group(monkeypatch, ep_group):
    package: Any = ModuleType("vllm")
    distributed: Any = ModuleType("vllm.distributed")
    parallel_state: Any = ModuleType("vllm.distributed.parallel_state")
    parallel_state.get_ep_group = lambda: type("Group", (), {"device_group": ep_group})()
    package.distributed = distributed
    distributed.parallel_state = parallel_state
    monkeypatch.setitem(sys.modules, "vllm", package)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", parallel_state)


def _expert_load_state(torch, *, load=None):
    """State shaped like ``AscendEplbState`` for the sync-load hook.

    The rank-local buffer defaults to zero while the stub ``_sync_load_pass``
    returns a distinct reduced result, so a handler that reads the buffer
    instead of the reduced tensors cannot pass.
    """
    if load is None:
        load = torch.zeros(2, 2)
    return type(
        "State",
        (),
        {
            "model_states": {
                "main": type(
                    "ModelState",
                    (),
                    {
                        "model_name": "main",
                        "expert_load_pass": load,
                    },
                )()
            }
        },
    )()


def _sync_load_pass(state, *args, **kwargs):
    """Mirror upstream: return the globally reduced load pass.

    The reduced tensors are distinct from the rank-local buffer. The busiest
    rank switches between layers (3 on layer 0, 4 on layer 1), so a handler
    that sums layers before taking the max also fails here.
    """
    import torch

    return [torch.tensor([[1.0, 3.0], [4.0, 2.0]])]


def test_eplb_sync_load_handler_records_reduced_load(monkeypatch):
    torch = pytest.importorskip("torch")
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"}),
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_eplb_expert_load", "eplb")
    ep_group = Mock()
    ep_group.rank.return_value = 0
    ep_group.size.return_value = 2
    _install_ep_group(monkeypatch, ep_group)

    loads = [torch.tensor([[1.0, 3.0], [4.0, 2.0]])]

    def stub(state, *args, **kwargs):
        return loads

    calls = []
    monkeypatch.setattr("torch.distributed.all_reduce", lambda *args, **kwargs: calls.append(args))

    result = handlers.eplb_sync_load_handler(stub, _expert_load_state(torch))

    # Core receives the reduced result untouched and no collective runs again.
    assert result is loads
    assert calls == []
    assert metrics.record_metric.call_count == 3
    recorded = {call.args[0]: call.kwargs for call in metrics.record_metric.call_args_list}
    # The reduced loads give per-layer rank means [2, 3] (avg 5) and per-layer
    # rank maxima [3, 4] (max 7); the busiest rank switches between layers.
    assert recorded["eplb:expert_load:avg_tokens"]["value"] == 5.0
    assert recorded["eplb:expert_load:max_tokens"]["value"] == 7.0
    assert recorded["eplb:expert_load:balancedness"]["value"] == pytest.approx(5.0 / 7.0)
    assert recorded["eplb:expert_load:avg_tokens"]["labels"] == {"rank": "0", "model": "main"}


def test_eplb_sync_load_handler_without_recorder_records_nothing(monkeypatch):
    torch = pytest.importorskip("torch")
    _install_provider_api(
        monkeypatch,
        MetricType=type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"}),
        get_metric_recorder=lambda: None,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_eplb_lb_no_recorder", "eplb")
    ep_group = Mock()
    ep_group.rank.return_value = 0
    ep_group.size.return_value = 2
    _install_ep_group(monkeypatch, ep_group)

    def forbidden(*args, **kwargs):
        raise AssertionError("per-rank statistics must not run without a recorder")

    monkeypatch.setattr(handlers, "_per_rank_tokens", forbidden)
    loads = [torch.tensor([[1.0, 3.0], [4.0, 2.0]])]

    def stub(state, *args, **kwargs):
        return loads

    result = handlers.eplb_sync_load_handler(stub, _expert_load_state(torch))

    assert result is loads


def test_eplb_sync_load_handler_records_only_on_rank_zero(monkeypatch):
    torch = pytest.importorskip("torch")
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"}),
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_eplb_lb_rank", "eplb")
    ep_group = Mock()
    ep_group.rank.return_value = 1
    ep_group.size.return_value = 2
    _install_ep_group(monkeypatch, ep_group)

    handlers.eplb_sync_load_handler(_sync_load_pass, _expert_load_state(torch))
    metrics.record_metric.assert_not_called()


def test_eplb_sync_load_handler_drops_zero_load_steps(monkeypatch, caplog):
    """Idle or dummy logging steps still reach the hook but record nothing.

    A zero reduce must be dropped silently: if it fell through to recording,
    the balancedness division would raise 0/0 and ``safe_recording`` would
    log a warning on every idle logging step.
    """
    torch = pytest.importorskip("torch")
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"}),
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_eplb_lb_zero", "eplb")
    ep_group = Mock()
    ep_group.rank.return_value = 0
    ep_group.size.return_value = 2
    _install_ep_group(monkeypatch, ep_group)

    def stub(state, *args, **kwargs):
        return [torch.zeros(2, 2)]

    with caplog.at_level(logging.WARNING):
        handlers.eplb_sync_load_handler(stub, _expert_load_state(torch))

    metrics.record_metric.assert_not_called()
    assert caplog.records == []


# ---------------------------------------------------------------------------
# EPLB V2 weight transfer (AscendHixlEplbCommunicator)
# ---------------------------------------------------------------------------


def test_eplb_transfer_handlers_record_per_layer_totals(monkeypatch):
    """One layer of HIXL reads: three descriptors, one peer, one request.

    Mirrors the receiver-initiated production path: the receiver stages reads
    through ``add_recv`` and HIXL serves local copies without the send
    handler. Expert 5 is read twice and still counts once, and all three
    descriptors share source rank 1, so they batch into a single transfer
    request while bytes accumulate per tensor (3 x 16).
    """
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"}),
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_eplb_transfer", "eplb")
    ep_group = Mock()
    ep_group.rank.return_value = 0
    ep_group.size.return_value = 2
    _install_ep_group(monkeypatch, ep_group)
    communicator = type("Communicator", (), {})()

    assert (
        handlers.eplb_transfer_context_handler(
            lambda *args, **kwargs: "context",
            communicator,
            None,
            3,
        )
        == "context"
    )
    tensors = [type("Tensor", (), {"nbytes": 16})()]
    for expert_id in (5, 6, 5):
        assert (
            handlers.eplb_transfer_recv_handler(
                lambda *args, **kwargs: "received",
                communicator,
                tensors,
                1,
                expert_id,
            )
            == "received"
        )
    assert handlers.eplb_transfer_execute_handler(lambda *args, **kwargs: "done", communicator) == "done"

    assert metrics.record_metric.call_count == 4
    recorded = {call.args[0]: call.kwargs for call in metrics.record_metric.call_args_list}
    assert recorded["eplb:transfer:send_experts"]["value"] == 0
    assert recorded["eplb:transfer:recv_experts"]["value"] == 2
    assert recorded["eplb:transfer:comm_requests"]["value"] == 1
    assert recorded["eplb:transfer:est_bytes"]["value"] == 48
    assert recorded["eplb:transfer:send_experts"]["labels"] == {"rank": "0", "phase": "all", "layer": "3"}
    assert recorded["eplb:transfer:recv_experts"]["labels"] == {"rank": "0", "phase": "all", "layer": "3"}


def test_eplb_transfer_execute_failure_clears_pending_accumulator(monkeypatch):
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"}),
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_eplb_transfer_fail", "eplb")
    ep_group = Mock()
    ep_group.rank.return_value = 0
    ep_group.size.return_value = 2
    _install_ep_group(monkeypatch, ep_group)
    communicator = type("Communicator", (), {})()

    handlers.eplb_transfer_context_handler(
        lambda *args, **kwargs: "context",
        communicator,
        None,
        3,
    )

    def failing_execute(*args, **kwargs):
        raise RuntimeError("execute failed")

    with pytest.raises(RuntimeError):
        handlers.eplb_transfer_execute_handler(failing_execute, communicator)

    # The accumulator is dropped, so nothing is recorded and a later execute
    # on the same communicator starts from a clean state.
    metrics.record_metric.assert_not_called()
    assert communicator not in handlers._pending


def test_runtime_guard_handler_counts_alerts_by_incident_type(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(
        monkeypatch,
        "test_vllm_ascend_metric_handlers_runtime_guard",
        "runtime_guard",
    )
    alert = type("Alert", (), {"incident_type": "token_repeat"})()

    result = handlers.runtime_guard_handle_alert_handler(
        lambda *_a, **_k: "armed",
        object(),
        alert,
    )

    assert result == "armed"
    metrics.get_or_create_metric.assert_called_once_with(
        metric_name="runtime_guard:anomaly:count",
        metric_type="counter",
        label_names=["incident_type"],
    )
    metrics.record_metric.assert_called_once_with(
        "runtime_guard:anomaly:count",
        value=1.0,
        labels={"incident_type": "token_repeat"},
    )


def test_runtime_guard_handler_skips_noop_early_return(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(
        monkeypatch,
        "test_vllm_ascend_metric_handlers_runtime_guard_noop",
        "runtime_guard",
    )
    alert = type("Alert", (), {"incident_type": "logits_finite"})()

    result = handlers.runtime_guard_handle_alert_handler(
        lambda *_a, **_k: None,
        object(),
        alert,
        write_report=False,
    )

    assert result is None
    metrics.record_metric.assert_not_called()


def test_runtime_guard_handler_preserves_result_when_recording_fails(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    metrics.get_or_create_metric.side_effect = RuntimeError("registry unavailable")
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(
        monkeypatch,
        "test_vllm_ascend_metric_handlers_runtime_guard_fail",
        "runtime_guard",
    )
    alert = type("Alert", (), {"incident_type": "rare_chars"})()

    assert (
        handlers.runtime_guard_handle_alert_handler(
            lambda *_a, **_k: "armed",
            object(),
            alert,
        )
        == "armed"
    )


def test_kv_pool_put_failure_handler_counts_failed_keys(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_pool_put_failure_keys", "kvpool")
    backend = type("MooncakeBackend", (), {})()

    result = handlers.kv_pool_put_failure_handler(
        lambda store, keys, mats: [True, False, False],
        backend,
        ["a", "b", "c"],
        [object()],
    )

    assert result == [True, False, False]
    metrics.record_metric.assert_called_once_with(
        "kvpool:put_failure_keys_total",
        value=2.0,
        labels={"backend": "mooncake"},
    )


def test_kv_pool_put_failure_handler_expands_batch_failure(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_pool_put_batch_failure", "kvpool")
    backend = type("MemcacheBackend", (), {})()

    handlers.kv_pool_put_failure_handler(lambda store, keys: False, backend, ["a", "b"])
    metrics.record_metric.assert_called_once_with(
        "kvpool:put_failure_keys_total",
        value=2.0,
        labels={"backend": "memcache"},
    )

    metrics.reset_mock()
    handlers.kv_pool_put_failure_handler(lambda store, keys: True, backend, ["a", "b"])
    metrics.record_metric.assert_not_called()


def test_kv_pool_put_failure_handler_labels_yuanrong_backend(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_pool_yuanrong_backend", "kvpool")
    backend = type("YuanrongBackend", (), {})()

    handlers.kv_pool_put_failure_handler(lambda store, keys: False, backend, ["a", "b"])
    metrics.record_metric.assert_called_once_with(
        "kvpool:put_failure_keys_total",
        value=2.0,
        labels={"backend": "yuanrong"},
    )


def test_kv_pool_load_error_handler_counts_blocks(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_pool_load_errors", "kvpool")
    worker = type("KVPoolWorker", (), {})()
    layerwise_worker = type("LayerwiseKVPoolWorker", (), {})()

    result = handlers.kv_pool_load_error_handler(lambda current_worker: {1, 2, 3}, worker)

    assert result == {1, 2, 3}
    metrics.record_metric.assert_called_once_with(
        "kvpool:load_error_blocks_total",
        value=3.0,
        labels={"mode": "standard"},
    )

    metrics.reset_mock()
    handlers.kv_pool_load_error_handler(lambda current_worker: {4}, layerwise_worker)
    metrics.record_metric.assert_called_once_with(
        "kvpool:load_error_blocks_total",
        value=1.0,
        labels={"mode": "layerwise"},
    )

    metrics.reset_mock()
    handlers.kv_pool_load_error_handler(lambda current_worker: set(), worker)
    metrics.record_metric.assert_not_called()


def test_kv_pool_layerwise_handlers_record_one_sample_per_load_path(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_pool_layerwise_modes", "kvpool")
    sys.modules[_COMMON_MODULE].set_metric_level("detail")
    thread = object()

    def original(obj, *args, **kwargs):
        return obj, args, kwargs

    assert handlers.kv_pool_layerwise_gva_load_handler(original, thread, "layer") == (thread, ("layer",), {})
    assert handlers.kv_pool_layerwise_key_load_handler(original, thread) == (thread, (), {})

    metrics.get_or_create_metric.assert_any_call(
        metric_name="kvpool:layerwise_load_get_duration_ms",
        metric_type="histogram",
        label_names=["mode"],
    )
    recorded = [call.kwargs["labels"] for call in metrics.record_metric.call_args_list]
    assert recorded == [{"mode": "gva"}, {"mode": "key"}]
    assert all(call.args[0] == "kvpool:layerwise_load_get_duration_ms" for call in metrics.record_metric.call_args_list)
    assert all(call.kwargs["value"] >= 0.0 for call in metrics.record_metric.call_args_list)


def test_kv_pool_layerwise_handlers_stay_dark_at_basic_level(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_kv_pool_layerwise_basic", "kvpool")
    sys.modules[_COMMON_MODULE].set_metric_level("basic")

    assert handlers.kv_pool_layerwise_gva_load_handler(lambda thread: "loaded", object()) == "loaded"
    assert handlers.kv_pool_layerwise_key_load_handler(lambda thread: "loaded", object()) == "loaded"

    metrics.get_or_create_metric.assert_not_called()
    metrics.record_metric.assert_not_called()


def test_async_seq_lens_update_handler_records_duration(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(monkeypatch, MetricType=metric_type, get_metric_recorder=lambda: metrics)
    async_scheduling = _load_feature_handlers(monkeypatch, "test_async_seq_lens_handler", "async_scheduling")
    calls = []

    def fake_update(runner, scheduler_output, num_seqs):
        calls.append((scheduler_output, num_seqs))
        return "ok"

    # basic: passthrough, the update runs but nothing is recorded.
    sys.modules[_COMMON_MODULE].set_metric_level("basic")
    assert async_scheduling.async_scheduling_seq_lens_update_handler(fake_update, Mock(), "sched", 2) == "ok"
    assert calls == [("sched", 2)]
    metrics.record_metric.assert_not_called()

    # detail: the update runs and a duration observation is recorded.
    sys.modules[_COMMON_MODULE].set_metric_level("detail")
    assert async_scheduling.async_scheduling_seq_lens_update_handler(fake_update, Mock(), "sched", 2) == "ok"
    assert calls == [("sched", 2), ("sched", 2)]
    assert metrics.record_metric.call_args.args[0] == "async_scheduling:seq_lens_update_ms"
    assert metrics.record_metric.call_args.kwargs["value"] >= 0
    assert metrics.record_metric.call_args.kwargs["labels"] == {}


def test_async_d2h_sync_handler_gates_by_level(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(monkeypatch, MetricType=metric_type, get_metric_recorder=lambda: metrics)
    async_scheduling = _load_feature_handlers(monkeypatch, "test_async_d2h_handler", "async_scheduling")
    calls = []

    def fake_sync(runner):
        calls.append("sync")
        return "ok"

    # basic (default): passthrough, the wait runs but nothing is recorded.
    assert async_scheduling.async_scheduling_d2h_sync_handler(fake_sync, Mock()) == "ok"
    assert calls == ["sync"]
    metrics.get_or_create_metric.assert_not_called()
    metrics.record_metric.assert_not_called()

    # detail: the wait runs and a duration observation is recorded.
    sys.modules[_COMMON_MODULE].set_metric_level("detail")
    assert async_scheduling.async_scheduling_d2h_sync_handler(fake_sync, Mock()) == "ok"
    assert calls == ["sync", "sync"]
    assert metrics.record_metric.call_args.args[0] == "async_scheduling:d2h_sync_ms"
    assert metrics.record_metric.call_args.kwargs["value"] >= 0
    assert metrics.record_metric.call_args.kwargs["labels"] == {}


def test_moe_comm_selection_handler_labels_comm_type(monkeypatch):
    metric_type = type("MetricType", (), {"GAUGE": "gauge", "HISTOGRAM": "histogram", "COUNTER": "counter"})
    metrics = Mock()
    _install_provider_api(
        monkeypatch,
        MetricType=metric_type,
        get_metric_recorder=lambda: metrics,
    )
    handlers = _load_feature_handlers(monkeypatch, "test_moe_comm_selection", "parallel")
    sys.modules[_COMMON_MODULE].set_metric_level("detail")
    allgather = type("MoECommType", (), {"name": "ALLGATHER"})()

    result = handlers.moe_comm_selection_handler(lambda *args, **kwargs: {"moe_comm_type": allgather})

    assert result == {"moe_comm_type": allgather}
    metrics.record_metric.assert_called_once_with(
        "parallel:moe_comm_selection_total",
        value=1.0,
        labels={"comm": "ALLGATHER"},
    )

    metrics.reset_mock()
    handlers.moe_comm_selection_handler(lambda *args, **kwargs: {"moe_comm_type": None})
    metrics.record_metric.assert_not_called()


def _scheduler_preempt_config() -> list[dict]:
    """The scheduler preemption entries, as configured."""
    config = yaml.safe_load((_PACKAGE_ROOT / "config" / "scheduler_metrics.yaml").read_text(encoding="utf-8"))
    return config


def test_scheduler_preempt_entries_declare_one_series_with_a_reason_per_outcome():
    """Every hooked outcome declares the same series with its own reason.

    The reason is a label of the entry, so the configuration states the
    mapping between the outcome and its label - and it is the only place the
    mapping exists, so the code and the configuration cannot drift apart.
    """
    config = _scheduler_preempt_config()

    assert len(config) == 3
    reasons = {}
    for item in config:
        assert len(item["metrics"]) == 1
        metric = item["metrics"][0]
        assert metric["name"] == "scheduler:ascend_preempt_outcome_total"
        assert metric["type"] == "counter"
        assert len(metric["labels"]) == 1
        label = metric["labels"][0]
        assert label["name"] == "reason"
        reasons[item["symbol"].split(":", 1)[1]] = label["expr"]

    assert reasons == {
        "RecomputeScheduler._finish_recomputed_request": "'recompute'",
        "RecomputeScheduler._abort_request_for_fine_grained_tp": "'aborted'",
        "DyntraLBPolicyMixin._lb_pause_request": "'lb_pause'",
    }


def test_scheduler_preempt_reasons_are_distinct():
    """The three outcomes cannot collapse into one label."""
    reasons = [item["metrics"][0]["labels"][0]["expr"] for item in _scheduler_preempt_config()]

    assert len(set(reasons)) == len(reasons)


def test_scheduler_preempt_entries_use_a_handler_that_keeps_the_wrap_path():
    """The entries must not fall back to the framework's default handler.

    The default handler asks for the locals of the hooked function as soon as
    the entry declares a label, and the framework captures the locals by
    injecting bytecode into the function. The injection inserts its exit hook
    before ``RETURN_VALUE``; Python 3.12 - the version of the deployment
    images - emits ``RETURN_CONST`` instead, so the exit hook is never
    inserted and the counter stays at zero without a word in the logs.

    ``phase_all_handler`` is a provider built-in that evaluates the label
    expression against the return value of the hooked function, so it stays on
    the plain wrap path and the label is recorded.
    """
    for item in _scheduler_preempt_config():
        assert item["handler"] == "ms_service_metric.provider_handlers:phase_all_handler", (
            f"the entry needs a handler that records the label on the wrap path: {item}"
        )


def test_scheduler_preempt_reason_labels_are_constant_expressions():
    """The reason must be a literal the framework can evaluate on its own.

    The label expression is evaluated by the framework without the locals of
    the hooked function, so it has to be a constant - anything else would
    raise inside the expression evaluator and the label would be dropped
    silently.
    """
    for item in _scheduler_preempt_config():
        for label in item["metrics"][0]["labels"]:
            assert ast.literal_eval(label["expr"]) in {
                "recompute",
                "aborted",
                "lb_pause",
            }, f"the reason must be a constant: {item}"


def test_scheduler_preempt_series_does_not_count_the_ordinary_preemption():
    """The ordinary preemption must not land in this series.

    The framework counts it on ``Scheduler._preempt_request``; a hook on the
    Ascend path that leads there would count the same event twice.
    """
    symbols = [item["symbol"] for item in _scheduler_preempt_config()]

    assert not any("._preempt_request" in symbol for symbol in symbols)
    assert not any("._preempt_or_recompute" in symbol for symbol in symbols)
