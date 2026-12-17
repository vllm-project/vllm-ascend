# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for V2 dispatch and composite push allocations."""

import ast
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

from vllm_ascend.ascend_config import SparseKVOffloadConfig
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p import hisparse_pd
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.config import validate_mooncake_sfa_config
from vllm_ascend.utils import vllm_version_is

ROOT = Path(__file__).resolve().parents[5]
PREFIX = "vllm_ascend/distributed/kv_transfer/"


def execute(relative, scope, *, owner=None, method=None):
    nodes = ast.parse((ROOT / (PREFIX + relative)).read_text(encoding="utf-8")).body
    if owner:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner).body
    if method:
        nodes = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == method]
    else:
        nodes = [n for n in nodes if isinstance(n, (ast.ClassDef, ast.Assign))]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), relative, "exec"), scope
    )
    return scope


def facade():
    return execute(
        "kv_p2p/mooncake/connector.py",
        {
            "KVConnectorBase_V1": type("Base", (), {}),
            "SupportsHMA": type("HMA", (), {}),
        },
    )


def registration():
    registry: dict[str, tuple[str, str]] = {}
    factory = SimpleNamespace(
        _registry=registry,
        register_connector=lambda name, module, cls: registry.__setitem__(name, (module, cls)),
    )
    offloading = ModuleType("vllm.v1.kv_offload.factory")
    offloading.OffloadingSpecFactory = SimpleNamespace(_registry={}, register_spec=Mock())  # type: ignore[attr-defined]
    scope: dict[str, Any] = {"KVConnectorFactory": factory, "logger": Mock()}
    execute("__init__.py", scope, method="_register_with_class_name_alias")
    execute("__init__.py", scope, method="register_connector")
    with patch.dict(sys.modules, {offloading.__name__: offloading}):
        scope["register_connector"]()
    return registry


@pytest.mark.parametrize(
    "connector_name,extra,expected",
    [
        ("MooncakeConnectorV2", {}, "MooncakePullConnector"),
        ("MooncakeConnectorV2", {"transfer_backend": "ascend"}, "MooncakePullConnector"),
        ("MooncakeConnectorV2", {"transfer_backend": "unknown"}, "MooncakePullConnector"),
        ("MooncakeConnectorV2", {"transfer_backend": "memfabric"}, "MooncakePullConnector"),
        ("MooncakeConnectorV2", {"use_layerwise": True}, "MooncakePushConnector"),
        ("MooncakeConnectorV2", {"use_layerwise": True, "transfer_backend": "memfabric"}, "MooncakePushConnector"),
        ("MooncakePullConnector", {}, "MooncakePullConnector"),
        ("MooncakePullConnector", {"transfer_backend": "unknown"}, "MooncakePullConnector"),
        ("MooncakePullConnector", {"use_layerwise": True}, "MooncakePullConnector"),
        ("MooncakePullConnector", {"transfer_backend": "memfabric"}, "MooncakePullConnector"),
    ],
)
def test_registered_v2_selects_requested_protocol(connector_name, extra, expected):
    classes = facade()
    registry = registration()
    module, name = registry[connector_name]
    assert module == "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector"
    assert name == "MooncakeSFACompatibleConnector"
    classes["SparseKVOffloadConfig"] = SparseKVOffloadConfig
    classes["validate_mooncake_sfa_config"] = validate_mooncake_sfa_config
    execute("kv_p2p/mooncake_sfa/connector.py", classes)
    assert "HiSparseMooncakePullConnector" not in registry
    assert "_HiSparseMooncakePullConnector" not in registry
    config = SimpleNamespace(
        additional_config={},
        kv_transfer_config=SimpleNamespace(kv_connector=connector_name, kv_connector_extra_config=extra),
    )
    role, cache = object(), object()
    expected_cls = classes[expected]
    with patch.object(expected_cls, "__init__", return_value=None) as init:
        result = classes[name](config, role, cache)
    assert type(result) is expected_cls
    init.assert_called_once_with(config, role, cache)
    assert classes["MooncakeConnector"] is classes["MooncakePullConnector"]


def test_v2_hisparse_selection_uses_explicit_flag():
    classes = facade()
    transfer = SimpleNamespace(kv_connector_extra_config={})
    assert (
        classes["MooncakeConnectorV2"]._get_connector_cls(transfer, use_hisparse=True)
        is hisparse_pd._HiSparseMooncakePullConnector
    )


@pytest.mark.parametrize("backend", ["mooncake", "memfabric"])
def test_v2_hisparse_selects_layerwise_push_for_both_transports(backend):
    classes = facade()
    transfer = SimpleNamespace(kv_connector_extra_config={"use_layerwise": True, "transfer_backend": backend})
    assert (
        classes["MooncakeConnectorV2"]._get_connector_cls(transfer, use_hisparse=True)
        is classes["MooncakePushConnector"]
    )


@pytest.mark.parametrize(("chosen", "range_load"), [(-1, False), (0, False), (1, False), (0, True)])
@pytest.mark.parametrize("num_external_tokens", [0, 16])
def test_push_retains_source_blocks_and_prefix_origin(chosen, range_load, num_external_tokens):
    if range_load and vllm_version_is("0.35.0"):
        pytest.skip("Range loading was introduced by vLLM #54240")
    classes = facade()
    push = object.__new__(classes["MooncakePushConnector"])
    scheduler = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_producer=True), _reqs_need_send_layerwise={})
    scope = execute(
        "kv_p2p/mooncake/push_scheduler.py",
        {},
        owner="MooncakePushConnectorScheduler",
        method="update_state_after_alloc",
    )
    scheduler.update_state_after_alloc = MethodType(scope["update_state_after_alloc"], scheduler)
    push.connector_scheduler = scheduler
    request = SimpleNamespace(
        request_id="p",
        num_prompt_tokens=64,
        kv_transfer_params=dict(
            do_remote_decode=True,
            remote_request_id="d",
            remote_num_external_tokens=64,
            remote_num_computed_tokens=0,
            remote_engine_id="d-engine",
            remote_host="127.0.0.1",
            remote_port=9000,
            remote_block_ids=([20, 21], [22, 23]),
            remote_worker_addresses=(),
        ),
    )
    block_ids = ([2, 3], [8, 9])
    empty = SimpleNamespace(get_block_ids=lambda: ([], []))
    blocks = SimpleNamespace(get_block_ids=lambda: block_ids, new_empty=lambda: empty)
    store = Mock(requires_full_blocks_on_update_after_alloc=False)
    multi = AscendMultiConnector.__new__(AscendMultiConnector)
    multi._connectors = [store, push]
    multi._range_load = range_load
    multi._requests_to_connector = {}
    if range_load:
        multi._load_plans = {}
        if num_external_tokens:
            store.get_loaded_kv_cache_group_ids_for_prefix.return_value = (0,)
            multi._load_plans["p"] = multi._single_load_plan(request, chosen, 16, 32, (False, False))
    else:
        multi._requests_to_connector["p"] = chosen
    scheduler.update_state_after_alloc = Mock(wraps=scheduler.update_state_after_alloc)
    multi.update_state_after_alloc(request, blocks, num_external_tokens)
    store.update_state_after_alloc.assert_called_once_with(request, blocks, num_external_tokens if chosen == 0 else 0)
    scheduler.update_state_after_alloc.assert_called_once_with(request, blocks, num_external_tokens)
    assert scheduler._reqs_need_send_layerwise["p"][1] == block_ids
    metadata = execute(
        "kv_p2p/mooncake/metadata.py",
        {
            "__name__": __name__,
            "dataclass": dataclass,
            "cached_property": cached_property,
            "KVConnectorHandshakeMetadata": type("Handshake", (), {}),
            "KVConnectorMetadata": type("Metadata", (), {}),
        },
    )
    scope = execute(
        "kv_p2p/mooncake/push_scheduler.py",
        {
            "MooncakeConnectorMetadata": metadata["MooncakeConnectorMetadata"],
            "vllm_version_is": vllm_version_is,
        },
        owner="MooncakePushConnectorScheduler",
        method="build_connector_meta",
    )
    scheduler._reqs_need_send = {}
    scheduler._reqs_sent_to_worker = set()
    scheduler._reqs_pending_send = {}
    scheduler._reqs_aborted = {}
    scheduler._get_transfer_block_ids = lambda ids, _: ids
    cached = SimpleNamespace(req_ids=[], num_computed_tokens=[], new_block_ids=[], resumed_req_ids=set())
    output = SimpleNamespace(
        scheduled_cached_reqs=cached,
        scheduled_new_reqs=[SimpleNamespace(req_id="p", num_computed_tokens=32)],
        num_scheduled_tokens={"p": 16},
    )
    meta = scope["build_connector_meta"](scheduler, output).push_send_requests["p"]
    assert meta.num_external_tokens == num_external_tokens
    assert meta.remote_num_external_tokens == 64
    # A later chunk appends allocations without losing the prefix's origin.
    output.scheduled_new_reqs = []
    cached.req_ids, cached.num_computed_tokens, cached.new_block_ids = ["p"], [48], [([4], [10])]
    meta = scope["build_connector_meta"](scheduler, output).push_send_requests["p"]
    assert meta.local_block_ids == ((2, 3, 4), (8, 9, 10))
    assert meta.num_external_tokens == num_external_tokens


@pytest.mark.parametrize("use_hisparse", [False, True])
def test_mooncake_pull_is_rejected_only_for_hisparse(use_hisparse):
    classes = facade()
    transfer = SimpleNamespace(kv_connector_extra_config={"transfer_backend": "mooncake"})
    select = classes["MooncakeConnectorV2"]._get_connector_cls
    if use_hisparse:
        with pytest.raises(ValueError, match="use_layerwise=True"):
            select(transfer, use_hisparse=True)
    else:
        assert select(transfer) is classes["MooncakePullConnector"]


@pytest.mark.parametrize("backend", ["memfabric", "mooncake"])
def test_hisparse_explicit_pull_only_rejects_mooncake(backend):
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector

    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeConnectorV2
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector import MooncakeSFACompatibleConnector

    transfer = SimpleNamespace(has_connector=lambda name: name in {"HiSparseConnector", "MooncakePullConnector"})
    config = SimpleNamespace(kv_transfer_config=transfer)
    child = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakePullConnector", kv_connector_extra_config={"transfer_backend": backend}
        )
    )
    selected = [(MooncakeConnectorV2, child)]
    with (
        patch.object(MultiConnector, "_get_connector_classes_and_configs", return_value=selected),
        patch.object(MooncakeSFACompatibleConnector, "_uses_sparse_offload", return_value=False),
    ):
        if backend == "mooncake":
            with pytest.raises(ValueError, match="Pull is not supported"):
                AscendMultiConnector._get_connector_classes_and_configs(config)
        else:
            assert AscendMultiConnector._get_connector_classes_and_configs(config) == selected
