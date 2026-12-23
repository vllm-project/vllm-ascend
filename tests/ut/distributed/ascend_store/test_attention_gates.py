# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import KVCacheConfig

from tests.ut.attention.test_mla_layerwise_load_cpu import load as load_ast_function
from tests.ut.distributed.ascend_store.cache_config_helpers import make_resolved_cache_config
from tests.ut.distributed.kv_transfer.kv_connector_utils import create_vllm_config
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, SlidingWindowSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import ascend_store_connector as connector_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import attention_fence
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_worker as base_pool_worker_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker as pool_worker_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker


@pytest.fixture
def fake_npu(monkeypatch):
    events = []

    def make_event():
        event = Mock()
        events.append(event)
        return event

    monkeypatch.setattr(
        attention_fence.torch,
        "npu",
        SimpleNamespace(Event=make_event, current_stream=lambda: "compute"),
        raising=False,
    )
    return events


def test_load_gate_records_once(fake_npu):
    load_gate = attention_fence.reset_attention_load_gate()

    attention_fence.record_attention_load_kv()
    attention_fence.record_attention_load_kv()

    assert load_gate.wait(timeout=0)
    assert len(fake_npu) == 1
    fake_npu[0].record.assert_called_once_with("compute")


def test_attention_window_releases_load_on_exception(fake_npu):
    load_gate = attention_fence.reset_attention_load_gate()

    with pytest.raises(RuntimeError, match="attention failed"), attention_fence.attention_transfer_window():
        raise RuntimeError("attention failed")

    assert load_gate.wait(timeout=0)
    assert len(fake_npu) == 1


def test_cancel_releases_load(fake_npu):
    load_gate = attention_fence.reset_attention_load_gate()
    load_gate.cancel()

    assert load_gate.wait(timeout=0)
    assert len(fake_npu) == 1


def test_reset_keeps_previous_prefetch_gate(fake_npu):
    previous_gate = attention_fence.reset_attention_load_gate()
    current_gate = attention_fence.reset_attention_load_gate()

    previous_gate.record()

    assert previous_gate.wait(timeout=0)
    assert not current_gate.wait(timeout=0)


@pytest.mark.parametrize("route", ["unrelated", "direct", "multi_connector"])
def test_connector_wait_opens_only_ascend_store_prefetch_gate(route):
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/attention/utils.py"
    functions: list[ast.stmt] = [
        node
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_supports_attention_prefetch_gate", "wait_for_kv_layer_from_connector"}
    ]
    connector = SimpleNamespace(
        has_connector_metadata=lambda: True,
        wait_for_layer_load=Mock(),
        supports_attention_prefetch_gate=route == "direct",
        sub_connectors=(SimpleNamespace(supports_attention_prefetch_gate=True),) if route == "multi_connector" else (),
    )
    record_prefetch = Mock()
    scope = {
        "Any": object,
        "has_kv_transfer_group": lambda: True,
        "is_v1_kv_transfer_group": lambda: True,
        "get_kv_transfer_group": lambda: connector,
        "get_forward_context": lambda: SimpleNamespace(attn_metadata={}, no_compile_layers={}),
        "_kv_layer_transfer_connectors": lambda *_args: (connector,),
        "record_attention_load_kv": record_prefetch,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), scope)

    cast(Callable[[str], None], scope["wait_for_kv_layer_from_connector"])("model.layers.0.attn")

    connector.wait_for_layer_load.assert_called_once_with("model.layers.0.attn")
    assert record_prefetch.call_count == int(route != "unrelated")


@pytest.fixture(autouse=True)
def _isolated_global_gate(monkeypatch):
    monkeypatch.setattr(attention_fence, "_attention_load_gate", None)


@pytest.fixture
def real_worker_gates(monkeypatch):
    # Restore real gate functions patched by tests/ut/conftest.py::_mock_ascend_store_deps.
    monkeypatch.setattr(pool_worker_mod, "get_attention_load_gate", attention_fence.get_attention_load_gate)
    monkeypatch.setattr(pool_worker_mod, "reset_attention_load_gate", attention_fence.reset_attention_load_gate)


def _make_real_connector(
    *,
    use_layerwise: bool = True,
    shared_pool_enabled: bool = False,
    has_shared_kv: bool = False,
    backend: str = "memcache",
    hybrid_groups: bool = False,
) -> connector_mod.AscendStoreConnector:
    cfg = create_vllm_config(max_num_batched_tokens=32, block_size=16)
    cfg.model_config.enforce_eager = True
    cfg.model_config.hf_text_config.num_hidden_layers = 4
    cfg.model_config.model_arch_config.total_num_hidden_layers = 4
    cfg.model_config.model_arch_config.total_num_kv_heads = 1
    cfg.model_config.hf_text_config.kv_source_layer_ids = [0, 2] if has_shared_kv else [0, 1, 2, 3]
    extra: dict[str, Any] = {"backend": backend, "use_layerwise": use_layerwise}
    if shared_pool_enabled:
        extra.update({"store_tp_size": 1, "cache_prefix": "epoch-1"})
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector="AscendStoreConnector",
        kv_connector_module_path="vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
    )
    raw_cache = None
    if hybrid_groups:
        full = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
        swa = SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32, sliding_window=16)
        raw_cache = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["model.layers.0.attn", "model.layers.2.attn"], full),
                KVCacheGroupSpec(["model.layers.1.attn", "model.layers.3.attn"], swa),
            ],
        )
    cache_cfg = make_resolved_cache_config(cfg, raw_cache)
    hw_profile = SimpleNamespace(memcache_requires_standalone=False)
    with (
        patch.object(connector_mod, "get_current_hardware_profile", return_value=hw_profile),
        patch.object(connector_mod, "LookupKeyServer"),
        patch.object(base_pool_worker_mod.envs, "VLLM_KV_CACHE_LAYOUT", "HND"),
        patch.object(
            base_pool_worker_mod.BaseKVPoolWorker,
            "_init_backend",
            lambda self, *_: setattr(self, "m_store", SimpleNamespace(requires_exists_before_put=False)),
        ),
    ):
        return connector_mod.AscendStoreConnector(cfg, KVConnectorRole.WORKER, cache_cfg)


def _bind_recv_collector(worker: LayerwiseKVPoolWorker) -> list[Any]:
    submitted: list[Any] = []
    layer0_done = threading.Event()
    layer0_done.set()
    worker.layer_load_finished_events = [
        layer0_done if layer == 0 else threading.Event() for layer in range(worker.num_layers)
    ]
    worker.kv_recv_thread = SimpleNamespace(  # type: ignore[assignment]
        raise_if_failed=lambda: None,
        add_request=submitted.append,
        load_disabled=threading.Event(),
    )
    return submitted


def _load_entry_a_wait_hook(connector: Any, *, composite: bool) -> Callable[[str], None]:
    layer = SimpleNamespace(kv_transfer_cache_names=("cache",)) if composite else SimpleNamespace()
    scope: dict[str, Any] = {
        "has_kv_transfer_group": lambda: True,
        "is_v1_kv_transfer_group": lambda: True,
        "get_kv_transfer_group": lambda: connector,
        "get_forward_context": lambda: SimpleNamespace(
            attn_metadata={},
            no_compile_layers={"model.layers.0.attn": layer},
        ),
        "record_attention_load_kv": attention_fence.record_attention_load_kv,
    }
    for name in (
        "_kv_layer_transfer_connectors",
        "_supports_attention_prefetch_gate",
        "wait_for_kv_layer_from_connector",
    ):
        load_ast_function("vllm_ascend/attention/utils.py", name, scope)
    return cast(Callable[[str], None], scope["wait_for_kv_layer_from_connector"])


@pytest.mark.parametrize(
    ("use_layerwise", "shared_pool_enabled", "has_shared_kv", "expected_gate", "expected_worker_cls"),
    [
        (True, False, False, True, LayerwiseKVPoolWorker),
        (True, True, False, False, KVPoolWorker),
        (True, False, True, False, LayerwiseKVPoolWorker),
        (True, True, True, False, KVPoolWorker),
        (False, False, False, False, KVPoolWorker),
    ],
)
def test_connector_prefetch_gate_flag_and_worker_routing(
    single_rank_pool_worker,
    use_layerwise: bool,
    shared_pool_enabled: bool,
    has_shared_kv: bool,
    expected_gate: bool,
    expected_worker_cls: type,
):
    connector = _make_real_connector(
        use_layerwise=use_layerwise,
        shared_pool_enabled=shared_pool_enabled,
        has_shared_kv=has_shared_kv,
    )
    assert connector.supports_attention_prefetch_gate is expected_gate
    assert type(connector.connector_worker) is expected_worker_cls


@pytest.mark.parametrize(("has_shared_kv", "expected_gate"), [(False, True), (True, False)])
def test_layerwise_worker_init_and_task_attachment_agree_with_connector(
    single_rank_pool_worker,
    real_worker_gates,
    has_shared_kv: bool,
    expected_gate: bool,
):
    connector = _make_real_connector(use_layerwise=True, shared_pool_enabled=False, has_shared_kv=has_shared_kv)
    worker = cast(LayerwiseKVPoolWorker, connector.connector_worker)
    submitted = _bind_recv_collector(worker)
    worker.current_layer = 0
    worker.layer_load_tasks = (
        [[object()], [], [object()], []] if has_shared_kv else [[object()], [object()], [object()], []]
    )

    assert worker.supports_attention_prefetch_gate is expected_gate
    assert worker.supports_attention_prefetch_gate is connector.supports_attention_prefetch_gate
    assert worker._enable_early_tail_save is expected_gate

    worker._submit_ready_layer_loads()
    future_tasks = [task for task in submitted if task.layer_id > 0]
    assert future_tasks
    assert any(task.load_gate is not None for task in future_tasks) is connector.supports_attention_prefetch_gate


@pytest.mark.parametrize("has_shared_kv", [False, True])
@pytest.mark.parametrize("via_multi_connector", [False, True])
def test_entry_a_layer_load_releases_attached_gate_without_attention_window(
    fake_npu,
    single_rank_pool_worker,
    real_worker_gates,
    monkeypatch,
    has_shared_kv: bool,
    via_multi_connector: bool,
):
    connector = _make_real_connector(use_layerwise=True, shared_pool_enabled=False, has_shared_kv=has_shared_kv)
    worker = cast(LayerwiseKVPoolWorker, connector.connector_worker)
    submitted = _bind_recv_collector(worker)
    worker.current_layer = 0
    worker.layer_load_tasks = (
        [[object()], [], [object()], []] if has_shared_kv else [[object()], [object()], [object()], []]
    )
    monkeypatch.setattr(connector, "has_connector_metadata", lambda: True)

    target: Any = connector
    if via_multi_connector:
        pd_child = SimpleNamespace(
            supports_composite_kv_loads=False,
            supports_attention_prefetch_gate=False,
            has_connector_metadata=lambda: False,
            wait_for_layer_load=Mock(),
        )
        target = SimpleNamespace(
            supports_composite_kv_loads=False,
            supports_attention_prefetch_gate=False,
            sub_connectors=(pd_child, connector),
            has_connector_metadata=lambda: True,
            wait_for_layer_load=lambda layer_name: [
                child.wait_for_layer_load(layer_name) for child in (pd_child, connector)
            ],
        )

    _load_entry_a_wait_hook(target, composite=has_shared_kv)("model.layers.0.attn")

    future_tasks = [task for task in submitted if task.layer_id > 0]
    assert future_tasks
    if has_shared_kv:
        assert all(task.load_gate is None for task in future_tasks)
        assert len(fake_npu) == 0
    else:
        assert all(task.load_gate is not None and task.load_gate.wait(timeout=0) for task in future_tasks)
        assert len(fake_npu) == 1


@pytest.mark.parametrize("has_shared_kv", [False, True])
def test_prepare_layerwise_step_creates_gate_only_when_enabled(
    fake_npu,
    single_rank_pool_worker,
    real_worker_gates,
    monkeypatch,
    has_shared_kv: bool,
):
    connector = _make_real_connector(use_layerwise=True, shared_pool_enabled=False, has_shared_kv=has_shared_kv)
    worker = cast(LayerwiseKVPoolWorker, connector.connector_worker)
    _bind_recv_collector(worker)
    monkeypatch.setattr(worker, "wait_for_previous_save", Mock())
    monkeypatch.setattr(worker, "process_layer_data", Mock())

    worker.prepare_layerwise_step(AscendConnectorMetadata(set()))
    with attention_fence.attention_transfer_window():
        pass

    assert len(fake_npu) == int(not has_shared_kv)


def test_wait_for_layer_load_hybrid_error_handles_none_gate(single_rank_pool_worker, real_worker_gates, monkeypatch):
    connector = _make_real_connector(
        use_layerwise=True,
        shared_pool_enabled=False,
        has_shared_kv=True,
        backend="mooncake",
        hybrid_groups=True,
    )
    worker = cast(LayerwiseKVPoolWorker, connector.connector_worker)
    _bind_recv_collector(worker)
    assert worker.block_key_hybrid is True
    assert worker.supports_attention_prefetch_gate is False

    drain_mock = Mock()
    finish_mock = Mock()
    monkeypatch.setattr(worker, "_drain_attention_transfers", drain_mock)
    monkeypatch.setattr(worker._data_plane, "finish_sessions", finish_mock)
    assert worker.kv_recv_thread is not None
    monkeypatch.setattr(worker.kv_recv_thread, "raise_if_failed", Mock(side_effect=RuntimeError("recv failed")))

    with pytest.raises(RuntimeError, match="recv failed"):
        worker.wait_for_layer_load()
    assert worker._layer_load_aborted.is_set()
    drain_mock.assert_called_once_with(full=True)
    finish_mock.assert_called_once()
