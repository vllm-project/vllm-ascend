# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import ascend_store_connector as connector_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import attention_fence
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker as pool_worker_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata


@pytest.fixture(autouse=True)
def _isolated_global_gate():
    attention_fence.clear_attention_load_gate()
    yield
    attention_fence.clear_attention_load_gate()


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


@pytest.fixture
def real_worker_gates(monkeypatch):
    # Undo tests/ut/conftest.py::_mock_ascend_store_deps so tests exercise real gate wiring.
    for name in ("get_attention_load_gate", "reset_attention_load_gate", "clear_attention_load_gate"):
        monkeypatch.setattr(pool_worker_mod, name, getattr(attention_fence, name))


def _load_wait_hook(
    connector: Any,
    *,
    composite: bool = False,
    record_fn: Callable[[], None] = attention_fence.record_attention_load_kv,
) -> Callable[[str], None]:
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/attention/utils.py"
    names = {"_kv_layer_transfer_connectors", "_supports_attention_prefetch_gate", "wait_for_kv_layer_from_connector"}
    functions: list[ast.stmt] = [
        node
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    layer = SimpleNamespace(kv_transfer_cache_names=("cache",)) if composite else SimpleNamespace()
    scope = {
        "Any": object,
        "Iterator": Iterator,
        "has_kv_transfer_group": lambda: True,
        "is_v1_kv_transfer_group": lambda: True,
        "get_kv_transfer_group": lambda: connector,
        "get_forward_context": lambda: SimpleNamespace(
            attn_metadata={},
            no_compile_layers={"model.layers.0.attn": layer},
        ),
        "record_attention_load_kv": record_fn,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), scope)
    return cast(Callable[[str], None], scope["wait_for_kv_layer_from_connector"])


def _make_layerwise_config(*, use_layerwise: bool, shared_pool_enabled: bool, has_shared_kv: bool):
    extra: dict[str, object] = {"backend": "memcache", "use_layerwise": use_layerwise}
    if shared_pool_enabled:
        extra.update({"store_tp_size": 1, "cache_prefix": "epoch-1"})
    spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
    cache_cfg = SimpleNamespace(
        kv_cache_groups=[KVCacheGroupSpec([f"model.layers.{layer}.attn" for layer in range(4)], spec)],
        hash_block_size=16,
        cache_hit_alignment_tokens=16,
    )
    cfg = MagicMock()
    cfg.kv_transfer_config.kv_role = "kv_both"
    cfg.kv_transfer_config.kv_connector = "AscendStoreConnector"
    cfg.kv_transfer_config.kv_connector_extra_config = extra
    cfg.cache_config.block_size = 16
    cfg.num_hash_lookahead_tokens = 0
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = False
    cfg.model_config.enforce_eager = True
    cfg.model_config.use_mla = False
    cfg.model_config.hf_text_config = SimpleNamespace(
        num_hidden_layers=4,
        kv_source_layer_ids=[0, 2] if has_shared_kv else [0, 1, 2, 3],
    )
    cfg.parallel_config.rank = 0
    cfg.parallel_config.tensor_parallel_size = 1
    cfg.parallel_config.pipeline_parallel_size = 1
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.kv_events_config = None
    cfg.speculative_config = None
    cfg.compilation_config.static_forward_context = {}
    return cfg, cache_cfg


def _make_connector(cfg, cache_cfg):
    # Patch hardware profile so memcache_requires_standalone=True (A3) never fails worker init in CPU UT.
    hw_profile = SimpleNamespace(memcache_requires_standalone=False)
    with (
        patch.object(connector_mod, "get_current_hardware_profile", return_value=hw_profile),
        patch.object(connector_mod, "create_kv_pool_worker"),
        patch.object(connector_mod, "LookupKeyServer"),
    ):
        return connector_mod.AscendStoreConnector(cfg, KVConnectorRole.WORKER, cache_cfg)


def _make_initialized_worker(cfg, cache_cfg, *, use_layerwise: bool, submitted: list[Any]):
    extra = cfg.kv_transfer_config.kv_connector_extra_config
    worker = pool_worker_mod.LayerwiseKVPoolWorker.__new__(pool_worker_mod.LayerwiseKVPoolWorker)
    worker.vllm_config = cfg
    worker.kv_cache_config = cache_cfg
    worker.dcp_size = 1
    worker.pcp_size = 1
    worker.tp_size = 1
    worker.pp_size = 1
    worker.use_kvpp = False
    worker.compress_ratios = None
    worker.hf_config = cfg.model_config.hf_text_config
    worker.model_name = "test-model"
    worker.shared_pool = object() if "store_tp_size" in extra else None
    worker._init_kv_transfer_config(cfg, extra, use_layerwise, cache_cfg)

    layer0_done = threading.Event()
    layer0_done.set()
    worker.current_layer = 0
    worker.num_layers = 4
    worker.next_layer_to_submit = 0
    worker.num_prefetch_layers = 2
    worker.prefetch_layer_map = {}
    worker.layer_load_tasks = (
        [[object()], [], [object()], []] if worker.has_shared_kv else [[object()], [object()], [object()], []]
    )
    worker.layer_save_tasks = [[] for _ in range(4)]
    worker._recurrent_layers = set()
    worker.layerwise_offload = False
    worker._layer_load_aborted = threading.Event()
    worker.external_slot_release_waiter = None
    worker.layer_load_finished_events = [layer0_done, threading.Event(), threading.Event(), threading.Event()]
    worker.kv_recv_thread = SimpleNamespace(
        raise_if_failed=lambda: None,
        add_request=submitted.append,
        load_disabled=threading.Event(),
    )
    return worker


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
    connector = SimpleNamespace(
        has_connector_metadata=lambda: True,
        wait_for_layer_load=Mock(),
        supports_attention_prefetch_gate=route == "direct",
        sub_connectors=(SimpleNamespace(supports_attention_prefetch_gate=True),) if route == "multi_connector" else (),
    )
    record_prefetch = Mock()
    wait_hook = _load_wait_hook(connector, record_fn=record_prefetch)

    wait_hook("model.layers.0.attn")

    connector.wait_for_layer_load.assert_called_once_with("model.layers.0.attn")
    assert record_prefetch.call_count == int(route != "unrelated")


@pytest.mark.parametrize(
    ("use_layerwise", "shared_pool_enabled", "has_shared_kv", "expected"),
    [
        (True, False, False, True),
        (True, True, False, False),
        (True, False, True, False),
        (True, True, True, False),
        (False, False, False, False),
    ],
)
def test_connector_and_worker_share_prefetch_gate_predicate(
    real_worker_gates,
    monkeypatch,
    use_layerwise: bool,
    shared_pool_enabled: bool,
    has_shared_kv: bool,
    expected: bool,
):
    cfg, cache_cfg = _make_layerwise_config(
        use_layerwise=use_layerwise,
        shared_pool_enabled=shared_pool_enabled,
        has_shared_kv=has_shared_kv,
    )
    connector = _make_connector(cfg, cache_cfg)
    assert connector.supports_attention_prefetch_gate is expected

    mock_kv_worker = Mock()
    mock_layerwise_worker = Mock()
    monkeypatch.setattr(connector_mod, "KVPoolWorker", mock_kv_worker)
    monkeypatch.setattr(connector_mod, "LayerwiseKVPoolWorker", mock_layerwise_worker)
    connector_mod.create_kv_pool_worker(cfg, connector.use_layerwise, cache_cfg)
    if shared_pool_enabled or not use_layerwise:
        mock_kv_worker.assert_called_once()
        mock_layerwise_worker.assert_not_called()
    else:
        mock_layerwise_worker.assert_called_once()

    submitted: list[Any] = []
    worker = _make_initialized_worker(cfg, cache_cfg, use_layerwise=connector.use_layerwise, submitted=submitted)
    assert worker.has_shared_kv is has_shared_kv
    assert worker.supports_attention_prefetch_gate is expected
    assert worker._enable_early_tail_save is expected
    if shared_pool_enabled:
        worker.shared_pool = None
        assert worker.supports_attention_prefetch_gate is False

    worker._submit_ready_layer_loads()
    future_tasks = [task for task in submitted if task.layer_id > 0]
    assert future_tasks
    assert any(task.load_gate is not None for task in future_tasks) is expected


@pytest.mark.parametrize("has_shared_kv", [False, True])
@pytest.mark.parametrize("via_multi_connector", [False, True])
def test_entry_a_layer_load_releases_attached_gate_without_attention_window(
    fake_npu,
    real_worker_gates,
    monkeypatch,
    has_shared_kv: bool,
    via_multi_connector: bool,
):
    cfg, cache_cfg = _make_layerwise_config(
        use_layerwise=True,
        shared_pool_enabled=False,
        has_shared_kv=has_shared_kv,
    )
    connector = _make_connector(cfg, cache_cfg)
    submitted: list[Any] = []
    connector.connector_worker = _make_initialized_worker(cfg, cache_cfg, use_layerwise=True, submitted=submitted)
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

    _load_wait_hook(target, composite=has_shared_kv)("model.layers.0.attn")

    future_tasks = [task for task in submitted if task.layer_id > 0]
    assert future_tasks
    if has_shared_kv:
        assert all(task.load_gate is None for task in future_tasks)
        assert len(fake_npu) == 0
    else:
        assert all(task.load_gate is not None and task.load_gate.wait(timeout=0) for task in future_tasks)
        assert len(fake_npu) == 1


@pytest.mark.parametrize("has_shared_kv", [False, True])
def test_prepare_layerwise_step_resets_or_clears_global_gate(fake_npu, real_worker_gates, monkeypatch, has_shared_kv):
    cfg, cache_cfg = _make_layerwise_config(
        use_layerwise=True,
        shared_pool_enabled=False,
        has_shared_kv=has_shared_kv,
    )
    worker = _make_initialized_worker(cfg, cache_cfg, use_layerwise=True, submitted=[])
    monkeypatch.setattr(worker, "wait_for_previous_save", Mock())
    monkeypatch.setattr(worker, "process_layer_data", Mock())

    stale_gate = attention_fence.reset_attention_load_gate()
    stale_cb = Mock()
    stale_gate.on_attention_enter = stale_cb

    worker.prepare_layerwise_step(AscendConnectorMetadata(set()))
    with attention_fence.attention_transfer_window():
        pass

    stale_cb.assert_not_called()
    assert not stale_gate.wait(timeout=0)
    assert len(fake_npu) == int(not has_shared_kv)


def test_wait_for_layer_load_guards_none_gate_on_tail_save_and_hybrid_error(fake_npu, real_worker_gates):
    cfg, cache_cfg = _make_layerwise_config(
        use_layerwise=True,
        shared_pool_enabled=False,
        has_shared_kv=True,
    )
    worker = _make_initialized_worker(cfg, cache_cfg, use_layerwise=True, submitted=[])
    assert worker.supports_attention_prefetch_gate is False

    # Tail-save branch skips callback attachment cleanly when load_gate is None.
    worker._enable_early_tail_save = True
    worker.can_put = True
    worker.current_layer = 3
    worker.next_layer_to_submit = 4
    worker.layer_save_tasks[3] = [object()]
    worker.layer_load_finished_events[3].set()
    worker.wait_for_layer_load()
    assert len(fake_npu) == 0

    # Block-key hybrid exception path must not fail with AttributeError on load_gate.cancel().
    worker.current_layer = 0
    worker.use_block_key_layerwise = True
    worker.block_key_hybrid = True
    worker._drain_attention_transfers = Mock()
    worker._data_plane = SimpleNamespace(finish_sessions=Mock())
    worker.kv_recv_thread.raise_if_failed = Mock(side_effect=RuntimeError("recv failed"))
    with pytest.raises(RuntimeError, match="recv failed"):
        worker.wait_for_layer_load()
    assert worker._layer_load_aborted.is_set()
    worker._drain_attention_transfers.assert_called_once_with(full=True)
    worker._data_plane.finish_sessions.assert_called_once()
