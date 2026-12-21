# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU unit tests for V2 target and speculator FULL_DECODE_ONLY ACLGraph recapture."""

from __future__ import annotations

import gc
import json
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.worker.v2 import aclgraph_recapture as recapture_mod
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import AutoRegressiveAclGraphManager
from vllm_ascend.worker.worker import NPUWorker


class _FakeGraph:
    """Lightweight weakref-able stand-in for torch.npu.NPUGraph."""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


def _make_updatable_graph() -> MagicMock:
    """Create a CPU-safe UpdatableGraph mock with real metadata containers."""
    graph = MagicMock(spec=UpdatableGraph)
    graph.tasks = [MagicMock(name="task")]
    graph.provider_sizes = {MagicMock(name="provider"): 1}
    graph.capture_resources = {"ws": object()}
    return graph


class _FakeWorkspaceManager:
    """Stand-in matching vllm.v1.worker.workspace.WorkspaceManager lock/unlock."""

    def __init__(self, *, locked: bool = True) -> None:
        self._locked = locked
        self.unlock_calls = 0
        self.lock_calls = 0

    def unlock(self) -> None:
        self._locked = False
        self.unlock_calls += 1

    def lock(self) -> None:
        self._locked = True
        self.lock_calls += 1


def _make_desc(num_tokens: int, cg_mode: CUDAGraphMode = CUDAGraphMode.FULL) -> BatchExecutionDescriptor:
    return BatchExecutionDescriptor(cg_mode=cg_mode, num_tokens=num_tokens, num_reqs=num_tokens)


class _BaseDummyManager(CudaGraphManager):
    """Minimal CudaGraphManager subclass avoiding GPU/NPU initialization."""

    def __init__(
        self,
        *,
        mode: CUDAGraphMode = CUDAGraphMode.FULL_DECODE_ONLY,
        descs: list[BatchExecutionDescriptor] | None = None,
        pool: Any = None,
        captured: bool = True,
        events: list[str] | None = None,
        event_prefix: str = "",
        use_breakable_cg: bool = False,
        updatable_graphs: bool = False,
    ) -> None:
        self.cudagraph_mode = mode
        self.use_breakable_cg = use_breakable_cg
        self.breakable_cg_runner = None
        self.pool = pool
        self.capture_stream = None
        self._events = events if events is not None else []
        self._event_prefix = event_prefix
        self._updatable = updatable_graphs
        if descs is None:
            descs = [_make_desc(8), _make_desc(2)] if mode != CUDAGraphMode.NONE else []
        self._capture_descs = {CUDAGraphMode.FULL: list(descs)} if descs else {}
        self.graphs: dict[BatchExecutionDescriptor, Any] = {}
        self._graphs_captured = False
        if captured and descs:
            self.populate_fresh_graphs()

    def populate_fresh_graphs(self) -> list[Any]:
        all_descs = [d for ds in self._capture_descs.values() for d in ds]
        self.graphs = {d: (_make_updatable_graph() if self._updatable else _FakeGraph()) for d in all_descs}
        self._graphs_captured = True
        return list(self.graphs.values())

    def release_graphs(self) -> None:
        self._events.append(f"{self._event_prefix}base_release_graphs")
        self.graphs.clear()
        self._graphs_captured = False

    def captured_token_counts(self) -> list[int]:
        return sorted({d.num_tokens for d in self.graphs})


class _TestTargetManager(ModelAclGraphManager, _BaseDummyManager):
    """Uses real ModelAclGraphManager + AscendGraphManagerMixin release/pool methods."""

    def __init__(self, **kwargs: Any) -> None:
        _BaseDummyManager.__init__(self, **kwargs)
        self.hidden_states: Any = object()
        self.aux_hidden_states: list[Any] = [object()]
        self.intermediate_tensors: Any = object()
        self.intermediate_tensor_rows: dict[Any, Any] = {"dummy": {"x": 1}}


class _TestAscendSpecManager(AutoRegressiveAclGraphManager, _BaseDummyManager):
    """Uses real AutoRegressiveAclGraphManager + AscendGraphManagerMixin.release_graphs."""

    def __init__(self, **kwargs: Any) -> None:
        _BaseDummyManager.__init__(self, **kwargs)


class _TestDFlashManager(DFlashAclGraphManager, _BaseDummyManager):
    """Uses real DFlashAclGraphManager + AscendGraphManagerMixin.release_graphs."""

    def __init__(self, *, speculator: Any = None, **kwargs: Any) -> None:
        _BaseDummyManager.__init__(self, **kwargs)
        self.speculator = speculator


def _build_harness(
    *,
    mode: CUDAGraphMode = CUDAGraphMode.FULL_DECODE_ONLY,
    desc_mode: CUDAGraphMode = CUDAGraphMode.FULL,
    frozen_gc: bool = False,
    speculator: Any = None,
    has_enc: bool = False,
    num_spec_tokens_for_verification: int = 0,
    updatable_graphs: bool = False,
    real_gc: bool = False,
):
    events: list[str] = []
    descs = [_make_desc(8, desc_mode), _make_desc(2, desc_mode)] if mode != CUDAGraphMode.NONE else []
    old_pool = MagicMock(name="old_pool")
    fresh_pool = MagicMock(name="fresh_pool")
    isolated_pools = [MagicMock(name="isolated_pool_1"), MagicMock(name="isolated_pool_2")]
    ws_mgr = _FakeWorkspaceManager(locked=True)

    gc_state = {"frozen": frozen_gc, "unfreeze_calls": 0, "freeze_calls": 0}

    def _gc_unfreeze() -> None:
        gc_state.update(frozen=False, unfreeze_calls=gc_state["unfreeze_calls"] + 1)
        events.append("gc_unfreeze")

    def _gc_freeze() -> None:
        gc_state.update(frozen=True, freeze_calls=gc_state["freeze_calls"] + 1)
        events.append("gc_freeze")

    def _gc_collect() -> int:
        events.append("gc_collect")
        return gc.collect() if real_gc else 0

    def _clear_wrappers() -> int:
        events.append("clear_wrappers")
        return 2

    def _rebind_wrappers(_p) -> int:
        events.append("rebind_wrappers")
        return 2

    fake_gc = SimpleNamespace(
        get_freeze_count=lambda: 1 if gc_state["frozen"] else 0,
        unfreeze=_gc_unfreeze,
        freeze=_gc_freeze,
        collect=_gc_collect,
    )
    wrapper_cls = SimpleNamespace(
        clear_all_graphs=MagicMock(side_effect=_clear_wrappers),
        rebind_global_graph_pool=MagicMock(side_effect=_rebind_wrappers),
    )
    breakable_cls = SimpleNamespace(_all_instances=[SimpleNamespace(graph_pool=old_pool)])
    pool_iter = iter(isolated_pools)

    def _isolated_pool():
        events.append("isolated_pool")
        return next(pool_iter)

    plat = SimpleNamespace(
        reset_global_graph_pool=MagicMock(side_effect=lambda: events.append("reset_pool")),
        get_global_graph_pool=MagicMock(return_value=fresh_pool),
        graph_pool_handle=MagicMock(side_effect=_isolated_pool),
    )
    stream_state = {"capturing": False}
    fake_torch = SimpleNamespace(
        npu=SimpleNamespace(
            synchronize=lambda: events.append("sync"),
            is_current_stream_capturing=lambda: stream_state["capturing"],
            empty_cache=lambda: None,
            mem_get_info=lambda: (100_000_000, 200_000_000),
        ),
    )

    mgr = _TestTargetManager(
        mode=mode,
        descs=descs,
        pool=old_pool,
        events=events,
        updatable_graphs=updatable_graphs,
    )

    runner = object.__new__(NPUModelRunner)
    runner.cudagraph_manager = mgr
    runner.compilation_config = SimpleNamespace(cudagraph_mode=mode)
    runner.vllm_config = SimpleNamespace(num_spec_tokens_for_verification=num_spec_tokens_for_verification)
    runner.speculator = speculator
    runner.execute_model_state = None
    runner.model_state = SimpleNamespace(
        supports_mm_inputs=has_enc,
        encoder_runner=SimpleNamespace(has_cudagraph=lambda: has_enc),
        capture_inner_cudagraphs=MagicMock(),
    )
    runner.lora_config = None
    runner.maybe_setup_dummy_loras = lambda _: nullcontext()
    runner.pcp_manager = None
    runner.input_buffers = object()
    runner.intermediate_tensors = None
    runner.block_tables = object()
    runner.attn_groups = []
    runner.kv_cache_config = object()
    runner.use_aux_hidden_state_outputs = False
    runner.pp_handler = None
    runner.model = object()
    runner.kv_connector = SimpleNamespace(reset_capture_state=MagicMock())

    @contextmanager
    def _draft_ctx():
        events.append("draft_context_enter")
        try:
            yield
        finally:
            events.append("draft_context_exit")

    runner.draft_context = _draft_ctx

    def _capture_model() -> int:
        assert not ws_mgr._locked, "workspace must be unlocked during recapture"
        events.append("capture_model")
        mgr.populate_fresh_graphs()
        if runner.speculator is not None and hasattr(runner.speculator, "capture"):
            with runner.draft_context():
                runner.speculator.capture()
        return 171798691

    def _target_mgr_capture(*args: Any, **kwargs: Any) -> None:
        assert not ws_mgr._locked, "workspace must be unlocked during target capture"
        events.append("target_capture_only")
        mgr.populate_fresh_graphs()

    mgr.capture = _target_mgr_capture  # type: ignore[method-assign]
    runner.capture_model = _capture_model  # type: ignore[method-assign]

    worker = object.__new__(NPUWorker)
    worker._kv_cache_suspended = False
    worker._extra_cleanup_pending = False
    worker.npugraph_memory_bytes = 0
    worker.model_runner = runner

    @contextmanager
    def _patches():
        with ExitStack() as stack:
            stack.enter_context(patch.object(recapture_mod.workspace, "_manager", ws_mgr))
            stack.enter_context(patch.object(recapture_mod, "gc", fake_gc))
            stack.enter_context(patch.object(recapture_mod, "torch", fake_torch))
            stack.enter_context(patch.object(recapture_mod, "ACLGraphWrapper", wrapper_cls))
            stack.enter_context(patch.object(recapture_mod, "BreakableACLGraphWrapper", breakable_cls))
            stack.enter_context(patch.object(recapture_mod, "current_platform", plat))
            stack.enter_context(patch.object(recapture_mod, "set_current_vllm_config", lambda _: nullcontext()))
            stack.enter_context(patch.object(recapture_mod, "torch_cuda_wrapper", lambda: nullcontext()))
            stack.enter_context(patch.object(recapture_mod, "communicator_switch", lambda: nullcontext()))
            stack.enter_context(patch.object(recapture_mod, "freeze_gc_for_cudagraph_capture", lambda: nullcontext()))
            stack.enter_context(patch.object(recapture_mod, "create_lora_capture_hook", lambda *_: None))
            yield

    return SimpleNamespace(
        worker=worker,
        runner=runner,
        mgr=mgr,
        ws_mgr=ws_mgr,
        events=events,
        gc_state=gc_state,
        old_pool=old_pool,
        fresh_pool=fresh_pool,
        isolated_pools=isolated_pools,
        breakable_cls=breakable_cls,
        wrapper_cls=wrapper_cls,
        plat=plat,
        stream_state=stream_state,
        patches=_patches,
    )


def _make_ar_speculator(
    *,
    old_pool: Any,
    events: list[str],
    num_spec_steps: int = 3,
    prefill_mode: CUDAGraphMode = CUDAGraphMode.FULL_DECODE_ONLY,
    decode_mode: CUDAGraphMode = CUDAGraphMode.FULL_DECODE_ONLY,
    updatable_graphs: bool = False,
) -> Any:
    prefill_mgr = _TestAscendSpecManager(
        mode=prefill_mode,
        descs=[_make_desc(8), _make_desc(4)] if prefill_mode != CUDAGraphMode.NONE else [],
        pool=old_pool,
        captured=prefill_mode != CUDAGraphMode.NONE,
        events=events,
        event_prefix="spec_prefill_",
        updatable_graphs=updatable_graphs,
    )
    decode_captured = decode_mode != CUDAGraphMode.NONE and num_spec_steps > 1
    decode_mgr = _TestAscendSpecManager(
        mode=decode_mode,
        descs=[_make_desc(4), _make_desc(1)] if decode_mode != CUDAGraphMode.NONE else [],
        pool=old_pool,
        captured=decode_captured,
        events=events,
        event_prefix="spec_decode_",
        updatable_graphs=updatable_graphs,
    )

    class _FakeARSpeculator:
        def __init__(self) -> None:
            self.num_speculative_steps = num_spec_steps
            self.prefill_cudagraph_manager = prefill_mgr
            self.decode_cudagraph_manager = decode_mgr

        def capture(self) -> None:
            events.append("speculator_capture")
            if self.prefill_cudagraph_manager.needs_capture():
                self.prefill_cudagraph_manager.populate_fresh_graphs()
            if self.num_speculative_steps <= 1:
                return
            if self.decode_cudagraph_manager.needs_capture():
                self.decode_cudagraph_manager.populate_fresh_graphs()

    return _FakeARSpeculator()


def _make_dspark_speculator(
    *,
    old_pool: Any,
    events: list[str],
    query_mode: CUDAGraphMode = CUDAGraphMode.FULL_DECODE_ONLY,
    updatable_graphs: bool = False,
) -> Any:
    class _FakeDSparkSpeculator:
        def __init__(self) -> None:
            self.draft_graph_replay_metadata: dict[str, Any] | None = {"layer0": object()}
            self.query_cudagraph_manager = _TestDFlashManager(
                speculator=self,
                mode=query_mode,
                descs=[_make_desc(20), _make_desc(5)] if query_mode != CUDAGraphMode.NONE else [],
                pool=old_pool,
                captured=query_mode != CUDAGraphMode.NONE,
                events=events,
                event_prefix="spec_query_",
                updatable_graphs=updatable_graphs,
            )

        def capture(self) -> None:
            events.append("dspark_speculator_capture")
            if self.query_cudagraph_manager.needs_capture():
                self.query_cudagraph_manager.populate_fresh_graphs()

    return _FakeDSparkSpeculator()


def test_recapture_main_model_ordering_pool_and_worker_delegation():
    h = _build_harness(frozen_gc=True, updatable_graphs=True)
    old_graphs = dict(h.mgr.graphs)

    with h.patches():
        res = h.worker.recapture_acl_graphs(reset_global_pool=True)

    assert h.events == [
        "sync",
        "clear_wrappers",
        "base_release_graphs",
        "gc_unfreeze",
        "gc_collect",
        "gc_freeze",
        "reset_pool",
        "rebind_wrappers",
        "capture_model",
        "sync",
    ]
    assert res["cudagraph_mode"] == str(CUDAGraphMode.FULL_DECODE_ONLY)
    assert res["released_graphs"] == 2
    assert res["recaptured_graphs"] == 2
    assert res["target_released_graphs"] == 2
    assert res["target_recaptured_graphs"] == 2
    assert res["speculator_released_graphs"] == 0
    assert res["speculator_recaptured_graphs"] == 0
    assert res["cleared_wrappers"] == 2
    assert res["pool_reset"] is True
    assert res["pool_isolated"] is False
    assert res["graph_memory_bytes"] == 171798691
    assert res["captured_token_counts"] == [2, 8]
    assert res["speculator"] == {}
    assert h.worker.npugraph_memory_bytes == 171798691
    assert h.mgr.pool is h.fresh_pool
    assert h.breakable_cls._all_instances[0].graph_pool is h.fresh_pool
    assert h.ws_mgr._locked is True
    assert h.ws_mgr.unlock_calls == 1 and h.ws_mgr.lock_calls == 1
    assert h.mgr.hidden_states is None and h.mgr.aux_hidden_states == [] and h.mgr.intermediate_tensors is None
    assert h.mgr.intermediate_tensor_rows == {}
    assert all(h.mgr.graphs[d] is not old_graphs[d] for d in old_graphs)
    for old_g in old_graphs.values():
        old_g.reset.assert_called_once_with()


def test_recapture_releases_old_graphs_for_gc_before_capture():
    h = _build_harness(real_gc=True)
    old_refs = [weakref.ref(g) for g in h.mgr.graphs.values()]
    alive_during_capture: list[bool] = []

    def _capture_checking_gc() -> int:
        alive_during_capture.extend(ref() is not None for ref in old_refs)
        h.mgr.populate_fresh_graphs()
        return 1024

    h.runner.capture_model = _capture_checking_gc  # type: ignore[method-assign]
    with h.patches():
        h.worker.recapture_acl_graphs(reset_global_pool=True)

    # Weakref tracking must allow old graphs to be GC'd before new capture begins.
    assert alive_during_capture == [False, False]


def test_split_release_then_recapture_without_second_pool_reset():
    h = _build_harness()

    with h.patches():
        rel = h.worker.release_acl_graphs(reset_global_pool=True)
        assert rel["cudagraph_mode"] == str(CUDAGraphMode.FULL_DECODE_ONLY)
        assert rel["released_graphs"] == 2
        assert rel["cleared_wrappers"] == 2
        assert rel["pool_reset"] is True
        assert rel["planned_descriptors"] == 2
        assert h.mgr.graphs == {} and not h.mgr._graphs_captured

        rec = h.worker.recapture_acl_graphs(reset_global_pool=False)

    assert rec["released_graphs"] == 0 and rec["recaptured_graphs"] == 2 and rec["pool_reset"] is False
    assert "reset_pool" in h.events[: h.events.index("capture_model")]
    assert h.events.count("reset_pool") == 1


def test_recapture_ar_speculator_mtp3_full_and_split():
    h = _build_harness(num_spec_tokens_for_verification=3, updatable_graphs=True)
    spec = _make_ar_speculator(old_pool=h.old_pool, events=h.events, num_spec_steps=3, updatable_graphs=True)
    h.runner.speculator = spec
    old_target = dict(h.mgr.graphs)
    old_prefill = dict(spec.prefill_cudagraph_manager.graphs)
    old_decode = dict(spec.decode_cudagraph_manager.graphs)

    with h.patches():
        res = h.worker.recapture_acl_graphs(reset_global_pool=True)

    assert res["released_graphs"] == 6
    assert res["recaptured_graphs"] == 6
    assert res["target_released_graphs"] == 2
    assert res["target_recaptured_graphs"] == 2
    assert res["speculator_released_graphs"] == 4
    assert res["speculator_recaptured_graphs"] == 4
    assert res["pool_reset"] is True
    assert res["pool_isolated"] is False
    assert res["speculator"]["prefill_cudagraph_manager"]["recaptured_graphs"] == 2
    assert res["speculator"]["prefill_cudagraph_manager"]["captured_token_counts"] == [4, 8]
    assert res["speculator"]["decode_cudagraph_manager"]["recaptured_graphs"] == 2
    assert res["speculator"]["decode_cudagraph_manager"]["captured_token_counts"] == [1, 4]
    assert h.mgr.pool is h.fresh_pool
    assert spec.prefill_cudagraph_manager.pool is h.fresh_pool
    assert spec.decode_cudagraph_manager.pool is h.fresh_pool
    assert all(h.mgr.graphs[d] is not old_target[d] for d in old_target)
    assert all(spec.prefill_cudagraph_manager.graphs[d] is not old_prefill[d] for d in old_prefill)
    assert all(spec.decode_cudagraph_manager.graphs[d] is not old_decode[d] for d in old_decode)
    for g in (*old_prefill.values(), *old_decode.values()):
        g.reset.assert_called_once_with()

    # Split two-step release -> recapture with speculator.
    with h.patches():
        rel = h.worker.release_acl_graphs(reset_global_pool=True)
        assert rel["released_graphs"] == 6
        assert rel["speculator_released_graphs"] == 4
        assert spec.prefill_cudagraph_manager.graphs == {}
        assert spec.decode_cudagraph_manager.graphs == {}
        rec = h.worker.recapture_acl_graphs(reset_global_pool=False)
        assert rec["released_graphs"] == 0
        assert rec["recaptured_graphs"] == 6
        assert rec["speculator_recaptured_graphs"] == 4


def test_recapture_ar_speculator_mtp1_skips_decode_manager_cleanly():
    h = _build_harness(num_spec_tokens_for_verification=1)
    spec = _make_ar_speculator(old_pool=h.old_pool, events=h.events, num_spec_steps=1)
    h.runner.speculator = spec
    assert len(spec.prefill_cudagraph_manager.graphs) == 2
    assert len(spec.decode_cudagraph_manager.graphs) == 0

    with h.patches():
        res = h.worker.recapture_acl_graphs(reset_global_pool=True)

    assert res["target_recaptured_graphs"] == 2
    assert res["speculator_recaptured_graphs"] == 2
    assert res["speculator"]["prefill_cudagraph_manager"]["recaptured_graphs"] == 2
    assert res["speculator"]["decode_cudagraph_manager"]["recaptured_graphs"] == 0
    # Uncaptured decode manager still gets its pool rebound so it holds no stale pool reference.
    assert spec.prefill_cudagraph_manager.pool is h.fresh_pool
    assert spec.decode_cudagraph_manager.pool is h.fresh_pool

    # Also handle FULL_DECODE_ONLY decode manager whose _capture_descs is empty (e.g. MTP=1 / MoE filter).
    spec.decode_cudagraph_manager._capture_descs = {}
    spec.decode_cudagraph_manager.pool = h.old_pool
    with h.patches():
        res_empty = h.worker.recapture_acl_graphs(reset_global_pool=True)
    assert res_empty["target_recaptured_graphs"] == 2
    assert res_empty["speculator_recaptured_graphs"] == 2
    assert set(res_empty["speculator"]) == {"prefill_cudagraph_manager"}
    assert spec.decode_cudagraph_manager.pool is h.fresh_pool


def test_recapture_multi_module_ar_speculator_and_rejects_unsupported_speculator_managers():
    # MultiModuleMTP uses AutoRegressiveAclGraphManager on `cudagraph_manager`.
    h = _build_harness()
    mm_mgr = _TestAscendSpecManager(mode=CUDAGraphMode.FULL_DECODE_ONLY, descs=[_make_desc(4)], pool=h.old_pool)

    class _FakeMultiModuleSpec:
        def __init__(self) -> None:
            self.cudagraph_manager = mm_mgr

        def capture(self) -> None:
            self.cudagraph_manager.populate_fresh_graphs()

    h.runner.speculator = _FakeMultiModuleSpec()
    with h.patches():
        res = h.worker.recapture_acl_graphs()
    assert set(res["speculator"]) == {"cudagraph_manager"}
    assert res["speculator_recaptured_graphs"] == 1
    assert mm_mgr.pool is h.fresh_pool

    # Active generic non-Ascend CudaGraphManager subclasses fail closed.
    h_custom = _build_harness()
    h_custom.runner.speculator = SimpleNamespace(
        custom_draft_manager=_BaseDummyManager(
            mode=CUDAGraphMode.FULL_DECODE_ONLY,
            descs=[_make_desc(2)],
            pool=h_custom.old_pool,
        )
    )
    with h_custom.patches():
        with pytest.raises(NotImplementedError, match="AutoRegressiveAclGraphManager and DFlashAclGraphManager"):
            h_custom.worker.release_acl_graphs()
        with pytest.raises(NotImplementedError, match="AutoRegressiveAclGraphManager and DFlashAclGraphManager"):
            h_custom.worker.recapture_acl_graphs()


def test_recapture_dspark_dflash_full_partial_split_and_metadata_cleanup():
    h = _build_harness(num_spec_tokens_for_verification=5, updatable_graphs=True)
    spec = _make_dspark_speculator(old_pool=h.old_pool, events=h.events, updatable_graphs=True)
    h.runner.speculator = spec
    old_target = dict(h.mgr.graphs)
    old_query = dict(spec.query_cudagraph_manager.graphs)

    # 1. Full one-shot recapture resets UpdatableGraphs, clears FIA metadata, and rebinds pool.
    with h.patches():
        res = h.worker.recapture_acl_graphs(reset_global_pool=True)

    assert res["released_graphs"] == 4
    assert res["recaptured_graphs"] == 4
    assert res["target_released_graphs"] == 2
    assert res["target_recaptured_graphs"] == 2
    assert res["speculator_released_graphs"] == 2
    assert res["speculator_recaptured_graphs"] == 2
    assert res["pool_reset"] is True
    assert res["pool_isolated"] is False
    assert set(res["speculator"]) == {"query_cudagraph_manager"}
    assert res["speculator"]["query_cudagraph_manager"]["recaptured_graphs"] == 2
    assert res["speculator"]["query_cudagraph_manager"]["captured_token_counts"] == [5, 20]
    assert spec.draft_graph_replay_metadata is None
    assert h.mgr.pool is h.fresh_pool
    assert spec.query_cudagraph_manager.pool is h.fresh_pool
    assert all(h.mgr.graphs[d] is not old_target[d] for d in old_target)
    assert all(spec.query_cudagraph_manager.graphs[d] is not old_query[d] for d in old_query)
    for g in old_query.values():
        g.reset.assert_called_once_with()

    # 2. Speculator-only recapture isolates pool, clears stale replay metadata, preserves target.
    spec.draft_graph_replay_metadata = {"layer0": object()}
    target_before = dict(h.mgr.graphs)
    query_before = dict(spec.query_cudagraph_manager.graphs)
    with h.patches():
        res_spec = h.worker.recapture_acl_graphs(include_target=False, include_speculator=True)

    assert res_spec["target_released_graphs"] == 0
    assert res_spec["target_recaptured_graphs"] == 0
    assert res_spec["speculator_released_graphs"] == 2
    assert res_spec["speculator_recaptured_graphs"] == 2
    assert res_spec["pool_reset"] is True
    assert res_spec["pool_isolated"] is True
    assert spec.draft_graph_replay_metadata is None
    assert h.mgr.pool is h.fresh_pool
    assert h.mgr.graphs == target_before
    assert spec.query_cudagraph_manager.pool is h.isolated_pools[0]
    assert all(spec.query_cudagraph_manager.graphs[d] is not query_before[d] for d in query_before)

    # 3. Target-only recapture isolates pool and preserves DSpark query graphs.
    query_after_spec = dict(spec.query_cudagraph_manager.graphs)
    with h.patches():
        res_target = h.worker.recapture_acl_graphs(include_target=True, include_speculator=False)

    assert res_target["target_released_graphs"] == 2
    assert res_target["target_recaptured_graphs"] == 2
    assert res_target["speculator_released_graphs"] == 0
    assert res_target["speculator_recaptured_graphs"] == 0
    assert res_target["pool_isolated"] is True
    assert h.mgr.pool is h.isolated_pools[1]
    assert spec.query_cudagraph_manager.graphs == query_after_spec

    # 4. Split two-step release -> recapture.
    spec.draft_graph_replay_metadata = {"layer0": object()}
    with h.patches():
        rel = h.worker.release_acl_graphs(reset_global_pool=True)
        assert rel["released_graphs"] == 4
        assert rel["speculator_released_graphs"] == 2
        assert spec.query_cudagraph_manager.graphs == {}
        assert spec.draft_graph_replay_metadata is None
        rec = h.worker.recapture_acl_graphs(reset_global_pool=False)
        assert rec["released_graphs"] == 0
        assert rec["recaptured_graphs"] == 4
        assert rec["speculator_recaptured_graphs"] == 2


def test_recapture_dspark_eager_draft_skipped_and_speculator_only_rejected():
    h = _build_harness(num_spec_tokens_for_verification=5)
    spec = _make_dspark_speculator(
        old_pool=h.old_pool,
        events=h.events,
        query_mode=CUDAGraphMode.NONE,
    )
    h.runner.speculator = spec
    with h.patches():
        res = h.worker.recapture_acl_graphs(reset_global_pool=True)
        assert res["target_recaptured_graphs"] == 2
        assert res["speculator"] == {}

        with pytest.raises(RuntimeError, match="No active speculator ACLGraph managers"):
            h.worker.recapture_acl_graphs(include_target=False, include_speculator=True)


def test_partial_recapture_isolates_pools_and_preserves_untouched_side():
    h = _build_harness(num_spec_tokens_for_verification=3)
    spec = _make_ar_speculator(old_pool=h.old_pool, events=h.events, num_spec_steps=3)
    h.runner.speculator = spec
    h.worker.npugraph_memory_bytes = 999999
    old_target_graphs = dict(h.mgr.graphs)
    old_prefill_graphs = dict(spec.prefill_cudagraph_manager.graphs)

    # 1. Speculator-only recapture: target untouched, isolated pool used, draft_context entered.
    with h.patches():
        res_spec = h.worker.recapture_acl_graphs(include_target=False, include_speculator=True)

    assert res_spec["target_released_graphs"] == 0
    assert res_spec["target_recaptured_graphs"] == 0
    assert res_spec["speculator_released_graphs"] == 4
    assert res_spec["speculator_recaptured_graphs"] == 4
    assert res_spec["cleared_wrappers"] == 0
    assert res_spec["pool_reset"] is True
    assert res_spec["pool_isolated"] is True
    assert h.mgr.pool is h.old_pool
    assert h.mgr.graphs == old_target_graphs
    assert spec.prefill_cudagraph_manager.pool is h.isolated_pools[0]
    assert spec.decode_cudagraph_manager.pool is h.isolated_pools[0]
    assert all(spec.prefill_cudagraph_manager.graphs[d] is not old_prefill_graphs[d] for d in old_prefill_graphs)
    assert "draft_context_enter" in h.events and "draft_context_exit" in h.events
    assert "reset_pool" not in h.events
    assert h.worker.npugraph_memory_bytes == 999999

    # 2. Target-only recapture while speculator is live: speculator untouched, isolated pool used.
    old_spec_after = dict(spec.prefill_cudagraph_manager.graphs)
    with h.patches():
        res_target = h.worker.recapture_acl_graphs(include_target=True, include_speculator=False)

    assert res_target["target_released_graphs"] == 2
    assert res_target["target_recaptured_graphs"] == 2
    assert res_target["speculator_released_graphs"] == 0
    assert res_target["speculator_recaptured_graphs"] == 0
    assert res_target["pool_isolated"] is True
    assert h.mgr.pool is h.isolated_pools[1]
    assert spec.prefill_cudagraph_manager.graphs == old_spec_after
    assert h.worker.npugraph_memory_bytes == 999999

    # 3. Target-only recapture with reset_global_pool=False while draft is live must also
    # preserve combined npugraph_memory_bytes even though pool_isolated is False.
    with h.patches():
        res_target_no_reset = h.worker.recapture_acl_graphs(
            include_target=True, include_speculator=False, reset_global_pool=False
        )

    assert res_target_no_reset["pool_isolated"] is False
    assert h.worker.npugraph_memory_bytes == 999999


def test_nongraph_speculator_allows_target_recapture_and_rejects_speculator_only():
    h = _build_harness()
    # Eager / ngram-like speculator with no active graph managers.
    h.runner.speculator = SimpleNamespace(
        cudagraph_manager=_TestAscendSpecManager(mode=CUDAGraphMode.NONE, descs=[], captured=False),
        capture=lambda: None,
    )

    with h.patches():
        res = h.worker.recapture_acl_graphs()
        assert res["target_recaptured_graphs"] == 2
        assert res["speculator"] == {}

        with pytest.raises(RuntimeError, match="No active speculator ACLGraph managers"):
            h.worker.recapture_acl_graphs(include_target=False, include_speculator=True)


def test_collective_rpc_string_bool_parsing_and_state_inspection():
    h = _build_harness(num_spec_tokens_for_verification=3)
    spec = _make_ar_speculator(old_pool=h.old_pool, events=h.events, num_spec_steps=3)
    h.runner.speculator = spec
    h.worker.npugraph_memory_bytes = 42_000

    with h.patches():
        state = h.worker.get_acl_graph_state()
        # Must be strictly JSON-serializable for FastAPI JSONResponse in /collective_rpc.
        roundtrip = json.loads(json.dumps(state))
        assert roundtrip["sleeping"] is False
        assert roundtrip["graph_memory_bytes"] == 42_000
        assert roundtrip["target"]["captured_graphs"] == 2
        assert roundtrip["speculator"]["prefill_cudagraph_manager"]["captured_graphs"] == 2
        assert roundtrip["speculator"]["decode_cudagraph_manager"]["captured_graphs"] == 2

        # "/collective_rpc" sends stringified kwargs ("false" must NOT evaluate truthy).
        rel = h.worker.release_acl_graphs(
            reset_global_pool="false",
            include_target="false",
            include_speculator="true",
        )
        assert rel["pool_reset"] is False
        assert rel["target_released_graphs"] == 0
        assert rel["speculator_released_graphs"] == 4

        with pytest.raises(ValueError, match="Expected a boolean"):
            h.worker.recapture_acl_graphs(reset_global_pool="not-a-bool")


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"mode": CUDAGraphMode.NONE},
        {"mode": CUDAGraphMode.PIECEWISE},
        {"mode": CUDAGraphMode.FULL},
        {"mode": CUDAGraphMode.FULL_AND_PIECEWISE},
        {"desc_mode": CUDAGraphMode.PIECEWISE},
        {"has_enc": True},
    ],
)
def test_recapture_rejects_unsupported_modes_and_auxiliary_graphs(bad_kwargs):
    h = _build_harness(**bad_kwargs)
    with h.patches():
        with pytest.raises(NotImplementedError):
            h.worker.release_acl_graphs()
        with pytest.raises(NotImplementedError):
            h.worker.recapture_acl_graphs()


@pytest.mark.parametrize(
    "spec_mgr_kwargs",
    [
        {"mode": CUDAGraphMode.PIECEWISE, "descs": [_make_desc(4, CUDAGraphMode.PIECEWISE)]},
        {"mode": CUDAGraphMode.FULL_AND_PIECEWISE, "descs": [_make_desc(4, CUDAGraphMode.FULL)]},
        {"mode": CUDAGraphMode.FULL_DECODE_ONLY, "descs": [_make_desc(4, CUDAGraphMode.PIECEWISE)]},
        {"mode": CUDAGraphMode.FULL_DECODE_ONLY, "descs": [_make_desc(4)], "use_breakable_cg": True},
    ],
)
def test_recapture_rejects_unsupported_speculator_graph_modes(spec_mgr_kwargs):
    h = _build_harness()
    h.runner.speculator = SimpleNamespace(
        prefill_cudagraph_manager=_TestAscendSpecManager(**spec_mgr_kwargs),
    )
    with h.patches():
        with pytest.raises(NotImplementedError):
            h.worker.release_acl_graphs()
        with pytest.raises(NotImplementedError):
            h.worker.recapture_acl_graphs()


def test_recapture_guards_sleep_state_inflight_capturing_stale_handles_and_failures():
    h = _build_harness(num_spec_tokens_for_verification=3)
    spec = _make_ar_speculator(old_pool=h.old_pool, events=h.events, num_spec_steps=3)
    h.runner.speculator = spec

    with h.patches():
        with pytest.raises(ValueError, match="At least one of include_target or include_speculator"):
            h.worker.recapture_acl_graphs(include_target=False, include_speculator=False)

        h.worker._kv_cache_suspended = True
        with pytest.raises(RuntimeError, match="sleep mode"):
            h.worker.recapture_acl_graphs()
        h.worker._kv_cache_suspended = False

        h.runner.execute_model_state = object()
        with pytest.raises(RuntimeError, match="execute_model step is in flight"):
            h.worker.recapture_acl_graphs()
        h.runner.execute_model_state = None

        h.stream_state["capturing"] = True
        with pytest.raises(RuntimeError, match="stream is capturing"):
            h.worker.recapture_acl_graphs()
        h.stream_state["capturing"] = False

        # Stale target handle detection.
        stale_target = dict(h.mgr.graphs)

        def _capture_stale_target() -> int:
            h.mgr.graphs.update(stale_target)
            h.mgr._graphs_captured = True
            spec.prefill_cudagraph_manager.populate_fresh_graphs()
            spec.decode_cudagraph_manager.populate_fresh_graphs()
            return 0

        h.runner.capture_model = _capture_stale_target
        with pytest.raises(RuntimeError, match="stale graph handle"):
            h.worker.recapture_acl_graphs()

        # Stale speculator handle detection.
        h.mgr.populate_fresh_graphs()
        spec.prefill_cudagraph_manager.populate_fresh_graphs()
        spec.decode_cudagraph_manager.populate_fresh_graphs()
        stale_spec = dict(spec.prefill_cudagraph_manager.graphs)

        def _capture_stale_spec() -> int:
            h.mgr.populate_fresh_graphs()
            spec.prefill_cudagraph_manager.graphs.update(stale_spec)
            spec.prefill_cudagraph_manager._graphs_captured = True
            spec.decode_cudagraph_manager.populate_fresh_graphs()
            return 0

        h.runner.capture_model = _capture_stale_spec
        with pytest.raises(RuntimeError, match="stale graph handle"):
            h.worker.recapture_acl_graphs()

        # Missing descriptor detection must also reset _graphs_captured via cleanup.
        h.mgr.populate_fresh_graphs()

        def _capture_missing_desc() -> int:
            h.mgr.graphs.clear()
            h.mgr._graphs_captured = True
            return 0

        h.runner.capture_model = _capture_missing_desc
        with pytest.raises(RuntimeError, match="missing descriptors"):
            h.worker.recapture_acl_graphs()
        assert h.mgr.graphs == {}
        assert h.mgr._graphs_captured is False
        assert spec.prefill_cudagraph_manager._graphs_captured is False
        assert spec.decode_cudagraph_manager._graphs_captured is False

        # Mid-capture exception cleans up partial graphs cleanly.
        h.mgr.populate_fresh_graphs()
        spec.prefill_cudagraph_manager.populate_fresh_graphs()
        spec.decode_cudagraph_manager.populate_fresh_graphs()
        partial_graph = _make_updatable_graph()

        def _failing_capture() -> int:
            h.mgr.graphs[_make_desc(8)] = partial_graph
            raise RuntimeError("boom during capture")

        h.runner.capture_model = _failing_capture  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="boom during capture"):
            h.worker.recapture_acl_graphs()
        assert h.mgr.graphs == {}
        partial_graph.reset.assert_called_once_with()


def test_release_graphs_without_intermediate_tensor_rows_v034():
    """vLLM v0.34.0 does not define intermediate_tensor_rows on CudaGraphManager."""
    h = _build_harness()
    delattr(h.mgr, "intermediate_tensor_rows")
    h.mgr.release_graphs()
    assert h.mgr.graphs == {}
    assert h.mgr._graphs_captured is False
    assert not hasattr(h.mgr, "intermediate_tensor_rows")


def test_updatable_graph_reset_clears_metadata_and_calls_base_reset():
    base_cls = UpdatableGraph.__mro__[1]
    graph = UpdatableGraph()
    graph.tasks = [MagicMock(name="task")]
    graph.provider_sizes = {MagicMock(name="provider"): 1}
    graph.capture_resources = {"ws": object()}
    with patch.object(base_cls, "reset", create=True) as mock_super_reset:
        graph.reset()
    assert graph.tasks == []
    assert graph.provider_sizes == {}
    assert graph.capture_resources == {}
    mock_super_reset.assert_called_once_with()


def test_recapture_composite_dmtp_speculator_full_and_speculator_only():
    """Composite speculators (e.g., DMTP native AR + DFlash tail) traverse recursively."""
    h = _build_harness(num_spec_tokens_for_verification=7, updatable_graphs=True)

    class _StubSpeculator(BaseSpeculator):
        def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
            pass

        def propose(self, *args: Any, **kwargs: Any) -> Any:
            return None

    class _CompositeNative(_StubSpeculator):
        def __init__(self) -> None:
            self.num_speculative_steps = 1
            self.prefill_cudagraph_manager = _TestAscendSpecManager(
                mode=CUDAGraphMode.FULL_DECODE_ONLY,
                descs=[_make_desc(8), _make_desc(4)],
                pool=h.old_pool,
                captured=True,
                events=h.events,
                event_prefix="native_prefill_",
                updatable_graphs=True,
            )
            # 1-token first drafter does not capture decode_cudagraph_manager even when K=7.
            self.decode_cudagraph_manager = _TestAscendSpecManager(
                mode=CUDAGraphMode.FULL_DECODE_ONLY,
                descs=[_make_desc(4)],
                pool=h.old_pool,
                captured=False,
                events=h.events,
                event_prefix="native_decode_",
                updatable_graphs=True,
            )

        def capture(self) -> None:
            self.prefill_cudagraph_manager.populate_fresh_graphs()

    class _CompositeTail(_StubSpeculator):
        def __init__(self) -> None:
            self.draft_graph_replay_metadata = {"stale": True}
            self.cudagraph_manager = _TestDFlashManager(
                speculator=self,
                mode=CUDAGraphMode.FULL_DECODE_ONLY,
                descs=[_make_desc(16), _make_desc(8)],
                pool=h.old_pool,
                captured=True,
                events=h.events,
                event_prefix="tail_",
                updatable_graphs=True,
            )

        def capture(self) -> None:
            self.cudagraph_manager.populate_fresh_graphs()

    class _CompositeDMTP(_StubSpeculator):
        def __init__(self) -> None:
            self.native = _CompositeNative()
            self.tail = _CompositeTail()
            # Cycle back-reference must not loop during discovery.
            self.tail.parent = self

        def capture(self) -> None:
            h.events.append("composite_capture")
            self.native.capture()
            self.tail.capture()

    spec = _CompositeDMTP()
    h.runner.speculator = spec
    old_target = dict(h.mgr.graphs)
    old_native = dict(spec.native.prefill_cudagraph_manager.graphs)
    old_tail = dict(spec.tail.cudagraph_manager.graphs)

    with h.patches():
        state = h.worker.get_acl_graph_state()
        assert set(state["speculator"]) == {
            "native.prefill_cudagraph_manager",
            "native.decode_cudagraph_manager",
            "tail.cudagraph_manager",
        }

        # Selective speculator-only recapture preserves target and clears tail metadata.
        spec_only = h.worker.recapture_acl_graphs(include_target=False, include_speculator=True)
        assert spec_only["pool_isolated"] is True
        assert spec_only["target_recaptured_graphs"] == 0
        assert spec_only["speculator_recaptured_graphs"] == 4
        assert h.mgr.graphs == old_target
        assert spec.tail.draft_graph_replay_metadata is None
        assert spec.native.prefill_cudagraph_manager.pool is h.isolated_pools[0]
        assert spec.tail.cudagraph_manager.pool is h.isolated_pools[0]
        assert spec.native.decode_cudagraph_manager.graphs == {}
        for d, g in old_native.items():
            assert spec.native.prefill_cudagraph_manager.graphs[d] is not g
        for d, g in old_tail.items():
            assert spec.tail.cudagraph_manager.graphs[d] is not g

        # Full target + composite speculator recapture resets the global pool.
        full = h.worker.recapture_acl_graphs(include_target=True, include_speculator=True)
        assert full["pool_reset"] is True
        assert full["pool_isolated"] is False
        assert full["recaptured_graphs"] == 6
        assert spec.native.prefill_cudagraph_manager.pool is h.fresh_pool
        assert spec.tail.cudagraph_manager.pool is h.fresh_pool


def test_speculator_expects_capture_falls_back_to_owner_steps_when_field_missing():
    """On vLLM 0.35.0, VllmConfig omits num_spec_tokens_for_verification."""
    mgr = _TestAscendSpecManager(mode=CUDAGraphMode.FULL_DECODE_ONLY, descs=[_make_desc(4)])
    vllm_cfg_035 = SimpleNamespace()
    with patch.object(recapture_mod, "vllm_version_is", return_value=False):
        spec_3 = SimpleNamespace(num_speculative_steps=3)
        assert recapture_mod._speculator_expects_capture(spec_3, "decode_cudagraph_manager", mgr, vllm_cfg_035) is True
        spec_1 = SimpleNamespace(num_speculative_steps=1)
        assert recapture_mod._speculator_expects_capture(spec_1, "decode_cudagraph_manager", mgr, vllm_cfg_035) is False


def test_recapture_rejects_dynamic_k_specialized_ar_decode_before_releasing_graphs():
    """Dynamic-K fused AR decode descriptors must be rejected before dropping live graphs."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _SpecializedDesc:
        cg_mode: CUDAGraphMode
        num_tokens: int
        num_reqs: int
        num_speculative_tokens: int

    h = _build_harness(num_spec_tokens_for_verification=3)
    specialized_desc = _SpecializedDesc(cg_mode=CUDAGraphMode.FULL, num_tokens=4, num_reqs=4, num_speculative_tokens=3)
    decode_mgr = _TestAscendSpecManager(
        mode=CUDAGraphMode.FULL_DECODE_ONLY,
        descs=[specialized_desc],
        pool=h.old_pool,
    )
    decode_mgr.is_draft_model_prefill = False

    class _DynamicKARSpec(BaseSpeculator):
        def __init__(self) -> None:
            self.decode_cudagraph_manager = decode_mgr
            self.num_speculative_steps = 3

    h.runner.speculator = _DynamicKARSpec()
    old_target = dict(h.mgr.graphs)
    old_spec = dict(decode_mgr.graphs)

    with h.patches(), pytest.raises(NotImplementedError, match="dynamic-K specialized"):
        h.worker.recapture_acl_graphs(include_target=True, include_speculator=True)

    # All live target and speculator graphs remain untouched.
    assert h.mgr.graphs == old_target
    assert decode_mgr.graphs == old_spec
