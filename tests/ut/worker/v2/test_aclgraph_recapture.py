# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU unit tests for main-model FULL_DECODE_ONLY ACLGraph release and recapture."""

from __future__ import annotations

import ast
import sys
from collections import namedtuple
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
MODES = SimpleNamespace(
    NONE="none",
    FULL="full",
    PIECEWISE="piecewise",
    FULL_DECODE_ONLY="full_decode_only",
    FULL_AND_PIECEWISE="full_and_piecewise",
)
DESC = namedtuple("DESC", "cg_mode num_tokens")


def _load_cls_methods(rel_path: str, cls_name: str, method_names: tuple[str, ...], ns: dict) -> type:
    tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    picked = [n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name in method_names]
    assert {n.name for n in picked} == set(method_names)
    cls_def = ast.ClassDef(name=cls_name, bases=[], keywords=[], body=picked, decorator_list=[])
    mod = ast.Module(body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0), cls_def], type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod), rel_path, "exec"), ns)
    return ns[cls_name]


def _load_top_defs(rel_path: str, names: tuple[str, ...], ns: dict) -> dict:
    tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    picked = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in picked} == set(names)
    mod = ast.Module(body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0), *picked], type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod), rel_path, "exec"), ns)
    return ns


def _build_harness(*, mode=MODES.FULL_DECODE_ONLY, desc_mode=None, frozen_gc=False, speculator=None, has_enc=False):
    events: list[str] = []
    desc_mode = mode_override = desc_mode or MODES.FULL
    descs = [DESC(mode_override, 8), DESC(mode_override, 2)]
    old_pool = MagicMock(name="old_pool")
    fresh_pool = MagicMock(name="fresh_pool")
    ws_mgr = SimpleNamespace(_locked=True)
    sys.modules["vllm.v1.worker.workspace"] = SimpleNamespace(_manager=ws_mgr)

    class _BaseMgr:
        def release_graphs(self) -> None:
            events.append("base_release_graphs")
            self.graphs.clear()
            self._graphs_captured = False

    gc_state = {"frozen": frozen_gc, "unfreeze_calls": 0, "freeze_calls": 0}
    fake_gc = SimpleNamespace(
        get_freeze_count=lambda: 1 if gc_state["frozen"] else 0,
        unfreeze=lambda: (
            gc_state.update(frozen=False, unfreeze_calls=gc_state["unfreeze_calls"] + 1),
            events.append("gc_unfreeze"),
        ),
        freeze=lambda: (
            gc_state.update(frozen=True, freeze_calls=gc_state["freeze_calls"] + 1),
            events.append("gc_freeze"),
        ),
        collect=lambda: (events.append("gc_collect"), 0)[1],
    )
    wrapper_cls = SimpleNamespace(
        clear_all_graphs=MagicMock(side_effect=lambda: (events.append("clear_wrappers"), 2)[1]),
        rebind_global_graph_pool=MagicMock(side_effect=lambda p: (events.append("rebind_wrappers"), 2)[1]),
    )
    breakable_cls = SimpleNamespace(_all_instances=[SimpleNamespace(graph_pool=old_pool)])
    plat = SimpleNamespace(
        reset_global_graph_pool=MagicMock(side_effect=lambda: events.append("reset_pool")),
        get_global_graph_pool=MagicMock(return_value=fresh_pool),
    )

    mgr_base = _load_cls_methods(
        "vllm_ascend/worker/v2/aclgraph_utils.py",
        "ModelAclGraphManager",
        ("release_graphs", "_collect_released_graphs", "reset_graph_pool", "validate_main_model_recapture"),
        {
            "gc": fake_gc,
            "CUDAGraphMode": MODES,
            "ACLGraphWrapper": wrapper_cls,
            "BreakableACLGraphWrapper": breakable_cls,
            "current_platform": plat,
        },
    )
    class Mgr(mgr_base, _BaseMgr):
        def captured_token_counts(self):
            return sorted(d.num_tokens for d in self.graphs)

    mgr = Mgr()
    mgr.cudagraph_mode = mode
    mgr._capture_descs = {MODES.FULL: list(descs)}
    mgr.graphs = {d: object() for d in descs}
    mgr._graphs_captured = True
    mgr.pool = old_pool
    mgr.hidden_states, mgr.aux_hidden_states, mgr.intermediate_tensors = object(), [object()], object()

    unlock_ns = _load_top_defs(
        "vllm_ascend/worker/v2/model_runner.py",
        ("_temporary_workspace_unlock",),
        {"sys": sys, "contextmanager": contextmanager, "Iterator": object},
    )
    fake_torch = SimpleNamespace(
        inference_mode=lambda: lambda fn: fn,
        npu=SimpleNamespace(synchronize=lambda: events.append("sync")),
    )
    runner_cls = _load_cls_methods(
        "vllm_ascend/worker/v2/model_runner.py",
        "NPUModelRunner",
        ("_validate_main_model_aclgraph_recapture", "release_main_model_aclgraphs", "recapture_main_model_aclgraphs"),
        {
            "torch": fake_torch,
            "CUDAGraphMode": MODES,
            "ACLGraphWrapper": wrapper_cls,
            "ModelAclGraphManager": Mgr,
            "set_current_vllm_config": lambda _: nullcontext(),
            "_temporary_workspace_unlock": unlock_ns["_temporary_workspace_unlock"],
        },
    )
    runner = runner_cls()
    runner.cudagraph_manager = mgr
    runner.compilation_config = SimpleNamespace(cudagraph_mode=mode)
    runner.vllm_config = object()
    runner.speculator = speculator
    runner.model_state = SimpleNamespace(
        supports_mm_inputs=has_enc,
        encoder_runner=SimpleNamespace(has_cudagraph=lambda: has_enc),
    )

    def _capture():
        assert not ws_mgr._locked, "workspace must be unlocked during recapture"
        events.append("capture_model")
        mgr.graphs = {d: object() for d in mgr._capture_descs[MODES.FULL]}
        mgr._graphs_captured = True
        return 171798691

    runner.capture_model = _capture
    worker_cls = _load_cls_methods(
        "vllm_ascend/worker/worker.py", "NPUWorker", ("release_acl_graphs", "recapture_acl_graphs"), {}
    )
    worker = worker_cls()
    worker._kv_cache_suspended = False
    worker._extra_cleanup_pending = False
    worker.npugraph_memory_bytes = 0
    worker.model_runner = runner
    return worker, runner, mgr, ws_mgr, events, gc_state, fresh_pool, breakable_cls


def test_recapture_main_model_ordering_pool_and_worker_delegation():
    worker, _, mgr, ws_mgr, events, _, fresh_pool, breakable_cls = _build_harness(frozen_gc=True)
    old_graphs = dict(mgr.graphs)

    res = worker.recapture_acl_graphs(reset_global_pool=True)

    assert events == [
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
    assert res["cudagraph_mode"] == MODES.FULL_DECODE_ONLY
    assert res["released_graphs"] == 2
    assert res["recaptured_graphs"] == 2
    assert res["cleared_wrappers"] == 2
    assert res["pool_reset"] is True
    assert res["graph_memory_bytes"] == 171798691
    assert res["captured_token_counts"] == [2, 8]
    assert worker.npugraph_memory_bytes == 171798691
    assert mgr.pool is fresh_pool
    assert breakable_cls._all_instances[0].graph_pool is fresh_pool
    assert ws_mgr._locked is True
    assert mgr.hidden_states is None and mgr.aux_hidden_states == [] and mgr.intermediate_tensors is None
    assert all(mgr.graphs[d] is not old_graphs[d] for d in old_graphs)


def test_split_release_then_recapture_without_second_pool_reset():
    worker, _, mgr, _, events, _, _, _ = _build_harness()

    rel = worker.release_acl_graphs(reset_global_pool=True)
    assert rel == {
        "cudagraph_mode": MODES.FULL_DECODE_ONLY,
        "released_graphs": 2,
        "cleared_wrappers": 2,
        "pool_reset": True,
        "planned_descriptors": 2,
    }
    assert mgr.graphs == {} and not mgr._graphs_captured

    rec = worker.recapture_acl_graphs(reset_global_pool=False)
    assert rec["released_graphs"] == 0 and rec["recaptured_graphs"] == 2 and rec["pool_reset"] is False
    assert "reset_pool" in events[: events.index("capture_model")]
    assert events.count("reset_pool") == 1


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"mode": MODES.NONE},
        {"mode": MODES.PIECEWISE},
        {"mode": MODES.FULL},
        {"mode": MODES.FULL_AND_PIECEWISE},
        {"speculator": object()},
        {"has_enc": True},
    ],
)
def test_recapture_rejects_unsupported_modes_and_auxiliary_graphs(bad_kwargs):
    worker, _, _, _, _, _, _, _ = _build_harness(**bad_kwargs)
    with pytest.raises(NotImplementedError):
        worker.release_acl_graphs()
    with pytest.raises(NotImplementedError):
        worker.recapture_acl_graphs()


def test_recapture_guards_sleep_state_stale_handles_and_missing_descriptors():
    worker, runner, mgr, _, _, _, _, _ = _build_harness()
    worker._kv_cache_suspended = True
    with pytest.raises(RuntimeError, match="sleep mode"):
        worker.recapture_acl_graphs()
    worker._kv_cache_suspended = False

    stale_graphs = dict(mgr.graphs)
    runner.capture_model = lambda: (mgr.graphs.update(stale_graphs), setattr(mgr, "_graphs_captured", True), 0)[2]
    with pytest.raises(RuntimeError, match="stale graph handle"):
        worker.recapture_acl_graphs()

    runner.capture_model = lambda: (mgr.graphs.clear(), setattr(mgr, "_graphs_captured", True), 0)[2]
    with pytest.raises(RuntimeError, match="missing descriptors"):
        worker.recapture_acl_graphs()
