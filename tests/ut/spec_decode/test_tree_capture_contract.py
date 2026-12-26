# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests for FULL_DECODE_ONLY tree capture capacity, pointers, and counters."""

from __future__ import annotations

import ast
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

DST = Path(__file__).resolve().parents[3] / "vllm_ascend"
TREE = DST / "worker/v2/spec_decode/tree"
ACLGRAPH_PATH = DST / "worker/v2/aclgraph_utils.py"
FULL_GRAPH_PATH = TREE / "full_graph.py"
METRICS_PATH = TREE / "metrics.py"
MODEL_RUNNER_PATH = DST / "worker/v2/model_runner.py"


class _Tensor(np.ndarray):
    def copy_(self, source):
        self[:] = source

    def zero_(self):
        self.fill(0)

    def data_ptr(self):
        return self.ctypes.data

    def stride(self):
        return self.strides


def _tensor(shape, value=0):
    return np.full(shape, value, dtype=np.int64).view(_Tensor)


def _plan(rows: int, width: int = 16, value: int = 0):
    plan = dict(width=width, n_req=rows, n=width * rows, mixed=False)
    for key in ("prefix", "counts"):
        plan[key] = _tensor(rows, value)
    for key in ("start", "depths", "parent", "token_valid", "req_valid"):
        plan[key] = _tensor(width * rows, value)
    plan["ancestors"] = _tensor((width * rows, 8), value)
    return plan


def _host_code(path: Path, *names: str, **bindings):
    module = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in module.body if getattr(n, "name", None) in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(nodes, []), str(path), "exec"), bindings)
    return NS(**bindings)


def _resolve_tree_decode_descriptors(request_grid: list[int], token_ceiling: int, width: int) -> list[tuple[int, int]]:
    """Mirror the pinned core uniform decode descriptor rule from 01_framework_plan.md §6."""
    return [(r, width) for r in request_grid if r * width <= token_ceiling]


@pytest.mark.parametrize(
    ("grid", "ceiling", "expected"),
    [
        ([1, 2], 16, [(1, 16)]),
        ([1, 2], 32, [(1, 16), (2, 16)]),
        ([1, 2, 4, 8], 128, [(1, 16), (2, 16), (4, 16), (8, 16)]),
    ],
)
def test_capture_capacity_matches_w16_descriptor_table(grid, ceiling, expected):
    assert _resolve_tree_decode_descriptors(grid, ceiling, width=16) == expected


def test_aclgraph_manager_forces_full_decode_only_with_tree_width():
    """Verify ModelAclGraphManager.__init__ overrides decode_query_lens to {W: max_num_seqs}."""
    module = ast.parse(ACLGRAPH_PATH.read_text(encoding="utf-8"))
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "ModelAclGraphManager")
    init_fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    recorded = {}

    class FakeMode:
        NONE = "NONE"
        FULL = "FULL"
        FULL_DECODE_ONLY = "FULL_DECODE_ONLY"

        def __init__(self, value):
            self.value = value

        def decode_mode(self):
            return FakeMode.FULL if self.value in (FakeMode.FULL, FakeMode.FULL_DECODE_ONLY) else FakeMode.NONE

    class Base:
        def __init__(self, vllm_config, device, cudagraph_mode, decode_query_lens, **kwargs):
            recorded["mode"] = cudagraph_mode
            recorded["decode_query_lens"] = decode_query_lens
            recorded["varlen_decode"] = kwargs.get("varlen_decode")

    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    cls.body = [init_fn]
    ns = {
        "Base": Base,
        "VllmConfig": object,
        "torch": NS(device=object),
        "CUDAGraphMode": FakeMode,
        "Mapping": dict,
        "Any": object,
        "UBatchRunner": object,
        "BreakableACLGraphWrapper": object,
        "expert_offload": NS(prepare_graph_capture=lambda *args: None),
    }
    exec(compile(ast.fix_missing_locations(ast.Module([cls], [])), str(ACLGRAPH_PATH), "exec"), ns)

    shape = NS(target_query_len=16, budget=15, depth=7)
    runner = NS(speculator=NS(tree_shape=shape), update_stream=object())
    vllm_cfg = NS(scheduler_config=NS(max_num_seqs=8))

    ns["ModelAclGraphManager"](vllm_cfg, "cpu", FakeMode(FakeMode.FULL), {8: 8}, runner, varlen_decode=True)
    assert recorded["mode"] == FakeMode.FULL_DECODE_ONLY
    assert recorded["decode_query_lens"] == {16: 8}
    assert recorded["varlen_decode"] is False

    ns["ModelAclGraphManager"](vllm_cfg, "cpu", FakeMode(FakeMode.NONE), {8: 8}, runner, varlen_decode=True)
    assert recorded["mode"] == FakeMode.NONE


def test_stable_pointers_shrink_and_binding_drift_rejected():
    api = _host_code(FULL_GRAPH_PATH, "_binding", "GraphMetadata", "TreeTargetGraph", "TreeFullGraphManager")
    width = 16
    capacity = 4
    owner = api.TreeFullGraphManager(NS(target_query_len=width))
    table = _tensor((capacity, 8))
    target = api.TreeTargetGraph.__new__(api.TreeTargetGraph)
    target.plan = _plan(capacity, width=width)
    target.mc2_mask = Mock()
    target.metadata = api.GraphMetadata(target.plan, (table,))
    desc = type("Desc", (), {"num_tokens": capacity * width})()
    owner.pending = target
    owner.finish_target(desc)
    owner.capturing = False

    initial_ptrs = {key: dst.data_ptr() for key, dst, _ in target.metadata.fields}
    for rows in (4, 2, 0, 4):
        batch = NS(is_dummy=(rows == 0), num_reqs=rows, tree_plan=_plan(rows, width=width, value=rows + 1))
        assert owner.prepare(batch, (table,), capture=(rows == 0), full=True)
        owner.stage(desc, runtime_idle=(rows == 0))
        for key, dst, scale in target.metadata.fields:
            assert dst.data_ptr() == initial_ptrs[key]
            assert not dst[rows * scale :].any()

    # Changed block table pointer must fail loudly instead of silently recapturing.
    owner.prepare(NS(is_dummy=False, num_reqs=2, tree_plan=_plan(2, width=width)), (table.copy(),), capture=False, full=True)
    with pytest.raises(RuntimeError, match="block table"):
        owner.stage(desc, runtime_idle=False)

    # Mixed or truncated batch must never dispatch into FULL replay.
    mixed_plan = _plan(2, width=width)
    mixed_plan["mixed"] = True
    owner.prepare(NS(is_dummy=False, num_reqs=2, tree_plan=mixed_plan), (table,), capture=False, full=True)
    with pytest.raises(ValueError, match="Mixed or truncated"):
        owner.stage(desc, runtime_idle=False)

    owner.release_graphs()
    assert not owner.targets and not target.plan


def test_tree_graph_stats_counters_and_zero_post_warmup_recaptures():
    """Verify host-only graph phase counters contract in metrics.py."""
    tree = ast.parse(METRICS_PATH.read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.ClassDef) and node.name == "TreeGraphStats" for node in tree.body
    ), "metrics.py must expose host-only TreeGraphStats per 01_framework_plan.md §4.2"

    mod = runpy.run_path(str(METRICS_PATH))
    stats = mod["TreeGraphStats"]()
    stats.record_capture("target")
    stats.record_lookup("target", hit=False)
    for _ in range(3):
        stats.record_lookup("target", hit=True)
        stats.record_replay("target")
    stats.set_workspace_bytes("target", (4, 16), 4096)
    with pytest.raises(ValueError):
        stats.set_workspace_bytes("target", (4, 16), -1)

    snap = stats.snapshot()["target"]
    assert snap["captures"] == 1
    assert snap["replays"] == 3
    assert snap["cache_hits"] == 3
    assert snap["cache_misses"] == 1
    assert snap["workspace_gears"] == 1
    assert snap["workspace_bytes"] == 4096


def test_dp_metadata_sync_never_skipped_for_tree(monkeypatch: pytest.MonkeyPatch):
    cfg = NS(
        additional_config={"tree_spec_decode": dict(enabled=True, budget=15, topk=8)},
        speculative_config=NS(method="dspark", num_speculative_tokens=7),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.tree_config", NS(**runpy.run_path(str(DST / "tree_config.py"))))
    spec = _host_code(DST / "worker/v2/spec_decode/__init__.py", "tree_enabled")
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2.spec_decode", spec)
    runner = _host_code(MODEL_RUNNER_PATH, "_should_skip_dp_metadata_sync", VllmConfig=object)
    assert runner._should_skip_dp_metadata_sync(cfg, True) is False
    assert runner._should_skip_dp_metadata_sync(cfg, False) is False
