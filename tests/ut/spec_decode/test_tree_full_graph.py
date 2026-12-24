# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the MRV2 tree graph lifecycle, with no torch_npu imports."""

import ast
import runpy
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"
TREE = ROOT / "worker/v2/spec_decode/tree"


def host_code(path, *names, **bindings):
    module = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in module.body if getattr(n, "name", None) in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(nodes, []), str(path), "exec"), bindings)
    return NS(**bindings)


class Tensor(np.ndarray):
    def copy_(self, source):
        self[:] = source

    def zero_(self):
        self.fill(0)

    def data_ptr(self):
        return self.ctypes.data

    def stride(self):
        return self.strides


def tensor(n, value=0):
    return np.full(n, value, dtype=np.int64).view(Tensor)


def plan(rows, value=0):
    plan = dict(width=3, n_req=rows, n=3 * rows, mixed=False)
    for key in ("prefix", "counts"):
        plan[key] = tensor(rows, value)
    for key in ("start", "depths", "parent", "token_valid", "req_valid"):
        plan[key] = tensor(3 * rows, value)
    plan["ancestors"] = tensor((3 * rows, 2), value)
    return plan


def manager(capacity):
    api = host_code(TREE / "full_graph.py", "_binding", "GraphMetadata", "TreeTargetGraph", "TreeFullGraphManager")
    owner = api.TreeFullGraphManager(NS(target_query_len=3))
    table = tensor((capacity, 8))
    target = api.TreeTargetGraph.__new__(api.TreeTargetGraph)
    target.plan = plan(capacity)
    target.metadata = api.GraphMetadata(target.plan, (table,))
    desc = type("Desc", (), {"num_tokens": capacity * 3})()
    owner.pending = target
    owner.finish_target(desc)
    owner.capturing = False
    return owner, target, desc, table


@pytest.mark.parametrize("capacity", [1, 4])
def test_prefix_staging_shrink_idle_and_release(capacity):
    owner, target, desc, table = manager(capacity)
    for n in (capacity, 1, 0, capacity):
        batch = NS(is_dummy=not n, num_reqs=n, tree_plan=plan(n, 9))
        assert owner.prepare(batch, (table,), capture=not n, full=True)
        owner.stage(desc)
        assert owner.pending is None
        if n:
            assert batch.tree_graph is target
        for key, dst, scale in target.metadata.fields:
            np.testing.assert_array_equal(dst[: n * scale], batch.tree_plan[key])
            assert not dst[n * scale :].any()
    owner.release_graphs()
    owner.release_graphs()
    assert not owner.targets and owner.pending is None and not target.plan
    assert target.query is target.post is None


def test_reject_changed_table_and_truncated_replay():
    owner, _, desc, table = manager(2)
    batch = NS(is_dummy=False, num_reqs=2, tree_plan=plan(2))
    owner.prepare(batch, (table.copy(),), capture=False, full=True)
    with pytest.raises(RuntimeError, match="block table"):
        owner.stage(desc)
    batch.tree_plan["n"] -= 1
    owner.prepare(batch, (table,), capture=False, full=True)
    with pytest.raises(ValueError, match="truncated"):
        owner.stage(desc)


def test_mixed_phase_boundaries_and_prompt_placeholders():
    geometry = runpy.run_path(str(TREE / "mixed_batch.py"))["TreeMixedBatch"]
    batch = NS(
        num_reqs=3,
        num_tokens=10,
        query_start_loc_np=[0, 3, 7, 10, 999],
        num_draft_tokens_per_req=[2, 2, 2],
        is_prefilling_np=[False, True, False],
        prefill_len_np=[0, 10, 0],
        num_computed_prefill_tokens_np=[0, 8, 0],
    )
    phases = geometry.from_batch(batch, 2)
    assert phases.mixed and phases.linear_lengths == (0, 2, 0)
    for bad in ([], [0, 3, 10], [0, 3, 3, 10], [0, 3, 7, 11]):
        batch.query_start_loc_np = bad
        with pytest.raises(ValueError):
            geometry.from_batch(batch, 2)
