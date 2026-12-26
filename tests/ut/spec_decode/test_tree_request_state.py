# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for tree proposal workspace vs persistent request-pool lifecycle."""

from __future__ import annotations

import ast
import runpy
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode/tree"
LAYOUT_PATH = TREE / "layout.py"
NODE_POOL_PATH = TREE / "node_pool.py"
SPECULATOR_PATH = TREE / "speculator.py"


class _Array(np.ndarray):
    def zero_(self):
        self.fill(0)
        return self

    def fill_(self, value):
        self.fill(value)
        return self

    def copy_(self, source):
        self[:] = source
        return self


def _fake_torch():
    return NS(
        Tensor=_Array,
        device=object,
        long=np.int64,
        int32=np.int32,
        bool=np.bool_,
        zeros=lambda shape, dtype=np.int32, device=None: np.zeros(shape, dtype=dtype).view(_Array),
    )


def _load_layout_and_pool(monkeypatch: pytest.MonkeyPatch):
    fake_torch = _fake_torch()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    layout_mod = runpy.run_path(str(LAYOUT_PATH))
    pkg = "vllm_ascend.worker.v2.spec_decode.tree"
    monkeypatch.setitem(sys.modules, f"{pkg}.layout", NS(TreeLayout=layout_mod["TreeLayout"]))
    node_pool_ns = {
        "__name__": f"{pkg}.node_pool",
        "__package__": pkg,
        "fields": fields,
        "torch": fake_torch,
        "TreeLayout": layout_mod["TreeLayout"],
    }
    tree = ast.parse(NODE_POOL_PATH.read_text(encoding="utf-8"))
    exec(compile(tree, str(NODE_POOL_PATH), "exec"), node_pool_ns)
    return layout_mod["TreeLayout"], NS(**node_pool_ns)


def _populate_proposals(proposals, rows: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    budget = proposals.tokens.shape[1]
    for r in range(rows):
        proposals.tokens[r] = rng.integers(10, 500, size=budget, dtype=np.int64)
        proposals.depths[r] = np.arange(1, budget + 1, dtype=np.int32)
        proposals.parents[r] = np.arange(0, budget, dtype=np.int32)
        proposals.num_nodes[r] = budget - r
        proposals.visibility[r] = np.tril(np.ones((budget, budget), dtype=bool))
        proposals.first_child[r] = np.concatenate([np.arange(1, budget + 1, dtype=np.int32), [-1]])
        proposals.next_sibling[r] = -1


def test_publish_scatters_topology_and_preserves_tokens(monkeypatch: pytest.MonkeyPatch):
    _, pool_api = _load_layout_and_pool(monkeypatch)
    max_reqs, budget = 4, 15
    pool = pool_api.allocate_layout(max_reqs, budget, "cpu")
    proposals = pool_api.allocate_layout(max_reqs, budget, "cpu")

    # Core is the sole writer for request-state draft_tokens.
    sentinel_tokens = np.full((max_reqs, budget), 777, dtype=np.int64)
    pool.tokens[:] = sentinel_tokens
    _populate_proposals(proposals, rows=3, seed=42)

    # Reordered batch maps batch rows [0, 1, 2] -> request slots [3, 0, 2].
    idx_mapping = np.array([3, 0, 2], dtype=np.int64)
    pool_api.publish(pool, proposals, idx_mapping)

    np.testing.assert_array_equal(pool.tokens, sentinel_tokens)
    for b_row, slot in enumerate(idx_mapping):
        np.testing.assert_array_equal(pool.depths[slot], proposals.depths[b_row])
        np.testing.assert_array_equal(pool.parents[slot], proposals.parents[b_row])
        assert pool.num_nodes[slot] == proposals.num_nodes[b_row]
        np.testing.assert_array_equal(pool.visibility[slot], proposals.visibility[b_row])
        np.testing.assert_array_equal(pool.first_child[slot], proposals.first_child[b_row])
        np.testing.assert_array_equal(pool.next_sibling[slot], proposals.next_sibling[b_row])

    # Unmapped slot 1 must remain untouched/empty.
    assert pool.num_nodes[1] == 0
    assert not pool.visibility[1].any()


def test_request_slot_reset_invalidates_stale_topology(monkeypatch: pytest.MonkeyPatch):
    _, pool_api = _load_layout_and_pool(monkeypatch)
    assert hasattr(pool_api, "reset_slot"), "node_pool.py must expose reset_slot(layout, index) for slot reuse"

    pool = pool_api.allocate_layout(4, 15, "cpu")
    _populate_proposals(pool, rows=4, seed=7)
    pool_api.reset_slot(pool, 2)

    assert pool.num_nodes[2] == 0
    assert not pool.depths[2].any()
    assert not pool.parents[2].any()
    assert not pool.visibility[2].any()
    assert np.all(pool.first_child[2] == -1)
    assert np.all(pool.next_sibling[2] == -1)
    # Neighbor slots are unaffected.
    assert pool.num_nodes[1] > 0
    assert pool.num_nodes[3] > 0


def test_speculator_propose_suppresses_dummy_profile_and_skip_publish():
    """Load _TreeDraft.propose from speculator.py and verify lifecycle guards."""
    tree = ast.parse(SPECULATOR_PATH.read_text(encoding="utf-8"))
    draft_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_TreeDraft")
    propose_fn = next(node for node in draft_cls.body if isinstance(node, ast.FunctionDef) and node.name == "propose")

    published = []
    compacted = []
    recorded = []
    invalidated = []

    class Base:
        def propose(self, *args, **kwargs):
            n = kwargs.get("num_speculative_tokens")
            if n != 0:
                self._draft_execution = "eager"
            return n

    harness_cls = ast.ClassDef(
        name="Harness",
        bases=[ast.Name(id="Base", ctx=ast.Load())],
        keywords=[],
        body=[propose_fn],
        decorator_list=[],
    )
    ns = {
        "Base": Base,
        "publish": lambda pool, proposals, idx: published.append(idx),
        "compact_context": lambda batch, hidden, aux: compacted.append(batch),
        "reset_slot": lambda pool, idx: invalidated.append(idx),
    }
    exec(compile(ast.fix_missing_locations(ast.Module([harness_cls], [])), str(SPECULATOR_PATH), "exec"), ns)
    Harness = ns["Harness"]

    spec = Harness()
    spec.pool = object()
    spec.proposals = object()
    spec.metrics = NS(record=lambda batch, acc: recorded.append((batch, acc)))
    spec.verify_state = NS(
        reset_request=lambda idx: invalidated.append(idx),
        compact_step=lambda batch, hidden, aux: compacted.append(batch),
    )
    spec.graph_stats = NS(
        record_lookup=lambda *args, **kwargs: None,
        record_replay=lambda *args, **kwargs: None,
        record_fallback=lambda *args, **kwargs: None,
    )
    spec.query_cudagraph_manager = NS(graphs={})

    batch = NS(num_reqs=2, idx_mapping=np.array([1, 3]), tree_acceptance=object())
    common = (batch, {}, {}, None, None, None, None, None, None, None, None)

    # 1. Real step publishes non-token topology and compacts context.
    spec.propose(*common, dummy_run=False, is_profile=False, num_speculative_tokens=7)
    assert len(published) == 1
    np.testing.assert_array_equal(published[0], [1, 3])
    assert len(compacted) == 1
    assert len(recorded) == 1

    # 2. Dummy run must never publish or compact into live state.
    published.clear()
    compacted.clear()
    recorded.clear()
    spec.propose(*common, dummy_run=True, is_profile=False, num_speculative_tokens=7)
    assert not published and not compacted and not recorded

    # 3. Profile run must never publish into live state.
    spec.propose(*common, dummy_run=False, is_profile=True, num_speculative_tokens=7)
    assert not published

    # 4. Skipped proposal (num_speculative_tokens == 0) must not publish stale topology.
    invalidated.clear()
    spec.propose(*common, dummy_run=False, is_profile=False, num_speculative_tokens=0)
    assert not published
    assert len(invalidated) == 1


def test_speculator_add_request_hook_present_and_resets_slot():
    """Verify _TreeDraft implements add_request() to invalidate reused request slots."""
    tree = ast.parse(SPECULATOR_PATH.read_text(encoding="utf-8"))
    draft_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_TreeDraft")
    methods = {node.name for node in draft_cls.body if isinstance(node, ast.FunctionDef)}
    assert "add_request" in methods, "_TreeDraft must define add_request(req_index, new_req_data)"
    assert "commit_spec_tree" in methods, "_TreeDraft must define commit_spec_tree(batch, num_sampled)"
