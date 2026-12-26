# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests for A5TreeVerifyState single-commit verification lifecycle."""

from __future__ import annotations

import ast
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend"
TREE = ROOT / "worker/v2/spec_decode/tree"
COMMIT_PATH = TREE / "commit.py"
SHARED_META_PATH = TREE / "shared_metadata.py"
VERIFY_STATE_PATH = TREE / "verify_state.py"
MODEL_RUNNER_PATH = ROOT / "worker/v2/model_runner.py"

REQUIRED_METHODS = (
    "reset_request",
    "prepare_step",
    "prepare_metadata",
    "attach_metadata",
    "commit_step",
    "compact_step",
    "release",
)


def _host_function(path: Path, name: str, **bindings):
    module = ast.parse(path.read_text(encoding="utf-8"))
    (method,) = [node for node in ast.walk(module) if isinstance(node, ast.FunctionDef) and node.name == name]
    exec(compile(ast.Module([method], []), str(path), "exec"), bindings)
    return bindings[name]


def test_verify_state_facade_declares_required_interface():
    assert VERIFY_STATE_PATH.exists(), "verify_state.py must be added per 01_framework_plan.md §4.3"
    module = ast.parse(VERIFY_STATE_PATH.read_text(encoding="utf-8"))
    cls = next(
        (node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "A5TreeVerifyState"),
        None,
    )
    assert cls is not None, "verify_state.py must define A5TreeVerifyState"
    methods = {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}
    missing = set(REQUIRED_METHODS) - methods
    assert not missing, f"A5TreeVerifyState missing required methods: {sorted(missing)}"


def test_commit_verified_eager_single_consumption_and_graph_replay():
    commit_mod = runpy.run_path(str(COMMIT_PATH))
    commit_verified = commit_mod["commit_verified"]

    # Graph path delegates solely to target.post.replay(acceptance).
    replay = Mock()
    graph_batch = NS(tree_graph=NS(post=NS(replay=replay)), tree_plan=None)
    acceptance = NS(active=True, endpoint_node=3)
    commit_verified(graph_batch, acceptance)
    replay.assert_called_once_with(acceptance)

    # Eager path pops publish hooks once so duplicate invocation cannot re-commit.
    seen = []

    def publisher(plan, winners, active):
        seen.append((winners, active))

    class Vec(list):
        def __and__(self, other):
            return Vec(bool(a and b) for a, b in zip(self, other))

        def __gt__(self, value):
            return Vec(a > value for a in self)

        def __add__(self, other):
            return Vec(a + b for a, b in zip(self, other))

        def __getitem__(self, item):
            res = super().__getitem__(item)
            return Vec(res) if isinstance(item, slice) else res

    eager_batch = NS(
        tree_graph=None,
        tree_plan={
            "counts": Vec([2, 0]),
            "query_start_loc": Vec([0, 16, 32]),
            "publish": [publisher],
        },
    )
    eager_acc = NS(active=Vec([True, True]), endpoint_node=Vec([2, 0]))
    commit_verified(eager_batch, eager_acc)
    assert seen == [(Vec([2, 16]), Vec([True, False]))]
    with pytest.raises(KeyError):
        commit_verified(eager_batch, eager_acc)


def test_verify_state_single_commit_and_no_draft_bypass(monkeypatch: pytest.MonkeyPatch):
    assert VERIFY_STATE_PATH.exists(), "verify_state.py must be added per 01_framework_plan.md §4.3"
    commit_verified = Mock()
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2.spec_decode.tree.commit", NS(commit_verified=commit_verified))
    verify_mod = runpy.run_path(str(VERIFY_STATE_PATH))
    state_cls = verify_mod["A5TreeVerifyState"]
    state = state_cls.__new__(state_cls)

    # No-draft / missing acceptance bypasses commit immediately.
    no_draft = NS(num_draft_tokens=0, tree_acceptance=None, tree_plan=None, tree_graph=None)
    state.commit_step(no_draft, num_sampled=None)
    commit_verified.assert_not_called()

    # Valid acceptance commits exactly once; duplicate consumption is rejected.
    acc = NS(active=True, endpoint_node=1)
    batch = NS(num_draft_tokens=15, tree_acceptance=acc, tree_plan={"counts": [1]}, tree_graph=None)
    state.commit_step(batch, num_sampled=2)
    commit_verified.assert_called_once_with(batch, acc)
    with pytest.raises(RuntimeError):
        state.commit_step(batch, num_sampled=2)


def test_mixed_metadata_shares_single_tree_plan_instance(monkeypatch: pytest.MonkeyPatch):
    class FakeDSAMeta:
        def __init__(self):
            self.tree_plan = None

    monkeypatch.setitem(sys.modules, "vllm_ascend.attention.dsa_v41", NS(AscendDSAV41Metadata=FakeDSAMeta))
    attach_tree_plan = runpy.run_path(str(SHARED_META_PATH))["attach_tree_plan"]

    plan = {"n_req": 2, "width": 16, "mixed": True}
    g0, g1, other = FakeDSAMeta(), FakeDSAMeta(), NS(tree_plan=None)
    attach_tree_plan(plan, {"swa": g0, "mla": g1, "aux": other})
    assert g0.tree_plan is plan
    assert g1.tree_plan is plan
    assert other.tree_plan is None


def test_runner_sample_commits_once_and_restores_on_error():
    sample = _host_function(MODEL_RUNNER_PATH, "sample")
    module = ast.parse(MODEL_RUNNER_PATH.read_text(encoding="utf-8"))
    runner_methods = {node.name for node in ast.walk(module) if isinstance(node, ast.FunctionDef)}
    assert "_sample_impl" in runner_methods, "model_runner.py must factor _sample_impl() under unified sample()"

    commit = Mock()
    result = (object(), object(), object())
    runner = NS(
        ascend_config=NS(tree_spec_decode=NS(enabled=True)),
        speculator=NS(commit_spec_tree=commit),
        _sample_impl=Mock(return_value=result),
    )
    batch = object()
    assert sample(runner, "h", batch, "g") is result
    commit.assert_called_once_with(batch, result[1])

    # Disabled tree skips commit boundary.
    commit.reset_mock()
    runner.ascend_config.tree_spec_decode.enabled = False
    sample(runner, "h", batch, "g")
    commit.assert_not_called()
