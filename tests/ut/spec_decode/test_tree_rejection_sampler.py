# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for TreeRejectionSampler semantics, async D2D clone, and no-commit boundary."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

TREE = Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode/tree"
SAMPLER_PATH = TREE / "rejection_sampler.py"
ACCEPTANCE_PATH = TREE / "acceptance.py"


def test_rejection_sampler_ast_contract():
    """Verify async_scheduling kwonly arg and removal of internal commit_verified()."""
    source = SAMPLER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TreeRejectionSampler")
    init_fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    kwonly_names = [arg.arg for arg in init_fn.args.kwonlyargs]
    assert "async_scheduling" in kwonly_names, (
        "TreeRejectionSampler.__init__ must require keyword-only async_scheduling"
    )
    assert "commit_verified" not in source, (
        "TreeRejectionSampler must not call commit_verified internally; commit belongs to speculator.commit_spec_tree"
    )
    call_fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__call__")
    call_args = [arg.arg for arg in call_fn.args.args]
    assert "draft_logits" in call_args and "num_drafts" in call_args


def _load_cpu_sampler_modules(monkeypatch: pytest.MonkeyPatch, torch_mod):
    class BaseRejectionSampler:
        def __init__(self, sampler, spec_config, device):
            self.sampler = sampler
            self.spec_config = spec_config
            self.num_speculative_steps = spec_config.num_speculative_tokens

    class FakeSamplerOutput:
        def __init__(self, sampled_token_ids, logprobs_tensors, num_nans, num_sampled, num_rejected):
            self.sampled_token_ids = sampled_token_ids
            self.logprobs_tensors = logprobs_tensors
            self.num_nans = num_nans
            self.num_sampled = num_sampled
            self.num_rejected = num_rejected

    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.input_batch", NS(InputBatch=object))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.metrics.logits", NS(get_num_nans=lambda _: None))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.sample.output", NS(SamplerOutput=FakeSamplerOutput))
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.worker.gpu.spec_decode.rejection_sampler",
        NS(RejectionSampler=BaseRejectionSampler),
    )

    import importlib.util

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, mod)
        spec.loader.exec_module(mod)
        return mod

    acc_mod = _load("vllm_ascend.worker.v2.spec_decode.tree.acceptance", ACCEPTANCE_PATH)
    layout_mod = _load("vllm_ascend.worker.v2.spec_decode.tree.layout", TREE / "layout.py")
    sampler_mod = _load("vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler", SAMPLER_PATH)
    return acc_mod, layout_mod, sampler_mod


def _make_b15_k7_tree(torch, layout_mod, rows: int = 1):
    """Build a 15-node, depth-7 tree with a branch at root (node 1 vs sibling 2)."""
    budget = 15
    tokens = torch.zeros((rows, budget), dtype=torch.long)
    depths = torch.zeros((rows, budget), dtype=torch.int32)
    parents = torch.zeros((rows, budget), dtype=torch.int32)
    # Chain A: 1->3->5->7->9->11->13 (depth 1..7, tokens 101..107)
    # Chain B: 2->4->6->8->10->12->14 (depth 1..7, tokens 201..207)
    # Extra leaf under 2: 15 (depth 2, token 299)
    chain_a = [1, 3, 5, 7, 9, 11, 13]
    chain_b = [2, 4, 6, 8, 10, 12, 14]
    for r in range(rows):
        prev_a = 0
        for d, node in enumerate(chain_a, start=1):
            tokens[r, node - 1] = 100 + d
            depths[r, node - 1] = d
            parents[r, node - 1] = prev_a
            prev_a = node
        prev_b = 0
        for d, node in enumerate(chain_b, start=1):
            tokens[r, node - 1] = 200 + d
            depths[r, node - 1] = d
            parents[r, node - 1] = prev_b
            prev_b = node
        tokens[r, 14] = 299
        depths[r, 14] = 2
        parents[r, 14] = 2

    layout = layout_mod.TreeLayout(
        tokens=tokens,
        depths=depths,
        parents=parents,
        num_nodes=torch.full((rows,), budget, dtype=torch.int32),
        visibility=torch.zeros((rows, budget, budget), dtype=torch.bool),
        first_child=torch.full((rows, budget + 1), -1, dtype=torch.int32),
        next_sibling=torch.full((rows, budget + 1), -1, dtype=torch.int32),
    )
    layout_mod.finalize_tree_layout_torch(
        layout,
        tokens.clone(),
        depths.clone(),
        parents.clone().to(torch.long),
        budget,
    )
    return layout


def test_greedy_tree_reject_all_acceptance_cases(monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    acc_mod, layout_mod, sampler_mod = _load_cpu_sampler_modules(monkeypatch, torch)

    k, budget = 7, 15
    width = budget + 1
    # 5 rows: root-only, sibling-partial(3), full-depth-bonus(7), inactive, truncated(node<=2)
    rows = 5
    tree = _make_b15_k7_tree(torch, layout_mod, rows=rows)
    target = torch.full((rows * width,), 999, dtype=torch.long)

    # Row 0: root-only (target emits 999, matches neither 101 nor 201).
    # Row 1: sibling B partial prefix depth 3 -> 201, 202, 203, then mismatch 888.
    target[1 * width + 0] = 201
    target[1 * width + 2] = 202
    target[1 * width + 4] = 203
    target[1 * width + 6] = 888
    # Row 2: chain A full depth 7 + bonus 777.
    chain_a = [0, 1, 3, 5, 7, 9, 11, 13]
    for step, node in enumerate(chain_a):
        target[2 * width + node] = (101 + step) if step < k else 777
    # Row 3: inactive row.
    # Row 4: truncated verified_nodes=2, matches 201 at root, tries 202 at node 2 (node 4 excluded!).
    target[4 * width + 0] = 201
    target[4 * width + 2] = 202

    cu = torch.arange(rows + 1, dtype=torch.int32) * width
    verified = torch.tensor([15, 15, 15, 15, 2], dtype=torch.int32)
    active = torch.tensor([True, True, True, False, True], dtype=torch.bool)
    sampled = torch.empty((rows, k + 1), dtype=torch.long)
    acc = acc_mod.TreeAcceptance(
        path_node_ids=torch.empty((rows, k), dtype=torch.long),
        num_sampled=torch.empty(rows, dtype=torch.int32),
        num_accepted=torch.empty(rows, dtype=torch.int32),
        endpoint_node=torch.empty(rows, dtype=torch.long),
        active=active,
    )
    sampler_mod.greedy_tree_reject_torch(tree, target, cu, verified, sampled, acc)

    assert acc.num_accepted.tolist() == [0, 3, 7, 0, 1]
    assert acc.num_sampled.tolist() == [1, 4, 8, 0, 2]
    assert acc.endpoint_node.tolist() == [0, 6, 13, 0, 2]
    assert sampled[0, 0].item() == 999
    assert sampled[1, :4].tolist() == [201, 202, 203, 888]
    assert sampled[2, :8].tolist() == [101, 102, 103, 104, 105, 106, 107, 777]
    assert torch.all(sampled[3] == -1)
    assert torch.all(acc.path_node_ids[3] == -1)
    assert acc.path_node_ids[4, :2].tolist() == [2, -1]
    assert sampled[4, :2].tolist() == [201, 202]


def test_tree_acceptance_endpoint_is_last_position_not_max_id(monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    acc_mod, _, _ = _load_cpu_sampler_modules(monkeypatch, torch)
    # Non-monotonic node IDs: path visits node 12 then node 3.
    path = torch.tensor([[12, 3, -1, -1]], dtype=torch.long)
    num_sampled = torch.tensor([3], dtype=torch.int32)
    acc = acc_mod.TreeAcceptance.from_path(path, num_sampled)
    assert acc.num_accepted.tolist() == [2]
    assert acc.endpoint_node.tolist() == [3]


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_rejection_sampler_async_d2d_clone_lifetime(monkeypatch: pytest.MonkeyPatch, async_scheduling: bool):
    torch = pytest.importorskip("torch")
    _, layout_mod, sampler_mod = _load_cpu_sampler_modules(monkeypatch, torch)

    # With 4 query/logit rows (verified_nodes=3), chain A nodes 1 (101) and 3 (102)
    # are both eligible: accept 101 -> 102, reject at node 3 (target=999).
    target_tokens = torch.tensor([101, 102, 999, 999], dtype=torch.long)
    base_sampler = NS(
        compute_nans=False,
        req_states=NS(prefill_len=NS(gpu=torch.tensor([1], dtype=torch.int32))),
        get_logprobs_dims=lambda _: None,
        sample=Mock(return_value=(target_tokens, None)),
    )
    spec_cfg = NS(num_speculative_tokens=7)
    rej = sampler_mod.TreeRejectionSampler(base_sampler, spec_cfg, torch.device("cpu"), async_scheduling=async_scheduling)

    tree = _make_b15_k7_tree(torch, layout_mod, rows=1)
    batch = NS(
        num_reqs=1,
        tree_layout=tree,
        cu_num_logits=torch.tensor([0, 4], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        seq_lens=torch.tensor([10], dtype=torch.int32),
        idx_mapping=torch.tensor([0], dtype=torch.long),
        idx_mapping_np=[0],
        expanded_idx_mapping=None,
        positions=torch.arange(4, dtype=torch.long),
        logits_indices=torch.arange(4, dtype=torch.long),
        input_ids=torch.zeros(4, dtype=torch.long),
        expanded_local_pos=None,
        seq_lens_cpu_upper_bound=torch.tensor([10], dtype=torch.int32),
    )
    logits = torch.zeros((4, 16), dtype=torch.float32)

    with pytest.raises(ValueError, match="Early draft exit"):
        rej(logits, batch, num_drafts=torch.tensor([1]))

    out1 = rej(logits, batch)
    assert out1.num_sampled.tolist() == [3]
    assert out1.num_rejected.tolist() == [1]  # 4 logits - 3 sampled = 1 rejected

    # Overwrite verifier reusable scratch on the next step.
    saved_sampled = out1.sampled_token_ids.clone()
    saved_count = out1.num_sampled.clone()
    base_sampler.sample.return_value = (torch.tensor([999, 999, 999, 999], dtype=torch.long), None)
    _ = rej(logits, batch)

    if async_scheduling:
        assert torch.equal(out1.sampled_token_ids, saved_sampled)
        assert torch.equal(out1.num_sampled, saved_count)
    else:
        assert out1.sampled_token_ids.data_ptr() == rej._sampled_buf[:1].data_ptr()
        assert out1.num_sampled.data_ptr() == rej._result_buf.num_sampled[:1].data_ptr()
