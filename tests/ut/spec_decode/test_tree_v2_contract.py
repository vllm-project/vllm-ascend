# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests pinning V2 runner/speculator interfaces and invariants."""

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
CORE_RUNNER = Path(__file__).resolve().parents[4] / "vllm/vllm/v1/worker/gpu/model_runner.py"
TREE = DST / "worker/v2/spec_decode/tree"

MODEL_RUNNER_PATH = DST / "worker/v2/model_runner.py"
INPUT_BATCH_PATH = DST / "worker/v2/input_batch.py"
ASCEND_CONFIG_PATH = DST / "ascend_config.py"
TREE_CONFIG_PATH = DST / "tree_config.py"
DSPARK_SPEC_PATH = DST / "worker/v2/spec_decode/dspark/speculator.py"
TREE_SPEC_PATH = TREE / "speculator.py"
DRAFT_TOKENS_PATH = TREE / "draft_tokens.py"
COMMIT_PATH = TREE / "commit.py"
CHAIN_PACK_PATH = TREE / "chain_pack.py"
REJECTION_PATH = TREE / "rejection_sampler.py"
TRANSPORT_PATH = TREE / "transport.py"


def _find_method(path: Path, method_name: str, class_name: str | None = None) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if class_name is None:
        return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == method_name)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)


def _arg_names(fn: ast.FunctionDef) -> list[str]:
    return [arg.arg for arg in fn.args.args]


def _host_function(path: Path, name: str, **bindings):
    fn = _find_method(path, name)
    exec(compile(ast.Module([fn], []), str(path), "exec"), bindings)
    return bindings[name]


def test_execute_model_signature_preserves_num_dummy_reqs():
    dst_args = _arg_names(_find_method(MODEL_RUNNER_PATH, "execute_model", "NPUModelRunner"))
    assert "num_dummy_reqs" in dst_args
    assert dst_args.index("context_len") < dst_args.index("num_dummy_reqs") < dst_args.index("valid_dummy_state_slots")
    assert "randomize_inputs" in dst_args

    if CORE_RUNNER.exists():
        core_args = _arg_names(_find_method(CORE_RUNNER, "execute_model", "GPUModelRunner"))
        assert dst_args == core_args


def test_prepare_inputs_and_sample_signatures_match_core():
    prep_args = _arg_names(_find_method(MODEL_RUNNER_PATH, "prepare_inputs", "NPUModelRunner"))
    assert prep_args == ["self", "scheduler_output", "batch_req_state", "batch_desc", "num_active_loras"]

    sample_args = _arg_names(_find_method(MODEL_RUNNER_PATH, "sample", "NPUModelRunner"))
    assert sample_args == ["self", "hidden_states", "input_batch", "grammar_output"]


def test_dspark_set_attn_and_tree_propose_signatures():
    set_attn_fn = _find_method(DSPARK_SPEC_PATH, "set_attn", "AscendDSparkSpeculator")
    set_attn_args = _arg_names(set_attn_fn)
    assert set_attn_args == [
        "self",
        "model_state",
        "kv_cache_config",
        "block_tables",
        "target_input_buffers",
        "target_attn_groups",
        "kernel_block_sizes",
    ]
    # kernel_block_sizes must remain required (no default value).
    assert not set_attn_fn.args.defaults

    propose_args = _arg_names(_find_method(TREE_SPEC_PATH, "propose", "_TreeDraft"))
    for required in (
        "input_batch",
        "dp_sync_state",
        "dummy_run",
        "skip_attn_for_dummy_run",
        "mm_inputs",
        "is_profile",
        "num_speculative_tokens",
    ):
        assert required in propose_args


def test_dimension_contract_b15_k8():
    shape_cls = runpy.run_path(str(TREE / "shape.py"))["TreeShape"]
    shape = shape_cls(depth=7, budget=15, topk=8)
    assert shape.depth == 7
    assert shape.budget == 15
    assert shape.topk == 8
    assert shape.target_query_len == 16
    assert shape.validate_selected_nodes(15) == 15
    with pytest.raises(ValueError):
        shape.validate_selected_nodes(16)


def test_tree_spec_decode_and_alias_config_contract():
    config_cls = runpy.run_path(str(TREE_CONFIG_PATH))["TreeSpecDecodeConfig"]
    cfg = config_cls.parse({"enabled": True, "budget": 15, "topk": 8})
    cfg.validate_backend(NS(method="dspark", num_speculative_tokens=7))
    with pytest.raises(ValueError):
        cfg.validate_backend(NS(method="dspark", num_speculative_tokens=16))

    ascend_src = ASCEND_CONFIG_PATH.read_text(encoding="utf-8")
    assert "tree_spec_decode" in ascend_src
    tree = ast.parse(ascend_src)
    has_alias = any(
        isinstance(node, ast.Constant) and node.value == "tree_spec_config"
        for node in ast.walk(tree)
    )
    if has_alias:
        # When alias support is enabled, both keys must resolve to the same schema.
        assert "TreeSpecDecodeConfig.parse" in ascend_src
    else:
        # Schema rejects unknown keys so a typo can never be silently ignored.
        with pytest.raises(ValueError):
            config_cls.parse({"tree_spec_config": {"enabled": True, "budget": 15, "topk": 8}})


def test_configure_tree_sampling_passes_async_scheduling_and_keeps_k(monkeypatch: pytest.MonkeyPatch):
    configure = _host_function(MODEL_RUNNER_PATH, "_configure_tree_sampling")
    shape = runpy.run_path(str(TREE / "shape.py"))["TreeShape"](7, 15, 8)
    rejection = Mock()
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler",
        NS(TreeRejectionSampler=rejection),
    )
    runner = NS(
        ascend_config=NS(tree_spec_decode=NS(enabled=True)),
        speculator=NS(tree_shape=shape),
        speculative_config=NS(num_speculative_tokens=7),
        scheduler_config=NS(async_scheduling=True),
        num_speculative_steps=7,
        decode_query_len=8,
        sampler=NS(num_speculative_tokens=8),
        structured_outputs_worker=NS(mask_stride=8),
        batch_sharder=object(),
        device="cpu",
    )
    configure(runner)
    assert runner.decode_query_len == 16
    assert runner.structured_outputs_worker.mask_stride == 16
    assert runner.sampler.num_speculative_tokens == 16
    assert runner.num_speculative_steps == 7
    assert runner.batch_sharder is None
    rejection.assert_called_once_with(
        runner.sampler,
        runner.speculative_config,
        "cpu",
        async_scheduling=True,
    )


def test_input_batch_declares_tree_lifecycle_fields():
    tree = ast.parse(INPUT_BATCH_PATH.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendInputBatch")
    annotated = {
        node.target.id
        for node in cls.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    for field_name in ("tree_layout", "tree_plan", "tree_graph", "tree_acceptance"):
        assert field_name in annotated, f"AscendInputBatch must declare optional field {field_name}"


@pytest.mark.parametrize(("width", "expected"), [(0, 0), (1, 1), (3, 3), (7, 15)])
def test_context_only_and_short_draft_publication_bounds(width: int, expected: int):
    class BaseHandler:
        def set_draft_tokens(self, batch, tokens):
            self.published = tokens

    old_torch = sys.modules.get("torch")
    old_utils = sys.modules.get("vllm.v1.worker.gpu.spec_decode.utils")
    sys.modules["torch"] = Mock()
    sys.modules["vllm.v1.worker.gpu.spec_decode.utils"] = NS(DraftTokensHandler=BaseHandler)
    try:
        cls = runpy.run_path(str(DRAFT_TOKENS_PATH))["TreeDraftTokensHandler"]
    finally:
        if old_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = old_torch
        if old_utils is None:
            sys.modules.pop("vllm.v1.worker.gpu.spec_decode.utils", None)
        else:
            sys.modules["vllm.v1.worker.gpu.spec_decode.utils"] = old_utils

    shape = runpy.run_path(str(TREE / "shape.py"))["TreeShape"](7, 15, 8)
    handler = cls.__new__(cls)
    handler.speculator = NS(tree_shape=shape, tree_builder=NS(num_selected_nodes=15))
    tokens = np.arange(30).reshape(2, 15)
    handler.req_states = NS(draft_tokens=tokens)
    batch = NS(idx_mapping=[1, 0])
    handler.set_draft_tokens(batch, tokens[batch.idx_mapping, :width])
    np.testing.assert_array_equal(handler.published, tokens[batch.idx_mapping, :expected])


def test_single_cursor_update_and_no_decode_d2h_sync():
    """Framework tree modules must never mutate num_computed_tokens or add D2H syncs."""
    for path in (COMMIT_PATH, CHAIN_PACK_PATH, REJECTION_PATH, TREE_SPEC_PATH, TRANSPORT_PATH):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "num_computed_tokens", (
                    f"{path.name} must not modify num_computed_tokens; core input_batch owns the single update"
                )
                assert node.attr not in {"item", "tolist", "cpu"}, (
                    f"{path.name} must not introduce decode-path D2H sync .{node.attr}()"
                )
