# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for skipping the per-step copy of the sequence lengths to the host.

``NPUModelRunner`` skips the copy while GLM-5.3-Flash decodes with its MTP draft.
``model_runner.py`` imports the NPU runtime, so the guard is loaded from its source file by
path and run on a stand-in runner:

- ``_can_skip_spec_cpu_length_sync()`` and the eligibility check it calls;
- the sharded-prefill input of the KPool indexer in ``indexer_kpool.py``, which must read the
  exact lengths from the device because the host copy may only hold an upper bound.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_RUNNER_SOURCE = REPO_ROOT / "vllm_ascend" / "worker" / "v2" / "model_runner.py"
INDEXER_KPOOL_SOURCE = REPO_ROOT / "vllm_ascend" / "attention" / "indexer_kpool.py"
RUNNER_CLASS = "NPUModelRunner"
GUARD = "_can_skip_spec_cpu_length_sync"
ELIGIBILITY_CHECK = "_glm5_next_mtp_reads_lengths_on_device"
BACKENDS_CONSTANT = "GLM5_NEXT_DEVICE_LENGTH_BACKENDS"
DEVICE_LENGTH_BACKENDS = ("ASCEND_SFA", "ASCEND_INDEXER_KPOOL", "ASCEND_INDEXER_KPOOL_TAIL", "GDN_ATTN")
OTHER_BACKEND = "ASCEND_FLASH_ATTENTION"
DRAFT_LAYER = "draft.0.attn"


def _load_guard() -> type:
    """A stand-in runner class that carries the guard and the eligibility check of the source."""
    tree = ast.parse(MODEL_RUNNER_SOURCE.read_text(encoding="utf-8"), filename=str(MODEL_RUNNER_SOURCE))
    constants = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == BACKENDS_CONSTANT
    ]
    runner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == RUNNER_CLASS)
    runner.bases = []
    runner.decorator_list = []
    runner.body = [
        node for node in runner.body if isinstance(node, ast.FunctionDef) and node.name in {GUARD, ELIGIBILITY_CHECK}
    ]
    namespace: dict[str, Any] = {"is_deepseek_v41": lambda hf_config: False}
    exec(compile(ast.Module(body=[*constants, runner], type_ignores=[]), GUARD, "exec"), namespace)
    return namespace[RUNNER_CLASS]


def _attention_group(layer_names: list[str], backend: str) -> SimpleNamespace:
    return SimpleNamespace(layer_names=layer_names, backend=SimpleNamespace(get_name=lambda: backend))


_ALL_TARGET_BACKENDS = [
    [_attention_group(["layers.3.attn", DRAFT_LAYER], "ASCEND_SFA")],
    [
        _attention_group(["layers.5.idx"], "ASCEND_INDEXER_KPOOL"),
        _attention_group(["layers.5.tail"], "ASCEND_INDEXER_KPOOL_TAIL"),
    ],
    [_attention_group(["layers.0.gdn"], "GDN_ATTN")],
]

# Keyword arguments of ``_runner`` and whether the runner is eligible.
ELIGIBILITY_CASES = [
    pytest.param({}, True, id="every-target-backend-reads-lengths-on-device"),
    pytest.param({"attn_groups": [[_attention_group(["layers.3.attn"], "ASCEND_SFA")]]}, True, id="sfa-only"),
    pytest.param({"with_speculation": False}, False, id="no-speculative-decoding"),
    pytest.param({"method": "dflash"}, False, id="not-mtp"),
    pytest.param({"draft_architectures": ("OtherDraftModel",)}, False, id="other-draft-model"),
    pytest.param({"model_type": "qwen3_next_text"}, False, id="other-model"),
    pytest.param({"adaptive_verification": True}, False, id="adaptive-verification"),
    pytest.param({"sparse_kv_offload": True}, False, id="sparse-kv-offload"),
    pytest.param({"xlite_graph": True}, False, id="xlite-graph"),
    pytest.param({"pipeline_parallel_size": 2}, False, id="pipeline-parallel"),
    pytest.param({"prefill_context_parallel_size": 2}, False, id="prefill-context-parallel"),
    pytest.param({"decode_context_parallel_size": 2}, False, id="decode-context-parallel"),
    pytest.param({"draft_layer_names": None}, False, id="draft-layers-unknown"),
    pytest.param({"attn_groups": [[_attention_group([DRAFT_LAYER], "ASCEND_SFA")]]}, False, id="no-target-layer"),
    pytest.param(
        {
            "attn_groups": [
                [_attention_group(["layers.9.attn"], OTHER_BACKEND), _attention_group(["layers.3.attn"], "ASCEND_SFA")]
            ]
        },
        False,
        id="a-target-layer-on-another-backend",
    ),
]


def _runner(runner_class: type, **overrides: Any) -> SimpleNamespace:
    """A GLM-5.3-Flash runner whose MTP draft and every target layer read the lengths on the device."""
    runner = runner_class()
    runner.sync_spec_pp_cpu_counts = False
    runner.model_state = None
    runner.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="glm5_next_text"),
        hf_text_config=SimpleNamespace(model_type="glm5_next_text"),
    )
    runner.speculative_config = None
    runner.speculator = None
    # Copied per runner, as the cases replace groups.
    runner.attn_groups = [[group for group in group_list] for group_list in _ALL_TARGET_BACKENDS]
    runner.ascend_config = SimpleNamespace(
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
        xlite_graph_config=SimpleNamespace(enabled=False),
    )
    runner.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
    )
    values: dict[str, Any] = {
        "with_speculation": True,
        "method": "mtp",
        "draft_architectures": ("Glm5NextMTPModel",),
        "model_type": "glm5_next_text",
        "adaptive_verification": False,
        "sparse_kv_offload": False,
        "xlite_graph": False,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "draft_layer_names": frozenset({DRAFT_LAYER}),
        "attn_groups": runner.attn_groups,
    }
    values.update(overrides)
    runner.model_config.hf_config.model_type = values["model_type"]
    runner.model_config.hf_text_config.model_type = values["model_type"]
    runner.attn_groups = values["attn_groups"]
    runner.ascend_config.sparse_kv_offload_config.enabled = values["sparse_kv_offload"]
    runner.ascend_config.xlite_graph_config.enabled = values["xlite_graph"]
    runner.parallel_config.pipeline_parallel_size = values["pipeline_parallel_size"]
    runner.parallel_config.prefill_context_parallel_size = values["prefill_context_parallel_size"]
    runner.parallel_config.decode_context_parallel_size = values["decode_context_parallel_size"]
    if values["with_speculation"]:
        runner.speculative_config = SimpleNamespace(
            method=values["method"],
            draft_model_config=SimpleNamespace(architectures=list(values["draft_architectures"])),
            enable_adaptive_verification=values["adaptive_verification"],
        )
        runner.speculator = SimpleNamespace(draft_attn_layer_names=values["draft_layer_names"])
    return runner


def test_guard_skips_the_length_copy_for_an_eligible_runner() -> None:
    runner = _runner(_load_guard())
    assert getattr(runner, GUARD)() is True


@pytest.mark.parametrize(("overrides", "eligible"), ELIGIBILITY_CASES)
def test_eligibility_check(overrides: dict[str, Any], eligible: bool) -> None:
    runner = _runner(_load_guard(), **overrides)
    assert getattr(runner, ELIGIBILITY_CHECK)() is eligible


@pytest.mark.parametrize(("overrides", "eligible"), ELIGIBILITY_CASES)
def test_guard_skips_the_copy_only_when_the_runner_is_eligible(overrides: dict[str, Any], eligible: bool) -> None:
    runner = _runner(_load_guard(), **overrides)
    assert getattr(runner, GUARD)() is eligible


def test_only_the_listed_backends_count_as_reading_lengths_on_device() -> None:
    runner = _runner(_load_guard())
    namespace = getattr(runner, ELIGIBILITY_CHECK).__globals__
    assert set(namespace[BACKENDS_CONSTANT]) == set(DEVICE_LENGTH_BACKENDS)


def test_indexer_shard_reads_the_exact_lengths_from_the_device() -> None:
    tree = ast.parse(INDEXER_KPOOL_SOURCE.read_text(encoding="utf-8"), filename=str(INDEXER_KPOOL_SOURCE))
    builder = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_build_indexer_row_shard"
    )
    assigned = [
        node.value
        for node in ast.walk(builder)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "seq_lens_cpu"
    ]
    assert len(assigned) == 1
    assert ast.unparse(assigned[0]).startswith("common_attn_metadata.seq_lens[")
    assert "_seq_lens_cpu" not in ast.unparse(builder)
