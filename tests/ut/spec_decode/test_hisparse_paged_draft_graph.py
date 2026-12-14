# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the draft lengths that get the HiSparse paged draft decode graph.

In that graph the draft layers read the KV pages that are resident on the device directly,
without the residency resolver. ``speculator.py`` imports the NPU runtime, so the gate and
the ``if`` that uses it are loaded from the source file by path and run on plain Python
values.
"""

import ast
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
ENVS_SOURCE = REPO_ROOT / "vllm_ascend" / "envs.py"
SPECULATOR_SOURCE = (
    REPO_ROOT / "vllm_ascend" / "worker" / "v2" / "spec_decode" / "target_dependent_ar" / "speculator.py"
)
SPECULATOR_CLASS = "AscendTargetDependentARSpeculator"
GATE_FUNCTION = "paged_draft_graph_enabled"
GATE_STEPS_CONSTANT = "_PAGED_DRAFT_GRAPH_STEPS"
HISPARSE_SFA_MODULE = "vllm_ascend.attention.sfa_hisparse"
GRAPH_STEPS = (3, 5)


def _exec(nodes: list[ast.stmt], namespace: dict, name: str) -> None:
    exec(compile(ast.Module(body=nodes, type_ignores=[]), name, "exec"), namespace)


def _speculator_tree() -> ast.Module:
    return ast.parse(SPECULATOR_SOURCE.read_text(encoding="utf-8"), filename=str(SPECULATOR_SOURCE))


def _init_method() -> ast.FunctionDef:
    """``__init__`` of the speculator, as the source defines it."""
    speculator = next(
        node for node in _speculator_tree().body if isinstance(node, ast.ClassDef) and node.name == SPECULATOR_CLASS
    )
    return next(node for node in speculator.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")


def _gate() -> Callable[[int], bool]:
    """``paged_draft_graph_enabled`` with its constant, as the source defines it."""
    tree = _speculator_tree()
    constant = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == GATE_STEPS_CONSTANT
    )
    gate = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == GATE_FUNCTION)
    namespace: dict = {}
    _exec([constant, gate], namespace, GATE_FUNCTION)
    return namespace[GATE_FUNCTION]


def _init_gate(
    monkeypatch: pytest.MonkeyPatch,
    gate: Callable[[int], bool],
    steps: int,
    hisparse: bool = True,
    cache_dtype: str = "int8",
    method: str = "mtp",
    supported: bool = True,
) -> bool:
    """Run the ``if`` in ``__init__`` that enables the paged draft graph.

    The HiSparse support check is imported inside the ``if``, so it is replaced by a stand-in module
    for the duration of the call.
    """
    gate_if = next(
        node
        for node in ast.walk(_init_method())
        if isinstance(node, ast.If) and f"{GATE_FUNCTION}(self.num_speculative_steps)" in ast.unparse(node)
    )
    stub = ModuleType(HISPARSE_SFA_MODULE)
    stub.supports_hisparse_resident_decode_graph = lambda vllm_config: supported
    monkeypatch.setitem(sys.modules, HISPARSE_SFA_MODULE, stub)
    self = SimpleNamespace(
        speculative_config=SimpleNamespace(method=method),
        num_speculative_steps=steps,
        _enable_hisparse_draft_paged=False,
    )
    hisparse_config = object() if hisparse else None
    vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=hisparse_config),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
    )
    namespace: dict = {"self": self, "vllm_config": vllm_config, GATE_FUNCTION: gate}
    _exec([gate_if], namespace, "paged draft gate")
    return self._enable_hisparse_draft_paged


@pytest.mark.parametrize("steps", GRAPH_STEPS)
def test_gate_allows_the_two_draft_lengths(steps: int) -> None:
    assert _gate()(steps) is True


@pytest.mark.parametrize("steps", [1, 2, 4, 6])
def test_gate_rejects_every_other_draft_length(steps: int) -> None:
    assert _gate()(steps) is False


def test_gate_reads_no_environment_variable() -> None:
    gate = next(
        node for node in _speculator_tree().body if isinstance(node, ast.FunctionDef) and node.name == GATE_FUNCTION
    )
    source = ast.unparse(gate)
    assert "envs" not in source
    assert "getenv" not in source


def test_init_reads_the_draft_length_through_the_gate() -> None:
    source = ast.unparse(_init_method())
    assert f"{GATE_FUNCTION}(self.num_speculative_steps)" in source


@pytest.mark.parametrize("steps", GRAPH_STEPS)
def test_init_enables_the_paged_draft_graph(monkeypatch: pytest.MonkeyPatch, steps: int) -> None:
    assert _init_gate(monkeypatch, _gate(), steps) is True


def test_init_keeps_the_resolver_for_other_draft_lengths(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _init_gate(monkeypatch, _gate(), 4) is False


@pytest.mark.parametrize(
    "conditions",
    [
        pytest.param({"hisparse": False}, id="no-hisparse-config"),
        pytest.param({"cache_dtype": "fp8"}, id="cache-dtype-not-int8"),
        pytest.param({"method": "dflash"}, id="method-not-mtp"),
        pytest.param({"supported": False}, id="hisparse-graph-not-supported"),
    ],
)
def test_init_keeps_the_resolver_when_the_other_conditions_are_not_met(
    monkeypatch: pytest.MonkeyPatch, conditions: dict
) -> None:
    assert _init_gate(monkeypatch, _gate(), 3, **conditions) is False
