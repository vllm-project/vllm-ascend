#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# mypy: ignore-errors
"""Regression: detector / catalog modules are importable as a first entry.

The ``runtime_config`` package used to eagerly import ``config.py`` in its
``__init__``, transitively pulling ``_defaults`` -> ``detector_catalog`` ->
every detector. Any detector module that imported a ``runtime_config``
submodule as the process's FIRST ``vllm_ascend`` import therefore hit a
circular import (the catalog re-imported the partially-initialized detector).

The fix rests on two pinned invariants (both asserted below):

1. Detector modules import from ``runtime_config`` only ``_constants`` and
   ``schema`` — never ``_defaults`` / ``config`` / ``detector_catalog`` /
   the package root (AST guard on every ``detector/*.py``). ``_constants``
   itself stays dependency-free (AST guard).
2. The package ``__init__`` lazily re-exports ``config.py`` names via
   PEP 562, and ``_defaults`` re-exports the ``_constants`` values
   identically (single source of truth).
"""

import ast
import os
import subprocess
import sys
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
from textwrap import dedent

REPO_ROOT = Path(__file__).resolve().parents[4]

_RUNTIME_CONFIG_PKG = "vllm_ascend.observability.runtime_config"
# The only runtime_config submodules a detector module may import at module
# level — both are dependency-free leaves on the detector side of the cycle.
_ALLOWED_RUNTIME_CONFIG_IMPORTS = ("_constants", "schema")


def _first_entry_modules() -> list[str]:
    """Modules that must import cleanly as the FIRST vllm_ascend import.

    Detector modules are derived from ``REGISTERED_DETECTOR_TYPES`` so a
    newly added detector is covered automatically (no list to forget).
    """
    from vllm_ascend.observability.runtime_config.detector_catalog import REGISTERED_DETECTOR_TYPES

    mods = {cls.__module__ for cls in REGISTERED_DETECTOR_TYPES}
    mods.update(
        {
            f"{_RUNTIME_CONFIG_PKG}",
            f"{_RUNTIME_CONFIG_PKG}._constants",
            f"{_RUNTIME_CONFIG_PKG}._defaults",
            f"{_RUNTIME_CONFIG_PKG}.config",
            f"{_RUNTIME_CONFIG_PKG}.detector_catalog",
            "vllm_ascend.observability.runtime_guard.detector.base",
            "vllm_ascend.observability.runtime_guard.detector.manager",
            "vllm_ascend.observability.runtime_guard.action.queue",
        }
    )
    return sorted(mods)


def _module_file(module: str) -> Path | None:
    path = REPO_ROOT.joinpath(*module.split("."))
    for candidate in (path / "__init__.py", path.with_suffix(".py")):
        if candidate.is_file():
            return candidate
    return None


def _eager_dependencies(module: str, path: Path) -> set[str]:
    """Resolve project imports, including package initializers on entry from outside."""
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    targets = set()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in _runtime_import_nodes(tree, eager_only=True):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            if base != module or path.name != "__init__.py":
                targets.add(base)
            for alias in node.names:
                if alias.name != "*":
                    targets.add(f"{base}.{alias.name}")

    dependencies = set()
    for target in targets:
        if target.split(".")[0] != "vllm_ascend":
            continue
        # Importing a sibling does not execute the current package again.
        while target:
            if _module_file(target):
                dependencies.add(target)
            target = target.rpartition(".")[0]
            if module == target or module.startswith(target + "."):
                break
    return dependencies


def test_first_entry_import_graph_is_acyclic():
    graph: dict[str, set[str]] = {}
    pending = _first_entry_modules()
    for entry in pending.copy():
        parent = entry.rpartition(".")[0]
        while parent:
            if _module_file(parent):
                pending.append(parent)
            parent = parent.rpartition(".")[0]
    while pending:
        module = pending.pop()
        if module in graph:
            continue
        path = _module_file(module)
        assert path is not None, f"Missing entry module: {module}"
        graph[module] = _eager_dependencies(module, path)
        pending.extend(sorted(graph[module]))

    try:
        TopologicalSorter(graph).prepare()
    except CycleError as error:
        # graphlib reports edges in dependent order. Show the actual import direction.
        cycle = " -> ".join(reversed(error.args[1]))
        raise AssertionError(f"Circular eager import: {cycle}") from error


def test_detector_first_import_and_lazy_config_exports():
    """Run one clean first import before any catalog or config initialization."""
    code = """
        import gc
        import sys

        # Reduce repeated collections during imports in this short-lived interpreter only.
        gc.set_threshold(10_000, 10, 10)
        assert "vllm_ascend" not in sys.modules
        import vllm_ascend.observability.runtime_guard.detector.token_repeat
        from vllm_ascend.observability import runtime_config

        assert "vllm_ascend.observability.runtime_config.config" not in sys.modules
        assert "RuntimeConfig" not in vars(runtime_config)
        exported = runtime_config.RuntimeConfig
        from vllm_ascend.observability.runtime_config.config import RuntimeConfig

        assert exported is RuntimeConfig
        assert vars(runtime_config)["RuntimeConfig"] is RuntimeConfig
    """
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-c", dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert result.returncode == 0, f"Detector first import failed (exit {result.returncode}):\\n{result.stderr}"


def test_constants_module_is_dependency_free():
    """_constants is the cycle breaker: it must never import vllm_ascend.

    AST-based (not textual): catches absolute/relative imports regardless of
    spacing or style. Textual tricks (``importlib``, ``__import__``) are out
    of scope for a leaf constants module that is reviewed like a contract.
    """
    import vllm_ascend.observability.runtime_config._constants as constants

    tree = ast.parse(Path(constants.__file__).read_text(encoding="utf-8"))
    offences: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "vllm_ascend" or alias.name.startswith("vllm_ascend."):
                    offences.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                offences.append(f"line {node.lineno}: relative import (level {node.level})")
            elif node.module and (node.module == "vllm_ascend" or node.module.startswith("vllm_ascend.")):
                offences.append(f"line {node.lineno}: from {node.module} import ...")
    assert not offences, f"_constants must stay dependency-free; found: {offences}"
    assert not getattr(constants, "__path__", None)


def _is_type_checking_test(test: ast.expr) -> bool:
    """Match ``if TYPE_CHECKING:`` / ``if typing.TYPE_CHECKING:`` tests."""
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _runtime_import_nodes(tree: ast.AST, *, eager_only: bool = False) -> list[ast.stmt]:
    """All Import/ImportFrom nodes that execute at runtime.

    Imports guarded by ``if TYPE_CHECKING:`` are compile-time only — they
    cannot affect import order — so their bodies are skipped.
    """
    out: list[ast.stmt] = []
    stack = [tree]
    while stack:
        node = stack.pop()
        if eager_only and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.append(node)
        children = list(ast.iter_child_nodes(node))
        if isinstance(node, ast.If) and _is_type_checking_test(node.test):
            children = node.orelse  # skip the TYPE_CHECKING body
        stack.extend(children)
    return out


def test_detectors_never_import_defaults_or_catalog():
    """AST guard pinning the other half of the broken cycle.

    ``_defaults`` bottom-imports ``detector_catalog``, which imports every
    detector — so any detector module importing ``_defaults`` / ``config`` /
    ``detector_catalog`` / the ``runtime_config`` package root at module
    level would re-create the cycle on first import. Only the leaves
    ``_constants`` and ``schema`` are allowed. Imports guarded by
    ``if TYPE_CHECKING:`` are compile-time only and exempt.
    """
    detector_dir = REPO_ROOT / "vllm_ascend" / "observability" / "runtime_guard" / "detector"
    offences: list[str] = []
    for py in sorted(detector_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in _runtime_import_nodes(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(f"{_RUNTIME_CONFIG_PKG}"):
                        offences.append(f"{py.name}: line {node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    offences.append(f"{py.name}: line {node.lineno}: relative import (level {node.level})")
                elif node.module and node.module.startswith(f"{_RUNTIME_CONFIG_PKG}"):
                    leaf = node.module[len(_RUNTIME_CONFIG_PKG) :].lstrip(".")
                    if leaf not in _ALLOWED_RUNTIME_CONFIG_IMPORTS:
                        offences.append(f"{py.name}: line {node.lineno}: from {node.module} import ...")
    assert not offences, "detector modules must not import _defaults/config/detector_catalog; found:\n" + "\n".join(
        offences
    )


def test_defaults_reexports_are_the_constants_objects():
    """Single source of truth: _defaults re-exports the very objects from
    _constants — a re-export list that missed (or shadowed) a constant fails
    here instead of drifting silently."""
    import vllm_ascend.observability.runtime_config._constants as constants
    import vllm_ascend.observability.runtime_config._defaults as defaults

    for name in (
        "HOT_RELOAD_INTERVAL_SECONDS",
        "ACTION_QUEUE_MAX_SIZE",
        "DUMP_FREE_HEADROOM_BYTES",
        "SPEC_SHORT_LOG_INTERVAL_SECONDS",
        "LOGITS_FINITE_DEFERRED_QUEUE_MAX",
    ):
        assert getattr(defaults, name) is getattr(constants, name), (
            f"_defaults.{name} is not the _constants object; the re-export list drifted"
        )


def test_package_facade_still_exports_config_names():
    """The lazy __init__ keeps the public façade (PEP 562) working."""
    from vllm_ascend.observability.runtime_config import (
        ADDITIONAL_CONFIG_STRIP_KEYS,
        RuntimeConfig,
        build_runtime_config_from_additional,
        resolve_runtime_config_path,
        resolve_runtime_report_dir,
    )

    assert ADDITIONAL_CONFIG_STRIP_KEYS
    assert callable(build_runtime_config_from_additional)
    assert callable(resolve_runtime_config_path)
    assert callable(resolve_runtime_report_dir)
    assert RuntimeConfig is not None
