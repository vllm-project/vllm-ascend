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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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


def _runtime_config_import_offences(tree: ast.AST) -> list[str]:
    """AST-level offences for imports that would re-create the cycle."""
    offences: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith(f"{_RUNTIME_CONFIG_PKG}"):
                    offences.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                offences.append(f"line {node.lineno}: relative import (level {node.level})")
            elif node.module and node.module.startswith(f"{_RUNTIME_CONFIG_PKG}"):
                leaf = node.module[len(_RUNTIME_CONFIG_PKG) :].lstrip(".")
                if leaf not in _ALLOWED_RUNTIME_CONFIG_IMPORTS:
                    offences.append(f"line {node.lineno}: from {node.module} import ...")
    return offences


def _import_first(module: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )


def test_modules_importable_as_first_vllm_ascend_entry():
    # Each module must be the first import in a clean interpreter, even when launches overlap.
    modules = _first_entry_modules()
    # Under pytest-xdist several workers can import torch concurrently.
    limit = 2 if os.environ.get("PYTEST_XDIST_WORKER") else 8
    workers = min(limit, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        failures = [
            f"direct import of {module} failed (exit {result.returncode}):\n{result.stderr[-2000:]}"
            for module, result in zip(modules, pool.map(_import_first, modules))
            if result.returncode
        ]
    assert not failures, "\n".join(failures)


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


def _runtime_import_nodes(tree: ast.AST) -> list[ast.stmt]:
    """All Import/ImportFrom nodes that execute at runtime.

    Imports guarded by ``if TYPE_CHECKING:`` are compile-time only — they
    cannot affect import order — so their bodies are skipped.
    """
    out: list[ast.stmt] = []
    stack = [tree]
    while stack:
        node = stack.pop()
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
