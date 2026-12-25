# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only regression checks for Triton module relocation."""

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_TRITON_PREFIXES = ("vllm_ascend.ops.triton", "vllm_ascend.ops.batch_invariant")


def test_triton_import_targets_exist():
    missing = []
    for source_root in ("vllm_ascend", "tests"):
        for source in (_ROOT / source_root).rglob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module] if node.level == 0 and node.module else []
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                for module in modules:
                    if not any(module == prefix or module.startswith(prefix + ".") for prefix in _TRITON_PREFIXES):
                        continue
                    target = _ROOT.joinpath(*module.split("."))
                    if not target.with_suffix(".py").is_file() and not (target / "__init__.py").is_file():
                        missing.append(f"{source.relative_to(_ROOT)}:{node.lineno}: {module}")
    assert not missing, "Missing relocated Triton imports:\n" + "\n".join(missing)


def test_v2_triton_namespace_is_retired():
    legacy_namespace = _ROOT / "vllm_ascend" / "ops" / "triton" / "v2"
    assert not list(legacy_namespace.rglob("*.py")), "V2 operators belong in ops/triton/"
