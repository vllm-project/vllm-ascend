# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only regression checks for Triton module relocation."""

import ast
import unicodedata
from pathlib import Path

import regex as re

_ROOT = Path(__file__).resolve().parents[3]
_TRITON_PREFIX = "vllm_ascend.ops.triton"
_TRITON_PATH = re.compile(r"vllm_ascend\s*\.\s*ops\s*\.\s*triton(?:\s*\.\s*\w+)*")


def _target_exists(module):
    target = _ROOT.joinpath(*module.split("."))
    return target.with_suffix(".py").is_file() or (target / "__init__.py").is_file()


def test_triton_import_targets_exist():
    missing = []
    for source_root in ("vllm_ascend", "tests"):
        for source in (_ROOT / source_root).rglob("*.py"):
            text = source.read_text(encoding="utf-8-sig")
            # Python normalizes identifiers and allows line continuations and spaces around dots.
            normalized = unicodedata.normalize("NFKC", text).replace("\\\n", "")
            if "triton" not in normalized or "vllm_ascend" not in normalized:
                continue
            # Only the AST can distinguish missing imports from strings, comments and relative imports.
            if all(_target_exists("".join(path.split())) for path in _TRITON_PATH.findall(normalized)):
                continue
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module] if node.level == 0 and node.module else []
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                for module in modules:
                    if module != _TRITON_PREFIX and not module.startswith(_TRITON_PREFIX + "."):
                        continue
                    if not _target_exists(module):
                        missing.append(f"{source.relative_to(_ROOT)}:{node.lineno}: {module}")
    assert not missing, "Missing relocated Triton imports:\n" + "\n".join(missing)


def test_v2_triton_namespace_is_retired():
    legacy_namespace = _ROOT / "vllm_ascend" / "ops" / "triton" / "v2"
    assert not list(legacy_namespace.rglob("*.py")), "V2 operators belong in ops/triton/"
