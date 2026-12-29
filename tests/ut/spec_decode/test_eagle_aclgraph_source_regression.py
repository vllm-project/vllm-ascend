# SPDX-License-Identifier: Apache-2.0
"""Source-level regressions for the verified-main Eagle ACL graph patch."""

from __future__ import annotations

import ast
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[3]
ACLGRAPH = ROOT / "vllm_ascend" / "worker" / "v2" / "spec_decode" / "target_dependent_ar" / "aclgraph.py"
PATCH = ROOT / "vllm_ascend" / "patch" / "worker" / "patch_eagle_speculator.py"


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name} not found")


def test_eagle_aclgraph_uses_verified_main_speculator_contract() -> None:
    tree = ast.parse(ACLGRAPH.read_text())
    cls = _class(tree, "AutoRegressiveAclGraphManager")

    assert any(isinstance(base, ast.Name) and base.id == "SpeculatorCudaGraphManager" for base in cls.bases)

    source = ACLGRAPH.read_text()
    assert "AttentionStatePair" not in source
    assert "PrefillSpeculatorCudaGraphManager" not in source
    assert "DecodeSpeculatorCudaGraphManager" not in source


@pytest.mark.parametrize("use_310p", [False, True])
def test_eagle_patch_replaces_verified_main_manager_symbol(monkeypatch, use_310p) -> None:
    from vllm.v1.worker.gpu.spec_decode import autoregressive, target_dependent_ar

    from vllm_ascend._310p.worker.v2.spec_decode.aclgraph import AutoRegressiveAclGraphManager310
    from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import AutoRegressiveAclGraphManager

    # Isolate both upstream construction sites from the worker's installed patches.
    monkeypatch.setattr(target_dependent_ar, "speculator", SimpleNamespace(), raising=False)
    monkeypatch.setattr(autoregressive, "speculator", SimpleNamespace(), raising=False)
    with patch("vllm_ascend.device.hardware_profile.get_current_hardware_profile") as profile:
        profile.return_value.supports.return_value = not use_310p
        runpy.run_path(str(PATCH))

    manager = AutoRegressiveAclGraphManager310 if use_310p else AutoRegressiveAclGraphManager
    with patch.object(manager, "__init__", return_value=None) as init:
        assert type(target_dependent_ar.speculator.SpeculatorCudaGraphManager()) is manager
        init.assert_called_once_with(is_draft_model_prefill=True)
        init.reset_mock()
        assert type(autoregressive.speculator.SpeculatorCudaGraphManager()) is manager
        init.assert_called_once_with(is_draft_model_prefill=False)

    source = PATCH.read_text()
    assert "PrefillSpeculatorCudaGraphManager" not in source
    assert "DecodeSpeculatorCudaGraphManager" not in source
