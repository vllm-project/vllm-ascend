# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""CPU coverage of MiniMax's configuration-only DSpark capability."""

import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_ascend.models.minimax_m3_config import supports_minimax_dspark_device_lengths


@pytest.mark.parametrize("model_type", ["minimax_m3_text", "minimax_m3_vl_text", "unrelated_model"])
@pytest.mark.parametrize("draft", ["MiniMaxM31FlashA3DSparkModel", "DSparkMiniMaxDraftModel", "Qwen3DSparkModel"])
def test_minimax_dspark_capability_preserves_config(model_type, draft):
    model = SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type))
    spec = SimpleNamespace(method="dspark", draft_model_config=SimpleNamespace(architectures=[draft]))
    before = deepcopy((model, spec))
    assert supports_minimax_dspark_device_lengths(model, spec) is (
        model_type != "unrelated_model" and draft != "Qwen3DSparkModel"
    )
    assert (model, spec) == before


@pytest.mark.parametrize("case", ["no_spec", "other_method", "no_draft", "no_architectures", "empty_architectures"])
def test_minimax_dspark_capability_rejects_unsupported_drafts(case):
    model = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="minimax_m3_vl_text"))
    spec = SimpleNamespace(
        method="dspark", draft_model_config=SimpleNamespace(architectures=["DSparkMiniMaxDraftModel"])
    )
    if case == "no_spec":
        spec = None
    elif case == "other_method":
        spec.method = "eagle3"
    elif case == "no_draft":
        spec.draft_model_config = None
    else:
        spec.draft_model_config.architectures = None if case == "no_architectures" else []
    assert not supports_minimax_dspark_device_lengths(model, spec)


def test_minimax_dspark_capability_import_does_not_load_model_or_npu():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/models/minimax_m3_config.py"
    # Load the complete module in a fresh interpreter, including all runtime imports.
    script = """
import importlib.abc
import importlib.util
import sys

class RejectRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torch_npu', 'acl', 'vllm', 'vllm_ascend', 'transformers'}:
            raise AssertionError('unexpected runtime dependency: ' + fullname)

sys.meta_path.insert(0, RejectRuntimeImports())
spec = importlib.util.spec_from_file_location('minimax_config_cpu_test', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert callable(module.supports_minimax_dspark_device_lengths)
"""
    subprocess.run([sys.executable, "-I", "-c", script, str(source)], check=True, capture_output=True, text=True)
