# SPDX-License-Identifier: Apache-2.0
"""Exercise the import guard independently of the model's device dependencies."""

import sys
from importlib import import_module
from pathlib import Path
from runpy import run_path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

_PACKAGE = "vllm.models.mistral.mistral_large4"
_HELPER = Path(__file__).resolve().parents[3] / "vllm_ascend/models/mistral_large4/upstream.py"


@pytest.fixture
def upstream(tmp_path):
    # Give the adapter a package with the same guard and absolute DSpARK import
    # as vLLM 0.34. Keep the fixture independent of the installed vLLM revision.
    root = tmp_path / "mistral_large4"
    amd = root / "amd"
    amd.mkdir(parents=True)
    (root / "__init__.py").write_text(
        'raise NotImplementedError("Mistral Large 4 is only supported on NVIDIA and AMD GPUs.")\n'
    )
    (amd / "__init__.py").touch()
    (amd / "model.py").write_text("class MistralLarge4ForCausalLM: pass\n")
    (amd / "dspark.py").write_text(
        f"from {_PACKAGE}.amd.model import MistralLarge4ForCausalLM\nclass MistralLarge4DSparkForCausalLM: pass\n"
    )
    platform = SimpleNamespace(device_type="npu")
    parent = ModuleType("vllm.models.mistral")
    parent.__path__ = [str(tmp_path)]
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
                del sys.modules[name]
        sys.modules["vllm.models.mistral"] = parent
        sys.modules["vllm.models"] = ModuleType("vllm.models")
        sys.modules["vllm.models"].mistral = parent
        sys.modules["vllm.platforms"] = ModuleType("vllm.platforms")
        sys.modules["vllm.platforms"].current_platform = platform
        yield run_path(str(_HELPER))["ensure_mistral_package"], platform, parent, root


def test_npu_target_and_draft_share_the_same_model(upstream):
    ensure, _, parent, root = upstream
    draft_file = root / "amd/dspark.py"
    draft = draft_file.read_text()
    draft_file.write_text('raise ImportError("draft dependency missing")\n')
    with pytest.raises(ImportError, match="draft dependency missing"):
        ensure()
    assert _PACKAGE not in sys.modules
    assert f"{_PACKAGE}.amd.model" not in sys.modules

    draft_file.write_text(draft)
    ensure()
    package = import_module(_PACKAGE)
    assert parent.mistral_large4 is package
    assert package.MistralLarge4ForCausalLM is package.amd.dspark.MistralLarge4ForCausalLM
    assert package.MistralLarge4DSparkForCausalLM is package.amd.dspark.MistralLarge4DSparkForCausalLM
    ensure()
    assert import_module(_PACKAGE) is package


def test_cpu_and_unrelated_errors_propagate(upstream):
    ensure, platform, _, root = upstream
    platform.device_type = "cpu"
    with pytest.raises(NotImplementedError, match="only supported on NVIDIA and AMD"):
        ensure()
    platform.device_type = "npu"
    (root / "__init__.py").write_text('raise NotImplementedError("unrelated error")\n')
    with pytest.raises(NotImplementedError, match="unrelated error"):
        ensure()


def test_preserve_package_cached_during_fallback(upstream, monkeypatch):
    ensure, _, _, _ = upstream
    existing = ModuleType(_PACKAGE)
    create_package = ensure.__globals__["module_from_spec"]

    def cache_competing_package(spec):
        package = create_package(spec)
        sys.modules[_PACKAGE] = existing
        return package

    monkeypatch.setitem(ensure.__globals__, "module_from_spec", cache_competing_package)
    with pytest.raises(ImportError, match="already cached"):
        ensure()
    assert sys.modules[_PACKAGE] is existing
