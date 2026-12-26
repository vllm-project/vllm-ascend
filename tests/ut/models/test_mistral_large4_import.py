# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed vLLM Mistral entry point without loading model dependencies."""

import sys
from importlib import import_module, invalidate_caches
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
from vllm.models import mistral

_PACKAGE = "vllm.models.mistral.mistral_large4"
_HELPER = Path(__file__).resolve().parents[3] / "vllm_ascend/models/mistral_large4/upstream.py"


@pytest.fixture
def upstream(tmp_path):
    # Keep the real platform guard. Only the AMD model files need stand-ins.
    amd = ModuleType(f"{_PACKAGE}.amd")
    amd.__path__ = [str(tmp_path)]

    platform = Mock(device_type="npu")
    platform.is_cuda.return_value = platform.is_rocm.return_value = False
    with (
        patch.dict(sys.modules, {"vllm.platforms": Mock(current_platform=platform)}),
        patch.object(mistral, "mistral_large4", None, create=True),
    ):
        for name in tuple(sys.modules):
            if name == _PACKAGE or name.startswith(f"{_PACKAGE}."):
                del sys.modules[name]
        sys.modules[amd.__name__] = amd

        # A normal import would run the Ascend package initializer before the test.
        spec = spec_from_file_location("ml4_upstream", _HELPER)
        assert spec is not None and spec.loader is not None
        helper = module_from_spec(spec)
        spec.loader.exec_module(helper)
        yield helper


def test_retry_after_missing_draft_shares_decoder(upstream, tmp_path):
    (tmp_path / "model.py").write_text("class MistralLarge4DecoderLayer: pass\nclass MistralLarge4ForCausalLM: pass\n")
    with pytest.raises(ModuleNotFoundError, match=r"amd\.dspark"):
        upstream.ensure_mistral_package()
    assert _PACKAGE not in sys.modules
    assert f"{_PACKAGE}.amd.model" not in sys.modules

    # DSpARK imports the decoder by its absolute upstream path.
    (tmp_path / "dspark.py").write_text(
        f"from {_PACKAGE}.amd.model import MistralLarge4DecoderLayer\nclass MistralLarge4DSparkForCausalLM: pass\n"
    )
    invalidate_caches()
    upstream.ensure_mistral_package()
    package = import_module(_PACKAGE)
    assert mistral.mistral_large4 is package
    assert package.amd.model.MistralLarge4DecoderLayer is package.amd.dspark.MistralLarge4DecoderLayer
    assert package.MistralLarge4ForCausalLM is package.amd.model.MistralLarge4ForCausalLM
    assert package.MistralLarge4DSparkForCausalLM is package.amd.dspark.MistralLarge4DSparkForCausalLM
    upstream.ensure_mistral_package()
    assert import_module(_PACKAGE) is package


def test_cpu_guard_propagates(upstream):
    upstream.current_platform.device_type = "cpu"
    with pytest.raises(NotImplementedError, match="only supported on NVIDIA and AMD"):
        upstream.ensure_mistral_package()


def test_unrelated_npu_error_propagates(upstream):
    upstream.current_platform.is_cuda.side_effect = NotImplementedError("unrelated error")
    with pytest.raises(NotImplementedError, match="unrelated error"):
        upstream.ensure_mistral_package()


def test_preserve_package_cached_during_fallback(upstream):
    existing = ModuleType(_PACKAGE)

    def cache_competing_package(spec):
        sys.modules[_PACKAGE] = existing
        return module_from_spec(spec)

    with (
        patch.object(upstream, "module_from_spec", cache_competing_package),
        pytest.raises(ImportError, match="already cached"),
    ):
        upstream.ensure_mistral_package()
    assert sys.modules[_PACKAGE] is existing
