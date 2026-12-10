# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import pytest
import vllm.v1.structured_output as structured_output
from vllm.config.structured_outputs import StructuredOutputsConfig
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.structured_output import StructuredOutputManager, backend_guidance, backend_xgrammar
from vllm.v1.structured_output.backend_types import StructuredOutputOptions

from vllm_ascend.patch.platform import patch_structured_output
from vllm_ascend.utils import vllm_version_is

MODEL_CONFIG = SimpleNamespace(is_diffusion=False)


@pytest.fixture(autouse=True)
def stub_lm_format_enforcer(monkeypatch):
    if not vllm_version_is("0.34.0") or importlib.util.find_spec("lmformatenforcer") is not None:
        return
    # vLLM v0.34.0 imports this optional backend while validating sampling
    # params. Stub the package so the release-lane tests still run their
    # assertions without requiring the lm-format-enforcer dependency.
    lmformatenforcer = ModuleType("lmformatenforcer")
    integrations = ModuleType("lmformatenforcer.integrations")
    integration_vllm = ModuleType("lmformatenforcer.integrations.vllm")
    lmformatenforcer.integrations = integrations
    integrations.vllm = integration_vllm
    monkeypatch.setitem(sys.modules, "lmformatenforcer", lmformatenforcer)
    monkeypatch.setitem(sys.modules, "lmformatenforcer.integrations", integrations)
    monkeypatch.setitem(sys.modules, "lmformatenforcer.integrations.vllm", integration_vllm)


def allow_guidance_tokenizer(monkeypatch) -> None:
    """Accept the dummy tokenizer for the guidance backend.

    Both supported vLLM lanes gate the guidance backend on
    ``GuidanceBackend.is_tokenizer_supported``. The tests pass
    ``tokenizer=object()``, so make the backend accept it.
    """
    monkeypatch.setattr(
        backend_guidance.GuidanceBackend,
        "is_tokenizer_supported",
        staticmethod(lambda tokenizer: True),
    )


class FakeBackend:
    def __init__(self, vllm_config, tokenizer, vocab_size):
        self.vllm_config = vllm_config
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size

    def compile_grammar(self, request_type, grammar_spec, stop_token_ids=None):
        assert stop_token_ids == {2}
        return (type(self).__name__, request_type, grammar_spec)


class FakeXgrammarBackend(FakeBackend):
    pass


class FakeGuidanceBackend(FakeBackend):
    pass


def make_manager() -> StructuredOutputManager:
    manager = object.__new__(StructuredOutputManager)
    if vllm_version_is("0.34.0"):
        manager.backend = None
        manager.backend_name = None
    else:
        manager.backends = {}
    manager.vllm_config = SimpleNamespace(model_config=SimpleNamespace(get_vocab_size=lambda: 128))
    manager.tokenizer = object()
    manager._use_async_grammar_compilation = False
    return manager


def manager_backend(manager: StructuredOutputManager, name: str):
    if vllm_version_is("0.34.0"):
        return manager.backend
    return manager.backends.get(name)


def make_request(backend: str):
    sampling_params = SimpleNamespace(
        structured_outputs=SimpleNamespace(_backend=backend),
        all_stop_token_ids={2},
    )
    return SimpleNamespace(
        request_id="structured-output-test",
        sampling_params=sampling_params,
        structured_output_request=SimpleNamespace(
            structured_output_key=(StructuredOutputOptions.JSON, "{}"),
            grammar=None,
        ),
    )


def validate_structured_outputs(params, config):
    params._validate_structured_outputs(MODEL_CONFIG, config, tokenizer=object())


def test_sampling_params_auto_selects_structured_output_backends(monkeypatch):
    allow_guidance_tokenizer(monkeypatch)

    def fake_validate_xgrammar(sampling_params):
        schema = sampling_params.structured_outputs.json
        if schema.get("force_guidance"):
            raise VLLMValidationError("xgrammar unsupported")

    monkeypatch.setattr(
        backend_xgrammar,
        "validate_xgrammar_grammar",
        fake_validate_xgrammar,
    )
    monkeypatch.setattr(
        backend_guidance,
        "has_guidance_unsupported_json_features",
        lambda schema: False,
    )
    monkeypatch.setattr(
        backend_guidance,
        "validate_guidance_grammar",
        lambda sampling_params, tokenizer=None: None,
    )

    config = StructuredOutputsConfig(backend="auto")
    xgrammar_params = SamplingParams(structured_outputs=StructuredOutputsParams(json={"type": "object"}))
    validate_structured_outputs(xgrammar_params, config)

    assert xgrammar_params.structured_outputs._backend == "xgrammar"

    guidance_params = SamplingParams(structured_outputs=StructuredOutputsParams(json={"force_guidance": True}))
    if vllm_version_is("0.34.0"):
        assert getattr(config, patch_structured_output._BACKEND_ATTR) == "xgrammar"
        with pytest.raises(VLLMValidationError, match="already using 'xgrammar'.*'guidance'"):
            validate_structured_outputs(guidance_params, config)
    else:
        validate_structured_outputs(guidance_params, config)
        assert guidance_params.structured_outputs._backend == "guidance"
        assert not hasattr(config, patch_structured_output._BACKEND_ATTR)


def test_sampling_params_allows_consistent_guidance_backend(monkeypatch):
    allow_guidance_tokenizer(monkeypatch)
    monkeypatch.setattr(
        backend_guidance,
        "has_guidance_unsupported_json_features",
        lambda schema: False,
    )
    monkeypatch.setattr(
        backend_guidance,
        "validate_guidance_grammar",
        lambda sampling_params, tokenizer=None: None,
    )

    config = StructuredOutputsConfig(backend="guidance")
    for _ in range(2):
        params = SamplingParams(structured_outputs=StructuredOutputsParams(json={"type": "array"}))
        validate_structured_outputs(params, config)

        assert params.structured_outputs._backend == "guidance"
        if vllm_version_is("0.34.0"):
            assert getattr(config, patch_structured_output._BACKEND_ATTR) == "guidance"
        else:
            assert not hasattr(config, patch_structured_output._BACKEND_ATTR)


def test_failed_first_validation_does_not_lock_config(monkeypatch):
    allow_guidance_tokenizer(monkeypatch)
    monkeypatch.setattr(
        backend_xgrammar,
        "validate_xgrammar_grammar",
        lambda sampling_params: (_ for _ in ()).throw(VLLMValidationError("xgrammar error")),
    )
    monkeypatch.setattr(
        backend_guidance,
        "has_guidance_unsupported_json_features",
        lambda schema: False,
    )
    monkeypatch.setattr(
        backend_guidance,
        "validate_guidance_grammar",
        lambda sampling_params, tokenizer=None: (_ for _ in ()).throw(VLLMValidationError("guidance error")),
    )

    config = StructuredOutputsConfig(backend="auto")
    params = SamplingParams(structured_outputs=StructuredOutputsParams(json={"force_guidance": True}))
    with pytest.raises(VLLMValidationError, match="guidance error"):
        validate_structured_outputs(params, config)

    assert not hasattr(config, patch_structured_output._BACKEND_ATTR)


def test_manager_routes_structured_output_backends(monkeypatch):
    monkeypatch.setattr(structured_output, "XgrammarBackend", FakeXgrammarBackend)
    monkeypatch.setattr(structured_output, "GuidanceBackend", FakeGuidanceBackend)

    manager = make_manager()
    xgrammar_request = make_request("xgrammar")
    manager.grammar_init(xgrammar_request)

    assert isinstance(manager_backend(manager, "xgrammar"), FakeXgrammarBackend)
    assert xgrammar_request.structured_output_request.grammar == (
        "FakeXgrammarBackend",
        StructuredOutputOptions.JSON,
        "{}",
    )

    guidance_request = make_request("guidance")
    if vllm_version_is("0.34.0"):
        assert getattr(manager, patch_structured_output._BACKEND_ATTR) == "xgrammar"
        with pytest.raises(VLLMValidationError, match="already using 'xgrammar'.*'guidance'"):
            manager.grammar_init(guidance_request)
    else:
        manager.grammar_init(guidance_request)
        assert isinstance(manager_backend(manager, "guidance"), FakeGuidanceBackend)
        assert guidance_request.structured_output_request.grammar == (
            "FakeGuidanceBackend",
            StructuredOutputOptions.JSON,
            "{}",
        )
        assert set(manager.backends) == {"xgrammar", "guidance"}
        assert not hasattr(manager, patch_structured_output._BACKEND_ATTR)


@pytest.mark.skipif(not vllm_version_is("0.34.0"), reason="Only vLLM v0.34.0 uses the backend lock")
def test_manager_rejects_mixed_backend_after_subclassed_backend_is_initialized():
    manager = make_manager()
    backend = FakeXgrammarBackend(
        manager.vllm_config,
        manager.tokenizer,
        manager.vllm_config.model_config.get_vocab_size(),
    )
    manager.backend = backend

    with pytest.raises(VLLMValidationError, match="already using 'xgrammar'.*'guidance'"):
        manager.grammar_init(make_request("guidance"))


def test_manager_allows_consistent_guidance_backend(monkeypatch):
    monkeypatch.setattr(structured_output, "GuidanceBackend", FakeGuidanceBackend)

    manager = make_manager()
    for _ in range(2):
        request = make_request("guidance")
        manager.grammar_init(request)

        assert isinstance(manager_backend(manager, "guidance"), FakeGuidanceBackend)
        if vllm_version_is("0.34.0"):
            assert getattr(manager, patch_structured_output._BACKEND_ATTR) == "guidance"
        else:
            assert not hasattr(manager, patch_structured_output._BACKEND_ATTR)
        assert request.structured_output_request.grammar == (
            "FakeGuidanceBackend",
            StructuredOutputOptions.JSON,
            "{}",
        )


def test_failed_first_backend_does_not_lock_manager(monkeypatch):
    monkeypatch.setattr(structured_output, "XgrammarBackend", FakeXgrammarBackend)

    manager = make_manager()
    with pytest.raises(ValueError, match="Unsupported structured output backend"):
        manager.grammar_init(make_request("unsupported"))

    assert not hasattr(manager, patch_structured_output._BACKEND_ATTR)

    request = make_request("xgrammar")
    manager.grammar_init(request)

    assert isinstance(manager_backend(manager, "xgrammar"), FakeXgrammarBackend)
    if vllm_version_is("0.34.0"):
        assert getattr(manager, patch_structured_output._BACKEND_ATTR) == "xgrammar"
    else:
        assert not hasattr(manager, patch_structured_output._BACKEND_ATTR)
