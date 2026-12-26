import json
from types import SimpleNamespace

from vllm_ascend.patch.platform import patch_mistral4_config

_is_mistral4_config = patch_mistral4_config._is_mistral4_config
_is_mistral_native_fp8_eagle_config = patch_mistral4_config._is_mistral_native_fp8_eagle_config


def _write_native_eagle_params(tmp_path) -> str:
    model_path = tmp_path / "mistral-eagle"
    model_path.mkdir()
    (model_path / "params.json").write_text(
        json.dumps(
            {
                "quantization": {
                    "qformat_weight": "fp8_e4m3",
                    "qscheme_act": "TENSOR",
                }
            }
        ),
        encoding="utf-8",
    )
    return str(model_path)


def test_nested_mistral4_config_is_detected() -> None:
    config = SimpleNamespace(
        model_arch_config=SimpleNamespace(model_type="mistral3"),
        hf_config=SimpleNamespace(model_type="mistral3"),
        hf_text_config=SimpleNamespace(model_type="mistral4"),
    )

    assert _is_mistral4_config(config)


def test_nested_hf_config_is_detected_before_hf_text_config_exists() -> None:
    config = SimpleNamespace(
        model_arch_config=SimpleNamespace(model_type="mistral3"),
        hf_config=SimpleNamespace(
            model_type="mistral3",
            text_config=SimpleNamespace(model_type="mistral4"),
        ),
    )

    assert _is_mistral4_config(config)


def test_non_mistral4_config_is_not_detected() -> None:
    config = SimpleNamespace(
        model_arch_config=SimpleNamespace(model_type="mistral3"),
        hf_config=SimpleNamespace(model_type="mistral3"),
        hf_text_config=SimpleNamespace(model_type="mistral"),
    )

    assert not _is_mistral4_config(config)


def test_local_mistral_native_fp8_eagle_is_detected_before_wrapping(
    tmp_path,
) -> None:
    config = SimpleNamespace(
        model=_write_native_eagle_params(tmp_path),
        model_arch_config=SimpleNamespace(
            model_type="deepseek_mtp",
            architectures=["EagleMistralLarge3ForCausalLM"],
        ),
        hf_config=SimpleNamespace(model_type="deepseek_mtp"),
    )

    assert _is_mistral_native_fp8_eagle_config(config)


def test_deepseek_eagle_is_not_detected(tmp_path) -> None:
    config = SimpleNamespace(
        model=_write_native_eagle_params(tmp_path),
        model_arch_config=SimpleNamespace(
            model_type="eagle",
            architectures=["EagleDeepseekV3ForCausalLM"],
        ),
        hf_config=SimpleNamespace(model_type="eagle"),
    )

    assert not _is_mistral_native_fp8_eagle_config(config)


def test_hf_eagle_without_native_params_is_not_detected(tmp_path) -> None:
    config = SimpleNamespace(
        model=str(tmp_path),
        model_arch_config=SimpleNamespace(
            model_type="eagle",
            architectures=["EagleMistralLarge3ForCausalLM"],
        ),
        hf_config=SimpleNamespace(model_type="eagle"),
    )

    assert not _is_mistral_native_fp8_eagle_config(config)


def test_fp8_discovered_during_verification_is_disabled(monkeypatch) -> None:
    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="mistral3",
            text_config=SimpleNamespace(model_type="mistral4"),
        ),
        quantization=None,
    )

    def reject_native_fp8(quant_method: str | None) -> None:
        raise AssertionError(f"native fp8 verification called for {quant_method}")

    platform = SimpleNamespace(
        device_name="npu",
        verify_quantization=reject_native_fp8,
    )

    def original_verify(candidate) -> None:
        candidate.quantization = "fp8"
        platform.verify_quantization(candidate.quantization)

    monkeypatch.setattr(patch_mistral4_config, "current_platform", platform)
    monkeypatch.setattr(
        patch_mistral4_config,
        "_ORIGINAL_VERIFY_QUANTIZATION",
        original_verify,
    )

    patch_mistral4_config._patched_verify_quantization(config)

    assert config.quantization is None
    assert platform.verify_quantization is reject_native_fp8


def test_fp8_auto_detection_is_not_reapplied(monkeypatch) -> None:
    model_config = SimpleNamespace(
        model_arch_config=SimpleNamespace(
            model_type="mistral3",
            quantization_config={"quant_method": "fp8"},
        ),
        hf_config=SimpleNamespace(
            model_type="mistral3",
            text_config=SimpleNamespace(model_type="mistral4"),
        ),
        quantization=None,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        quant_config="stale-fp8-config",
    )

    def reject_auto_detection(candidate) -> None:
        raise AssertionError(f"auto detection unexpectedly called for {candidate}")

    monkeypatch.setattr(
        patch_mistral4_config,
        "_ORIGINAL_AUTO_DETECT_QUANTIZATION",
        reject_auto_detection,
    )

    patch_mistral4_config._patched_maybe_auto_detect_quantization(vllm_config)

    assert model_config.quantization is None
    assert vllm_config.quant_config is None


def test_inner_mistral4_config_uses_checkpoint_detection(monkeypatch) -> None:
    model_config = SimpleNamespace(
        model_arch_config=SimpleNamespace(
            model_type="mistral4",
            quantization_config=None,
        ),
        hf_config=SimpleNamespace(
            model_type="mistral4",
            quantization_config=None,
        ),
        model="/models/mistral4",
        revision="main",
        quantization=None,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        quant_config=None,
    )
    calls = []

    def detect(model, revision=None):
        calls.append((model, revision))
        return "fp8"

    monkeypatch.setattr(
        patch_mistral4_config.quantization_utils,
        "detect_quantization_method",
        detect,
    )

    patch_mistral4_config._patched_maybe_auto_detect_quantization(vllm_config)

    assert calls == [("/models/mistral4", "main")]
    assert model_config.quantization is None
    assert vllm_config.quant_config is None


def test_native_eagle_fp8_is_disabled_during_verification(monkeypatch, tmp_path) -> None:
    config = SimpleNamespace(
        model=_write_native_eagle_params(tmp_path),
        model_arch_config=SimpleNamespace(
            model_type="deepseek_mtp",
            architectures=["EagleMistralLarge3ForCausalLM"],
        ),
        hf_config=SimpleNamespace(model_type="deepseek_mtp"),
        quantization=None,
    )

    def reject_native_fp8(quant_method: str | None) -> None:
        raise AssertionError(f"native fp8 verification called for {quant_method}")

    platform = SimpleNamespace(
        device_name="npu",
        verify_quantization=reject_native_fp8,
    )

    def original_verify(candidate) -> None:
        candidate.quantization = "fp8"
        platform.verify_quantization(candidate.quantization)

    monkeypatch.setattr(patch_mistral4_config, "current_platform", platform)
    monkeypatch.setattr(
        patch_mistral4_config,
        "_ORIGINAL_VERIFY_QUANTIZATION",
        original_verify,
    )

    patch_mistral4_config._patched_verify_quantization(config)

    assert config.quantization is None
    assert platform.verify_quantization is reject_native_fp8


def test_is_deepseek_mla_recognizes_mistral4(monkeypatch) -> None:
    monkeypatch.setattr(patch_mistral4_config, "_ORIGINAL_IS_DEEPSEEK_MLA", lambda _self: False)

    mistral4_convertor = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="mistral4"))
    other_convertor = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="llama"))

    assert patch_mistral4_config._patched_is_deepseek_mla(mistral4_convertor) is True
    assert patch_mistral4_config._patched_is_deepseek_mla(other_convertor) is False
