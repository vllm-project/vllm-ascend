# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU routing tests for Gemma 4 FA3 decoder attention (all layers on A3/A5; 512-dim full on A2)."""

from types import SimpleNamespace as NS

import pytest
import torch

from tests.ut.attention import test_minimax_fa3

profiles = test_minimax_fa3.profiles
selection = test_minimax_fa3.selection


def _configure_gemma4(
    runtime,
    *,
    device,
    installed,
    model_type,
    head_size,
    has_sliding_window=False,
    spec_state="none",
):
    runtime.device = getattr(runtime.profiles.AscendDeviceType, device)
    runtime.installed = installed
    runtime.config.model_config = NS(
        architecture="Gemma4ForCausalLM",
        hf_config=NS(architectures=["Gemma4ForCausalLM"]),
        hf_text_config=NS(model_type=model_type),
    )
    runtime.config.speculative_config = (
        None if spec_state == "none" else NS(method="mtp", draft_model_config=NS(), enable_adaptive_verification=False)
    )
    runtime.config.parallel_config.pipeline_parallel_size = 1
    runtime.config.parallel_config.decode_context_parallel_size = 1
    runtime.config.quant_config = None
    runtime.config.attention_config = NS(hisparse_config=None)
    runtime.selector.head_size = head_size
    runtime.selector.attn_type = "decoder"
    runtime.selector.has_sliding_window = has_sliding_window
    runtime.selector.use_non_causal = False
    runtime.selector.use_mm_prefix = False


@pytest.mark.parametrize(
    ("device", "head_size", "has_sliding_window", "expected_fa3"),
    [
        ("A2", 512, False, True),
        ("A2", 256, True, False),
        ("A2", 512, True, False),
        ("A3", 512, False, True),
        ("A3", 256, True, True),
        ("A5", 512, False, True),
        ("A5", 256, True, True),
        ("_310P", 512, False, False),
        ("_310P", 256, True, False),
    ],
)
def test_gemma4_device_and_layer_routing(selection, device, head_size, has_sliding_window, expected_fa3):
    _configure_gemma4(
        selection,
        device=device,
        installed=True,
        model_type="gemma4_text",
        head_size=head_size,
        has_sliding_window=has_sliding_window,
    )
    assert ("flash_attention_v3" in selection.select()) is expected_fa3


@pytest.mark.parametrize(
    "model_type",
    ["gemma4", "gemma4_text", "gemma4_mtp", "gemma4_unified", "gemma4_unified_text"],
)
@pytest.mark.parametrize(
    ("head_size", "has_sliding_window"),
    [(256, True), (512, False)],
)
def test_gemma4_model_types_and_mtp_route_to_fa3(selection, model_type, head_size, has_sliding_window):
    spec_state = "mtp" if model_type == "gemma4_mtp" else "none"
    _configure_gemma4(
        selection,
        device="A3",
        installed=True,
        model_type=model_type,
        head_size=head_size,
        has_sliding_window=has_sliding_window,
        spec_state=spec_state,
    )
    assert "flash_attention_v3" in selection.select()


def test_gemma4_multimodal_text_config_and_mm_prefix_routing(selection):
    _configure_gemma4(
        selection, device="A3", installed=True, model_type="gemma4_text", head_size=512, has_sliding_window=False
    )
    selection.config.model_config.architecture = "Gemma4ForConditionalGeneration"
    assert "flash_attention_v3" in selection.select()

    # Both SWA (256-dim, use_mm_prefix=True) and full (512-dim) decoder layers
    # route to FA3 on A3/A5.
    selection.selector.head_size = 256
    selection.selector.has_sliding_window = True
    selection.selector.use_mm_prefix = True
    assert "flash_attention_v3" in selection.select()

    selection.selector.head_size = 512
    selection.selector.has_sliding_window = False
    selection.selector.use_mm_prefix = True
    assert "flash_attention_v3" in selection.select()

    # Non-decoder layers (vision/audio encoders) must not enter FA3.
    selection.selector.attn_type = "encoder_only"
    assert "flash_attention_v3" not in selection.select()


def test_gemma4_a5_mxfp4_weight_quant_with_bf16_kv_routes_to_fa3(selection):
    _configure_gemma4(
        selection, device="A5", installed=True, model_type="gemma4_text", head_size=256, has_sliding_window=True
    )
    selection.config.quant_config = NS(enable_c8_quant=False)
    assert "flash_attention_v3" in selection.select()


@pytest.mark.parametrize("installed", [True, False])
@pytest.mark.parametrize(("head_size", "has_sliding_window"), [(256, True), (512, False)])
def test_gemma4_slot_decision_rejects_inner_language_model(selection, installed, head_size, has_sliding_window):
    _configure_gemma4(
        selection,
        device="A3",
        installed=installed,
        model_type="gemma4_text",
        head_size=head_size,
        has_sliding_window=has_sliding_window,
    )
    # with_hf_config replaces hf_config.architectures with ["Gemma4ForCausalLM"].
    # SlotDecision sets the full layers' prefix flags only after constructing them.
    selection.config.model_config.architecture = "Gemma4ForSlotDecision"
    with pytest.raises(ValueError, match="Gemma4ForSlotDecision"):
        selection.select()


def test_diffusion_gemma_bypasses_gemma4_fa3_guards(selection):
    # Reusing Gemma4Model does not change DiffusionGemma's text model type.
    _configure_gemma4(selection, device="A3", installed=False, model_type="diffusion_gemma_text", head_size=512)
    model_config = selection.config.model_config
    model_config.architecture = "DiffusionGemmaForBlockDiffusion"
    model_config.hf_config.architectures = [model_config.architecture]
    selection.selector.use_mm_prefix = True
    selection.selector.use_non_causal = True
    assert "flash_attention_v3" not in selection.select()


def test_gemma4_fa3_pipeline_parallel_non_spec_only(selection):
    for device, head_size, has_sw in (("A2", 512, False), ("A3", 256, True), ("A5", 256, True)):
        _configure_gemma4(
            selection,
            device=device,
            installed=True,
            model_type="gemma4_text",
            head_size=head_size,
            has_sliding_window=has_sw,
        )
        selection.config.parallel_config.pipeline_parallel_size = 2
        assert "flash_attention_v3" in selection.select()

    _configure_gemma4(selection, device="A3", installed=True, model_type="gemma4_text", head_size=512, spec_state="mtp")
    selection.config.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline_parallel_size=2 with speculative decoding"):
        selection.select()


@pytest.mark.parametrize(("device", "head_size", "has_sliding_window"), [("A3", 512, False), ("A5", 256, True)])
@pytest.mark.parametrize(
    "fault",
    [
        "not_installed",
        "dtype",
        "kv_cache_dtype",
        "cache_dtype",
        "fp8_cache_dtype",
        "mxfp8_cache_dtype",
        "c8",
        "has_sink",
        "use_dcp",
        "use_non_causal",
        "use_rswa",
        "use_batch_invariant",
        "use_per_head_quant_scales",
        "use_adaptive_verification",
        "decode_context_parallel_size",
        "hisparse_config",
    ],
)
def test_gemma4_fa3_guards_fail_fast(selection, device, head_size, has_sliding_window, fault):
    _configure_gemma4(
        selection,
        device=device,
        installed=True,
        model_type="gemma4_text",
        head_size=head_size,
        has_sliding_window=has_sliding_window,
    )
    assert "flash_attention_v3" in selection.select()

    if fault == "not_installed":
        selection.installed = False
    elif fault == "dtype":
        selection.selector.dtype = torch.float32
    elif fault == "kv_cache_dtype":
        selection.selector.kv_cache_dtype = "int8"
    elif fault == "cache_dtype":
        selection.config.cache_config.cache_dtype = "int8"
    elif fault == "fp8_cache_dtype":
        selection.config.cache_config.cache_dtype = "fp8"
    elif fault == "mxfp8_cache_dtype":
        selection.config.cache_config.cache_dtype = "mxfp8"
    elif fault == "c8":
        selection.config.quant_config = NS(enable_c8_quant=True)
    elif fault == "decode_context_parallel_size":
        selection.config.parallel_config.decode_context_parallel_size = 2
    elif fault == "hisparse_config":
        selection.config.attention_config = NS(hisparse_config=NS())
    else:
        setattr(selection.selector, fault, True)

    expected_match = {
        "not_installed": "is not installed",
        "dtype": "dtype=torch.float32",
        "kv_cache_dtype": "kv_cache_dtype='int8'",
        "cache_dtype": "cache_dtype='int8'",
        "fp8_cache_dtype": "cache_dtype='fp8'",
        "mxfp8_cache_dtype": "cache_dtype='mxfp8'",
        "c8": "enable_c8_quant=True",
        "has_sink": "has_sink=True",
        "use_dcp": "use_dcp=True",
        "use_non_causal": "requires causal decoder attention",
        "use_rswa": "use_rswa=True",
        "use_batch_invariant": "use_batch_invariant=True",
        "use_per_head_quant_scales": "use_per_head_quant_scales=True",
        "use_adaptive_verification": "use_adaptive_verification=True",
        "decode_context_parallel_size": "decode_context_parallel_size=2",
        "hisparse_config": "does not support HiSparse",
    }[fault]
    with pytest.raises(ValueError, match=expected_match):
        selection.select()
