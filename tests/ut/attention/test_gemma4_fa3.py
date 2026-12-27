# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU routing tests for A2/A3 Gemma 4 512-dim FA3 attention."""

from types import SimpleNamespace as NS

import pytest
import torch

from tests.ut.attention import test_minimax_fa3

profiles = test_minimax_fa3.profiles
selection = test_minimax_fa3.selection


def _configure_gemma4(runtime, *, device, installed, model_type, head_size, spec_state="none"):
    runtime.device = getattr(runtime.profiles.AscendDeviceType, device)
    runtime.installed = installed
    runtime.config.model_config = NS(
        hf_config=NS(architectures=["Gemma4ForCausalLM"], model_type=model_type),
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
    runtime.selector.use_mm_prefix = False


@pytest.mark.parametrize("device", ["A2", "A3", "A5", "_310P"])
@pytest.mark.parametrize("installed", [False, True])
@pytest.mark.parametrize("model_type", ["gemma4", "gemma4_text", "gemma4_mtp"])
@pytest.mark.parametrize("head_size", [256, 512])
@pytest.mark.parametrize("spec_state", ["none", "mtp"])
def test_gemma4_a2_a3_large_head_routing(selection, device, installed, model_type, head_size, spec_state):
    _configure_gemma4(
        selection,
        device=device,
        installed=installed,
        model_type=model_type,
        head_size=head_size,
        spec_state=spec_state,
    )
    expected = device in ("A2", "A3") and installed and head_size == 512
    assert ("flash_attention_v3" in selection.select()) is expected


def test_gemma4_multimodal_nested_text_config_routing(selection):
    selection.device = selection.profiles.AscendDeviceType.A3
    selection.installed = True
    selection.config.model_config = NS(
        hf_config=NS(architectures=["Gemma4ForConditionalGeneration"], text_config=NS(model_type="gemma4_text")),
        hf_text_config=NS(model_type="gemma4_text"),
    )
    selection.config.speculative_config = None
    selection.selector.head_size = 512
    selection.selector.use_mm_prefix = False
    assert "flash_attention_v3" in selection.select()

    # SWA layers (head_size=256) stay on the default FIA backend, while 512-dim global layers
    # still use FA3 even when is_mm_prefix_lm sets use_mm_prefix=True on Attention layers.
    selection.selector.head_size = 256
    assert "flash_attention_v3" not in selection.select()
    selection.selector.head_size = 512
    selection.selector.use_mm_prefix = True
    assert "flash_attention_v3" in selection.select()


def test_gemma4_fa3_pipeline_parallel_non_spec_only(selection):
    _configure_gemma4(selection, device="A3", installed=True, model_type="gemma4_text", head_size=512)
    selection.config.parallel_config.pipeline_parallel_size = 2
    assert "flash_attention_v3" in selection.select()

    _configure_gemma4(selection, device="A3", installed=True, model_type="gemma4_text", head_size=512, spec_state="mtp")
    selection.config.parallel_config.pipeline_parallel_size = 2
    assert "flash_attention_v3" not in selection.select()


@pytest.mark.parametrize(
    "fault",
    [
        "dtype",
        "kv_cache_dtype",
        "cache_dtype",
        "c8",
        "has_sink",
        "use_dcp",
        "use_rswa",
        "use_batch_invariant",
        "use_per_head_quant_scales",
        "use_adaptive_verification",
        "decode_context_parallel_size",
        "hisparse_config",
    ],
)
def test_gemma4_fa3_guards_fail_closed(selection, fault):
    _configure_gemma4(selection, device="A3", installed=True, model_type="gemma4_text", head_size=512)
    assert "flash_attention_v3" in selection.select()

    if fault == "dtype":
        selection.selector.dtype = torch.float32
    elif fault == "kv_cache_dtype":
        selection.selector.kv_cache_dtype = "int8"
    elif fault == "cache_dtype":
        selection.config.cache_config.cache_dtype = "int8"
    elif fault == "c8":
        selection.config.quant_config = NS(enable_c8_quant=True)
    elif fault == "decode_context_parallel_size":
        selection.config.parallel_config.decode_context_parallel_size = 2
    elif fault == "hisparse_config":
        selection.config.attention_config = NS(hisparse_config=NS())
    else:
        setattr(selection.selector, fault, True)

    assert "flash_attention_v3" not in selection.select()
