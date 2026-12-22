# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Exercise MiniMax Flash draft selection on CPU without NPU imports."""

import sys

import pytest
import torch

from tests.ut.attention import test_minimax_fa3

profiles = test_minimax_fa3.profiles
selection = test_minimax_fa3.selection


@pytest.fixture
def selector_runtime(selection):
    selection.device = selection.profiles.AscendDeviceType.A5
    selection.backends = sys.modules["vllm.compilation"].backends
    selection.backends.model_tag = "dspark_head"
    return selection


@pytest.mark.parametrize("architecture", ["MiniMaxM31FlashA3DSparkModel", "DSparkMiniMaxDraftModel"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("model_type", ["minimax_m3_text", "minimax_m3_vl_text"])
def test_flash_draft_selection(selector_runtime, architecture, dtype, model_type):
    r = selector_runtime
    r.config.speculative_config.draft_model_config.architectures = [architecture]
    r.config.speculative_config.target_model_config.hf_config.model_type = model_type
    r.selector.dtype = dtype
    assert "fa_v1." in r.select()


def test_flash_draft_selection_preserves_physical_pcp_when_selector_clears_use_pcp(selector_runtime):
    r = selector_runtime
    r.config.parallel_config.prefill_context_parallel_size = 4
    r.selector.use_pcp = False
    assert "fa_v1." in r.select()
    r.selector.use_pcp = True
    assert "fa_v1." not in r.select()


@pytest.mark.parametrize("method", ["eagle3", "mtp"])
def test_eagle_head_keeps_target_and_layer_guards(selector_runtime, method):
    r = selector_runtime
    r.backends.model_tag = "eagle_head"
    r.config.speculative_config.method = method
    r.config.speculative_config.draft_model_config.architectures = [
        "Eagle3Qwen3ForCausalLM" if method == "eagle3" else "Qwen3NextMTP"
    ]
    r.config.model_config.hf_config.architectures = ["Qwen3ForCausalLM"]
    assert "fa_v1." in r.select()
    r.selector.use_dcp = True
    assert "fa_v1." not in r.select()
    r.selector.use_dcp = False
    r.config.model_config.hf_config.architectures = ["OtherForCausalLM"]
    assert "fa_v1." in r.select()


@pytest.mark.parametrize("device,expected", [("A2", "attention_v1."), ("A3", "flash_attention_v3."), ("A5", "fa_v1.")])
def test_dspark_selection_isolates_local_draft_kv(selector_runtime, device, expected):
    r = selector_runtime
    r.device = getattr(r.profiles.AscendDeviceType, device)
    r.config.cache_config.cache_dtype = "int8"
    r.config.speculative_config.draft_model_config.architectures = ["UnknownDraft"]
    r.config.model_config.hf_config.architectures = ["UnknownTarget"]
    r.selector.kv_cache_dtype = "bfloat16"
    assert expected in r.select()
    r.selector.kv_cache_dtype = "int8"
    assert "attention_v1." in r.select()
    r.selector.kv_cache_dtype = "bfloat16"
    r.backends.model_tag = "backbone"
    assert "attention_v1." in r.select()


@pytest.mark.parametrize("device", ["A3", "A5"])
@pytest.mark.parametrize("fault", ["adaptive", "pp", "unknown_method", "mismatched_tag", "unsupported_head"])
def test_dspark_selection_guards(selector_runtime, device, fault):
    r = selector_runtime
    r.device = getattr(r.profiles.AscendDeviceType, device)
    if fault == "adaptive":
        r.config.speculative_config.enable_adaptive_verification = True
    elif fault == "pp":
        r.config.parallel_config.pipeline_parallel_size = 2
    elif fault == "unknown_method":
        r.config.speculative_config.method = "unknown"
    elif fault == "mismatched_tag":
        r.backends.model_tag = "dflash_head"
    else:
        r.selector.head_size = 160
    assert "attention_v1." in r.select()
