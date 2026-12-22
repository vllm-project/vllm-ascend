# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Exercise MiniMax Flash draft selection on CPU without NPU imports."""

from types import SimpleNamespace

import pytest
import torch

from tests.ut.attention import test_minimax_fa3

profiles = test_minimax_fa3.profiles
selection = test_minimax_fa3.selection


@pytest.fixture
def selector_runtime(selection):
    selection.device = selection.profiles.AscendDeviceType.A5
    selection.installed = False
    selection.backends.model_tag = "dspark_head"
    selection.config.speculative_config.target_model_config.hf_text_config = SimpleNamespace(
        model_type="minimax_m3_text"
    )
    return selection


@pytest.mark.parametrize("architecture", ["MiniMaxM31FlashA3DSparkModel", "DSparkMiniMaxDraftModel"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("model_type", ["minimax_m3_text", "minimax_m3_vl_text"])
def test_flash_draft_selection(selector_runtime, architecture, dtype, model_type):
    r = selector_runtime
    r.config.speculative_config.draft_model_config.architectures = [architecture]
    r.config.speculative_config.target_model_config.hf_text_config.model_type = model_type
    r.selector.dtype = dtype
    assert "fa_v1." in r.select()


def test_flash_draft_selection_preserves_physical_pcp_when_selector_clears_use_pcp(selector_runtime):
    r = selector_runtime
    r.config.parallel_config.prefill_context_parallel_size = 4
    r.selector.use_pcp = False
    assert "fa_v1." in r.select()
    r.selector.use_pcp = True
    assert "attention_v1." in r.select()
