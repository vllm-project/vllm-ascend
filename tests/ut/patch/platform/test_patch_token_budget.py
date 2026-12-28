# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
from vllm.config import CUDAGraphMode
from vllm.sampling_params import SamplingParams
from vllm.v1.request import Request

from vllm_ascend.core.recompute_scheduler import RecomputeScheduler, RecomputeSchedulerConfig
from vllm_ascend.patch.platform import patch_token_budget as budget


@pytest.fixture
def config():
    target = NS(
        architecture="KimiK31ForConditionalGeneration",
        max_model_len=4096,
        hf_text_config=NS(max_position_embeddings=8192),
    )
    draft = NS(max_model_len=4096, hf_text_config=NS(max_position_embeddings=8192))
    with patch("vllm_ascend.ascend_config.get_ascend_config") as ascend:
        ascend.return_value.finegrained_tp_config.requires_graph.return_value = True
        yield NS(
            model_config=target,
            scheduler_config=Mock(spec=RecomputeSchedulerConfig, async_scheduling=True),
            cache_config=NS(enable_prefix_caching=False, mamba_block_size=4096, block_size=768),
            speculative_config=NS(
                method="dspark", num_speculative_tokens=3, draft_model_config=draft, max_model_len=None
            ),
            compilation_config=NS(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
            parallel_config=NS(data_parallel_size=2),
        )


@pytest.mark.parametrize(
    "prompt,requested,expected", [(4080, 16, 16), (4080, 116, 16), (4094, 2, 2), (4095, 1, 1), (4080, 3, 3)]
)
def test_internal_capacity_keeps_output_limit(config, prompt, requested, expected):
    req = Request(
        request_id="boundary",
        prompt_token_ids=[1] * prompt,
        sampling_params=SamplingParams(max_tokens=requested),
        pooling_params=None,
    )
    with (
        patch.object(RecomputeScheduler, "__init__", return_value=None),
        patch.object(RecomputeScheduler, "add_request", autospec=True) as original,
    ):
        budget.reserve_verification_capacity(config)
        scheduler = RecomputeScheduler()
        assert scheduler.max_model_len == 4102
        scheduler.add_request(req)
        original.assert_called_once_with(scheduler, req)
    assert req.max_tokens == expected
    # A fully accepted group can cross the public limit. Only its first
    # token should be returned when one output slot is left.
    req.append_output_token_ids([2] * (expected - 1))
    req.num_output_placeholders = 4
    req.num_computed_tokens = prompt + expected + 2
    tokens, stopped = scheduler._update_request_with_output(req, [3, 4, 5, 6])
    assert stopped and tokens == [3]
    assert req.num_output_tokens == expected
    assert req.num_output_placeholders == 0
    assert config.model_config.max_model_len == 4608
    assert config.speculative_config.draft_model_config.max_model_len == 4608
    assert config.cache_config.mamba_block_size == 4608


def test_rejection_reserve(config):
    # The async scheduler skips when computed + 2 - placeholders >= limit.
    # The last eligible step has four pending placeholders and computed=4097.
    computed = 4096 + 4 - 3
    assert budget._internal_capacity(config) == computed + 4 + 1
    config.scheduler_config.async_scheduling = False
    assert budget._internal_capacity(config) == 4099


@pytest.mark.parametrize("which", ["target", "draft", "explicit", "other_scheduler"])
def test_keep_renderer_guard_without_headroom(config, which):
    if which == "target":
        config.model_config.hf_text_config.max_position_embeddings = 4096
    elif which == "draft":
        config.speculative_config.draft_model_config.hf_text_config.max_position_embeddings = 4101
    elif which == "explicit":
        config.speculative_config.max_model_len = 4096
    else:
        config.scheduler_config = NS(async_scheduling=True)
    assert budget._internal_capacity(config) is None
    budget.reserve_verification_capacity(config)
    assert config.model_config.max_model_len == 4096
