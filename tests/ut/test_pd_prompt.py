# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

from vllm_ascend.ascend_config import SchedulerConfig
from vllm_ascend.platform import NPUPlatform


@pytest.mark.parametrize("embeds", [False, True])
def test_pd_prompt_prefill_boundary(monkeypatch, embeds):
    config = SchedulerConfig.from_additional_config({"scheduler_config": {"pd_max_prompt_tokens": 10}})
    monkeypatch.setattr("vllm_ascend.platform.get_ascend_config", lambda: SimpleNamespace(scheduler_config=config))
    params = SamplingParams(max_tokens=1, extra_args={"kv_transfer_params": {"do_remote_decode": True}})

    def prompt(n):
        if embeds:
            return {"type": "embeds", "prompt_embeds": torch.zeros(n, 2)}
        return {"type": "token", "prompt_token_ids": list(range(n))}

    NPUPlatform.validate_request(prompt(10), params)
    with pytest.raises(VLLMValidationError, match="Prompt length 11.*limit of 10"):
        NPUPlatform.validate_request(prompt(11), params)
    NPUPlatform.validate_request(prompt(11), SamplingParams())
    NPUPlatform.validate_request(
        prompt(11), SamplingParams(extra_args={"kv_transfer_params": {"do_remote_prefill": True}})
    )
    config.pd_max_prompt_tokens = None
    NPUPlatform.validate_request(prompt(11), params)


@pytest.mark.parametrize("limit", [0, -1])
def test_pd_prompt_rejects_invalid_limit(limit):
    with pytest.raises(ValueError, match="pd_max_prompt_tokens"):
        SchedulerConfig.from_additional_config({"scheduler_config": {"pd_max_prompt_tokens": limit}})
