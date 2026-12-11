# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from vllm.entrypoints.openai.responses.protocol import ResponsesRequest


def test_responses_pd_prefill_sampling_params():
    kv_transfer_params = {"do_remote_decode": True, "do_remote_prefill": False}
    request = ResponsesRequest.model_validate(
        {"input": "hello", "max_output_tokens": 1, "min_tokens": 1, "kv_transfer_params": kv_transfer_params}
    )

    params = request.to_sampling_params(default_max_tokens=16)

    assert params.max_tokens == 1
    assert params.min_tokens == 1
    assert params.extra_args["kv_transfer_params"] == kv_transfer_params


def test_responses_min_tokens_defaults_to_zero():
    request = ResponsesRequest.model_validate({"input": "hello"})
    assert request.to_sampling_params(default_max_tokens=16).min_tokens == 0
