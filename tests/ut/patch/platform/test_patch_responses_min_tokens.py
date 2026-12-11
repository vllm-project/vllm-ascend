# SPDX-License-Identifier: Apache-2.0

import pytest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError


def test_responses_min_tokens_schema():
    field = ResponsesRequest.model_json_schema()["properties"]["min_tokens"]
    assert field["type"] == "integer"
    assert field["default"] == 0


@pytest.mark.parametrize("options,expected", [({}, 0), ({"min_tokens": 0}, 0), ({"min_tokens": 1}, 1)])
def test_responses_min_tokens_reaches_sampling_params(options, expected):
    request = ResponsesRequest.model_validate({"input": "hello", "max_output_tokens": 1, **options})
    assert request.to_sampling_params(default_max_tokens=16).min_tokens == expected


@pytest.mark.parametrize("min_tokens", [-1, 3])
def test_responses_min_tokens_respects_effective_limit(min_tokens):
    request = ResponsesRequest.model_validate({"input": "hello", "max_output_tokens": 8, "min_tokens": min_tokens})
    with pytest.raises(VLLMValidationError, match="min_tokens"):
        request.to_sampling_params(default_max_tokens=2)
