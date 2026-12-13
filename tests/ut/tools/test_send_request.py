# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest

from tools import send_request


@pytest.mark.parametrize(
    "bad_choice",
    [
        {"finish_reason": "error"},
        {"token_ids": []},
        {"logprobs": None},
        {"logprobs": {"content": [{"logprob": float("nan")}]}},
    ],
)
def test_chat_requires_requested_token_evidence(monkeypatch, bad_choice):
    choice = {
        "message": {"reasoning": "yes"},
        "finish_reason": "length",
        "token_ids": [42],
        "logprobs": {"content": [{"logprob": -0.2}]},
    }
    response = Mock()
    response.json.return_value = {"choices": [choice.copy(), choice], "usage": {"completion_tokens": 2}}
    monkeypatch.setattr(send_request.requests, "post", Mock(return_value=response))
    args = ("hello", "glm", Mock(), {"n": 2, "return_token_ids": True, "logprobs": True})
    send_request.send_v1_chat_completions(*args)
    choice.update(bad_choice)
    with pytest.raises(AssertionError):
        send_request.send_v1_chat_completions(*args)
