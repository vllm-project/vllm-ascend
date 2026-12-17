# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import io
import json
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

import pytest

from examples import prefix_cache_repro as repro


@pytest.mark.parametrize(
    "finish,reason,extra,expected",
    [
        ("stop", None, ["--require-stop"], 0),
        ("stop", None, ["--choice", "Paris", "--choice", "Berlin"], 0),
        ("stop", None, ["--choice", "Berlin", "--choice", "Madrid"], 1),
        ("length", None, ["--choice", "Paris", "--choice", "Berlin"], 1),
        ("length", None, [], 0),
        ("length", None, ["--require-stop"], 1),
        ("repetition", "repetition_detected", ["--detect-repetition", "8", "5"], 1),
        ("stop", "repetition_detected", [], 1),
    ],
)
def test_matching_text_is_not_sufficient(finish, reason, extra, expected):
    choice = {"message": {"content": "Paris"}, "finish_reason": finish, "stop_reason": reason}

    def respond(request, timeout):
        if "--choice" in extra:
            assert json.loads(request.data)["structured_outputs"] == {"choice": extra[1::2]}
        else:
            assert "structured_outputs" not in json.loads(request.data)
        if "--detect-repetition" in extra:
            assert json.loads(request.data)["repetition_detection"] == {"max_pattern_size": 8, "min_count": 5}
        response = io.BytesIO(json.dumps({"choices": [choice], "usage": {"completion_tokens": 12}}).encode())
        response.status = 200
        return response

    argv = ["repro", "--model", "test", "--serial-requests", "1", "--concurrent-requests", "1", *extra]
    out = io.StringIO()
    with patch.object(sys, "argv", argv), patch.object(repro.urllib_request, "urlopen", respond), redirect_stdout(out):
        assert repro.main() == expected
    report = json.loads(out.getvalue())
    assert report["consistent"]
    assert report["valid"] == (expected == 0)
    assert [row["finish_reason"] for row in report["requests"]] == [finish, finish]
    assert all(row["completion_tokens"] == 12 for row in report["requests"])


@pytest.mark.parametrize("finish,expected", [("stop", 0), ("length", 1), ("repetition", 1)])
def test_only_constrain_after_reasoning(finish, expected):
    calls = []

    def respond(request, timeout):
        params = json.loads(request.data)
        calls.append(params)
        if len(calls) == 1:
            assert params["stop_token_ids"] == [42]
            assert "structured_outputs" not in params
            data = {
                "prompt_token_ids": [1, 2],
                "choices": [{"finish_reason": finish, "stop_reason": 42, "token_ids": [7, 42]}],
            }
        else:
            assert request.full_url.endswith("/v1/completions")
            assert params["prompt"] == [1, 2, 7, 42]
            assert params["max_tokens"] == 6
            assert params["structured_outputs"] == {"choice": ["Paris", "Berlin"]}
            data = {"choices": [{"text": "Paris", "finish_reason": "stop"}]}
        response = io.BytesIO(json.dumps(data).encode())
        response.status = 200
        return response

    argv = [
        "repro",
        "--model",
        "test",
        "--serial-requests",
        "0",
        "--concurrent-requests",
        "1",
        "--reasoning-end-token-id",
        "42",
        "--choice",
        "Paris",
        "--choice",
        "Berlin",
    ]
    with (
        patch.object(sys, "argv", argv),
        patch.object(repro.urllib_request, "urlopen", respond),
        redirect_stdout(io.StringIO()),
    ):
        assert repro.main() == expected
    assert len(calls) == (2 if expected == 0 else 1)
