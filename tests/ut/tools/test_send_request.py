# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tools.send_request import validate_response


@pytest.mark.parametrize("expected", [{}, None], ids=["empty", "missing"])
def test_validate_response_enforces_model_length_without_token_expectations(expected: dict[str, int] | None) -> None:
    response = {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    validate_response(response, expected)
    validate_response(response, expected, max_model_len=15)
    with pytest.raises(AssertionError, match=r"total_tokens \(15\) exceeds max_model_len \(12\)"):
        validate_response(response, expected, max_model_len=12)
