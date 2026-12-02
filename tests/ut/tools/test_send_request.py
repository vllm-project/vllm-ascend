# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest

from tools.send_request import validate_response


class TestValidateResponse(unittest.TestCase):
    def setUp(self):
        self.response = {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}

    def test_without_expected_enforces_model_length(self):
        for expected in ({}, None):
            with (
                self.subTest(expected=expected),
                self.assertRaisesRegex(AssertionError, r"total_tokens \(15\) exceeds max_model_len \(12\)"),
            ):
                validate_response(self.response, expected, max_model_len=12)

    def test_without_expected_allows_model_length_boundary(self):
        for expected in ({}, None):
            with self.subTest(expected=expected):
                validate_response(self.response, expected, max_model_len=15)

    def test_without_expected_allows_unbounded_usage(self):
        for expected in ({}, None):
            with self.subTest(expected=expected):
                validate_response(self.response, expected)

    def test_expected_model_length_overrides_server_limit(self):
        validate_response(self.response, {"max_model_len": 15}, max_model_len=12)
        with self.assertRaisesRegex(AssertionError, r"max_model_len \(14\)"):
            validate_response(self.response, {"max_model_len": 14}, max_model_len=20)

    def test_expected_token_checks(self):
        validate_response(self.response, {"prompt_tokens": 10, "completion_tokens": 5})
        for field in ("prompt_tokens", "completion_tokens"):
            with self.subTest(field=field), self.assertRaisesRegex(AssertionError, f"{field} mismatch"):
                validate_response(self.response, {field: 1})
