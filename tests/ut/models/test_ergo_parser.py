# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm_ascend.models.ergo.parser import _ergo_arg_converter


@pytest.mark.parametrize(
    ("args", "expected"),
    [('{"x":2}', '{"x": 2}'), ('{"x":}', '{"x":}'), ('{"x":2', '{"x":2')],
)
def test_ergo_tool_argument_conversion(args: str, expected: str):
    raw = '{"name":"f","arguments":' + args
    assert _ergo_arg_converter(raw, partial=True) == ""
    assert _ergo_arg_converter(raw, partial=False) == expected
