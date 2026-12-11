# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
from vllm.parser.kimi_k3 import KimiK3Parser
from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser

from vllm_ascend.patch.platform import patch_kimi_k3_reasoning  # noqa: F401

THINK = "<|open|>think<|sep|>"
END = "<|close|>think<|sep|>"
RESPONSE = "<|open|>response<|sep|>"


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        # All three markers have a common token prefix and span multiple IDs.
        return list(text.encode())

    def get_vocab(self):
        return {}


class DelegatingParser(KimiK3Parser):
    reasoning_parser_cls = KimiK3ReasoningParser


@pytest.mark.parametrize(
    ("thinking", "text", "expected"),
    [
        (True, "abc", ("abc", None, 3)),
        (True, THINK + "abc", ("abc", None, 3)),
        (True, "abc" + END + RESPONSE + "answer", ("abc", "answer", 3)),
        (True, THINK + "abc" + END + RESPONSE + "answer", ("abc", "answer", 3)),
        (True, RESPONSE + "answer", (None, "answer", 0)),
        (True, "", (None, None, 0)),
        (False, "answer", (None, "answer", 0)),
    ],
)
def test_kimi_k3_reasoning_and_usage(thinking, text, expected):
    tokenizer = Tokenizer()
    kwargs = {"chat_template_kwargs": {"enable_thinking": thinking}}
    parser = KimiK3ReasoningParser(tokenizer, **kwargs)
    reasoning, content = parser.extract_reasoning(text, SimpleNamespace(tools=None))
    count = DelegatingParser(tokenizer, **kwargs).count_reasoning_tokens(tokenizer.encode(text))
    assert (reasoning, content, count) == expected
