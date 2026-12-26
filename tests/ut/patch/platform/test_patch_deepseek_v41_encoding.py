#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from typing import Any

from vllm.tokenizers import deepseek_v41_encoding

import vllm_ascend.patch.platform.patch_deepseek_v41_encoding  # noqa: F401


class TestPatchDeepseekV41Encoding(unittest.TestCase):
    def test_leading_system_rendering(self) -> None:
        cases: list[tuple[str, list[dict[str, Any]], dict[str, Any], str]] = [
            (
                "system_only_chat",
                [{"role": "system", "content": "hi"}],
                {"thinking_mode": "chat"},
                "<｜begin▁of▁sentence｜><｜System｜>hi<｜Assistant｜></think>",
            ),
            (
                "system_only_thinking",
                [{"role": "system", "content": "hi"}],
                {"thinking_mode": "thinking", "reasoning_effort": "low"},
                "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 "
                "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                "hi<｜Assistant｜><think>",
            ),
            (
                "system_only_no_generation_prompt",
                [{"role": "system", "content": "hi"}],
                {"thinking_mode": "chat", "add_generation_prompt": False},
                "<｜begin▁of▁sentence｜><｜System｜>hi",
            ),
            (
                "leading_system_before_assistant",
                [
                    {"role": "system", "content": "policy"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "q"},
                ],
                {"thinking_mode": "thinking"},
                "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 "
                "(range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                "policy<｜Assistant｜></think>hello<｜end▁of▁sentence｜>"
                "<｜User｜>q<｜Assistant｜><think>",
            ),
            (
                "leading_system_before_user_unchanged",
                [
                    {"role": "system", "content": "policy"},
                    {"role": "user", "content": "hi"},
                ],
                {"thinking_mode": "chat"},
                "<｜begin▁of▁sentence｜><｜System｜>policy<｜User｜>hi<｜Assistant｜></think>",
            ),
        ]
        for name, messages, kwargs, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(deepseek_v41_encoding.encode_messages(messages, **kwargs), expected)
