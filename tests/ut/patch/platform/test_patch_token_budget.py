# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, Mock

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.inputs import tokens_input
from vllm.renderers.online_renderer import OnlineRenderer

from vllm_ascend.utils import vllm_version_is


@skipUnless(vllm_version_is("0.34.0"), "Release-only token budget check")
class TestTokenBudget(IsolatedAsyncioTestCase):
    def setUp(self):
        config = SimpleNamespace(
            model="test",
            served_model_name="test",
            hf_config=SimpleNamespace(model_type="test"),
            max_model_len=10,
            is_encoder_decoder=False,
            multimodal_config=None,
            enable_prompt_embeds=False,
        )
        self.renderer = OnlineRenderer(
            config, Mock(tokenizer=None), request_logger=None, chat_template=None, chat_template_content_format="auto"
        )
        self.messages = [{"role": "user", "content": "hello"}]

    async def test_chat_checks_rendered_length_and_prefers_max_completion_tokens(self):
        prompt = tokens_input([1] * 8)
        self.renderer.renderer.render_chat_async = AsyncMock(return_value=([[]], [prompt]))
        request = ChatCompletionRequest(messages=self.messages, max_tokens=1, max_completion_tokens=3)
        with self.assertRaisesRegex(VLLMValidationError, "max_completion_tokens=3"):
            await self.renderer.render_chat(request)

        for limit in (2, None):
            request = ChatCompletionRequest(messages=self.messages, max_tokens=limit)
            _, inputs = await self.renderer.render_chat(request)
            self.assertEqual(inputs, [prompt])

    async def test_decode_reused_ids_cannot_bypass_budget(self):
        request = ChatCompletionRequest(
            messages=self.messages, max_tokens=3, kv_transfer_params={"prompt_token_ids": [1] * 8}
        )
        with self.assertRaisesRegex(VLLMValidationError, "max_tokens=3"):
            await self.renderer.render_chat(request)

    async def test_completion_checks_each_prompt(self):
        prompts = [[1], [1] * 8]
        self.renderer.renderer.render_cmpl_async = AsyncMock(return_value=[tokens_input(ids) for ids in prompts])
        with self.assertRaisesRegex(VLLMValidationError, "max_tokens=3"):
            await self.renderer.render_completion(CompletionRequest(prompt=prompts, max_tokens=3))

    async def test_responses_checks_output_budget(self):
        self.renderer.renderer.render_chat_async = AsyncMock(return_value=([[]], [tokens_input([1] * 8)]))
        with self.assertRaisesRegex(VLLMValidationError, "max_output_tokens=3"):
            await self.renderer.render_responses(ResponsesRequest(input="hello", max_output_tokens=3))
