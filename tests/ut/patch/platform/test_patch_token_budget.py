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
        self.renderer = self.make_renderer()
        self.messages = [{"role": "user", "content": "hello"}]

    def make_renderer(self, spec_tokens=0, default_limit=None):
        config = SimpleNamespace(
            model="test",
            served_model_name="test",
            hf_config=SimpleNamespace(model_type="test"),
            max_model_len=10,
            is_encoder_decoder=False,
            multimodal_config=None,
            enable_prompt_embeds=False,
            get_diff_sampling_param=lambda: {"max_tokens": default_limit},
        )
        spec = SimpleNamespace(num_speculative_tokens=spec_tokens) if spec_tokens else None
        renderer = Mock(tokenizer=None, config=SimpleNamespace(speculative_config=spec))
        return OnlineRenderer(
            config, renderer, request_logger=None, chat_template=None, chat_template_content_format="auto"
        )

    async def test_speculative_overflow_rejects_only_that_request(self):
        renderer = self.make_renderer(spec_tokens=3)
        prompt = tokens_input([1] * 5)
        renderer.renderer.render_chat_async = AsyncMock(return_value=([[]], [prompt]))
        with self.assertRaisesRegex(VLLMValidationError, "3 speculative tokens"):
            await renderer.render_chat(ChatCompletionRequest(messages=self.messages, max_completion_tokens=3))

        _, inputs = await renderer.render_chat(ChatCompletionRequest(messages=self.messages, max_completion_tokens=2))
        self.assertEqual(inputs, [prompt])

    async def test_speculative_implicit_output_keeps_smaller_server_default(self):
        for default_limit, expected in ((None, 2), (5, 2), (1, None)):
            renderer = self.make_renderer(spec_tokens=3, default_limit=default_limit)
            renderer.renderer.render_chat_async = AsyncMock(return_value=([[]], [tokens_input([1] * 5)]))
            request = ResponsesRequest(input="hello")
            await renderer.render_responses(request)
            self.assertEqual(request.max_output_tokens, expected)

    async def test_speculative_decode_needs_room_for_one_sample(self):
        renderer = self.make_renderer(spec_tokens=3)
        request = ChatCompletionRequest(messages=self.messages, kv_transfer_params={"prompt_token_ids": [1] * 7})
        with self.assertRaisesRegex(VLLMValidationError, "at least one output token"):
            await renderer.render_chat(request)

        request = ChatCompletionRequest(messages=self.messages, kv_transfer_params={"prompt_token_ids": [1] * 6})
        await renderer.render_chat(request)
        self.assertEqual(request.max_tokens, 1)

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
