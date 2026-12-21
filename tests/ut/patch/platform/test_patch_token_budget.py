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

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler
from tests.ut.kv_offload.utils import create_request, create_vllm_config
from vllm_ascend.core.recompute_scheduler import AsyncRecomputeScheduler
from vllm_ascend.utils import vllm_version_is


@skipUnless(vllm_version_is("0.34.0"), "Release-only token budget check")
class TestTokenBudget(IsolatedAsyncioTestCase):
    messages = [{"role": "user", "content": "hello"}]

    def make_renderer(self, drafts=0, default=None, length=8):
        model = SimpleNamespace(
            model="test",
            served_model_name="test",
            hf_config=SimpleNamespace(model_type="test"),
            max_model_len=10,
            is_encoder_decoder=False,
            multimodal_config=None,
            enable_prompt_embeds=False,
            get_diff_sampling_param=lambda: {"max_tokens": default},
        )
        spec = SimpleNamespace(num_speculative_tokens=drafts) if drafts else None
        scheduler = SimpleNamespace(async_scheduling=False)
        renderer = Mock(tokenizer=None, config=SimpleNamespace(speculative_config=spec, scheduler_config=scheduler))
        renderer.render_chat_async = AsyncMock(return_value=([[]], [tokens_input([1] * length)]))
        return OnlineRenderer(
            model, renderer, request_logger=None, chat_template=None, chat_template_content_format="auto"
        )

    async def test_chat_rejects_one_over_then_accepts_exact_fit(self):
        for drafts in (0, 3):
            with self.subTest(drafts=drafts):
                renderer = self.make_renderer(drafts, length=8 - drafts)
                request = ChatCompletionRequest(messages=self.messages, max_tokens=1, max_completion_tokens=3)
                with self.assertRaisesRegex(VLLMValidationError, "max_completion_tokens=3"):
                    await renderer.render_chat(request)

                for limit in (2, None):
                    request = ChatCompletionRequest(messages=self.messages, max_tokens=limit)
                    _, inputs = await renderer.render_chat(request)
                    self.assertEqual(len(inputs[0]["prompt_token_ids"]), 8 - drafts)
                    self.assertEqual(request.max_tokens, 2 if drafts else limit)

    async def test_decode_checks_reused_ids_and_reserves_one_sample(self):
        renderer = self.make_renderer(drafts=3)

        def reused(length, limit=None):
            return ChatCompletionRequest(
                messages=self.messages, max_tokens=limit, kv_transfer_params={"prompt_token_ids": [1] * length}
            )

        with self.assertRaisesRegex(VLLMValidationError, "max_tokens=3"):
            await renderer.render_chat(reused(5, 3))
        with self.assertRaisesRegex(VLLMValidationError, "at least one output token"):
            await renderer.render_chat(reused(7))
        request = reused(6)
        await renderer.render_chat(request)
        self.assertEqual(request.max_tokens, 1)

    async def test_async_reserves_unverified_drafts_before_the_next_step(self):
        config = create_vllm_config(speculative_method="mtp", num_speculative_tokens=3)
        config.kv_transfer_config = None
        config.scheduler_config.async_scheduling = True
        config.model_config.max_model_len = 10
        renderer = OnlineRenderer(
            config.model_config,
            Mock(tokenizer=None, config=config),
            request_logger=None,
            chat_template=None,
            chat_template_content_format="auto",
        )

        async def render(length, limit=None):
            request = ChatCompletionRequest(
                messages=self.messages,
                max_completion_tokens=limit,
                kv_transfer_params={"prompt_token_ids": [1] * length},
            )
            await renderer.render_chat(request)
            return request.build_tok_params(renderer.model_config).max_output_tokens

        with self.assertRaises(VLLMValidationError):
            await render(3, 2)
        self.assertEqual(await render(6, 1), 1)

        for length, expected_limit, next_width in ((2, 2, 4), (3, 1, 0)):
            limit = await render(length)
            self.assertEqual(limit, expected_limit)
            scheduler = create_dyntra_lb_scheduler(config, scheduler_cls=AsyncRecomputeScheduler)
            req = create_request(1, num_tokens=length, max_tokens=limit)
            scheduler.add_request(req)
            req.num_computed_tokens = length - 1  # Replay the last prompt token.
            self.assertEqual(scheduler.schedule().num_scheduled_tokens[req.request_id], 4)
            # Schedule again before verification settles. Never dispatch a clipped query.
            self.assertEqual(scheduler.schedule().num_scheduled_tokens.get(req.request_id, 0), next_width)

    async def test_completion_checks_each_prompt(self):
        renderer = self.make_renderer()
        prompts = [[1], [1] * 8]
        renderer.renderer.render_cmpl_async = AsyncMock(return_value=[tokens_input(ids) for ids in prompts])
        with self.assertRaisesRegex(VLLMValidationError, "max_tokens=3"):
            await renderer.render_completion(CompletionRequest(prompt=prompts, max_tokens=3))

    async def test_responses_limits_implicit_output_and_preserves_smaller_default(self):
        for default, expected in ((None, 2), (5, 2), (1, None)):
            renderer = self.make_renderer(drafts=3, default=default, length=5)
            request = ResponsesRequest(input="hello")
            await renderer.render_responses(request)
            self.assertEqual(request.max_output_tokens, expected)

    async def test_responses_rejects_explicit_overflow(self):
        renderer = self.make_renderer()
        with self.assertRaisesRegex(VLLMValidationError, "max_output_tokens=3"):
            await renderer.render_responses(ResponsesRequest(input="hello", max_output_tokens=3))
