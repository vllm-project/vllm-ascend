# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.renderers.online_renderer import OnlineRenderer


class TestTokenBudget(IsolatedAsyncioTestCase):
    async def test_async_decode_near_context_limit(self):
        model = Mock(
            model="test",
            served_model_name="test",
            max_model_len=10,
            is_encoder_decoder=False,
            multimodal_config=None,
            enable_prompt_embeds=False,
        )
        model.get_diff_sampling_param.return_value = {}
        for tp, strict in (
            ({}, False),
            ({"lmhead_tensor_parallel_size": 8}, False),
            ({"oproj_tensor_parallel_size": 8}, True),
        ):
            with self.subTest(tp=tp):
                config = SimpleNamespace(
                    additional_config={"finegrained_tp_config": tp},
                    parallel_config=SimpleNamespace(data_parallel_size=8),
                    speculative_config=SimpleNamespace(num_speculative_tokens=3),
                    scheduler_config=SimpleNamespace(async_scheduling=True),
                )
                renderer = OnlineRenderer(
                    model,
                    Mock(tokenizer=None, config=config),
                    request_logger=None,
                    chat_template=None,
                    chat_template_content_format="auto",
                )
                request = ChatCompletionRequest(
                    messages=[{"role": "user", "content": "hello"}],
                    kv_transfer_params={"prompt_token_ids": [1] * 3},
                    max_completion_tokens=2,
                )
                # 3 prompt + 2 output + 6 async draft slots would require 11 tokens.
                if strict:
                    with self.assertRaisesRegex(VLLMValidationError, "require 11 tokens"):
                        await renderer.render_chat(request)
                else:
                    await renderer.render_chat(request)
                request = request.model_copy(
                    update={"max_completion_tokens": None, "kv_transfer_params": {"prompt_token_ids": [1] * 3}}
                )
                await renderer.render_chat(request)
                self.assertEqual(request.build_tok_params(model).max_output_tokens, 1 if strict else None)
