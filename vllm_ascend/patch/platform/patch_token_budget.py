# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Reject requests that would silently lose part of their output budget on vLLM 0.34.0."""

from functools import wraps

from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.exceptions import VLLMValidationError
from vllm.renderers.inputs.preprocess import extract_prompt_len
from vllm.renderers.online_renderer import OnlineRenderer, ResponsesRenderResult


def _check_token_budget(render):
    @wraps(render)
    async def checked(self: OnlineRenderer, request, **kwargs):
        result = await render(self, request, **kwargs)
        if isinstance(result, ErrorResponse):
            return result

        # Use the same field precedence as the request's tokenizer configuration.
        params = request.build_tok_params(self.model_config)
        output_len = params.max_output_tokens
        if not output_len:
            return result

        if isinstance(result, ResponsesRenderResult):
            inputs = [result.engine_input]
        elif isinstance(result, tuple):
            _, inputs = result  # Chat returns the conversation alongside its inputs.
        else:
            inputs = result

        limit = self.model_config.max_model_len
        for prompt in inputs:
            input_len = extract_prompt_len(self.model_config, prompt)
            if input_len + output_len > limit:
                raise VLLMValidationError(
                    f"This model's maximum context length is {limit} tokens. "
                    f"The prompt contains {input_len} tokens and {params.max_output_tokens_param}={output_len} "
                    f"requires {input_len + output_len} tokens in total. "
                    "Please shorten the prompt or request fewer output tokens.",
                    parameter=params.max_output_tokens_param,
                    value=output_len,
                )
        return result

    return checked


OnlineRenderer.render_chat = _check_token_budget(OnlineRenderer.render_chat)
OnlineRenderer.render_completion = _check_token_budget(OnlineRenderer.render_completion)
OnlineRenderer.render_responses = _check_token_budget(OnlineRenderer.render_responses)
