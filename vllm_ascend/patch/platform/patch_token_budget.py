# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Reject requests that would silently lose part of their output budget on vLLM 0.34.0."""

from functools import wraps

from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.exceptions import VLLMValidationError
from vllm.renderers.inputs.preprocess import extract_prompt_len
from vllm.renderers.online_renderer import OnlineRenderer, ResponsesRenderResult

_original_init = OnlineRenderer.__init__


@wraps(_original_init)
def _init_with_token_budget(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    spec = self.renderer.config.speculative_config
    self._ascend_spec_tokens = (spec.num_speculative_tokens or 0) if spec is not None else 0
    if self._ascend_spec_tokens:
        # Resolve the model default once, never load generation_config.json per request.
        self._ascend_default_limit = self.model_config.get_diff_sampling_param().get("max_tokens")


def _check_token_budget(render):
    @wraps(render)
    async def checked(self, request, **kwargs):
        result = await render(self, request, **kwargs)
        if isinstance(result, ErrorResponse):
            return result

        # Use the same field precedence as the request's tokenizer configuration.
        params = request.build_tok_params(self.model_config)
        output_len = params.max_output_tokens
        spec_tokens = self._ascend_spec_tokens
        if not output_len and not spec_tokens:
            return result

        if isinstance(result, ResponsesRenderResult):
            inputs = [result.engine_input]
        elif isinstance(result, tuple):
            _, inputs = result  # Chat returns the conversation alongside its inputs.
        else:
            inputs = result

        if not inputs:
            return result

        # All prompts share the output limit. The last sample counts towards
        # that limit, so only the drafts need extra space for verification.
        input_len = max(extract_prompt_len(self.model_config, prompt) for prompt in inputs)
        limit = self.model_config.max_model_len
        available = limit - input_len - spec_tokens
        if spec_tokens and available < 1:
            raise VLLMValidationError(
                f"This model's maximum context length is {limit} tokens. "
                f"The prompt contains {input_len} tokens. Leave room for {spec_tokens} speculative tokens "
                "and at least one output token. Please shorten the prompt.",
                parameter="input_tokens",
                value=input_len,
            )
        if output_len is None:
            # An omitted limit would otherwise consume all remaining context.
            default = self._ascend_default_limit
            if default is None or default > available:
                setattr(request, params.max_output_tokens_param, available)
        elif output_len > available:
            raise VLLMValidationError(
                f"This model's maximum context length is {limit} tokens. "
                f"The prompt contains {input_len} tokens. With {params.max_output_tokens_param}={output_len} "
                f"and {spec_tokens} speculative tokens, the request requires "
                f"{input_len + output_len + spec_tokens} tokens in total. "
                "Please shorten the prompt or request fewer output tokens.",
                parameter=params.max_output_tokens_param,
                value=output_len,
            )
        return result

    return checked


OnlineRenderer.__init__ = _init_with_token_budget
OnlineRenderer.render_chat = _check_token_budget(OnlineRenderer.render_chat)
OnlineRenderer.render_completion = _check_token_budget(OnlineRenderer.render_completion)
OnlineRenderer.render_responses = _check_token_budget(OnlineRenderer.render_responses)
