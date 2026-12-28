# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Restore v0.31 input limits on the final rendered prompt, reserving space for drafts."""

from functools import wraps

from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.exceptions import VLLMValidationError
from vllm.renderers.inputs.preprocess import extract_prompt_len
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.utils.math_utils import round_up

_original_init = OnlineRenderer.__init__


def _internal_capacity(config) -> int | None:
    """Return a private DSpark verification limit for the PD decode process."""
    spec = getattr(config, "speculative_config", None)
    if spec is None or spec.method != "dspark":
        return None
    from vllm.config import CUDAGraphMode

    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.core.recompute_scheduler import RecomputeSchedulerConfig

    target = config.model_config
    scheduler = config.scheduler_config
    if (
        not isinstance(scheduler, RecomputeSchedulerConfig)
        or config.cache_config.enable_prefix_caching
        or target.architecture != "KimiK31ForConditionalGeneration"
        or config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        or config.parallel_config.data_parallel_size <= 1
        or not get_ascend_config().finegrained_tp_config.requires_graph(config)
    ):
        return None

    # All drafts in the in-flight step can be rejected. Until rollback the
    # scheduler needs room for both that step's drafts and the next ones.
    capacity = target.max_model_len + spec.num_speculative_tokens * (2 if scheduler.async_scheduling else 1)
    draft = spec.draft_model_config
    if round_up(capacity, config.cache_config.block_size) > min(
        target.hf_text_config.max_position_embeddings, draft.hf_text_config.max_position_embeddings
    ):
        return None
    if spec.max_model_len is not None and spec.max_model_len < capacity:
        return None
    return capacity


def reserve_verification_capacity(config) -> None:
    """Called only in the engine subprocess before workers and KV sizing."""
    capacity = _internal_capacity(config)
    if capacity is None:
        return

    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

    limit = config.model_config.max_model_len
    # With prefix caching disabled the full context is also the Mamba block
    # size. An unaligned block can inflate the hybrid KV group LCM and SFA
    # capture workspace. Round allocation only, not the scheduling limit.
    allocation = round_up(capacity, config.cache_config.block_size)
    config.cache_config.mamba_block_size = allocation
    config.model_config.max_model_len = allocation
    config.speculative_config.draft_model_config.max_model_len = allocation
    original_init = RecomputeScheduler.__init__

    @wraps(original_init)
    def init_with_reserve(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.max_model_len = capacity
        add_request = self.add_request

        @wraps(add_request)
        def add_with_output_limit(request):
            request.max_tokens = min(request.max_tokens, limit - request.num_prompt_tokens)
            return add_request(request)

        self.add_request = add_with_output_limit

    RecomputeScheduler.__init__ = init_with_reserve


@wraps(_original_init)
def _init_with_token_budget(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    spec = self.renderer.config.speculative_config
    self._ascend_internal_capacity = _internal_capacity(self.renderer.config)
    self._ascend_spec_tokens = (spec.num_speculative_tokens or 0) if spec else 0
    if self._ascend_spec_tokens:
        self._ascend_default_limit = self.model_config.get_diff_sampling_param().get("max_tokens")


def _check_token_budget(render, get_inputs):
    @wraps(render)
    async def checked(self, request, **kwargs):
        result = await render(self, request, **kwargs)
        if isinstance(result, ErrorResponse) or self._ascend_internal_capacity is not None:
            return result

        params = request.build_tok_params(self.model_config)
        drafts = self._ascend_spec_tokens
        prompts = get_inputs(result)
        if not prompts or (not params.max_output_tokens and not drafts):
            return result

        # Async scheduling can issue the next verification before rejected
        # drafts roll back. With one output token the scheduler skips that step.
        limit = self.model_config.max_model_len
        output = params.max_output_tokens or 1
        in_flight = drafts if self.renderer.config.scheduler_config.async_scheduling else 0
        reserve = drafts + in_flight if output > 1 else drafts
        max_input_tokens = limit - output - reserve
        input_len = max(extract_prompt_len(self.model_config, prompt) for prompt in prompts)
        if input_len > max_input_tokens:
            field = params.max_output_tokens_param
            requested = f"{field}={output}" if params.max_output_tokens else "at least one output token"
            raise VLLMValidationError(
                f"Maximum context length is {limit} tokens. {input_len} input tokens, {requested} "
                f"and {reserve} speculative tokens require {input_len + output + reserve} tokens. "
                "Shorten the prompt or request fewer output tokens.",
                parameter=field if params.max_output_tokens else "input_tokens",
                value=params.max_output_tokens or input_len,
            )

        if params.max_output_tokens is None:
            available = max(1, limit - input_len - drafts - in_flight)
            if self._ascend_default_limit is None or self._ascend_default_limit > available:
                setattr(request, params.max_output_tokens_param, available)
        return result

    return checked


OnlineRenderer.__init__ = _init_with_token_budget
OnlineRenderer.render_chat = _check_token_budget(OnlineRenderer.render_chat, lambda r: r[1])
OnlineRenderer.render_completion = _check_token_budget(OnlineRenderer.render_completion, lambda inputs: inputs)
OnlineRenderer.render_responses = _check_token_budget(OnlineRenderer.render_responses, lambda r: [r.engine_input])
