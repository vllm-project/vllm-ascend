# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Keep full speculative steps within the context window for graph-only local TP."""

from copy import copy
from functools import wraps

from vllm.entrypoints.generate.base.serving import GenerateBaseServing
from vllm.logger import logger
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.renderers.inputs.preprocess import extract_prompt_components, extract_prompt_len

_original_init = GenerateBaseServing.__init__


def _output_budget(config, prompt):
    remaining = config.model_config.max_model_len - extract_prompt_len(config.model_config, prompt)
    drafts = config.speculative_config.num_speculative_tokens
    if remaining <= drafts:
        return 0
    # Async verification can overlap a pending step. With one output token
    # the scheduler skips the next step, so only one set of drafts must fit.
    reserve = 2 * drafts if config.scheduler_config.async_scheduling else drafts
    return max(1, remaining - reserve)


async def _empty_result(client, prompt, params, request_id, kwargs):
    # A successful empty response bypasses the serving layer's rejection
    # cleanup. Release remote prefill blocks even though no decode will run.
    kv = (params.extra_args or {}).get("kv_transfer_params")
    if kv and kv.get("do_remote_prefill") and client.vllm_config.kv_transfer_config:
        try:
            await client.notify_kv_transfer_request_rejected(
                request_id, kv, data_parallel_rank=kwargs.get("data_parallel_rank")
            )
        except Exception:
            logger.warning("Failed to release remote KV for request %s", request_id, exc_info=True)

    text, ids, embeds = extract_prompt_components(client.model_config, prompt)
    if ids is None:
        ids = [0] * len(embeds)
    yield RequestOutput(
        request_id=request_id,
        prompt=text,
        prompt_token_ids=ids,
        prompt_logprobs=[None] * len(ids) if params.prompt_logprobs is not None else None,
        outputs=[
            CompletionOutput(
                index=i,
                text="",
                token_ids=[],
                cumulative_logprob=None,
                logprobs=[] if params.logprobs is not None else None,
                finish_reason="length",
            )
            for i in range(params.n)
        ],
        finished=True,
        lora_request=kwargs.get("lora_request"),
    )


def _wrap_generate(client):
    generate = client.generate
    config = client.vllm_config

    @wraps(generate)
    def capped(prompt, sampling_params, request_id, **kwargs):
        # Only rendered inputs have a final length. Each item in a completion
        # batch and each Responses tool turn gets its own budget.
        if isinstance(prompt, dict) and ("prompt_token_ids" in prompt or "prompt_embeds" in prompt):
            budget = _output_budget(config, prompt)
            if not budget:
                return _empty_result(client, prompt, sampling_params, request_id, kwargs)
            if sampling_params.max_tokens is None or sampling_params.max_tokens > budget:
                sampling_params = copy(sampling_params)
                sampling_params.max_tokens = budget
                sampling_params.min_tokens = min(sampling_params.min_tokens, budget)
        return generate(prompt, sampling_params, request_id, **kwargs)

    return capped


def _wrap_beam_search(beam_search, config):
    @wraps(beam_search)
    def capped(prompt, request_id, params, *args, **kwargs):
        # Beam search consumes one logprob row per step. Stop the outer loop
        # before an individual beam would receive an empty token list.
        params = copy(params)
        params.max_tokens = min(params.max_tokens, _output_budget(config, prompt))
        return beam_search(prompt, request_id, params, *args, **kwargs)

    return capped


@wraps(_original_init)
def _init_with_token_budget(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    client = self.engine_client
    config = getattr(client, "vllm_config", None)
    additional = getattr(config, "additional_config", None)
    tp = additional.get("finegrained_tp_config") if isinstance(additional, dict) else None
    if not tp or config.parallel_config.data_parallel_size <= 1:
        return

    from vllm_ascend.ascend_config import FinegrainedTPConfig

    spec = config.speculative_config
    if not spec or not spec.num_speculative_tokens or not FinegrainedTPConfig(**tp).requires_graph(config):
        return

    # Chat, Completions and Responses share a client.
    if not getattr(client, "_ascend_token_budget_installed", False):
        client.generate = _wrap_generate(client)
        client._ascend_token_budget_installed = True
    self.beam_search = _wrap_beam_search(self.beam_search, config)


GenerateBaseServing.__init__ = _init_with_token_budget
