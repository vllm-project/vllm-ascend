# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import torch
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

from vllm_ascend.lora.punica_npu import prompt_lora_start


def _prompt_logits(logits_fn: Callable[[torch.Tensor], torch.Tensor], hidden_states: torch.Tensor):
    def compute_logits(chunk: torch.Tensor) -> torch.Tensor:
        # Both scoring paths pass row slices of the scheduled hidden states.
        # Use tensor metadata so even a request-local slice needs no device sync.
        offset = chunk.storage_offset() - hidden_states.storage_offset()
        token = prompt_lora_start.set(offset // hidden_states.stride(0))
        try:
            return logits_fn(chunk)
        finally:
            prompt_lora_start.reset(token)

    return compute_logits


class LoRAPromptLogprobsWorker(PromptLogprobsWorker):
    """Select token LoRA slots only inside the prompt logits callback."""

    def compute_prompt_logprobs(self, logits_fn, hidden_states, *args, **kwargs):
        return super().compute_prompt_logprobs(_prompt_logits(logits_fn, hidden_states), hidden_states, *args, **kwargs)

    def compute_prompt_token_id_logprobs(self, logits_fn, hidden_states, *args, **kwargs):
        return super().compute_prompt_token_id_logprobs(
            _prompt_logits(logits_fn, hidden_states), hidden_states, *args, **kwargs
        )
