# SPDX-License-Identifier: Apache-2.0
"""Publish the batch rows behind each prompt-logit compute_logits call.

Target: ``PromptLogprobsWorker.compute_prompt_logprobs`` and
        ``PromptLogprobsWorker.compute_prompt_token_id_logprobs`` in
        ``vllm.v1.worker.gpu.sample.prompt_logprob``.
Why: ``LogitsProcessorWithLoRA`` passes only the sliced hidden states to
     ``PunicaWrapperNPU.add_lora_logits``. The wrapper keeps a request-indexed
     sampler mapping, which cannot describe a prompt-token slice: with mixed
     adapters every chunk after the first would use the wrong adapter, and a
     short final chunk could look like the sampled rows.
How: Wrap both entry points, map the tensor handed to ``logits_fn`` back to the
     batch rows it slices, and publish that range while the call runs
     (``vllm_ascend.lora.prompt_logits_rows``). ``add_lora_logits`` then takes
     the per-token indices of exactly those rows.
Related PR: No upstream pass-through of the logits row mapping exists yet.
Future plan: Remove once ``add_lora_logits`` receives the logits row mapping.
"""

from vllm_ascend.lora.prompt_logits_rows import prompt_logits_mode, prompt_logits_rows


def _rows_aware_logits_fn(logits_fn, hidden_states):
    """Return ``logits_fn`` with the batch rows of each slice published."""

    if hidden_states.dim() != 2 or not hidden_states.is_contiguous():
        return logits_fn

    storage = hidden_states.untyped_storage().data_ptr()
    base_offset = hidden_states.storage_offset()
    row_stride = hidden_states.stride(0)

    def call(rows):
        if rows.dim() == 2 and rows.untyped_storage().data_ptr() == storage and rows.stride(0) == row_stride:
            start = (rows.storage_offset() - base_offset) // row_stride
            if start >= 0 and start + rows.size(0) <= hidden_states.size(0):
                with prompt_logits_rows(start):
                    return logits_fn(rows)
        return logits_fn(rows)

    return call


def _install() -> None:
    # Imported here: the worker module only exists in the pinned V2 layout, and
    # older supported vLLM releases keep the plain prompt-logprob path.
    try:
        from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
    except ImportError:
        return
    if getattr(PromptLogprobsWorker, "_vllm_ascend_prompt_rows", False):
        return

    compute_prompt_logprobs = PromptLogprobsWorker.compute_prompt_logprobs
    compute_prompt_token_id_logprobs = PromptLogprobsWorker.compute_prompt_token_id_logprobs

    def patched_compute_prompt_logprobs(self, logits_fn, hidden_states, *args, **kwargs):
        with prompt_logits_mode():
            logits_fn = _rows_aware_logits_fn(logits_fn, hidden_states)
            return compute_prompt_logprobs(self, logits_fn, hidden_states, *args, **kwargs)

    def patched_compute_prompt_token_id_logprobs(self, logits_fn, hidden_states, *args, **kwargs):
        with prompt_logits_mode():
            logits_fn = _rows_aware_logits_fn(logits_fn, hidden_states)
            return compute_prompt_token_id_logprobs(self, logits_fn, hidden_states, *args, **kwargs)

    PromptLogprobsWorker.compute_prompt_logprobs = patched_compute_prompt_logprobs
    PromptLogprobsWorker.compute_prompt_token_id_logprobs = patched_compute_prompt_token_id_logprobs
    PromptLogprobsWorker._vllm_ascend_prompt_rows = True


_install()
