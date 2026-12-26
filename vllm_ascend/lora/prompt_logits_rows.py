# SPDX-License-Identifier: Apache-2.0
"""Batch row mapping for LoRA deltas on batched prompt logits.

``LogitsProcessorWithLoRA`` hands ``add_lora_logits`` whichever hidden-state
rows ``compute_logits`` was called with. Sampled rows match the
request-indexed sampler mapping, but the V2 prompt-logprob worker slices
``hidden_states[start:end]``, and a row count cannot recover ``start``.
``vllm_ascend.patch.worker.patch_prompt_logprobs`` publishes the batch rows of
each prompt slice here for the duration of that ``compute_logits`` call.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

# True while a prompt-logprob entry point runs, so a short prompt slice is
# never mistaken for the sampled rows.
_IN_PROMPT_LOGITS: ContextVar[bool] = ContextVar("vllm_ascend_in_prompt_logits", default=False)

# True around a sampled-rows compute_logits call the runner marks itself (the
# lmhead-TP path pads those rows up to a group-agreed capacity).
_IN_SAMPLED_LOGITS: ContextVar[bool] = ContextVar("vllm_ascend_in_sampled_logits", default=False)

# First batch token row of the slice currently handed to compute_logits.
_PROMPT_ROWS_START: ContextVar[int | None] = ContextVar("vllm_ascend_prompt_rows_start", default=None)


@contextmanager
def prompt_logits_mode() -> Iterator[None]:
    token = _IN_PROMPT_LOGITS.set(True)
    try:
        yield
    finally:
        _IN_PROMPT_LOGITS.reset(token)


@contextmanager
def sampled_logits_mode() -> Iterator[None]:
    token = _IN_SAMPLED_LOGITS.set(True)
    try:
        yield
    finally:
        _IN_SAMPLED_LOGITS.reset(token)


@contextmanager
def prompt_logits_rows(start: int) -> Iterator[None]:
    token = _PROMPT_ROWS_START.set(start)
    try:
        yield
    finally:
        _PROMPT_ROWS_START.reset(token)


def in_prompt_logits() -> bool:
    return _IN_PROMPT_LOGITS.get()


def in_sampled_logits() -> bool:
    return _IN_SAMPLED_LOGITS.get()


def prompt_logits_start() -> int | None:
    return _PROMPT_ROWS_START.get()
