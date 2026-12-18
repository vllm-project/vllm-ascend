"""Read graph and prompt metadata from the scheduler when available."""

from importlib.util import find_spec

if find_spec("vllm.qwen4_alignment") is not None:
    from vllm.qwen4_alignment.state import (long_capture, dense_capture, dense_replay_metadata, capture_key, replay_key, captured_geometry, eager_bound, scheduler_spans, prompt_spans, scheduled_rows)
else:
    from contextvars import ContextVar

    long_capture = ContextVar("q4_long_capture", default=False)
    dense_capture = ContextVar("q4_dense_capture", default=False)
    dense_replay_metadata = ContextVar("q4_dense_replay_metadata", default=False)
    capture_key = ContextVar("q4_capture_key", default=None)
    replay_key = ContextVar("q4_replay_key", default=None)
    captured_geometry = set()
    eager_bound = ContextVar("q4_eager_length_bound", default=None)
    scheduler_spans = ContextVar("q4_scheduler_prompt_spans", default=None)
    prompt_spans = ContextVar("q4_attention_prompt_spans", default=None)
    scheduled_rows = ContextVar("q4_textgr_scheduled_rows", default=None)
