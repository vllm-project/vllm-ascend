"""
End-to-end tests for BatchJobAwareScheduler.

This test module verifies the correctness of the BatchJobAwareScheduler
by comparing outputs with the default scheduler.
"""

from pathlib import Path
from typing import Any

import pytest

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.utils import check_greedy_against_reference

MODEL = "Qwen/Qwen3-0.6B"

example_prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

# Extended prompts for testing with 20 samples
extended_prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
    "Machine learning is a subset of",
    "The largest ocean in the world is",
    "Python is a programming language that",
    "The speed of light is approximately",
    "The human brain consists of",
    "Climate change is primarily caused by",
    "The Eiffel Tower is located in",
    "Artificial intelligence can be defined as",
    "The Great Wall of China was built to",
    "Quantum computing uses principles of",
    "The theory of relativity was proposed by",
    "Solar energy is generated through",
    "The human heart pumps approximately",
    "Blockchain technology enables",
    "The Amazon rainforest is home to",
    "Electric vehicles are powered by",
]


def _check_scheduler(
    case: str,
    tmp_path: Path,
    prompts: list[str],
    max_tokens: int,
    *,
    async_scheduling: bool,
    chunk_size: int | None = None,
    custom_config: dict[str, int] | None = None,
) -> None:
    common: dict[str, Any] = dict(
        max_model_len=2048,
        gpu_memory_utilization=0.7,
        async_scheduling=async_scheduling,
        max_num_seqs=chunk_size or len(prompts),
    )
    if chunk_size is None:
        common["cudagraph_capture_sizes"] = [len(prompts)]
    else:
        # Keep the small token budget and varying batch sizes for chunked prefill.
        common.update(enable_chunked_prefill=True, max_num_batched_tokens=chunk_size)

    with VllmRunner(
        MODEL,
        additional_config={"scheduler_config": {"batch_job_sched_config": {"enabled": True, **(custom_config or {})}}},
        **common,
    ) as runner:
        outputs = runner.generate_greedy(prompts, max_tokens)

    check_greedy_against_reference(case, tmp_path, MODEL, prompts, max_tokens, outputs, **common)


@pytest.mark.parametrize("max_tokens", [4])
def test_batch_job_aware_scheduler_basic(max_tokens: int, tmp_path: Path) -> None:
    _check_scheduler("batch_job_basic", tmp_path, example_prompts, max_tokens, async_scheduling=False)


@pytest.mark.parametrize("max_tokens", [4])
def test_batch_job_aware_scheduler_with_async_scheduling(max_tokens: int, tmp_path: Path) -> None:
    _check_scheduler("batch_job_async", tmp_path, example_prompts, max_tokens, async_scheduling=True)


@pytest.mark.parametrize("max_tokens", [4])
@pytest.mark.parametrize("chunked_prefill_token_size", [16])
def test_batch_job_aware_scheduler_with_chunked_prefill(
    max_tokens: int, chunked_prefill_token_size: int, tmp_path: Path
) -> None:
    _check_scheduler(
        "batch_job_chunked",
        tmp_path,
        extended_prompts,
        max_tokens,
        async_scheduling=False,
        chunk_size=chunked_prefill_token_size,
    )


@pytest.mark.parametrize("max_tokens", [4])
def test_batch_job_aware_scheduler_with_custom_config(max_tokens: int, tmp_path: Path) -> None:
    _check_scheduler(
        "batch_job_custom",
        tmp_path,
        extended_prompts,
        max_tokens,
        async_scheduling=False,
        custom_config={
            "max_jobs": 10,
            "reserve_margin_blocks": 4,
            "reserve_max_blocks": 12,
            "low_available_tokens_threshold": 2048,
            "short_decode_token_threshold": 32,
        },
    )
