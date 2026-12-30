# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""MegaTree e2e: acceptance regression floor on the validated serving recipe.

Mirrors the validated MegaTree serving recipe for the BF16 Qwen3.8-27B hybrid
target and its DFlash2 draft on a single A5 device: one request per step,
FULL decode graphs sized for both the 16-token draft forward and the
33-token tree verification, no prefix caching and no async scheduling.
"""

from __future__ import annotations

from typing import Any

import pytest
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner

TARGET_MODEL = "Qwen/Qwen3.8-27B"
DRAFT_MODEL = "z-lab/Qwen3.8-27B-DFlash2"

# DFlash2 proposes 15 positions per step. MegaTree fills up to 32 non-root
# nodes across them, so the target verifies up to 33 tokens per request.
NUM_SPECULATIVE_TOKENS = 15
TREE_BUDGET = 32

# GSM8K-style arithmetic prompts matching the online evaluation recipe: a
# step-by-step request with the boxed-answer suffix, thinking mode disabled.
PROMPTS = (
    "A baker makes 24 muffins in the morning and sells 15 of them by noon. "
    "In the afternoon he bakes twice as many muffins as he had left, then "
    "sells 30 more. How many muffins does the baker have at the end of the day?"
    "\nPlease reason step by step, and put your final answer within \\boxed{}.",
    "A library had 480 books. It lent out one third of them on Monday, and on "
    "Tuesday it received 60 new donations. How many books does the library "
    "have now?\nPlease reason step by step, and put your final answer within \\boxed{}.",
    "Tom drives at 60 kilometers per hour for 2 hours, then at 80 kilometers "
    "per hour for 1.5 hours. How many kilometers does he travel in total?"
    "\nPlease reason step by step, and put your final answer within \\boxed{}.",
    "A store sells pens for 3 dollars each and notebooks for 5 dollars each. "
    "Maria buys 4 pens and some notebooks, paying 37 dollars in total. How "
    "many notebooks did she buy?\nPlease reason step by step, and put your "
    "final answer within \\boxed{}.",
)

# Greedy decoding makes these four outputs deterministic; with the baseline
# run dropped, the boxed answers guard output correctness at zero extra cost.
EXPECTED_BOXED_ANSWERS = ("18", "380", "240", "5")

# Same shape as the online deployment on one A5 device, with the sequence
# length and token budget bounded for CI.
RUNNER_KWARGS: dict[str, Any] = dict(
    dtype="bfloat16",
    block_size=128,
    max_model_len=2048,
    max_num_seqs=1,
    max_num_batched_tokens=1024,
    gpu_memory_utilization=0.95,
    enable_prefix_caching=False,
    async_scheduling=False,
    seed=42,
    compilation_config={
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [NUM_SPECULATIVE_TOKENS + 1, TREE_BUDGET + 1],
    },
)


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode",
    parallel="",
    deploy="",
    hardware="A5",
    quantization="BF16",
    graph_mode="full_decode_only",
)
def test_dflash_megatree_acceptance(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tree acceptance length must stay above the serving recipe's floor."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # Each prompt is its own single-turn conversation: LLM.chat() treats a
    # flat list[dict] as one multi-turn conversation instead of requests.
    prompts = [[{"role": "user", "content": prompt}] for prompt in PROMPTS]
    sampling_params = SamplingParams(temperature=0, max_tokens=256)

    with VllmRunner(
        TARGET_MODEL,
        disable_log_stats=False,
        speculative_config={
            "method": "dflash",
            "model": DRAFT_MODEL,
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
        },
        additional_config={"tree_spec_config": {"budget": TREE_BUDGET, "candidate_size": 64}},
        **RUNNER_KWARGS,
    ) as runner:
        outputs = runner.model.chat(
            prompts, sampling_params, chat_template_kwargs={"enable_thinking": False}
        )
        metrics = runner.model.get_metrics()

    for output, expected in zip(outputs, EXPECTED_BOXED_ANSWERS):
        assert f"\\boxed{{{expected}}}" in output.outputs[0].text

    num_drafts: float = 0.0
    num_accepted_tokens: float = 0.0
    accepted_per_pos = [0] * NUM_SPECULATIVE_TOKENS
    for metric in metrics:
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, Counter)
            num_drafts += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens":
            assert isinstance(metric, Counter)
            num_accepted_tokens += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            assert isinstance(metric, Vector)
            for pos, count in enumerate(metric.values):
                accepted_per_pos[pos] += count

    # TreeScheduler indexes per-position stats by draft depth, so the vector
    # must stay consistent with the accepted-token total.
    assert num_drafts > 0
    assert sum(accepted_per_pos) == num_accepted_tokens
    acceptance_length = 1 + num_accepted_tokens / num_drafts
    print(f"Model: {TARGET_MODEL}, MegaTree budget {TREE_BUDGET}, acceptance length: {acceptance_length:.3f}")
    print(f"Acceptance rates per draft position: {[count / num_drafts for count in accepted_per_pos]}")
    # Regression floor for the tree acceptance length on this checkpoint pair.
    assert acceptance_length > 9.5
