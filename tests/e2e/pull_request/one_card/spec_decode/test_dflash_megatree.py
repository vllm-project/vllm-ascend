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

from tests.e2e.pull_request.utils import _run_speculative_decoding


def _fa3_custom_mask_available() -> bool:
    try:
        from flash_attn_npu_3.custom_mask import fa3_custom_mask

        return callable(fa3_custom_mask)
    except (ImportError, AttributeError):
        return False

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

# The serving recipe's measured acceptance length. The band keeps head room
# until the first A5 CI run calibrates the value (see the PR description).
ACCEPTANCE_LENGTH = 9.5
ACCEPTANCE_RTOL = 0.15


@pytest.mark.skipif(
    not _fa3_custom_mask_available(),
    reason="flash-attn-npu lacks fa3_custom_mask (needs v0.7.0+); "
           "the CI image pins an older version",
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
    """The tree acceptance length stays in the serving recipe's band."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    _run_speculative_decoding(
        model_name=TARGET_MODEL,
        speculative_config={
            "method": "dflash",
            "model": DRAFT_MODEL,
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
        },
        expected_acceptance_length=ACCEPTANCE_LENGTH,
        acceptance_length_rtol=ACCEPTANCE_RTOL,
        runner_kwargs={
            **RUNNER_KWARGS,
            "additional_config": {"tree_spec_config": {"budget": TREE_BUDGET, "candidate_size": 64}},
        },
        example_prompts=PROMPTS,
        max_tokens=256,
        is_moe=False,
        enable_thinking=False,
        expected_output_substrings=[f"\\boxed{{{answer}}}" for answer in EXPECTED_BOXED_ANSWERS],
    )
