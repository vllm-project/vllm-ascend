# SPDX-License-Identifier: Apache-2.0
"""Qwen4 batch invariance on the four-card Ascend 950 runner."""

import os

import pytest

from tests.e2e.common.rlhf.batch_invariant.common import (
    assert_bitwise_batch_invariance,
    assert_schedule_invariance,
    model_kwargs,
)

MODEL = "Qwen/Qwen4-35B-A3B"
CONFIG = model_kwargs(os.getenv("VLLM_TEST_QWEN4_MODEL", MODEL))
CONFIG.update(enable_prefix_caching=True, max_num_seqs=32, compilation_config={})
CONFIG["extra_kwargs"].update(
    enforce_eager=True,
    async_scheduling=False,
    enable_chunked_prefill=True,
    max_num_batched_tokens=4096,
    disable_log_stats=False,
    seed=0,
)


@pytest.mark.e2e_model("Qwen/Qwen4-35B-A3B")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="batch_invariant,logprobs,prefix_caching,chunked_prefill",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="BF16",
    graph_mode="eager",
)
@pytest.mark.model(**CONFIG)
@pytest.mark.parametrize(
    "scenario", ["batch_size", "prefill_decode", "chunked_prefill", "mixed_prefill", "prefix_cache", "preemption"]
)
def test_qwen4_batch_invariance(vllm_runner, scenario):
    if scenario == "batch_size":
        assert_bitwise_batch_invariance(vllm_runner)
    else:
        assert_schedule_invariance(vllm_runner, scenario)
