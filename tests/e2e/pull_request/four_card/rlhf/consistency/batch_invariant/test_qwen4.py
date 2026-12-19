# SPDX-License-Identifier: Apache-2.0
"""Qwen4 batch invariance on the four-card Ascend 950 runner."""

import os
from unittest.mock import patch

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
    elif scenario == "prefix_cache":
        for length in (None, 4096, 4130):
            assert_schedule_invariance(vllm_runner, scenario, prompt_length=length)
    else:
        assert_schedule_invariance(vllm_runner, scenario)


SPLIT_CONFIG = {
    **CONFIG,
    "max_num_seqs": 2,
    "enable_prefix_caching": False,
    "extra_kwargs": {
        **CONFIG["extra_kwargs"],
        "max_num_batched_tokens": 512,
        "enable_logging_iteration_details": True,
    },
}


@pytest.mark.e2e_model("Qwen/Qwen4-35B-A3B")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="batch_invariant,logprobs,chunked_prefill",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="BF16",
    graph_mode="eager",
)
@pytest.mark.model(**SPLIT_CONFIG)
def test_qwen4_gdn_one_token_tail(vllm_runner):
    """Verify the actual schedule as well as the sampled IDs and logprob bits."""
    engine = vllm_runner.model.llm_engine
    get_output = engine.engine_core.get_output
    budget = engine.vllm_config.scheduler_config.max_num_batched_tokens
    sizes = []

    def record_output():
        output = get_output()
        if output.scheduler_stats is not None:
            for record in output.scheduler_stats.iteration_records:
                if not record.is_dummy:
                    sizes.append(record.num_ctx_tokens + record.num_generation_tokens)
        return output

    with patch.object(engine.engine_core, "get_output", record_output):
        for length in (65, 129, 193):
            sizes.clear()
            assert_schedule_invariance(vllm_runner, "one_token_tail", prompt_length=length)
            # The isolated request decodes alone. The two full iterations
            # then leave exactly one prompt token and one companion decode.
            assert sizes and sizes[0] == length, (length, sizes)
            assert budget in sizes, (length, sizes)
            start = sizes.index(budget)
            assert sizes[start : start + 3] == [budget, budget, 2], (length, sizes)
