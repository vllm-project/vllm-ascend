# SPDX-License-Identifier: Apache-2.0
"""Qwen4-specific scheduling checks with exact sampled probability comparisons."""

import os
import random

import pytest
import torch
from vllm import SamplingParams

from tests.e2e.common.rlhf.batch_invariant.common import _random_prompt, extract_step_logprobs


def assert_bitwise_batch_invariance(vllm_runner):
    rng = random.getstate()
    try:
        random.seed(int(os.getenv("VLLM_TEST_SEED", "12345")))
        prompts = [_random_prompt(10, 50) for _ in range(32)]
    finally:
        random.setstate(rng)
    sp = SamplingParams(temperature=0.6, top_p=1.0, max_tokens=8, seed=1234, logprobs=5)
    generate = vllm_runner.model.generate
    solo = [generate([p], sp, use_tqdm=False)[0] for p in prompts]
    together = generate(prompts, sp, use_tqdm=False)
    for i, (one, many) in enumerate(zip(solo, together, strict=True)):
        a, tokens = extract_step_logprobs(one)
        b, other = extract_step_logprobs(many)
        assert tokens == other and len(tokens), i
        assert a is not None and b is not None and torch.isfinite(a).all() and torch.isfinite(b).all()
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), i


def _run_schedule(engine, prompt, count, *, warm=False, companion=None, preempt=False):
    """Generate a greedy trace, recording when the target starts decoding."""
    if not warm and engine.vllm_config.cache_config.enable_prefix_caching and not engine.reset_prefix_cache():
        pytest.fail("Could not reset the prefix cache")
    params = SamplingParams(temperature=0, max_tokens=count, ignore_eos=True, logprobs=1)
    if companion is not None:
        engine.add_request("companion", {"prompt_token_ids": companion}, params)
    engine.add_request("target", {"prompt_token_ids": prompt}, params)

    def preemptions():
        return sum(m.value for m in engine.get_metrics() if m.name == "vllm:num_preemptions")

    before = preemptions() if preempt else 0
    result = first_step = None
    interrupted = False
    step = 0
    while engine.has_unfinished_requests():
        step += 1
        for output in engine.step():
            if output.request_id != "target" or not output.outputs[0].token_ids:
                continue
            first_step = first_step or step
            if preempt and not interrupted and len(output.outputs[0].token_ids) >= 5:
                assert not output.finished
                if not engine.reset_prefix_cache(reset_running_requests=True):
                    pytest.fail("Could not force recomputation")
                interrupted = True
            if output.finished:
                result = output
    assert result is not None and len(result.outputs[0].token_ids) == count
    if preempt:
        assert interrupted and preemptions() > before, "No scheduler preemption observed"
    if warm:
        assert (result.num_cached_tokens or 0) > 0, "No prefix cache hit observed"
    return result, first_step


def assert_schedule_invariance(vllm_runner, scenario: str, *, prompt_length: int | None = None) -> None:
    """Compare selected FP32 logprob bits with a cold, single-request decode."""
    engine = vllm_runner.model.llm_engine
    budget = engine.vllm_config.scheduler_config.max_num_batched_tokens
    count = 16
    length = budget - 3 if prompt_length is None else prompt_length
    prompt = [1000 + i % 239 for i in range(length)]
    base, cold_step = _run_schedule(engine, prompt, count)
    expected, tokens = extract_step_logprobs(base)
    assert expected is not None and torch.isfinite(expected).all()
    offset = 0
    if scenario == "prefix_cache":
        actual, _ = _run_schedule(engine, prompt, count, warm=True)
    elif scenario == "one_token_tail":
        assert not engine.vllm_config.cache_config.enable_prefix_caching
        assert 1 < len(prompt) < budget
        # Fill the first iteration and leave space for all but the final
        # target token in the second. The third also decodes the companion.
        companion = [2000 + i % 83 for i in range(2 * budget - (len(prompt) - 1))]
        actual, first_step = _run_schedule(engine, prompt, count, companion=companion)
        assert first_step > cold_step, "Target was not split"
    elif scenario == "preemption":
        actual, _ = _run_schedule(engine, prompt, count, preempt=True)
    elif scenario == "mixed_prefill":
        companion = [2000 + i % 83 for i in range(budget // 3)]
        actual, mixed_step = _run_schedule(engine, prompt, count, companion=companion)
        assert mixed_step > cold_step, "The companion did not change the target schedule"
    elif scenario in ("prefill_decode", "chunked_prefill"):
        # Replay generated tokens as input. One token keeps the prompt within
        # budget, while five force a cold replay across a prefill boundary.
        offset = 1 if scenario == "prefill_decode" else 5
        replay = prompt + list(tokens[:offset])
        assert (len(replay) > budget) == (scenario == "chunked_prefill")
        actual, _ = _run_schedule(engine, replay, count - offset)
    else:
        raise ValueError(f"Unknown BI schedule: {scenario}")
    observed, actual_tokens = extract_step_logprobs(actual)
    assert observed is not None and torch.isfinite(observed).all()
    assert list(actual_tokens) == list(tokens[offset:]), f"{scenario}: token IDs diverged"
    torch.testing.assert_close(observed.view(torch.int32), expected[offset:].view(torch.int32), atol=0, rtol=0)
