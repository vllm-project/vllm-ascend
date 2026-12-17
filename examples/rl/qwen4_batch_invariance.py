# SPDX-License-Identifier: Apache-2.0
"""Check Qwen4-35B-A3B token IDs and selected logprobs under different schedules."""

import argparse
import math
import struct

import vllm.envs as envs
from vllm import LLM, SamplingParams


def check(label, output, reference, offset=0):
    actual = output.outputs[0]
    expected = reference.outputs[0]
    assert actual.logprobs and expected.logprobs
    assert len(actual.token_ids) == len(actual.logprobs) == len(expected.token_ids) - offset
    for i, token in enumerate(actual.token_ids):
        pos = offset + i
        assert token == expected.token_ids[pos], f"{label} token mismatch at {pos}"
        lp = actual.logprobs[i][token].logprob
        ref = expected.logprobs[pos][token].logprob
        assert math.isfinite(lp) and struct.pack("!f", lp) == struct.pack("!f", ref), (
            f"{label} logprob mismatch at {pos}: {lp} vs {ref}"
        )
    print(f"{label} passed for {len(actual.token_ids)} tokens")


def preemptions(engine):
    return sum(m.value for m in engine.get_metrics() if m.name == "vllm:num_preemptions")


def run(engine, prompt, *, count=16, warm=False, companion=None, preempt=False):
    if not warm and not engine.reset_prefix_cache():
        raise RuntimeError("Could not start a cold request")
    params = SamplingParams(temperature=0, max_tokens=count, ignore_eos=True, logprobs=1)
    if companion is not None:
        engine.add_request("companion", {"prompt_token_ids": companion}, params)
    engine.add_request("target", {"prompt_token_ids": prompt}, params)
    before = preemptions(engine)
    result = None
    interrupted = False
    first_step = None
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
                    raise RuntimeError("Could not preempt the request")
                interrupted = True
            if output.finished:
                result = output
    assert result is not None and len(result.outputs[0].token_ids) == count
    if preempt:
        delta = preemptions(engine) - before
        assert interrupted and delta > 0, "No scheduler preemption observed"
        print(f"Observed {delta} preemption(s)")
    if warm:
        assert (result.num_cached_tokens or 0) > 0, "No prefix hit observed"
        print(f"Reused {result.num_cached_tokens} prompt tokens")
    return result, first_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    if not envs.VLLM_BATCH_INVARIANT:
        parser.error("Set VLLM_BATCH_INVARIANT=1 before launching Python")
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=4,
        enforce_eager=True,
        async_scheduling=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        max_model_len=8192,
        max_num_batched_tokens=4096,
        max_num_seqs=4,
        disable_log_stats=False,
        seed=0,
    )
    engine = llm.llm_engine
    # A single request fits the budget. Scheduling a distinct request first
    # forces the target across a boundary while its companion begins decoding.
    prompt = [1000 + i % 239 for i in range(4093)]
    companion = [2000 + i % 83 for i in range(1597)]
    base, cold_step = run(engine, prompt)
    warm, _ = run(engine, prompt, warm=True)
    check("Prefix cache", warm, base)
    mixed, mixed_step = run(engine, prompt, companion=companion)
    assert mixed_step > cold_step, "The companion did not change the target schedule"
    check("Mixed chunked prefill", mixed, base)
    # Replay the first five generated tokens as prompt tokens. The logits for
    # the sixth token now come from prefill instead of single-token decode.
    # This cold replay also exceeds the entire per-step budget (4098 > 4096).
    replay = prompt + list(base.outputs[0].token_ids[:5])
    assert len(replay) > engine.vllm_config.scheduler_config.max_num_batched_tokens
    pd, _ = run(engine, replay, count=11)
    check("Prefill/decode", pd, base, offset=5)
    resumed, _ = run(engine, prompt, preempt=True)
    check("Preemption and recomputation", resumed, base)


if __name__ == "__main__":
    main()
