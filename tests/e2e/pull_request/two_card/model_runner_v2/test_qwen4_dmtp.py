# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Real-weight Qwen4 DMTP accuracy and acceptance on two NPUs."""

import os
import time
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner

TARGET_MODEL = "Qwen/Qwen4-35B-A3B"
DRAFT_MODEL = "Piggy12/Qwen4-35B-A3B-dmtp"
NUM_DRAFT_TOKENS = 7
MAX_TOKENS = 32


@pytest.fixture(scope="module", autouse=True)
def paired_vllm():
    pytest.importorskip("vllm.v1.worker.gpu.spec_decode.dmtp.speculator")
    with patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}):
        yield


def _generate(runner):
    # Two different suffixes after the same long prefix exercise chunked
    # prefill, the 2049-token draft window, and prefix cache reuse.
    tokenizer = runner.model.get_tokenizer()
    prefix = tokenizer.encode("The history of science and engineering. " * 512, add_special_tokens=False)[:2304]
    assert len(prefix) > 2049
    params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, logprobs=5)
    prompts = [
        {"prompt_token_ids": prefix + tokenizer.encode("Summarize in one sentence.", add_special_tokens=False)},
        {"prompt": "The capital of France is"},
    ]
    runner.model.generate(prompts, params, use_tqdm=False)
    prompts[0] = {"prompt_token_ids": prefix + tokenizer.encode("List three topics.", add_special_tokens=False)}
    start = time.perf_counter()
    outputs = runner.model.generate(prompts, params, use_tqdm=False)
    elapsed = time.perf_counter() - start
    return [output.outputs[0] for output in outputs], elapsed


def _runner_kwargs():
    return dict(
        language_model_only=True,
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_model_len=4096,
        max_num_batched_tokens=1024,
        max_num_seqs=4,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        generation_config="vllm",
        disable_log_stats=False,
        async_scheduling=False,
        seed=0,
    )


@pytest.fixture(scope="module")
def greedy_reference():
    with VllmRunner(TARGET_MODEL, enforce_eager=True, **_runner_kwargs()) as runner:
        return _generate(runner)


@pytest.mark.parametrize("enforce_eager,draft_sample_method", [(True, "greedy"), (False, "probabilistic")])
def test_qwen4_dmtp_tp2(greedy_reference, enforce_eager, draft_sample_method, record_property):
    spec = dict(
        method="dmtp",
        model=DRAFT_MODEL,
        num_speculative_tokens=NUM_DRAFT_TOKENS,
        draft_sample_method=draft_sample_method,
    )
    compilation_config = CompilationConfig(
        cudagraph_mode="NONE" if enforce_eager else "FULL_DECODE_ONLY",
        cudagraph_capture_sizes=[8, 16, 32],
    )
    with VllmRunner(
        TARGET_MODEL,
        enforce_eager=enforce_eager,
        speculative_config=spec,
        compilation_config=compilation_config,
        **_runner_kwargs(),
    ) as runner:
        actual, elapsed = _generate(runner)
        metrics = runner.model.get_metrics()
        if draft_sample_method == "probabilistic":
            stochastic = runner.model.generate(
                ["Explain why the sky is blue."],
                SamplingParams(temperature=0.8, seed=0, max_tokens=MAX_TOKENS, ignore_eos=True),
                use_tqdm=False,
            )
            assert len(stochastic[0].outputs[0].token_ids) == MAX_TOKENS

    expected, reference_elapsed = greedy_reference
    for result, reference in zip(actual, expected, strict=True):
        assert len(result.token_ids) == len(reference.token_ids) == MAX_TOKENS
        for index, (token, expected_token) in enumerate(zip(result.token_ids, reference.token_ids, strict=True)):
            if token == expected_token:
                continue
            # BF16 verification can change an argmax near a tie. Compare the
            # first divergence while both autoregressive histories agree.
            for completion, selected, alternative in (
                (result, token, expected_token),
                (reference, expected_token, token),
            ):
                assert completion.logprobs is not None
                scores = completion.logprobs[index]
                assert alternative in scores
                assert -1e-5 <= scores[selected].logprob - scores[alternative].logprob <= 0.25
            break

    drafts = accepted = 0
    per_position = [0] * NUM_DRAFT_TOKENS
    for metric in metrics:
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, Counter)
            drafts += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens":
            assert isinstance(metric, Counter)
            accepted += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            assert isinstance(metric, Vector)
            per_position = [a + b for a, b in zip(per_position, metric.values, strict=True)]
    assert drafts > 0
    assert 0 < accepted <= NUM_DRAFT_TOKENS * drafts
    assert sum(per_position) == accepted
    assert all(0 <= count <= drafts for count in per_position)
    record_property("acceptance_length", 1 + accepted / drafts)
    record_property("accepted_per_position", per_position)
    record_property("tokens_per_second", len(actual) * MAX_TOKENS / elapsed)
    record_property("reference_tokens_per_second", len(expected) * MAX_TOKENS / reference_elapsed)
