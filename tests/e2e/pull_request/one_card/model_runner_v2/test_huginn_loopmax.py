# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from typing import Any

import pytest
import torch
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter

from tests.e2e.conftest import VllmRunner

TARGET = "tomg-group-umd/huginn-0125"
TARGET_REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
DRAFTER = "haiquanlu/Huginn-0125-LoopMax"
DRAFTER_REVISION = "4bbd00e8bcebc85a9d8146e5478dc6ad78cd1b44"
GARDEN_PROMPT = (
    "Arianna plants a garden that has 10 rows of flowers with 20 flowers in each row. "
    "Currently, only 4/5 of the planted flowers have bloomed. "
    "How many flowers in Arianna's garden have bloomed?"
)


@pytest.mark.parametrize(
    "graph_mode",
    [None, "FULL_DECODE_ONLY", "FULL"],
    ids=["native-eager", "batch-invariant-aclgraph", "full-prefill-aclgraph"],
)
def test_huginn_loopmax_greedy_parity(graph_mode, monkeypatch, capfd):
    """Check greedy parity, sampling filters, seeded sampling, and graph replay."""
    if torch.npu.get_device_name(0) != "Ascend910B3":
        pytest.skip("Huginn LoopMax is validated on Ascend 910B3")
    graph_replay = graph_mode is not None
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if graph_replay else "0")
    if graph_replay:
        pytest.importorskip("batch_invariant_ops")
    options: dict[str, Any] = dict(
        revision=TARGET_REVISION,
        dtype="bfloat16",
        max_model_len=256,
        kv_cache_memory_bytes=4 * 1024**3,
        max_num_seqs=1,
        block_size=128,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        disable_log_stats=False,
        generation_config="vllm",
        hf_overrides={"huginn_latent_seed": 0},
    )
    regular = SamplingParams(temperature=0, max_tokens=48, ignore_eos=True)
    single_candidate = SamplingParams(temperature=0.7, top_k=1, max_tokens=8, ignore_eos=True, seed=123)
    filtered_single_candidate = SamplingParams(
        temperature=0.7, top_k=1, top_p=0.7, max_tokens=8, ignore_eos=True, seed=123
    )
    nucleus = SamplingParams(temperature=1.0, top_p=0.7, max_tokens=12, ignore_eos=True, seed=123)

    def outputs(runner, prompts, params):
        return [result.outputs[0] for result in runner.model.generate(prompts, params, use_tqdm=False)]

    prose = "The purpose of this document is to describe how a city library tracks its collections. "
    with VllmRunner(TARGET, **options) as runner:
        tokenizer = runner.model.get_tokenizer()
        ids = tokenizer.encode(prose * 30, add_special_tokens=False)
        math_prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": r"Solve the following math problem step by step. Give your final answer in \boxed{}."
                    + "\n\n"
                    + GARDEN_PROMPT,
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts = [
            "What is 2 + 2? Show your work.",
            {"prompt_token_ids": ids[:127]},
            {"prompt_token_ids": tokenizer.encode(math_prompt, add_special_tokens=False)},
        ]
        reference = outputs(runner, prompts, regular)
        reference_single_candidate = outputs(runner, prompts[:1], single_candidate)[0]
        reference_nucleus = outputs(runner, prompts[2:], nucleus)[0]
        stop = SamplingParams(
            temperature=0,
            max_tokens=24,
            ignore_eos=True,
            stop_token_ids=[reference[0].token_ids[3]],
        )
        reference_stop = outputs(runner, prompts[:1], stop)[0]
        assert reference_stop.finish_reason == "stop"

    spec = {
        "method": "loopmax",
        "model": DRAFTER,
        "revision": DRAFTER_REVISION,
        "draft_sample_method": "probabilistic",
    }
    if graph_replay:
        options.update(
            enforce_eager=False,
            compilation_config={
                "mode": 3,
                "cudagraph_mode": graph_mode,
                "decode_cudagraph_capture_request_sizes": [1],
                "max_decode_cudagraph_capture_tokens": 32,
            },
            additional_config={"ascend_compilation_config": {"enable_npugraph_ex": False}},
        )
        if graph_mode == "FULL":
            # The 127-token prompt exercises a padded full prefill graph.
            options["compilation_config"].update(
                prefill_cudagraph_capture_token_sizes=[128],
                max_prefill_cudagraph_capture_tokens=128,
            )
    with VllmRunner(TARGET, speculative_config=spec, **options) as runner:
        actual = outputs(runner, prompts, regular)
        actual_stop = outputs(runner, prompts[:1], stop)[0]
        for candidate, expected in zip([*actual, actual_stop], [*reference, reference_stop], strict=True):
            assert candidate.token_ids == expected.token_ids
            assert candidate.finish_reason == expected.finish_reason
            assert candidate.stop_reason == expected.stop_reason

        counters = {metric.name: metric.value for metric in runner.model.get_metrics() if isinstance(metric, Counter)}
        assert 0 < counters["vllm:spec_decode_num_accepted_tokens"] < counters["vllm:spec_decode_num_draft_tokens"]

        for params in (single_candidate, filtered_single_candidate):
            sampled = outputs(runner, prompts[:1], params)[0]
            assert sampled.token_ids == reference_single_candidate.token_ids
            assert sampled.finish_reason == reference_single_candidate.finish_reason
        nucleus_outputs = [outputs(runner, prompts[2:], nucleus)[0] for _ in range(2)]
        assert len(nucleus_outputs[0].token_ids) == nucleus.max_tokens
        assert nucleus_outputs[0].token_ids == nucleus_outputs[1].token_ids == reference_nucleus.token_ids
        assert nucleus_outputs[0].finish_reason == reference_nucleus.finish_reason

        draft_count = next(
            metric.value
            for metric in runner.model.get_metrics()
            if isinstance(metric, Counter) and metric.name == "vllm:spec_decode_num_draft_tokens"
        )
        assert draft_count > counters["vllm:spec_decode_num_draft_tokens"]

    if graph_replay:
        stdout, stderr = capfd.readouterr()
        worker_logs = stdout + stderr
        assert "LoopMax uses batched target verification" in worker_logs
        assert "Replaying Huginn LoopMax proposal ACLGraph" in worker_logs
        assert "Replaying Huginn LoopMax sampled proposal ACLGraph" in worker_logs
        assert "Replaying Huginn LoopMax sampled nucleus proposal ACLGraph" in worker_logs
        assert "Replaying Huginn LoopMax target ACLGraph with 32 rows" in worker_logs
        if graph_mode == "FULL":
            assert "Replaying Huginn full prefill ACLGraph with 128 rows" in worker_logs
