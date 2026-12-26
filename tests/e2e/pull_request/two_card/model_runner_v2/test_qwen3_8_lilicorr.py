# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Real-weight LiLiCorr correctness and acceptance checks on two NPUs."""

import os
from typing import TypedDict
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.utils import PROMPTS_SHORT

TARGET_MODEL = "Qwen/Qwen3.8-27B"
DRAFT_MODEL = "niannianxu/Qwen3.8-27B-LiLiCorr-block8-epoch0"
NUM_SPECULATIVE_TOKENS = 7
MAX_TOKENS = 64
PADDED_MAX_TOKENS = 16
GREEDY_NEAR_TIE_LOGPROB_GAP = 0.25
GREEDY_TOP_LOGPROBS = 5


class _RunnerKwargs(TypedDict):
    tensor_parallel_size: int
    dtype: str
    enforce_eager: bool
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float
    enable_prefix_caching: bool
    async_scheduling: bool
    generation_config: str
    seed: int
    compilation_config: dict


RUNNER_KWARGS: _RunnerKwargs = {
    "tensor_parallel_size": 2,
    "dtype": "bfloat16",
    "enforce_eager": False,
    "max_model_len": 4096,
    "max_num_seqs": len(PROMPTS_SHORT),
    "gpu_memory_utilization": 0.8,
    "enable_prefix_caching": False,
    "async_scheduling": True,
    "generation_config": "vllm",
    "seed": 0,
    "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY", "decode_cudagraph_capture_request_sizes": [1, 2, 4]},
}


@pytest.fixture(scope="module", autouse=True)
def mrv2_environment():
    with patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}):
        yield


@pytest.fixture(scope="module")
def greedy_reference(mrv2_environment):
    references = []
    with VllmRunner(TARGET_MODEL, **RUNNER_KWARGS) as runner:
        for prompts, length in ((PROMPTS_SHORT, MAX_TOKENS), (PROMPTS_SHORT[:3], PADDED_MAX_TOKENS)):
            outputs = runner.model.generate(
                prompts,
                SamplingParams(
                    temperature=0.0,
                    seed=0,
                    max_tokens=length,
                    ignore_eos=True,
                    logprobs=GREEDY_TOP_LOGPROBS,
                ),
                use_tqdm=False,
            )
            references.append([output.outputs[0] for output in outputs])
    return references


def _track_draft_graph_replays(worker):
    """Instrument only the test worker; detect silent eager fallback."""
    manager = worker.model_runner.speculator.query_cudagraph_manager
    manager._test_replay_count = 0
    manager._test_padded_replay_count = 0
    speculator = worker.model_runner.speculator
    assert speculator.model.model.lilicorr.do_not_compile
    prepare = speculator._prepare_graph_replay
    original = manager.run_fullgraph

    def stage(input_batch, *args, **kwargs):
        manager._test_live_reqs = input_batch.num_reqs
        return prepare(input_batch, *args, **kwargs)

    speculator._prepare_graph_replay = stage

    def counted(desc):
        manager._test_replay_count += 1
        if desc.num_reqs > manager._test_live_reqs:
            manager._test_padded_replay_count += 1
        return original(desc)

    manager.run_fullgraph = counted
    return bool(manager.graphs)


def _read_draft_graph_replays(worker):
    manager = worker.model_runner.speculator.query_cudagraph_manager
    return manager._test_replay_count, manager._test_padded_replay_count


@pytest.mark.e2e_model(TARGET_MODEL, DRAFT_MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="spec_decode",
    parallel="TP",
    deploy="",
    hardware="A3",
    quantization="BF16",
    graph_mode="eager,full_decode_only",
)
@pytest.mark.parametrize(
    "draft_sample_method,temperature",
    [("greedy", 0.0), ("probabilistic", 0.0), ("probabilistic", 0.8)],
)
@pytest.mark.parametrize("draft_enforce_eager", [True, False])
def test_qwen38_lilicorr_tp2(draft_sample_method, temperature, draft_enforce_eager, greedy_reference, record_property):
    # A block of eight contains one anchor and at most seven draft tokens.
    speculative_config = {
        "method": "dflash",
        "model": DRAFT_MODEL,
        "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
        "draft_tensor_parallel_size": 2,
        "enforce_eager": draft_enforce_eager,
        "draft_sample_method": draft_sample_method,
    }
    with VllmRunner(
        TARGET_MODEL, **RUNNER_KWARGS, disable_log_stats=False, speculative_config=speculative_config
    ) as runner:
        engine_config = runner.model.llm_engine.vllm_config
        assert engine_config.scheduler_config.async_scheduling
        config = engine_config.speculative_config
        assert "LiLiCorrDraftModel" in config.draft_model_config.architectures
        assert config.draft_sample_method == draft_sample_method
        captured = runner.model.collective_rpc(_track_draft_graph_replays)
        assert captured == [not draft_enforce_eager] * RUNNER_KWARGS["tensor_parallel_size"]
        outputs = runner.model.generate(
            PROMPTS_SHORT,
            SamplingParams(
                temperature=temperature,
                seed=0,
                max_tokens=MAX_TOKENS,
                ignore_eos=True,
                logprobs=GREEDY_TOP_LOGPROBS if temperature == 0.0 else None,
            ),
            use_tqdm=False,
        )
        first_replay_counts = runner.model.collective_rpc(_read_draft_graph_replays)
        first_counts = _read_acceptance_counts(runner.model.get_metrics())
        # A second call reuses request-state slots. Three live requests require
        # padding to the four-request capture bucket (32 draft query tokens).
        padded_outputs = runner.model.generate(
            PROMPTS_SHORT[:3],
            SamplingParams(
                temperature=temperature,
                seed=1,
                max_tokens=PADDED_MAX_TOKENS,
                ignore_eos=True,
                logprobs=GREEDY_TOP_LOGPROBS if temperature == 0.0 else None,
            ),
            use_tqdm=False,
        )
        replay_counts = runner.model.collective_rpc(_read_draft_graph_replays)
        assert len(first_replay_counts) == len(replay_counts) == len(captured)
        if draft_enforce_eager:
            assert all(count == 0 for count, _ in replay_counts)
        else:
            assert all(
                count > before > 0 and padded > padded_before
                for (count, padded), (before, padded_before) in zip(replay_counts, first_replay_counts, strict=True)
            )
        record_property("draft_graph_replays", replay_counts)
        total_counts = _read_acceptance_counts(runner.model.get_metrics())

    reference, padded_reference = greedy_reference
    _check_outputs(outputs, reference, MAX_TOKENS, temperature)
    _check_outputs(padded_outputs, padded_reference, PADDED_MAX_TOKENS, temperature)

    first_drafts, first_accepted, first_per_pos = first_counts
    total_drafts, total_accepted, total_per_pos = total_counts
    padded_per_pos = [total - first for total, first in zip(total_per_pos, first_per_pos, strict=True)]
    _check_acceptance(first_drafts, first_accepted, first_per_pos, "initial", record_property)
    _check_acceptance(
        total_drafts - first_drafts,
        total_accepted - first_accepted,
        padded_per_pos,
        "padded",
        record_property,
    )


def _read_acceptance_counts(metrics):
    num_drafts = num_accepted = 0
    accepted_per_pos = [0] * NUM_SPECULATIVE_TOKENS
    for metric in metrics:
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, Counter)
            num_drafts += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens":
            assert isinstance(metric, Counter)
            num_accepted += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            assert isinstance(metric, Vector)
            assert len(metric.values) == NUM_SPECULATIVE_TOKENS
            accepted_per_pos = [a + b for a, b in zip(accepted_per_pos, metric.values, strict=True)]

    return num_drafts, num_accepted, accepted_per_pos


def _check_acceptance(num_drafts, num_accepted, accepted_per_pos, workload, record_property):
    assert num_drafts > 0, f"{workload}: LiLiCorr must execute real draft steps"
    assert 0 < num_accepted <= NUM_SPECULATIVE_TOKENS * num_drafts, workload
    assert sum(accepted_per_pos) == num_accepted, workload
    # Later positions can only be accepted after the preceding ones.
    bounds = [num_drafts, *accepted_per_pos[:-1]]
    assert all(0 <= count <= bound for count, bound in zip(accepted_per_pos, bounds, strict=True)), workload
    record_property(f"{workload}_acceptance_length", 1 + num_accepted / num_drafts)
    record_property(f"{workload}_accepted_per_position", accepted_per_pos)


def _check_outputs(outputs, reference, length, temperature):
    assert all(output.finished and len(output.outputs) == 1 for output in outputs)
    tokens = [list(output.outputs[0].token_ids) for output in outputs]
    assert len(tokens) == len(reference)
    assert all(len(ids) == length for ids in tokens)
    if temperature == 0.0:
        for request_idx, (actual_ids, baseline) in enumerate(zip(tokens, reference, strict=True)):
            baseline_ids = list(baseline.token_ids[:length])
            assert len(baseline_ids) == length
            first_diff = next(
                (i for i, (actual, expected) in enumerate(zip(actual_ids, baseline_ids)) if actual != expected), None
            )
            if first_diff is None:
                assert actual_ids == baseline_ids
                continue

            # Different verify batch shapes can change a BF16 argmax near a
            # tie. Check the first divergence while both histories still
            # agree; later tokens have different autoregressive contexts.
            actual = outputs[request_idx].outputs[0]
            for side, completion, selected, alternative in (
                ("baseline", baseline, baseline_ids[first_diff], actual_ids[first_diff]),
                ("speculative", actual, actual_ids[first_diff], baseline_ids[first_diff]),
            ):
                assert completion.logprobs is not None
                assert len(completion.logprobs) >= length
                scores = completion.logprobs[first_diff]
                assert selected in scores
                assert alternative in scores, (
                    f"request {request_idx}, token {first_diff}, {side}: "
                    f"alternative token {alternative} is outside top {GREEDY_TOP_LOGPROBS}"
                )
                gap = scores[selected].logprob - scores[alternative].logprob
                assert -1e-5 <= gap <= GREEDY_NEAR_TIE_LOGPROB_GAP, (
                    f"request {request_idx}, token {first_diff}, {side}: logprob gap {gap:.4f} "
                    f"exceeds near-tie bound {GREEDY_NEAR_TIE_LOGPROB_GAP}"
                )
