# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Real-weight LiLiCorr correctness and acceptance checks on two NPUs."""

import os
from typing import Any, TypedDict
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.config.compilation import CompilationMode
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.utils import ACCEPTANCE_LENGTH_RTOL, PROMPTS_SHORT
from vllm_ascend.utils import vllm_version_is

TARGET_MODEL = "Qwen/Qwen3.8-27B"
DRAFT_MODEL = "niannianxu/Qwen3.8-27B-LiLiCorr-block8-epoch0"
NUM_SPECULATIVE_TOKENS = 7
MAX_TOKENS = 128
PADDED_MAX_TOKENS = 64
# Comparing single-token plain decode against multi-token (q_len=8) speculative
# verify on Qwen3.8-27B's 48 BF16 GDN layers accumulates recurrent-state drift
# past ~40 tokens (observed at token 41 across both eager and graph drafts).
# Check a 32-token prefix against the plain target, and verify full-length
# greedy parity (128 / 64 tokens) against the matched eager-draft baseline.
GREEDY_PLAIN_VERIFY_TOKENS = 32
GREEDY_PLAIN_NEAR_TIE_LOGPROB_GAP = 0.50
GREEDY_NEAR_TIE_LOGPROB_GAP = 0.25
GREEDY_TOP_LOGPROBS = 20


class _BaseRunnerKwargs(TypedDict):
    tensor_parallel_size: int
    dtype: str
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float
    enable_prefix_caching: bool
    generation_config: str
    seed: int


BASE_RUNNER_KWARGS: _BaseRunnerKwargs = {
    "tensor_parallel_size": 2,
    "dtype": "bfloat16",
    "max_model_len": 4096,
    "max_num_seqs": len(PROMPTS_SHORT),
    "gpu_memory_utilization": 0.8,
    "enable_prefix_caching": False,
    "generation_config": "vllm",
    "seed": 0,
}

GRAPH_COMPILATION_CONFIG: dict[str, Any] = {
    "mode": CompilationMode.VLLM_COMPILE,
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "decode_cudagraph_capture_request_sizes": [1, 2, 4],
}


class LiLiCorrGraphProbeWorker:
    """Verify FA3 backend/compile bypass and count draft graph replays per worker."""

    model_runner: Any

    def install_draft_graph_probe(self, expect_compilation_enabled: bool = False) -> bool:
        from importlib import util

        speculator = self.model_runner.speculator
        assert speculator.attn_backends, "Draft speculator must expose attention backends."
        if util.find_spec("flash_attn_npu_3") is not None:
            fa3_backend = ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend")
            assert all(backend.full_cls_name() == fa3_backend for backend in speculator.attn_backends.values()), (
                "Expected FA3 exclusively for LiLiCorr draft when flash_attn_npu_3 is installed, "
                f"got {speculator.attn_backends}"
            )
        if expect_compilation_enabled:
            assert speculator.vllm_config.compilation_config.mode == CompilationMode.VLLM_COMPILE
            assert speculator.model.model.lilicorr.do_not_compile

        manager = speculator.query_cudagraph_manager if vllm_version_is("0.36.0") else speculator.cudagraph_manager
        manager._test_replay_count = 0
        manager._test_padded_replay_count = 0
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

    def read_draft_graph_replays(self) -> tuple[int, int]:
        speculator = self.model_runner.speculator
        manager = speculator.query_cudagraph_manager if vllm_version_is("0.36.0") else speculator.cudagraph_manager
        return manager._test_replay_count, manager._test_padded_replay_count


@pytest.fixture(scope="module", autouse=True)
def mrv2_environment():
    with patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}):
        yield


@pytest.fixture(scope="module")
def greedy_reference(mrv2_environment):
    references = []
    with VllmRunner(
        TARGET_MODEL,
        **BASE_RUNNER_KWARGS,
        enforce_eager=False,
        async_scheduling=True,
        compilation_config=GRAPH_COMPILATION_CONFIG,
    ) as runner:
        for prompts in (PROMPTS_SHORT, PROMPTS_SHORT[:3]):
            outputs = runner.model.generate(
                prompts,
                SamplingParams(
                    temperature=0.0,
                    seed=0,
                    max_tokens=GREEDY_PLAIN_VERIFY_TOKENS,
                    ignore_eos=True,
                    logprobs=GREEDY_TOP_LOGPROBS,
                ),
                use_tqdm=False,
            )
            references.append([output.outputs[0] for output in outputs])
    return references


def _run_lilicorr_case(
    *,
    draft_sample_method: str,
    temperature: float,
    target_enforce_eager: bool,
    draft_enforce_eager: bool,
    async_scheduling: bool,
    greedy_reference,
) -> dict[str, Any]:
    # A block of eight contains one anchor and at most seven draft tokens.
    speculative_config = {
        "method": "dflash",
        "model": DRAFT_MODEL,
        "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
        "draft_tensor_parallel_size": 2,
        "enforce_eager": draft_enforce_eager,
        "draft_sample_method": draft_sample_method,
    }
    runner_kwargs: dict[str, Any] = {
        **BASE_RUNNER_KWARGS,
        "enforce_eager": target_enforce_eager,
        "async_scheduling": async_scheduling,
        "disable_log_stats": False,
        "speculative_config": speculative_config,
        "worker_extension_cls": f"{__name__}.LiLiCorrGraphProbeWorker",
    }
    if not target_enforce_eager:
        runner_kwargs["compilation_config"] = GRAPH_COMPILATION_CONFIG

    expect_draft_graph = not target_enforce_eager and not draft_enforce_eager
    with VllmRunner(TARGET_MODEL, **runner_kwargs) as runner:
        engine_config = runner.model.llm_engine.vllm_config
        assert engine_config.scheduler_config.async_scheduling is async_scheduling
        config = engine_config.speculative_config
        assert "LiLiCorrDraftModel" in config.draft_model_config.architectures
        assert config.draft_sample_method == draft_sample_method
        captured = runner.model.collective_rpc(
            "install_draft_graph_probe",
            args=(expect_draft_graph,),
        )
        assert captured == [expect_draft_graph] * BASE_RUNNER_KWARGS["tensor_parallel_size"]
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
        first_replay_counts = runner.model.collective_rpc("read_draft_graph_replays")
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
        replay_counts = runner.model.collective_rpc("read_draft_graph_replays")
        assert len(first_replay_counts) == len(replay_counts) == len(captured)
        if not expect_draft_graph:
            assert all(count == 0 for count, _ in replay_counts)
        else:
            assert all(
                count > before > 0 and padded > padded_before
                for (count, padded), (before, padded_before) in zip(replay_counts, first_replay_counts, strict=True)
            )
        total_counts = _read_acceptance_counts(runner.model.get_metrics())

    reference, padded_reference = greedy_reference
    _check_outputs(
        outputs,
        reference,
        MAX_TOKENS,
        temperature,
        verify_prefix=GREEDY_PLAIN_VERIFY_TOKENS,
        near_tie_gap=GREEDY_PLAIN_NEAR_TIE_LOGPROB_GAP,
    )
    _check_outputs(
        padded_outputs,
        padded_reference,
        PADDED_MAX_TOKENS,
        temperature,
        verify_prefix=GREEDY_PLAIN_VERIFY_TOKENS,
        near_tie_gap=GREEDY_PLAIN_NEAR_TIE_LOGPROB_GAP,
    )

    first_drafts, first_accepted, first_per_pos = first_counts
    total_drafts, total_accepted, total_per_pos = total_counts
    padded_per_pos = [total - first for total, first in zip(total_per_pos, first_per_pos, strict=True)]
    initial_accept = _check_acceptance(first_drafts, first_accepted, first_per_pos, "initial")
    padded_accept = _check_acceptance(
        total_drafts - first_drafts,
        total_accepted - first_accepted,
        padded_per_pos,
        "padded",
    )
    return {
        "draft_graph_replays": replay_counts,
        "initial_acceptance_length": initial_accept,
        "initial_accepted_per_position": first_per_pos,
        "padded_acceptance_length": padded_accept,
        "padded_accepted_per_position": padded_per_pos,
        "outputs": outputs,
        "padded_outputs": padded_outputs,
    }


def _record_case_properties(result: dict[str, Any], record_property) -> None:
    for key, value in result.items():
        if key not in ("outputs", "padded_outputs"):
            record_property(key, value)


@pytest.fixture(scope="module")
def async_eager_draft_greedy_baseline(greedy_reference):
    return _run_lilicorr_case(
        draft_sample_method="greedy",
        temperature=0.0,
        target_enforce_eager=False,
        draft_enforce_eager=True,
        async_scheduling=True,
        greedy_reference=greedy_reference,
    )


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
def test_qwen38_lilicorr_async_eager_draft_greedy_tp2(async_eager_draft_greedy_baseline, record_property):
    _record_case_properties(async_eager_draft_greedy_baseline, record_property)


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
    "draft_sample_method,temperature,target_enforce_eager,draft_enforce_eager,async_scheduling",
    [
        pytest.param("greedy", 0.0, True, True, False, id="sync_all_eager_greedy"),
        pytest.param("greedy", 0.0, False, False, True, id="async_graph_draft_greedy"),
        pytest.param("probabilistic", 0.0, False, False, True, id="async_graph_draft_prob_t0"),
        pytest.param("probabilistic", 0.8, False, False, True, id="async_graph_draft_prob_t08"),
    ],
)
def test_qwen38_lilicorr_tp2(
    draft_sample_method,
    temperature,
    target_enforce_eager,
    draft_enforce_eager,
    async_scheduling,
    greedy_reference,
    request,
    record_property,
):
    result = _run_lilicorr_case(
        draft_sample_method=draft_sample_method,
        temperature=temperature,
        target_enforce_eager=target_enforce_eager,
        draft_enforce_eager=draft_enforce_eager,
        async_scheduling=async_scheduling,
        greedy_reference=greedy_reference,
    )
    _record_case_properties(result, record_property)

    if not draft_enforce_eager and temperature == 0.0:
        baseline_result = request.getfixturevalue("async_eager_draft_greedy_baseline")
        _check_outputs(
            result["outputs"],
            [output.outputs[0] for output in baseline_result["outputs"]],
            MAX_TOKENS,
            temperature,
        )
        _check_outputs(
            result["padded_outputs"],
            [output.outputs[0] for output in baseline_result["padded_outputs"]],
            PADDED_MAX_TOKENS,
            temperature,
        )
        if draft_sample_method == "greedy":
            for workload in ("initial", "padded"):
                key = f"{workload}_acceptance_length"
                actual = result[key]
                baseline = baseline_result[key]
                relative_error = abs(actual - baseline) / baseline
                assert relative_error <= ACCEPTANCE_LENGTH_RTOL, (
                    f"{workload}: greedy graph acceptance length {actual:.3f} diverged from "
                    f"eager-draft baseline {baseline:.3f} (relative error {relative_error:.2%}, "
                    f"tolerance {ACCEPTANCE_LENGTH_RTOL:.0%})"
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


def _check_acceptance(num_drafts, num_accepted, accepted_per_pos, workload) -> float:
    assert num_drafts > 0, f"{workload}: LiLiCorr must execute real draft steps"
    assert 0 < num_accepted <= NUM_SPECULATIVE_TOKENS * num_drafts, workload
    assert sum(accepted_per_pos) == num_accepted, workload
    # Later positions can only be accepted after the preceding ones.
    bounds = [num_drafts, *accepted_per_pos[:-1]]
    assert all(0 <= count <= bound for count, bound in zip(accepted_per_pos, bounds, strict=True)), workload
    return 1 + num_accepted / num_drafts


def _check_outputs(
    outputs,
    reference,
    length,
    temperature,
    *,
    verify_prefix: int | None = None,
    near_tie_gap: float = GREEDY_NEAR_TIE_LOGPROB_GAP,
):
    assert all(output.finished and len(output.outputs) == 1 for output in outputs)
    tokens = [list(output.outputs[0].token_ids) for output in outputs]
    assert len(tokens) == len(reference)
    assert all(len(ids) == length for ids in tokens)
    if temperature == 0.0:
        check_len = length if verify_prefix is None else min(length, verify_prefix)
        for request_idx, (actual_ids, baseline) in enumerate(zip(tokens, reference, strict=True)):
            actual_prefix = actual_ids[:check_len]
            baseline_prefix = list(baseline.token_ids[:check_len])
            assert len(baseline_prefix) == check_len
            first_diff = next(
                (i for i, (actual, expected) in enumerate(zip(actual_prefix, baseline_prefix)) if actual != expected),
                None,
            )
            if first_diff is None:
                assert actual_prefix == baseline_prefix
                continue

            # Different verify batch shapes can change a BF16 argmax near a
            # tie. Check the first divergence while both histories still
            # agree; later tokens have different autoregressive contexts.
            actual = outputs[request_idx].outputs[0]
            for side, completion, selected, alternative in (
                ("baseline", baseline, baseline_prefix[first_diff], actual_prefix[first_diff]),
                ("speculative", actual, actual_prefix[first_diff], baseline_prefix[first_diff]),
            ):
                assert completion.logprobs is not None
                assert len(completion.logprobs) >= check_len
                scores = completion.logprobs[first_diff]
                assert selected in scores
                assert alternative in scores, (
                    f"request {request_idx}, token {first_diff}, {side}: "
                    f"alternative token {alternative} is outside top {GREEDY_TOP_LOGPROBS}"
                )
                gap = scores[selected].logprob - scores[alternative].logprob
                assert -1e-5 <= gap <= near_tie_gap, (
                    f"request {request_idx}, token {first_diff}, {side}: logprob gap {gap:.4f} "
                    f"exceeds near-tie bound {near_tie_gap}"
                )
