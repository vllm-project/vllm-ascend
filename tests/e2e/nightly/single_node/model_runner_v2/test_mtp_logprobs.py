# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import json
import os
from itertools import islice
from pathlib import Path
from typing import Any, TypedDict
from unittest.mock import patch

import pytest
import regex as re
import torch
from huggingface_hub import snapshot_download as hf_snapshot_download
from huggingface_hub.constants import HF_HUB_OFFLINE
from modelscope import snapshot_download as ms_snapshot_download  # type: ignore[import-untyped]
from vllm import SamplingParams, envs
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile

MODEL = "Qwen/Qwen3.5-0.8B"
PROMPTS = ["The capital of France is", "1, 2, 3, 4, 5,"]
MAX_TOKENS = 16
NUM_SPECULATIVE_TOKENS = 2


class _RunnerKwargs(TypedDict):
    dtype: str
    max_model_len: int
    max_num_seqs: int
    gpu_memory_utilization: float
    language_model_only: bool
    enable_prefix_caching: bool
    generation_config: str
    logprobs_mode: str


def _spec_decode_count(runner, metric_name):
    counters = [metric for metric in runner.model.get_metrics() if metric.name == metric_name]
    assert all(isinstance(metric, Counter) for metric in counters)
    return sum(metric.value for metric in counters)


@pytest.mark.e2e_model(MODEL)
@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "full_decode_only"])
@patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "1"})
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_mtp_logprobs_match_greedy_reference(enforce_eager: bool) -> None:
    if envs.VLLM_USE_MODELSCOPE:
        model_path = ms_snapshot_download(MODEL, local_files_only=HF_HUB_OFFLINE)
    else:
        model_path = hf_snapshot_download(MODEL, local_files_only=HF_HUB_OFFLINE)
    runner_kwargs: _RunnerKwargs = {
        "dtype": "bfloat16",
        "max_model_len": 256,
        "max_num_seqs": len(PROMPTS),
        "gpu_memory_utilization": 0.3,
        "language_model_only": True,
        "enable_prefix_caching": False,
        "generation_config": "vllm",
        "logprobs_mode": "raw_logprobs",
    }
    params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, logprobs=5, ignore_eos=True)
    with VllmRunner(model_path, enforce_eager=True, **runner_kwargs) as runner:
        reference = runner.generate_w_logprobs(PROMPTS, params, use_tqdm=False)

    compilation_config = (
        {}
        if enforce_eager
        else {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [3, 6],
        }
    )
    with VllmRunner(
        model_path,
        enforce_eager=enforce_eager,
        disable_log_stats=False,
        speculative_config={"method": "qwen3_5_mtp", "num_speculative_tokens": NUM_SPECULATIVE_TOKENS},
        compilation_config=compilation_config,
        **runner_kwargs,
    ) as runner:
        drafts_before = _spec_decode_count(runner, "vllm:spec_decode_num_drafts")
        accepted_before = _spec_decode_count(runner, "vllm:spec_decode_num_accepted_tokens")
        actual = runner.generate_w_logprobs(PROMPTS, params, use_tqdm=False)
        assert _spec_decode_count(runner, "vllm:spec_decode_num_drafts") > drafts_before
        assert _spec_decode_count(runner, "vllm:spec_decode_num_accepted_tokens") > accepted_before

    assert len(actual) == len(reference) == len(PROMPTS)
    for (token_ids, _, logprobs), (ref_ids, _, ref_logprobs) in zip(actual, reference, strict=True):
        assert len(token_ids) == MAX_TOKENS
        assert token_ids == ref_ids
        assert logprobs is not None and ref_logprobs is not None
        for token_id, scores, ref_scores in zip(token_ids, logprobs, ref_logprobs, strict=True):
            assert scores[token_id].logprob == pytest.approx(ref_scores[token_id].logprob, abs=0.1)


SHARED_HEAD_MODEL = "Qwen/Qwen3.5-2B"
SHARED_HEAD_MTP_TOKENS = 3
NUM_GSM8K_QUESTIONS = 128
MAX_ANSWER_TOKENS = 32768

# A5 accuracy and per-position acceptance on the first 128 GSM8K cases,
# rounded down to whole percentages for each format.
GSM8K_BASELINES = {
    "int8": (0.64, (0.93, 0.85, 0.77)),
    "mxfp8": (0.66, (0.93, 0.85, 0.77)),
}
GSM8K_TOLERANCE = 0.02


class DraftHeadWorker:
    model_runner: Any  # Provided by the worker extension host.

    def check_draft_head(self, fmt: str) -> bool:
        target = self.model_runner.get_model()
        if hasattr(target, "get_language_model"):
            target = target.get_language_model()
        draft_head = self.model_runner.get_draft_model().lm_head
        assert target.lm_head.weight.dtype == torch.bfloat16
        assert draft_head is not target.lm_head
        expected = {"int8": torch.int8, "mxfp8": torch.float8_e4m3fn}[fmt]
        assert draft_head.weight.dtype == expected, (fmt, draft_head.weight.dtype)
        return True


def _draft_counts(runner) -> tuple[int, ...]:
    # This TP1 test runs a single engine. Snapshot all counters in the same window.
    metrics = {m.name: m for m in runner.model.get_metrics()}
    positions = metrics["vllm:spec_decode_num_accepted_tokens_per_pos"]
    assert isinstance(positions, Vector) and len(positions.values) == SHARED_HEAD_MTP_TOKENS
    counts = {name: m.value for name, m in metrics.items() if isinstance(m, Counter)}
    return (
        counts["vllm:spec_decode_num_draft_tokens"],
        counts["vllm:spec_decode_num_drafts"],
        counts["vllm:spec_decode_num_accepted_tokens"],
        *positions.values,
    )


def _gsm8k_cases() -> list[tuple[str, str]]:
    path = ms_snapshot_download("vllm-ascend/gsm8k", repo_type="dataset", local_files_only=HF_HUB_OFFLINE)
    with (Path(path) / "test.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in islice(file, NUM_GSM8K_QUESTIONS)]
    assert len(rows) == NUM_GSM8K_QUESTIONS
    return [(row["question"], row["answer"].rsplit("####", 1)[1].strip().replace(",", "")) for row in rows]


def _run_draft_head(model_path: str, fmt: str, cases: list[tuple[str, str]]) -> tuple[float, tuple[float, ...]]:
    instruction = "Explain briefly. End with a separate line 'Answer: X' where X is an integer without units."
    messages = [[{"role": "user", "content": f"{question}\n{instruction}"}] for question, _ in cases]

    with VllmRunner(
        model_path,
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=MAX_ANSWER_TOKENS + 2048,
        max_num_seqs=8,
        gpu_memory_utilization=0.5,
        disable_log_stats=False,
        enable_prefix_caching=False,
        generation_config="vllm",
        hf_overrides={"head_dtype": "float32"},
        worker_extension_cls=f"{__name__}.DraftHeadWorker",
        speculative_config={"method": "mtp", "num_speculative_tokens": SHARED_HEAD_MTP_TOKENS},
        quantization_config={"draft_lm_head": fmt},
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [(SHARED_HEAD_MTP_TOKENS + 1) * n for n in (1, 2, 4, 8)],
        },
    ) as runner:
        assert runner.model.collective_rpc("check_draft_head", args=(fmt,)) == [True]
        before = _draft_counts(runner)
        outputs = runner.model.chat(
            messages,
            SamplingParams(temperature=0.0, max_tokens=MAX_ANSWER_TOKENS),
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )
        proposed, drafts, accepted, *per_pos = (
            end - start for end, start in zip(_draft_counts(runner), before, strict=True)
        )

    assert drafts >= 1000 and 0 < accepted <= proposed, (fmt, drafts, accepted, proposed)
    assert sum(per_pos) == accepted and drafts >= per_pos[0] >= per_pos[1] >= per_pos[2] >= 0
    overall_rate = accepted / proposed
    rates = tuple(count / drafts for count in per_pos)
    correct = 0
    truncated, unparsed = [], []
    for case, ((_, answer), result) in enumerate(zip(cases, outputs, strict=True), start=1):
        output = result.outputs[0]
        if output.finish_reason == "length":
            truncated.append(case)
            continue
        match = re.fullmatch(r"Answer:\s*(-?\d+(?:,\d{3})*)\.?", output.text.strip().split("\n")[-1], re.I)
        if not match:
            unparsed.append(case)
        elif match[1].replace(",", "") == answer:
            correct += 1

    print(f"{fmt}: {correct}/{len(cases)} correct, {truncated=}, {unparsed=}")
    print(f"{accepted=}, {proposed=}, {drafts=}, {per_pos=}, {overall_rate=}, {rates=}")
    return correct / len(cases), rates


@pytest.mark.e2e_model(SHARED_HEAD_MODEL)
@patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "1"})
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_mtp_quantized_shared_lm_head() -> None:
    # This checkpoint shares its unquantized target head with MTP.
    download = ms_snapshot_download if envs.VLLM_USE_MODELSCOPE else hf_snapshot_download
    model_path = download(SHARED_HEAD_MODEL, local_files_only=HF_HUB_OFFLINE)
    cases = _gsm8k_cases()
    # A2/A3 run INT8 only. A5 supports both INT8 and MXFP8.
    supports_mx = get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP8)
    formats = ("int8", "mxfp8") if supports_mx else ("int8",)
    for fmt in formats:
        accuracy, rates = _run_draft_head(model_path, fmt, cases)
        baseline_accuracy, baseline_rates = GSM8K_BASELINES[fmt]
        for metric, actual, baseline in zip(
            ("accuracy", "pos1", "pos2", "pos3"), (accuracy, *rates), (baseline_accuracy, *baseline_rates), strict=True
        ):
            assert baseline - GSM8K_TOLERANCE <= actual <= baseline + GSM8K_TOLERANCE, (fmt, metric, actual, baseline)
