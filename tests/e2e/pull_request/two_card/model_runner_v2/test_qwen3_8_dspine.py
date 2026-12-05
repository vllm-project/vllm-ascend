# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Real-weight DSpine generation and acceptance on two A3 NPUs."""

import os
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.utils import PROMPTS_SHORT
from vllm_ascend.utils import vllm_version_is

TARGET_MODEL = "Qwen/Qwen3.8-27B"
DRAFT_MODEL = "tencent-community/Qwen3.8-27B-DSpine-b16"
NUM_SPECULATIVE_TOKENS = 15
MAX_TOKENS = 64


@pytest.mark.skipif(vllm_version_is("0.34.0"), reason="vLLM 0.34.0 lacks DSpine")
@pytest.mark.e2e_model(TARGET_MODEL, DRAFT_MODEL)
@pytest.mark.parametrize(
    "enforce_eager",
    [
        pytest.param(True, id="eager"),
        pytest.param(False, id="full-decode-only"),
    ],
)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="spec_decode",
    parallel="TP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="eager,full_decode_only",
)
@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
def test_qwen38_dspine_tp2(enforce_eager, record_property):
    speculative_config = {
        "method": "dflash",
        "model": DRAFT_MODEL,
        "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
        "draft_tensor_parallel_size": 2,
        "draft_sample_method": "greedy",
        "enable_adaptive_verification": False,
        "enforce_eager": enforce_eager,
    }
    with VllmRunner(
        TARGET_MODEL,
        tensor_parallel_size=2,
        dtype="bfloat16",
        language_model_only=True,
        enforce_eager=enforce_eager,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=2,
        gpu_memory_utilization=0.8,
        enable_prefix_caching=False,
        async_scheduling=False,
        generation_config="vllm",
        seed=0,
        disable_log_stats=False,
        speculative_config=speculative_config,
        compilation_config={
            "cudagraph_mode": "NONE" if enforce_eager else "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [(NUM_SPECULATIVE_TOKENS + 1) * batch_size for batch_size in (1, 2)],
        },
    ) as runner:
        config = runner.model.llm_engine.vllm_config.speculative_config
        assert "DSpineDraftModel" in config.draft_model_config.architectures
        assert config.speculator_config.speculator_class == (
            "vllm.v1.worker.gpu.spec_decode.dspine.speculator.DSpineSpeculator"
        )
        sampling_params = SamplingParams(temperature=0.0, seed=0, max_tokens=MAX_TOKENS, ignore_eos=True)
        # Reuse request slots with different prompt lengths and batch sizes.
        # K=15 gives 16 query tokens per request during full-graph verification.
        previous_drafts = previous_accepted = 0
        for prompts in (PROMPTS_SHORT[:1], PROMPTS_SHORT[2:4]):
            outputs = runner.model.generate(prompts, sampling_params, use_tqdm=False)
            assert len(outputs) == len(prompts)
            for output in outputs:
                assert output.finished
                assert len(output.outputs) == 1
                assert len(output.outputs[0].token_ids) == MAX_TOKENS
            metrics = runner.model.get_metrics()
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

            batch_drafts = num_drafts - previous_drafts
            batch_accepted = num_accepted - previous_accepted
            assert batch_drafts > 0, "Each batch must execute real DSpine draft steps"
            assert 0 < batch_accepted <= NUM_SPECULATIVE_TOKENS * batch_drafts
            assert sum(accepted_per_pos) == num_accepted
            assert all(0 <= count <= num_drafts for count in accepted_per_pos)
            record_property(f"acceptance_length_bs{len(prompts)}", 1 + batch_accepted / batch_drafts)
            previous_drafts, previous_accepted = num_drafts, num_accepted
