# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check Step5 FP32 residuals across a real TP2 x PP2 boundary on Ascend 950."""

from dataclasses import replace

import pytest
import torch
from vllm import SamplingParams

from tests.e2e.common.rlhf.weight_transfer.case import STEP5_CASE
from tests.e2e.common.rlhf.weight_transfer.weight_source import Step5WeightSource, fixed_startup_checkpoint
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free


def _generate(checkpoint, pp_size, use_sp):
    with VllmRunner(
        str(checkpoint),
        tokenizer_name=STEP5_CASE.model,
        dtype="bfloat16",
        block_size=128,
        tensor_parallel_size=2,
        pipeline_parallel_size=pp_size,
        enable_expert_parallel=use_sp,
        additional_config={"enable_flashcomm1": use_sp},
        distributed_executor_backend="mp",
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_seqs=1,
    ) as runner:
        config = runner.model.llm_engine.vllm_config
        assert config.parallel_config.use_sequence_parallel_moe == use_sp
        assert config.model_config.hf_text_config.fp32_residual_connection
        params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, prompt_logprobs=0)
        output = runner.model.generate("Explain why the sky is blue in one sentence.", params)[0]
        assert output.prompt_logprobs and output.prompt_token_ids
        scores = [
            step[token].logprob
            for token, step in zip(output.prompt_token_ids[1:], output.prompt_logprobs[1:], strict=True)
        ]
        assert scores
        return output.outputs[0].token_ids, scores


@pytest.fixture(scope="module")
def step5_checkpoint():
    # Reuse the four-layer Step5 fixture. Both layouts must load identical
    # weights, including the two layers on the far side of the PP cut.
    overrides = STEP5_CASE.hf_overrides
    text_config = {**overrides["text_config"], "fp32_residual_connection": True}
    case = replace(STEP5_CASE, hf_overrides={**overrides, "text_config": text_config})
    with fixed_startup_checkpoint(Step5WeightSource(case, torch.device("cpu"))) as checkpoint:
        yield checkpoint


@pytest.mark.e2e_model("stepfun-ai/Step-5-Preview-BF16")
@pytest.mark.parametrize("use_sp", [False, True], ids=["tp", "tp-ep-sp"])
@wait_until_npu_memory_free()
def test_step5_pp_preserves_fp32_residuals(step5_checkpoint, use_sp):
    expected_ids, expected_scores = _generate(step5_checkpoint, pp_size=1, use_sp=use_sp)
    actual_ids, actual_scores = _generate(step5_checkpoint, pp_size=2, use_sp=use_sp)
    assert actual_ids == expected_ids
    assert actual_scores == pytest.approx(expected_scores, abs=1e-4)
