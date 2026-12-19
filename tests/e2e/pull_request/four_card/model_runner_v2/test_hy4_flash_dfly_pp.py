# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Compare greedy HY4 Flash generation with and without DFly on the same PP layout."""

import os
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from vllm_ascend.device.device_config import is_950

MODEL = "tencent/Hy4-flash-FP8"


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="spec_decode",
    parallel="PP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="eager",
)
@pytest.mark.skipif(not is_950(), reason="HY4 Flash FP8 requires Ascend 950")
@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_hy4_flash_dfly_pp_matches_target_tokens():
    prompts = ["Count from 1 to 20: 1, 2, 3,", "List the days of the week in order: Monday,"]
    params = SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=True)
    outputs = []
    for spec in (None, {"method": "dfly", "num_speculative_tokens": 5}):
        with VllmRunner(
            MODEL,
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            enable_expert_parallel=True,
            distributed_executor_backend="mp",
            dtype="bfloat16",
            kv_cache_dtype="fp8",
            block_size=64,
            max_model_len=2048,
            max_num_seqs=2,
            max_num_batched_tokens=256,
            enforce_eager=True,
            disable_log_stats=False,
            engram_config={"cpu_offload": True},
            additional_config={"enable_mlapo": False, "enable_fused_mc2": 0, "enable_flashcomm1": False},
            speculative_config=spec,
        ) as runner:
            requests = runner.model.generate(prompts, params)
            outputs.append([list(request.outputs[0].token_ids) for request in requests])
            if spec is not None:
                metrics = runner.model.get_metrics()
                assert any(
                    isinstance(m, Counter) and m.name == "vllm:spec_decode_num_drafts" and m.value > 0 for m in metrics
                ), "DFly did not generate drafts"
                assert any(
                    isinstance(m, Vector)
                    and m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
                    and sum(m.values) > 0
                    for m in metrics
                ), "DFly did not accept any draft tokens"
    assert len(outputs[0]) == len(prompts)
    assert all(len(ids) == params.max_tokens for ids in outputs[0])
    assert outputs[1] == outputs[0]
