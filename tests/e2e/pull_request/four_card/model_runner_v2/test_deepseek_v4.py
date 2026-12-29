#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
import os
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.one_card.model_runner_v2.utils import calculate_acceptance_per_pos

pytestmark = pytest.mark.spec_decode(hccl_buffsize=2048)

DSPARK_MAIN_MODEL = ["UploadWeight/DeepSeek-V4-Flash-DSpark-w4a8-test"]

MODEL = "gdydems/DeepSeek-V4-Flash-w4a8-mtp"


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="mtp",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W4A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free()
def test_deepseek_v4_mtp_full_decode_only():
    """Verify DeepSeek V4 MTP acceptance with ModelRunner V2."""
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
        "What is the meaning of life?",
    ]
    max_tokens = 1024
    num_speculative_tokens = 3
    sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0, seed=0)

    with VllmRunner(
        MODEL,
        max_model_len=8192,
        max_num_seqs=16,
        max_num_batched_tokens=4096,
        dtype="auto",
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        gpu_memory_utilization=0.9,
        quantization="ascend",
        tokenizer_mode="deepseek_v4",
        block_size=128,
        enable_prefix_caching=True,
        enforce_eager=False,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        disable_log_stats=False,
        async_scheduling=True,
        speculative_config={
            "num_speculative_tokens": num_speculative_tokens,
            "method": "mtp",
        },
        attention_config={"indexer_kv_dtype": "int8"},
    ) as runner:
        runner.model.generate(prompts, sampling_params)
        metrics = runner.model.get_metrics()

        # Verify compressed hybrid sub-block prefix-cache recovery (< 16,384
        # logical C128 page at block_size=128) reusing this loaded engine.
        from vllm.v1.core.block_pool import BlockPool

        prefix_len = 1408  # 11 * 128
        tokenizer = runner.model.get_tokenizer()
        base_ids = tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 400)
        assert len(base_ids) >= prefix_len + 32
        prefix_ids = base_ids[:prefix_len]
        distinct_tokens = list(dict.fromkeys(base_ids[10:64]))
        assert len(distinct_tokens) >= 2
        tail_a = [distinct_tokens[0]] * 16
        # MTP incorporates num_speculative_tokens lookahead tokens into block
        # hashes, so share those lookahead tokens after the 1,408 boundary.
        tail_b = tail_a[:num_speculative_tokens] + [distinct_tokens[1]] * (16 - num_speculative_tokens)
        probe_sampling = SamplingParams(max_tokens=1, temperature=0.0, seed=0)
        runner.model.generate([{"prompt_token_ids": prefix_ids + tail_a}], probe_sampling)
        warm_outputs = runner.model.generate([{"prompt_token_ids": prefix_ids + tail_b}], probe_sampling)
        num_cached = getattr(warm_outputs[0], "num_cached_tokens", None)
        assert num_cached is not None, "RequestOutput.num_cached_tokens is unavailable"
        if hasattr(BlockPool, "is_block_unmaterialized"):
            assert num_cached == prefix_len, f"Expected compressed sub-block hit {prefix_len}, got {num_cached}"
        else:
            assert num_cached == 0, f"Expected 0 without unmaterialized-block tracking, got {num_cached}"

    acceptance_per_pos = calculate_acceptance_per_pos(
        metrics,
        num_speculative_tokens,
        Counter,
        Vector,
    )
    golden = [0.85, 0.65, 0.35]
    match = all((a >= b) or (b - a < 0.03) for a, b in zip(acceptance_per_pos, golden))
    assert match, f"acceptance_per_pos {acceptance_per_pos} below golden {golden}"


@pytest.mark.parametrize("model", DSPARK_MAIN_MODEL)
@pytest.mark.parametrize("max_tokens", [1024])
@pytest.mark.parametrize("enforce_eager", [False])
@pytest.mark.parametrize(
    ("compilation_config", "enable_adaptive_verification"),
    [
        pytest.param(
            {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [6, 12]},
            False,
            id="full_decode_only",
        ),
        pytest.param({}, False, id="default_full_and_piecewise"),
        pytest.param(
            {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [6, 12]},
            True,
            id="full_decode_only-adaptive",
        ),
    ],
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dspark_spec_decoding(
    model: str,
    max_tokens: int,
    enforce_eager: bool,
    enable_adaptive_verification: bool,
    compilation_config: dict,
) -> None:
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]

    num_speculative_tokens = 5
    sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)
    with VllmRunner(
        model,
        max_model_len=4096,
        max_num_seqs=len(prompts),
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enforce_eager=enforce_eager,
        disable_log_stats=False,
        async_scheduling=True,
        attention_config={"indexer_kv_dtype": "int8"},
        speculative_config={
            "method": "dspark",
            "num_speculative_tokens": num_speculative_tokens,
            **({"enable_adaptive_verification": True} if enable_adaptive_verification else {}),
        },
        compilation_config=compilation_config,
    ) as runner:
        runner.model.generate(prompts, sampling_params)
        metrics = runner.model.get_metrics()

    if enable_adaptive_verification:
        return

    acceptance_per_pos = calculate_acceptance_per_pos(
        metrics,
        num_speculative_tokens,
        Counter,
        Vector,
    )
    golden = [0.73, 0.64, 0.55, 0.49, 0.42]
    match = all((a >= b) or (b - a < 0.03) for a, b in zip(acceptance_per_pos, golden))
    assert match, f"acceptance_per_pos {acceptance_per_pos} below golden {golden}"
