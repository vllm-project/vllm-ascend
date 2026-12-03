#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
"""
Prefix-cache hit-structure coverage for hybrid models on Ascend.

The resolved hybrid block size feeds directly into the prefix-cache hit
structure, so silent block-size changes move customer-visible TTFT.
Precedent: PR #14340 moved the resolved value for Qwen3.5/Qwen3.8-27B from
1536 to 896 without any test noticing; a prefix-1546 workload's hit rate
dropped from 99.4% to 58.0%, cancelling the PR's own optimization gains.

These tests pin the resolved block size and the resulting hit structure.
If they fail after a KV-cache PR, update the golden values AND document the
prefix-cache hit-rate impact in your PR description.

Run `pytest -sv tests/e2e/pull_request/two_card/model_runner_v2/test_mamba_prefix_cache_hit.py`.
"""

import os

import pytest
from vllm import SamplingParams

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

QWEN35_HYBRID_MODEL = os.environ.get("QWEN35_HYBRID_MODEL", "Qwen/Qwen3.5-27B")

# Golden (Qwen3.5/Qwen3.8-27B hybrid geometry, TP=2, post-#14340):
#   attn page/token = 2 kv-heads x (256+256) x 2B   =   2,048 B
#   mamba page      = conv 30,720 + ssm 1,572,864   = 1,603,584 B
#   block size      = 128 x cdiv(1603584/(128x2048)) = 128 x 7 = 896
EXPECTED_BLOCK_SIZE = 896


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="prefix_caching",
    parallel="TP",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="eager",
)
@wait_until_npu_memory_free(0.8)
def test_qwen35_27b_hybrid_resolved_block_size():
    """Pin the end-to-end resolved hybrid block size."""
    with VllmRunner(
        QWEN35_HYBRID_MODEL,
        tensor_parallel_size=2,
        max_model_len=4096,
        enable_prefix_caching=True,
        enforce_eager=True,
        gpu_memory_utilization=0.9,
        distributed_executor_backend="mp",
    ) as vllm_model:
        resolved = vllm_model.model.llm_engine.vllm_config.cache_config.block_size
        assert resolved == EXPECTED_BLOCK_SIZE


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="prefix_caching",
    parallel="TP",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="eager",
)
@wait_until_npu_memory_free(0.8)
def test_qwen35_27b_prefix_cache_hit_structure():
    """A shared prefix whose length falls inside the second block must hit
    exactly one full block (cached_tokens == block size).

    The prefix is built from token ids (truncated to 1500 tokens) so the
    expectation does not depend on tokenizer variance: with a resolved block
    size of 896, 896 <= 1500 < 1792 means exactly one complete block hit.
    """
    hit_tokens = 1500  # in [896, 1792): exactly one complete-block hit
    with VllmRunner(
        QWEN35_HYBRID_MODEL,
        tensor_parallel_size=2,
        max_model_len=4096,
        enable_prefix_caching=True,
        enforce_eager=True,
        gpu_memory_utilization=0.9,
        distributed_executor_backend="mp",
    ) as vllm_model:
        llm = vllm_model.model
        tokenizer = llm.get_tokenizer()
        base_ids = tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 300)
        prefix_ids = base_ids[:hit_tokens]
        sampling = SamplingParams(max_tokens=1, temperature=0.0)

        # Cold request: fills the prefix cache.
        llm.generate([{"prompt_token_ids": prefix_ids + [13]}], sampling)
        # Warm request: same prefix, different tail.
        outputs = llm.generate(
            [{"prompt_token_ids": prefix_ids + [42]}],
            sampling,
        )
        assert outputs, "no request outputs returned"
        num_cached = getattr(outputs[0], "num_cached_tokens", None)
        assert num_cached is not None, "RequestOutput.num_cached_tokens is unavailable"
        assert num_cached == EXPECTED_BLOCK_SIZE
