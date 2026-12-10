#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""Dense sequence parallelism (FlashComm SP) for the Qwen3.5 dense family."""

import os

from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.utils import compare_logprobs

# Qwen3.8-27B is the dense Qwen3.5-family checkpoint (model_type
# "qwen3_5_text", Qwen3_5ForConditionalGeneration architecture).
MODEL = os.environ.get("DENSE_SP_TEST_MODEL", "Qwen/Qwen3.8-27B")

PROMPTS = [
    "Hello, what's your name?",
    "The capital of the United States is",
    "The capital of France is",
    "The future of AI is",
]

# Long prompts whose prefill batch exceeds the dense-SP fusion threshold
# (_DENSE_SP_FUSED_MIN_TOKENS = 8192): each prompt alone tokenizes above
# 8192 tokens (10 tokens per sentence repetition with the Qwen tokenizer),
# so a single-prompt prefill already crosses the threshold and the fused
# matmul-collective kernels (AllGather+Matmul / Matmul+ReduceScatter)
# take the fused path instead of the unfused fallback covered by the
# short-prompt cases. Narrative text avoids an immediate EOS after the
# prefill, so the 3-token generation the logprob comparison expects
# actually completes.
FUSED_PROMPTS = [
    "The quick brown fox jumps over the lazy dog. " * 1200,
    "In a distant kingdom surrounded by mountains, there lived a young blacksmith who dreamed of forging a sword so sharp it could cut through stone and so bright it shone like the morning sun. " * 260,
]

RUNNER_KWARGS = {
    "model_name": MODEL,
    "max_model_len": 1024,
    "max_num_seqs": 4,
    "max_num_batched_tokens": 256,
    "tensor_parallel_size": 2,
    "additional_config": {
        "enable_flashcomm1": True,
    },
}


@wait_until_npu_memory_free(0.7)
def test_qwen3_8_27b_dense_sequence_parallel_tp2_eager(monkeypatch) -> None:
    monkeypatch.delenv("HCCL_OP_EXPANSION_MODE", raising=False)

    # Dense FlashComm SP must stay numerically consistent with the plain
    # eager baseline. `additional_config` is excluded from the baseline by
    # compare_logprobs, so the baseline runs without the feature.
    compare_logprobs(
        runner_kwargs={
            **RUNNER_KWARGS,
            "enforce_eager": True,
        },
        prompts=PROMPTS,
    )


@wait_until_npu_memory_free(0.7)
def test_qwen3_8_27b_dense_sequence_parallel_tp2_graph(monkeypatch) -> None:
    monkeypatch.delenv("HCCL_OP_EXPANSION_MODE", raising=False)

    # Dense SP with decode ACL graphs (capture sizes aligned to the TP size
    # by the SP config) must stay numerically consistent with the plain
    # eager baseline. `additional_config` and `compilation_config` are
    # excluded from the baseline by compare_logprobs.
    compare_logprobs(
        runner_kwargs={
            **RUNNER_KWARGS,
            "compilation_config": {
                "cudagraph_capture_sizes": [4],
                "cudagraph_mode": "FULL_DECODE_ONLY",
            },
        },
        prompts=PROMPTS,
    )


@wait_until_npu_memory_free(0.7)
def test_qwen3_8_27b_dense_sequence_parallel_tp2_fused_eager(monkeypatch) -> None:
    monkeypatch.delenv("HCCL_OP_EXPANSION_MODE", raising=False)

    # Long prefills push the total token count past the fusion threshold
    # (_DENSE_SP_FUSED_MIN_TOKENS = 8192), so the qkv / o_proj / MLP
    # projections run the fused AllGather+Matmul / Matmul+ReduceScatter
    # kernels. The fused kernels are numerically identical to the unfused
    # dense-SP layout (verified on A3: the same logprob values with the
    # threshold raised above the batch size), so the residual drift here
    # is the bf16 reduction-order difference of the sequence-parallel
    # layout itself versus the non-SP baseline, which grows with the
    # sequence length — hence the wider atol than the short-prompt cases.
    compare_logprobs(
        runner_kwargs={
            **RUNNER_KWARGS,
            "max_model_len": 16384,
            "max_num_seqs": 1,
            "max_num_batched_tokens": 16384,
            "enforce_eager": True,
        },
        prompts=FUSED_PROMPTS,
        atol=0.4,
    )
