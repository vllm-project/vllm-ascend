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
#
"""Model Runner V2 context-parallel accuracy and feature guards.

Run `pytest tests/e2e/pull_request/four_card/context_parallel/test_accuracy_v2.py`.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.inputs import TokensPrompt

from tests.e2e.common.cp_test_utils import check_cp_accuracy, check_cp_spec_decode
from tests.e2e.conftest import DPVllmRunner, VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.utils import run_pd_disaggregation

MAX_NUM_SEQS = 4
FULL_DECODE_GRAPH = {
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "cudagraph_capture_sizes": [MAX_NUM_SEQS],
}
PCP_FULL_DECODE_GRAPH = {
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "cudagraph_capture_sizes": [1, 2, 4, 8],
}

DSV3_2_MODEL = os.getenv(
    "DSV3_2_MODEL_PATH",
    "vllm-ascend/DeepSeek-V3.2-W8A8-Pruning",
)
ACCURACY_PROMPTS = [
    "The capital of France is",
    "Hello, my name is Tom, I am",
    "The president of United States is",
]
# With PCP=2 and three decode requests, round-robin assigns the long request
# and one short request to the same rank (peak ~3L). Load balancing assigns
# the long request alone and both short requests to the other rank (peak 2L),
# which beats round-robin and passes the default 10% flatten guard.
PCP_DECODE_BALANCE_BASE_PROMPT = "Context parallel attention distributes decode work across ranks. "
PCP_DECODE_BALANCE_PROMPTS = [
    PCP_DECODE_BALANCE_BASE_PROMPT * 16,
    PCP_DECODE_BALANCE_BASE_PROMPT * 8 + "First variant.",
    PCP_DECODE_BALANCE_BASE_PROMPT * 8 + "Second variant.",
]
DSV3_2_SFA_DCP_GOLDENS = (
    [
        "The capital of France isoint054 Rund compasses",
        "Hello, my name is Tom, I am" + "ERIC slicpacelike挂",
        "The president of United States isoint054 Rund959arki",
    ],
    [
        "The capital of France isoint054 Rund959arki",
        "Hello, my name is Tom, I am" + "ERIC slicpacelike挂",
        "The president of United States isoint054 Rund959arki",
    ],
    [
        "The capital of France isorrionicALLY casmith",
        "Hello, my name is Tom, I am" + "ERIC slicpacelike挂",
        "The president of United States is平行于我 charm与技术oi",
    ],
    [
        "The capital of France isorrionic Tudefeault",
        "Hello, my name is Tom, I am" + "ERIC slicpacelike挂",
        "The president of United States is平行于我 charm与技术oi",
    ],
)
MTP_PCP_MODEL = "wemaster/deepseek_mtp_main_random_bf16"
EAGLE3_PCP_TARGET_MODEL = "Qwen/Qwen3-8B"
EAGLE3_PCP_DRAFT_MODEL = "RedHatAI/Qwen3-8B-speculator.eagle3"

# The random MTP model provides an output-consistency baseline, not semantic accuracy.
# Repeat the 9-token prompt to create four requests within max_num_seqs=4 while
# retaining a golden that is already covered by the reference run.
MTP_PCP_PROMPTS = [*ACCURACY_PROMPTS, ACCURACY_PROMPTS[1]]
MTP_PCP_GOLDENS = [
    "The capital of France is Salmonella团团 elsewhereッγκ",
    "Hello, my name is Tom, I amEiSlowukt Analysis sprouts",
    "The president of United States is Salmonella团团 elsewhereッγκ",
    "Hello, my name is Tom, I amEiSlowukt Analysis sprouts",
]
# Five generated tokens from the reference runs; match each three-prompt set as a whole.
EAGLE3_PCP_GOLDENS = (
    [
        "The capital of France is Paris. The capital of",
        "Hello, my name is Tom, I am 25 years old",
        "The president of United States is the head of state and",
    ],
    [
        "The capital of France is Paris. The capital of",
        "Hello, my name is Tom, I am 23 years old",
        "The president of United States is the head of state and",
    ],
)
# Five reference PCP1 runs with the shared prompts and the same generation configuration.
EAGLE3_PCP_MIN_ACCEPTANCE_RATES = [0.54, 0.29, 0.15]
ACCEPTANCE_RATE_TOLERANCE = 0.03


@dataclass(frozen=True)
class AccuracyCase:
    name: str
    model: str
    prompts: Sequence[str]
    expected_outputs: Sequence[Sequence[str]]
    max_tokens: int
    runner_kwargs: dict[str, Any]
    minimum_acceptance_rates: Sequence[float] | None = None
    # None checks the full output; a prefix leaves the generation/acceptance workload unchanged.
    output_prefix_tokens: int | None = None


@dataclass(frozen=True)
class InferenceCase:
    model: str
    prompts: Sequence[str]
    max_tokens: int
    runner_kwargs: dict[str, Any]


def _run_accuracy_case(case: AccuracyCase) -> None:
    runner_cls = DPVllmRunner if case.runner_kwargs.get("data_parallel_size", 1) > 1 else VllmRunner
    with runner_cls(case.model, **case.runner_kwargs) as runner:
        if case.minimum_acceptance_rates is None:
            check_cp_accuracy(
                runner,
                prompts=case.prompts,
                max_tokens=case.max_tokens,
                expected=case.expected_outputs,
                output_prefix_tokens=case.output_prefix_tokens,
            )
        else:
            check_cp_spec_decode(
                runner,
                prompts=case.prompts,
                max_tokens=case.max_tokens,
                expected=case.expected_outputs,
                num_speculative_tokens=case.runner_kwargs["speculative_config"]["num_speculative_tokens"],
                output_prefix_tokens=case.output_prefix_tokens,
                min_acceptance_rates=case.minimum_acceptance_rates,
                acceptance_tolerance=ACCEPTANCE_RATE_TOLERANCE,
            )


def _run_inference_case(case: InferenceCase) -> None:
    """Verify that the configured service starts and returns generated tokens."""
    runner_cls = DPVllmRunner if case.runner_kwargs.get("data_parallel_size", 1) > 1 else VllmRunner
    with runner_cls(case.model, **case.runner_kwargs) as runner:
        outputs = runner.generate_greedy(list(case.prompts), case.max_tokens)

    assert len(outputs) == len(case.prompts)
    for token_ids, output_text in outputs:
        assert token_ids, "Each request should return at least one generated token"
        assert isinstance(output_text, str) and output_text, "Each request should return non-empty text"


DSV3_2_SFA_PCP_CASE = InferenceCase(
    model=DSV3_2_MODEL,
    prompts=ACCURACY_PROMPTS,
    max_tokens=5,
    runner_kwargs={
        "max_model_len": 1024,
        "max_num_seqs": MAX_NUM_SEQS,
        "max_num_batched_tokens": 1024,
        "tensor_parallel_size": 2,
        "prefill_context_parallel_size": 2,
        "enable_expert_parallel": True,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": True,
        "gpu_memory_utilization": 0.8,
        "cp_kv_cache_interleave_size": 128,
        "block_size": 128,
        "quantization": "ascend",
        "compilation_config": FULL_DECODE_GRAPH,
    },
)

DSV3_2_SFA_PCP_DCP_CASE = AccuracyCase(
    name="dsv3_2_sfa_pcp_dcp_mtp5_replicated_indexer_mrv2_tp2_pcp2_dcp4",
    model=DSV3_2_MODEL,
    prompts=ACCURACY_PROMPTS,
    expected_outputs=DSV3_2_SFA_DCP_GOLDENS,
    max_tokens=5,
    runner_kwargs={
        "max_model_len": 1024,
        "max_num_seqs": MAX_NUM_SEQS,
        "max_num_batched_tokens": 1024,
        "tensor_parallel_size": 2,
        "prefill_context_parallel_size": 2,
        "decode_context_parallel_size": 4,
        "enable_expert_parallel": True,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": True,
        "gpu_memory_utilization": 0.8,
        "cp_kv_cache_interleave_size": 128,
        "block_size": 128,
        "quantization": "ascend",
        # MTP5 verifies six target tokens per request; capture 1-4 requests.
        "compilation_config": {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [6, 12, 18, 24],
        },
        "additional_config": {
            "enable_sparse_li_c8": False,
        },
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 5},
    },
)

DSV3_2_SFA_PCP_DP_CASE = InferenceCase(
    model=DSV3_2_MODEL,
    prompts=ACCURACY_PROMPTS,
    max_tokens=5,
    runner_kwargs={
        **DSV3_2_SFA_PCP_CASE.runner_kwargs,
        "tensor_parallel_size": 1,
        "data_parallel_size": 2,
        "distributed_executor_backend": "mp",
    },
)


@pytest.mark.e2e_model(DSV3_2_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="sfa_pcp",
    parallel="TP,EP,PCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_BUFFSIZE": "768",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv3_2_sfa_pcp_model_runner_v2_graph() -> None:
    """Verify load-balanced decode preserves round-robin output on skewed contexts."""
    outputs_by_policy: dict[str, list[list[int]]] = {}
    for balance_policy in ("round_robin", "load_balance"):
        kwargs = dict(DSV3_2_SFA_PCP_CASE.runner_kwargs)
        kwargs["additional_config"] = {
            **kwargs.get("additional_config", {}),
            "pcp_decode_balance_policy": balance_policy,
        }
        with VllmRunner(DSV3_2_MODEL, **kwargs) as runner:
            if balance_policy == "round_robin":
                tokenizer = runner.model.get_tokenizer()
                prompt_lens = [len(tokenizer.encode(prompt)) for prompt in PCP_DECODE_BALANCE_PROMPTS]
                longest = max(prompt_lens)
                other_total = sum(prompt_lens) - longest
                # For three decodes on PCP=2, the load-balanced peak is
                # max(longest, other_total). With tau=0.10, the flatten guard
                # accepts it when 9/11 <= longest / other_total <= 11/9.
                assert 11 * longest >= 9 * other_total and 9 * longest <= 11 * other_total, (
                    f"Skewed PCP decode prompts do not enable load balancing: token lengths {prompt_lens}"
                )
            outputs = runner.generate_greedy_logprobs(
                PCP_DECODE_BALANCE_PROMPTS,
                DSV3_2_SFA_PCP_CASE.max_tokens,
                num_logprobs=None,
            )
        assert len(outputs) == len(PCP_DECODE_BALANCE_PROMPTS)
        token_outputs = []
        for token_ids, output_text, _ in outputs:
            assert len(token_ids) >= 2, "Each request should decode at least two generated tokens"
            assert output_text, "Each request should return non-empty text"
            token_outputs.append(token_ids)
        outputs_by_policy[balance_policy] = token_outputs
    assert outputs_by_policy["load_balance"] == outputs_by_policy["round_robin"]


@pytest.mark.e2e_model(DSV3_2_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="sfa_pcp,chunked_prefill,prefix_caching",
    parallel="DP,EP,PCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_BUFFSIZE": "768",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv3_2_sfa_pcp_dp_model_runner_v2_graph() -> None:
    """Guard MRV2 SFA PCP graph execution with two DP replicas."""
    _run_inference_case(DSV3_2_SFA_PCP_DP_CASE)


@pytest.mark.e2e_model(DSV3_2_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="sfa_pcp,mtp,prefix_caching",
    parallel="TP,EP,PCP,DCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_BATCH_INVARIANT": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_BUFFSIZE": "768",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv3_2_sfa_pcp_dcp_model_runner_v2_graph_accuracy() -> None:
    """Guard MRV2 SFA PCP+DCP+MTP full-decode-only graph accuracy."""
    case = DSV3_2_SFA_PCP_DCP_CASE
    with VllmRunner(case.model, **case.runner_kwargs) as runner:
        # Nine uncached tokens on PCP2 split into head/tail lengths (3, 1) and (3, 2).
        # Both Indexer ranks therefore plan for six tokens.
        token_ids = [19923, 14, 1026, 2329, 344, 9807, 14, 342, 1030]
        assert runner.model.get_tokenizer().encode(case.prompts[1]) == token_ids
        outputs = runner.model.generate(
            [case.prompts[0], TokensPrompt(prompt_token_ids=token_ids), case.prompts[2]],
            SamplingParams(temperature=0.0, max_tokens=case.max_tokens),
        )
        assert outputs[1].prompt_token_ids == token_ids
        assert outputs[1].num_cached_tokens == 0

        # One DCP block leaves a one-token tail plus five MTP slots, or a two-token prefill.
        prefix_len = case.runner_kwargs["block_size"] * case.runner_kwargs["decode_context_parallel_size"]
        params = SamplingParams(temperature=0.0, max_tokens=case.max_tokens, ignore_eos=True)
        for tail_len in (1, 2):
            # Use distinct prefixes and replay each full prompt for MTP's lookahead hash.
            prompt_ids = [1000 * tail_len + i for i in range(prefix_len + tail_len)]
            prompt = TokensPrompt(prompt_token_ids=prompt_ids)
            cold = runner.model.generate([prompt], params, use_tqdm=False)[0]
            warm = runner.model.generate([prompt], params, use_tqdm=False)[0]
            assert cold.num_cached_tokens == 0
            assert warm.prompt_token_ids == prompt_ids
            assert warm.num_cached_tokens == prefix_len
            assert warm.finished and len(warm.outputs[0].token_ids) == case.max_tokens
            assert warm.outputs[0].token_ids == cold.outputs[0].token_ids

    texts = [(prompt + output.outputs[0].text).strip() for prompt, output in zip(case.prompts, outputs, strict=True)]
    assert texts in DSV3_2_SFA_DCP_GOLDENS


MTP_PCP_CASE = AccuracyCase(
    name="mtp_mla_pcp",
    model=MTP_PCP_MODEL,
    prompts=MTP_PCP_PROMPTS,
    expected_outputs=MTP_PCP_GOLDENS,
    # The random MTP head accepts no drafts; a zero golden cannot guard acceptance regressions.
    max_tokens=32,
    output_prefix_tokens=5,
    runner_kwargs={
        "tensor_parallel_size": 2,
        "prefill_context_parallel_size": 2,
        "max_model_len": 1024,
        "max_num_batched_tokens": 64,
        "max_num_seqs": MAX_NUM_SEQS,
        "disable_log_stats": False,
        "distributed_executor_backend": "mp",
        "enable_chunked_prefill": True,
        "seed": 0,
        "compilation_config": PCP_FULL_DECODE_GRAPH,
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
    },
)


EAGLE3_PCP_CASE = AccuracyCase(
    name="eagle3_gqa_pcp",
    model=EAGLE3_PCP_TARGET_MODEL,
    prompts=ACCURACY_PROMPTS,
    expected_outputs=EAGLE3_PCP_GOLDENS,
    minimum_acceptance_rates=EAGLE3_PCP_MIN_ACCEPTANCE_RATES,
    max_tokens=32,
    output_prefix_tokens=5,
    runner_kwargs={
        "tensor_parallel_size": 2,
        "prefill_context_parallel_size": 2,
        "decode_context_parallel_size": 1,
        "max_model_len": 2048,
        "max_num_seqs": 256,
        "distributed_executor_backend": "mp",
        "gpu_memory_utilization": 0.7,
        "disable_log_stats": False,
        "async_scheduling": True,
        "seed": 0,
        "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [12]},
        "speculative_config": {
            "method": "eagle3",
            "model": EAGLE3_PCP_DRAFT_MODEL,
            "num_speculative_tokens": 3,
            "draft_tensor_parallel_size": 2,
        },
    },
)


@pytest.mark.e2e_model(MTP_PCP_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="mtp,chunked_prefill",
    parallel="TP,PCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_BUFFSIZE": "1024",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
@pytest.mark.parametrize("balance_policy", ["round_robin", "load_balance"])
def test_mtp_mla_spec_decode_with_pcp(balance_policy: str) -> None:
    """Verify MRV2 MTP MLA PCP output consistency against its reference golden."""
    kwargs = dict(MTP_PCP_CASE.runner_kwargs)
    kwargs["additional_config"] = {
        **kwargs.get("additional_config", {}),
        "pcp_decode_balance_policy": balance_policy,
    }
    _run_accuracy_case(replace(MTP_PCP_CASE, runner_kwargs=kwargs))


@pytest.mark.e2e_model(EAGLE3_PCP_TARGET_MODEL, EAGLE3_PCP_DRAFT_MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="eagle3,chunked_prefill",
    parallel="TP,PCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_BUFFSIZE": "1024",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_eagle3_gqa_spec_decode_with_pcp() -> None:
    """Verify MRV2 Eagle3 PCP-only output accuracy and acceptance in one generation."""
    _run_accuracy_case(EAGLE3_PCP_CASE)


@pytest.mark.e2e_model(EAGLE3_PCP_TARGET_MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="aclgraph",
    parallel="PCP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_gqa_pcp_pd_model_runner_v2_graph() -> None:
    """Verify PCP2 KV transfer and greedy accuracy with an async TP1 GQA decoder."""
    output = run_pd_disaggregation(
        model=EAGLE3_PCP_TARGET_MODEL,
        model_args=[
            "--dtype",
            "bfloat16",
            "--seed",
            "0",
            "--chat-template",
            "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        ],
        prefill_tp_size=1,
        prefill_pcp_size=2,
        decode_tp_size=1,
        async_scheduling=True,
    )
    assert output == " Alex, and I am"
