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
"""MLA context parallelism with speculative decoding, Q replication, KV pool and PD."""

import json
import os
from contextlib import ExitStack
from unittest.mock import patch

import pytest

from tests.e2e.common.cp_test_utils import (
    CPTopologyProbe,
    check_cp_accuracy,
    check_cp_prefix_cache,
    check_cp_scheduling_and_cache,
    check_cp_spec_decode,
    check_cp_topology,
    cp_workload_runner_kwargs,
    start_cp_memcache_pool,
)
from tests.e2e.common.mooncake_pd import check_mooncake_pd_transfer, start_mooncake_pd
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

MTP_MODEL = "wemaster/deepseek_mtp_main_random_bf16"
# Repeat the 9-token prompt to create four requests within max_num_seqs=4 while
# retaining a golden that is already covered by the reference run.
MTP_PROMPTS = [
    "The capital of France is",
    "Hello, my name is Tom, I am",
    "The president of United States is",
    "Hello, my name is Tom, I am",
]
# The random MTP model provides an output-consistency baseline, not semantic accuracy.
MTP_GOLDENS = [
    "The capital of France is Salmonella团团 elsewhereッγκ",
    "Hello, my name is Tom, I amEiSlowukt Analysis sprouts",
    "The president of United States is Salmonella团团 elsewhereッγκ",
    "Hello, my name is Tom, I amEiSlowukt Analysis sprouts",
]

MLA_MODEL = "deepseek-ai/DeepSeek-V2-Lite"
MLA_BLOCK_SIZE = 128
DCP_ONLY_SIZE = 2
MLA_PROMPTS = [
    "The capital of France is",
    "Explain how context parallel attention works. " * 40,
    "A computer scientist studies algorithms. " * 70,
]
# Greedy BF16 reference on A3 with TP2, CP and Q replication disabled.
MLA_GOLDENS = [
    MLA_PROMPTS[0] + " Paris.\nThe currency of France is the Euro.\nThe languages spoken in",
    MLA_PROMPTS[1] + "\n\n## 1. Introduction\n\nThe ability to understand and use language",
    MLA_PROMPTS[2] + "\n\n## 1.1.1.1.1.1.",
]
# Keep the 281-token shape with a prompt stable under single-request decoding.
MLA_TRANSFER_PROMPTS = (MLA_PROMPTS[0], "We study efficient attention for long sequences. " * 35, MLA_PROMPTS[2])
MLA_PD_ARGS = (
    "--trust-remote-code",
    "--dtype",
    "bfloat16",
    "--block-size",
    str(MLA_BLOCK_SIZE),
    "--max-model-len",
    "2048",
    "--max-num-batched-tokens",
    "512",
    "--max-num-seqs",
    "4",
    "--seed",
    "0",
    "--enable-prefix-caching",
    "--enable-chunked-prefill",
    "--additional-config",
    json.dumps({"enable_mlapo": False}),
    "--compilation-config",
    json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}),
)


class MLACPProbe(CPTopologyProbe):
    """Inspect MLA-specific Q replication state on each worker."""

    _dcp_impl_attr = "dcp_q_replicate_enabled"

    def check_q_replicate(self, *, enabled: bool) -> None:
        impls = self.get_attention_impls(required_attr=self._dcp_impl_attr)
        num_layers = self.model_runner.vllm_config.model_config.hf_text_config.num_hidden_layers
        assert len(impls) == num_layers
        assert all(impl.dcp_q_replicate_enabled is enabled for impl in impls)


# The static coverage report reads literal arguments on function decorators.
@pytest.mark.e2e_model("wemaster/deepseek_mtp_main_random_bf16")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="mtp,chunked_prefill",
    parallel="TP,PCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HCCL_BUFFSIZE": "1024"})
@wait_until_npu_memory_free(target_free_percentage=0.8)
@pytest.mark.parametrize("balance_policy", ["round_robin", "load_balance"])
def test_mtp_mla_spec_decode_with_pcp(balance_policy: str) -> None:
    """Verify MRV2 MTP MLA PCP output consistency against its reference golden."""
    with VllmRunner(
        MTP_MODEL,
        tensor_parallel_size=2,
        prefill_context_parallel_size=2,
        max_model_len=1024,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        disable_log_stats=False,
        distributed_executor_backend="mp",
        enable_chunked_prefill=True,
        seed=0,
        additional_config={"pcp_decode_balance_policy": balance_policy},
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8]},
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    ) as runner:
        check_cp_spec_decode(
            runner,
            prompts=MTP_PROMPTS,
            max_tokens=32,
            output_prefix_tokens=5,
            expected=(MTP_GOLDENS,),
            num_speculative_tokens=3,
        )


@pytest.mark.e2e_model("deepseek-ai/DeepSeek-V2-Lite")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="chunked_prefill,prefix_caching",
    parallel="TP,DCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_mla_dcp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare graph-mode MLA DCP with Q replication off and on, including prefix reuse."""
    for env_var in ("VLLM_DCP_Q_REPLICATE", "VLLM_BATCH_INVARIANT"):
        monkeypatch.delenv(env_var, raising=False)
    # Check OFF against the golden, then use its verified batch as the reference for ON.
    reference = tuple(MLA_GOLDENS)
    for enabled in (False, True):
        with VllmRunner(
            MLA_MODEL,
            dtype="bfloat16",
            tensor_parallel_size=2,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=DCP_ONLY_SIZE,
            dcp_q_replicate=enabled,
            worker_extension_cls=f"{__name__}.MLACPProbe",
            max_model_len=2048,
            max_num_seqs=4,
            max_num_batched_tokens=128,
            block_size=MLA_BLOCK_SIZE,
            disable_log_stats=False,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            cp_kv_cache_interleave_size=1,
            additional_config={"enable_mlapo": False},
            seed=0,
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
        ) as runner:
            runner.model.collective_rpc("check_q_replicate", kwargs={"enabled": enabled})
            check_cp_topology(runner, tp_size=2, pcp_size=1, dcp_size=DCP_ONLY_SIZE, interleave=1)
            reference = check_cp_prefix_cache(
                runner,
                prompts=MLA_PROMPTS,
                max_tokens=16,
                expected=(reference,),
                virtual_block_size=MLA_BLOCK_SIZE * DCP_ONLY_SIZE,
            )


@pytest.mark.e2e_model("deepseek-ai/DeepSeek-V2-Lite")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="chunked_prefill,prefix_caching,mixed_lengths",
    parallel="TP,PCP,DCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_and_piecewise,full_decode_only",
)
@pytest.mark.parametrize(
    "dcp,graph_mode,use_pool",
    [
        pytest.param(2, "FULL_AND_PIECEWISE", True, id="pcp2-dcp2-pool"),
        pytest.param(4, "FULL_DECODE_ONLY", False, id="pcp2-dcp4"),
    ],
)
@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HCCL_BUFFSIZE": "1024"})
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_mla_pcp_dcp(monkeypatch: pytest.MonkeyPatch, dcp: int, graph_mode: str, use_pool: bool) -> None:
    """M3 keeps TP-local heads, M4 gathers distinct heads across TP."""
    for env_var in ("VLLM_DCP_Q_REPLICATE", "VLLM_BATCH_INVARIANT"):
        monkeypatch.delenv(env_var, raising=False)
    with ExitStack() as stack:
        transfer = start_cp_memcache_pool(stack, "mla_pcp2_dcp2") if use_pool else None
        runner = stack.enter_context(
            VllmRunner(
                MLA_MODEL,
                dtype="bfloat16",
                tensor_parallel_size=2,
                prefill_context_parallel_size=2,
                decode_context_parallel_size=dcp,
                dcp_q_replicate=False,
                worker_extension_cls=f"{__name__}.MLACPProbe",
                max_model_len=4096,
                max_num_seqs=4,
                max_num_batched_tokens=512,
                block_size=MLA_BLOCK_SIZE,
                cp_kv_cache_interleave_size=MLA_BLOCK_SIZE,
                enable_chunked_prefill=True,
                enable_prefix_caching=True,
                kv_transfer_config=transfer,
                additional_config={"enable_mlapo": False},
                seed=0,
                **cp_workload_runner_kwargs(graph_mode),
            )
        )
        runner.model.collective_rpc("check_q_replicate", kwargs={"enabled": False})
        check_cp_topology(runner, tp_size=2, pcp_size=2, dcp_size=dcp, interleave=MLA_BLOCK_SIZE)
        check_cp_accuracy(runner, prompts=MLA_PROMPTS, max_tokens=16, expected=(MLA_GOLDENS,))
        check_cp_scheduling_and_cache(
            runner,
            virtual_block_size=MLA_BLOCK_SIZE * dcp,
            use_pool=use_pool,
            piecewise=graph_mode == "FULL_AND_PIECEWISE",
        )


@pytest.mark.e2e_model("deepseek-ai/DeepSeek-V2-Lite")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="chunked_prefill,prefix_caching",
    parallel="TP,PCP,DCP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_mla_pcp_dcp_pd(monkeypatch: pytest.MonkeyPatch) -> None:
    """M5 transfers replicated KV from a PCP2 producer to a DCP2 consumer."""
    for env_var in ("VLLM_DCP_Q_REPLICATE", "VLLM_BATCH_INVARIANT"):
        monkeypatch.delenv(env_var, raising=False)
    with start_mooncake_pd(
        model=MLA_MODEL,
        prefill={"tp_size": 1, "pcp_size": 2, "dcp_size": 1},
        decode={"tp_size": 2, "pcp_size": 1, "dcp_size": DCP_ONLY_SIZE},
        model_args=MLA_PD_ARGS,
        interleave=MLA_BLOCK_SIZE,
    ) as cluster:
        check_mooncake_pd_transfer(
            cluster,
            golden_prompts=MLA_PROMPTS,
            expected=MLA_GOLDENS,
            transfer_prompts=MLA_TRANSFER_PROMPTS,
            max_tokens=16,
        )
