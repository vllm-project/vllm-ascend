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
"""Model Runner V2 MLA query replication on two A3 devices."""

import os
from typing import Any
from unittest.mock import patch

import pytest

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.attention.context_parallel.test_accuracy_v2 import (
    MAX_NUM_SEQS,
    InferenceCase,
)
from vllm_ascend.utils import vllm_version_is

DCP_Q_REPLICATE_MLA_MODEL = "deepseek-ai/DeepSeek-V2-Lite"


class DCPQReplicationWorker:
    """Read the actual group and attention state in each model worker."""

    model_runner: Any

    def check_dcp_q_replication(self, enabled: bool) -> int:
        from vllm.distributed import get_dcp_group

        group = get_dcp_group()
        assert group.world_size == 2
        assert group.ranks == [0, 1]
        config = self.model_runner.vllm_config
        if not vllm_version_is("0.36.0"):
            from vllm.config import ParallelGroup

            # Check the resolved layout without registering another Q_PROJ consumer.
            q_group = config.parallel_config.for_group(ParallelGroup.Q_PROJ)
            assert q_group.tensor_parallel_size == (1 if enabled else 2)

        # The MLA wrapper and its attention layer can expose the same backend.
        implementations = {}
        for layer in config.compilation_config.static_forward_context.values():
            impl = getattr(layer, "impl", None)
            if impl is not None and hasattr(impl, "dcp_q_replicate_enabled"):
                implementations[id(impl)] = impl
        assert len(implementations) == config.model_config.hf_text_config.num_hidden_layers
        assert all(impl.dcp_q_replicate_enabled is enabled for impl in implementations.values())
        return group.rank_in_group


DCP_Q_REPLICATE_MLA_CASE = InferenceCase(
    model=DCP_Q_REPLICATE_MLA_MODEL,
    prompts=[
        "The capital of France is",
        "Explain how context parallel attention works. " * 40,
        "A computer scientist studies algorithms. " * 70,
    ],
    max_tokens=16,
    runner_kwargs={
        "dtype": "bfloat16",
        "tensor_parallel_size": 2,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 2,
        "worker_extension_cls": f"{__name__}.DCPQReplicationWorker",
        "max_model_len": 2048,
        "max_num_seqs": MAX_NUM_SEQS,
        "max_num_batched_tokens": 128,
        "block_size": 128,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": True,
        "cp_kv_cache_interleave_size": 1,
        "additional_config": {"enable_mlapo": False},
        "seed": 0,
    },
)


@pytest.mark.parametrize(
    "graph_mode",
    [
        pytest.param(
            graph_mode,
            id=f"mla-{graph_mode or 'eager'}",
            marks=pytest.mark.e2e_model(DCP_Q_REPLICATE_MLA_MODEL),
        )
        for graph_mode in (None, "FULL_DECODE_ONLY")
    ],
)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="chunked_prefill,prefix_caching",
    parallel="TP,DCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="eager,full_decode_only",
)
@patch.dict(
    os.environ,
    {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dcp_q_replication(graph_mode: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare MRV2 MLA Q replication OFF/ON with TP2 and DCP2 on two NPUs."""
    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    case = DCP_Q_REPLICATE_MLA_CASE
    results = []
    for enabled in (False, True):
        with VllmRunner(
            case.model,
            **case.runner_kwargs,
            dcp_q_replicate=enabled,
            enforce_eager=graph_mode is None,
            compilation_config=(
                {"cudagraph_mode": graph_mode, "cudagraph_capture_sizes": [1, 2, 4]} if graph_mode else {}
            ),
        ) as runner:
            ranks = runner.model.collective_rpc("check_dcp_q_replication", args=(enabled,))
            assert sorted(ranks) == [0, 1]
            generations = []
            for _ in range(2):
                generated_outputs = runner.generate_greedy_logprobs(
                    list(case.prompts),
                    case.max_tokens,
                    num_logprobs=None,
                )
                outputs = []
                for prompt, (token_ids, text, _) in zip(case.prompts, generated_outputs, strict=True):
                    assert token_ids
                    outputs.append((prompt + text).strip())
                generations.append(outputs)
            results.append(generations)
    # Compare OFF/ON at matching cache states, using OFF outputs as reference goldens.
    for baseline, replicated in zip(*results, strict=True):
        assert replicated == baseline


@pytest.mark.e2e_model(DCP_Q_REPLICATE_MLA_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="lora",
    parallel="TP,DCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="eager",
)
@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_legacy_dcp_q_replication_with_lora(monkeypatch: pytest.MonkeyPatch) -> None:
    """A legacy request with LoRA must load on both ranks using regular TP."""
    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    case = DCP_Q_REPLICATE_MLA_CASE
    with VllmRunner(
        case.model, **case.runner_kwargs, enable_lora=True, dcp_q_replicate=True, enforce_eager=True
    ) as runner:
        assert runner.model.llm_engine.vllm_config.lora_config is not None
        ranks = runner.model.collective_rpc("check_dcp_q_replication", args=(False,))
        assert sorted(ranks) == [0, 1]
