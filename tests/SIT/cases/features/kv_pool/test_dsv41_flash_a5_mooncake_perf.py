# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 DeepSeek-V4.1-Flash DP8 x TP1 Mooncake pool performance watch.

Single-node A5 (8x Ascend950DT). The out-of-frame UB CLOS plane is not wired
on this pod, so HIXL is pinned to the in-board full mesh with
``comm_resource_config.link_priority=PEER2PEER``. The DP8 x TP1 / EP8 layout
keeps every collective group at 8 ranks, which avoids the HCCL 4/2-rank
``AicpuAllGatherSoleMeshConcur`` second-link hang seen on this platform.

Coverage (single-node DRAM pool; SSD offload is not enabled):
- pool A/B: leg A = mooncake pool on, local prefix cache off; leg B = pool
  off, local prefix cache on;
- accuracy: secret-number prompt, greedy answer must match;
- pool hit: R1 cold write -> R2/R3 repeat hits -> R4 disjoint miss;
- perf: shared-prefix waves, throughput A >= 0.90 x B, both legs must report
  the same per-request hit count before the comparison.
"""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    build_pool_accuracy_prompt,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = os.environ.get(
    "DEEPSEEK_V41_MODEL_PATH",
    "/home/weight/DeepSeek-V4.1-Flash-1017",
)

DATA_PARALLEL_SIZE = 8
TENSOR_PARALLEL_SIZE = 1
NUM_SPECULATIVE_TOKENS = 5
POOL_BLOCK_SIZE = 128
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
# Two lcm blocks plus a 2/9 tail -> 32,768 / 36,408 = 90% shared prefix.
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_PERF_SHARED_TOKENS = 2 * POOL_LCM_BLOCK_SIZE
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
POOL_BATCHED_TOKENS = 4096
CASE_NAME = "a5_dsv41_dp8_mooncake_perf"
STORE_ERROR_MARKERS = (
    "Failed to get ",
    "Failed to load blocks.",
    "KV load failed for hybrid request",
    "Transfer failed for key:",
)

POOL_ENV = {
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTHONHASHSEED": "0",
    # Single-node A5 pod: no usable out-of-frame CLOS plane.
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.link_priority":"PEER2PEER"}',
    "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
    "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
    "HCCL_BUFFSIZE": "1600",
    "HCCL_CONNECT_TIMEOUT": "1200",
    "HCCL_EXEC_TIMEOUT": "2040",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
}

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "mooncake",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
    },
}


def _build_mooncake_config() -> MooncakeKVPoolConfig:
    return MooncakeKVPoolConfig(
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            "global_segment_size": "2GB",
            "local_buffer_size": "1GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
        },
        master_port=get_open_port(),
        metrics_port=get_open_port(),
    )


@contextmanager
def _leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            data_parallel_size=DATA_PARALLEL_SIZE,
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            enable_expert_parallel=True,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            max_num_seqs=64,
            tokenizer_mode="deepseek_v41",
            block_size=128,
            gpu_memory_utilization=0.90,
            quantization="deepseek_v4_fp8",
            engram_config={"cpu_offload": True, "dp_shared_memory": True},
            additional_config={
                "multistream_overlap_shared_expert": True,
                "combine_quant_mode": 4,
            },
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            dp_start_timeout=4800.0,
            dp_request_timeout=3000.0,
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            },
        )
        if use_pool:
            manager = stack.enter_context(SingleNodeMooncakeManager(_build_mooncake_config(), case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        runner = stack.enter_context(DPVllmRunner(MODEL, **kwargs))
        yield runner
        if use_pool:
            # Lookup counters alone do not prove that the subsequent load succeeded.
            # Older image runners write directly to pytest's captured output.
            # Check that output separately when no per-rank files are exposed.
            for path in getattr(runner, "_dp_log_files", ()):
                text = path.read_text(errors="replace")
                for marker in STORE_ERROR_MARKERS:
                    assert marker not in text, f"Store transfer error in {path}: {marker}"


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,dspark,chunked_prefill",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@patch.dict(os.environ, POOL_ENV)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_a5_mooncake_perf() -> None:
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN, secret="7391")

    def accuracy(runner: Any) -> list[float]:
        outputs = runner.generate_greedy([prompt_ids], max_tokens=32)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == "7391", answer
        print(f"[kv_pool_acc] secret answer={answer}", flush=True)
        return [1.0]

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=POOL_BLOCK_SIZE,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=DATA_PARALLEL_SIZE,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            # DSpark's speculative verify can shift tokens; keep the semantic
            # secret-answer guard and the exact hit-token / R4 checks.
            check_output=False,
            answer_secret="7391",
            tag="a5-dsv41-dp8-mooncake-perf",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prompt_ids,
        token_identity=False,
        pool_first=True,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        perf_shared_tokens=POOL_PERF_SHARED_TOKENS,
        # The seed ends one engine page after the shared prefix so the last
        # reusable block sits exactly at the shared boundary.
        perf_seed_block_tokens=POOL_BLOCK_SIZE,
        perf_assert_equal_hits=True,
        throughput_ratio=0.90,
    )

