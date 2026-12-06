# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 N11: DeepSeek-V4.1-Flash DP8 x TP1 mooncake offload watch.

N10 owns the throughput gate; N11 owns the offload/read-back path. On a pod
without the out-of-frame UB CLOS plane, HIXL is pinned to the in-board full
mesh (``link_priority=PEER2PEER``), and DP8 x TP1 / EP8 keeps every collective
group at 8 ranks so the HCCL 4/2-rank Concur second-link hang is not entered.

Offload is opt-in: with ``KV_POOL_SSD_ENABLE=0`` (default) the case runs the
DRAM-only mooncake A/B, hit sequence and content checks. With
``KV_POOL_SSD_ENABLE=1`` the mooncake master is started with
``--enable_offload=true`` and the store config arms the SSD offload tier; set
``A5_OFFLOAD_PRESSURE_PROMPTS`` to force a working set larger than the DRAM
tier and assert that the original prefix is still answered after the pressure
rounds (SSD -> DRAM read-back).
"""

from __future__ import annotations

import os
import shutil
import tempfile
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
    "DEEPSEEK_V4_1_FLASH_MODEL_PATH",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
)

SSD_ENABLED = os.environ.get("KV_POOL_SSD_ENABLE", "0").lower() in ("1", "true", "yes", "on")
SSD_PRESSURE_PROMPTS = int(os.environ.get("A5_OFFLOAD_PRESSURE_PROMPTS", "0"))

DATA_PARALLEL_SIZE = 8
TENSOR_PARALLEL_SIZE = 1
NUM_SPECULATIVE_TOKENS = 5
POOL_BLOCK_SIZE = 128
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_PERF_SHARED_TOKENS = 2 * POOL_LCM_BLOCK_SIZE
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
POOL_BATCHED_TOKENS = 4096
CASE_NAME = "a5_dsv41_dp8_mooncake_offload"

POOL_ENV = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTHONHASHSEED": "0",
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


def _build_mooncake_config(ssd_root: str | None) -> MooncakeKVPoolConfig:
    config: dict[str, Any] = {
        "metadata_server": "P2PHANDSHAKE",
        "protocol": "ascend",
        "device_name": "",
        "global_segment_size": os.environ.get("A5_OFFLOAD_DRAM_TIER", "2GB"),
        "local_buffer_size": "1GB",
        "preferred_segment": False,
        "prefer_alloc_in_same_node": True,
    }
    master_extra_args: tuple[str, ...] = ()
    if ssd_root:
        # The master must advertise offload availability or every worker's
        # disk-segment mount fails with UNABLE_OFFLOAD.
        config.update(
            {
                "enable_ssd_offload": True,
                "ssd_offload_path": ssd_root,
                "enable_ssd_prefetch": True,
                "ssd_prefetch_cooldown_sec": int(os.environ.get("A5_OFFLOAD_PREFETCH_COOLDOWN_SEC", "5")),
                "ssd_prefetch_dedup_ttl_sec": 30,
            }
        )
        master_extra_args = ("--enable_offload=true",)
    return MooncakeKVPoolConfig(
        config=config,
        master_port=get_open_port(),
        metrics_port=get_open_port(),
        master_extra_args=master_extra_args,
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
            dp_start_timeout=float(os.environ.get("A5_POOL_DP_START_TIMEOUT", "1800")),
            dp_request_timeout=float(os.environ.get("A5_POOL_DP_REQUEST_TIMEOUT", "900")),
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            },
        )
        if use_pool:
            ssd_root: str | None = None
            if SSD_ENABLED:
                ssd_root = os.environ.get("KV_POOL_SSD_ROOT") or tempfile.mkdtemp(prefix=f"{case_name}_ssd_")
                os.makedirs(ssd_root, exist_ok=True)
                stack.callback(shutil.rmtree, ssd_root, ignore_errors=True)
            manager = stack.enter_context(SingleNodeMooncakeManager(_build_mooncake_config(ssd_root), case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(DPVllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,dspark,ssd_offload",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@patch.dict(os.environ, POOL_ENV)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_a5_mooncake_offload() -> None:
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN, secret="7391")

    def accuracy(runner: Any) -> list[float]:
        outputs = runner.generate_greedy([prompt_ids], max_tokens=32)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == "7391", answer
        print(f"[kv_pool_acc] secret answer={answer} ssd={SSD_ENABLED}", flush=True)
        return [1.0]

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=POOL_BLOCK_SIZE,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=DATA_PARALLEL_SIZE,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            check_output=False,
            answer_secret="7391",
            tag="nightly-a5-n11",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]

        if SSD_ENABLED and SSD_PRESSURE_PROMPTS > 0:
            # Force the working set past the DRAM tier, then read the original
            # prefix again. With the SSD tier armed this exercises
            # SSD -> DRAM read-back rather than a fresh prefill.
            for index in range(SSD_PRESSURE_PROMPTS):
                pressure = build_pool_accuracy_prompt(
                    tokenizer,
                    POOL_PROMPT_TOKENS,
                    POOL_MAX_MODEL_LEN,
                    secret=str(1000 + index),
                )
                runner.generate_greedy([pressure], max_tokens=32)
            readback = runner.generate_greedy([prompt_ids], max_tokens=32)
            answer = extract_pool_answer(readback[0][1])
            assert answer == "7391", f"offload read-back answer={answer}"
            print(
                f"[kv_pool_offload] pressure={SSD_PRESSURE_PROMPTS} read-back answer={answer}",
                flush=True,
            )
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
        # N10 owns the throughput gate; N11 keeps perf sampling for context
        # but does not fail on the ratio.
        gate=False,
    )
