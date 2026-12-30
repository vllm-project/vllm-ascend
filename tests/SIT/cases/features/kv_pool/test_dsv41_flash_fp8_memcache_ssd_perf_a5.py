# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSV4.1 A5 DP8 x TP1 Memcache UnderFS file-backend load test.

Sends PERF_REQUESTS requests over PERF_PREFIXES distinct prefixes at an in-flight
concurrency of PERF_PREFIXES (32 sequences on each of the 8 DP ranks). The load
overflows the 1GB-per-rank DRAM tier, so Memcache evicts to the UBS IO UnderFS
local-directory file backend; no raw block device is required. The test reports
how many hits the pool served while the storage tier was active.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import build_load_prompts, run_pool_load
from tests.SIT.cases.features.kv_pool.test_dsv41_flash_fp8_memcache_ssd_a5 import (
    _memcache_ssd_leg,
    _prepare_a5_memcache_runtime,
)

# 256 prefixes of this length store more than the whole DRAM tier holds, so the
# load evicts to the UnderFS file tier and reads part of the hits back from it.
PERF_PROMPT_TOKENS = 16 * 1024
PERF_PREFIXES = 256
PERF_REQUESTS = 1024
MAX_OUTPUT_TOKENS = 8
CASE_NAME = "a5_dsv41_flash_fp8_memcache_ssd_perf_dp8"


@pytest.mark.e2e_model("deepseek-ai/DeepSeek-V4.1-Flash-1017")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,dspark",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "PYTHONHASHSEED": "0",
        "OMP_PROC_BIND": "false",
        "OMP_NUM_THREADS": "10",
        "HCCL_BUFFSIZE": "1600",
        "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "MF_HYBM_ENABLE_4K_PAGE": "1",
        "HCCL_CONNECT_TIMEOUT": "1200",
        "HCCL_EXEC_TIMEOUT": "3600",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
        "VLLM_ENGINE_READY_TIMEOUT_S": "4800",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_fp8_memcache_ssd_perf_dp8(tmp_path: Path) -> None:
    _prepare_a5_memcache_runtime()
    underfs_root = str(tmp_path / "underfs")
    os.makedirs(underfs_root, exist_ok=True)
    prompts = build_load_prompts(PERF_PREFIXES, PERF_PROMPT_TOKENS)
    try:
        with _memcache_ssd_leg(True, CASE_NAME, underfs_root) as runner:
            result = run_pool_load(
                runner, prompts=prompts, requests=PERF_REQUESTS, max_tokens=MAX_OUTPUT_TOKENS, tag=CASE_NAME
            )
            assert result["pool_hits"] > 0, f"[{CASE_NAME}] the pool served no hit in {result['hit_waves']} hit waves"
            print(
                f"[kv_pool_perf] {CASE_NAME} summary prefixes={PERF_PREFIXES} concurrency={PERF_PREFIXES} "
                f"requests={PERF_REQUESTS} prompt_tokens={PERF_PROMPT_TOKENS} elapsed_s={result['elapsed']:.1f} "
                f"throughput={PERF_REQUESTS * PERF_PROMPT_TOKENS / result['elapsed']:.0f}tok/s "
                f"pool_hits=+{result['pool_hits']:.0f} ssd_hits=+{result['ssd_hits']:.0f}",
                flush=True,
            )
    finally:
        shutil.rmtree(underfs_root, ignore_errors=True)
