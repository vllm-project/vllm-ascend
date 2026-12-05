# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSV4.1-Flash A3 KV pool case: single-node DP4 x TP4 memcache colocation (DRAM and DRAM+SSD tiers)."""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    TIER3_THROUGHPUT_LIMIT,
    build_pool_accuracy_prompt,
    derive_eviction_watermarks,
    expected_pool_hit_tokens,
    extract_pool_answer,
    require_ubsio_disk,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

DSV41_MODEL = os.environ.get("DEEPSEEK_V41_MODEL_PATH", "Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8")

COLOCATION_LCM_BLOCK_SIZE = 128
COLOCATION_SEED_BLOCK_TOKENS = 128

# Accuracy/hit input: 64K tokens plus a 4-token tail, DP4 x TP4 colocation.
COLOCATION_PROMPT_TOKENS = 64 * 1024 + 4
# Perf input: 64K tokens per request at a 90% prefix hit. 461 of 512 pages are
# shared (59,008 = 90.04%) and every request recomputes its own 51-page tail.
COLOCATION_PERF_PROMPT_TOKENS = 64 * 1024
COLOCATION_PERF_SHARED_TOKENS = 461 * 128  # 59,008
COLOCATION_MAX_NUM_BATCHED_TOKENS = 16384
COLOCATION_MAX_MODEL_LEN = max(COLOCATION_PROMPT_TOKENS, COLOCATION_PERF_PROMPT_TOKENS) + 128
COLOCATION_REPLICAS = 4
SECRET_ACC_MAX_TOKENS = 32

MEMCACHE_ENV = {
    "meta": {"ock.mmc.log_level": "error"},
    "local": {
        "ock.mmc.log_level": "error",
        "ock.mmc.local_service.world_size": 256,
        "ock.mmc.local_service.protocol": "device_sdma",
        "ock.mmc.local_service.dram.size": "6GB",
    },
}

# --- Tier-3 (DRAM + SSD) supplement -------------------------------------
# Mirrors the GLM-5.3-Flash tier-3 scenarios (PR #23741): the DRAM tier keeps
# the merged case's sizing, the UBS IO storage tier catches the pages the
# derived eviction watermarks spill, and two distinct 64K pressure prompts
# between the cold write (R1) and the hit rounds (R2/R3) push the oldest
# pages - the shared prefix - down to the storage tier. R2/R3 keep the full
# expected hit count only when the storage tier serves the spilled pages
# back, so a broken tier fails the hit gate instead of passing silently.
# One standalone UBS IO device per DRAM-enabled LocalService (guide :811): the
# colocation leg runs DP4 x TP4 = 16 worker processes.
MEMCACHE_UBSIO_DEVICES = int(os.environ.get("KV_POOL_MEMCACHE_UBSIO_DEVICES", 16))
MEMCACHE_UBSIO_MEM_GB = int(os.environ.get("KV_POOL_DSV41_UBSIO_MEM_GB", "5"))
# Planning estimate of one 64K prompt's pool payload per TP rank, used only to
# derive the eviction watermarks below (high just under the working-set
# utilization so the crossing happens during the last pressure prompt). The
# estimate is env-overridable; recalibrate it when a tier-3 run stops
# spilling (no loop-device writes during the pressure rounds).
PROMPT_POOL_MB_PER_RANK = int(os.environ.get("KV_POOL_DSV41_PROMPT_MB_PER_RANK", "1536"))
SSD_PRESSURE_PROMPTS = 2
_SSD_TIER_MB = 6 * 1024
MEMCACHE_EVICT_THRESHOLD_HIGH, MEMCACHE_EVICT_THRESHOLD_LOW = derive_eviction_watermarks(
    tier_mb=_SSD_TIER_MB,
    prompt_mb_per_rank=PROMPT_POOL_MB_PER_RANK,
    pressure_prompts=SSD_PRESSURE_PROMPTS,
    high_env="KV_POOL_DSV41_EVICT_HIGH",
    low_env="KV_POOL_DSV41_EVICT_LOW",
)


def _build_memcache_config(tier_ssd: bool = False, ubsio_disk: str | None = None) -> MemcacheKVPoolConfig:
    config: dict[str, Any] = {
        "meta": {"ock.mmc.log_level": "error"},
        "local": dict(MEMCACHE_ENV["local"]),
    }
    if tier_ssd:
        if ubsio_disk is None:
            raise ValueError("the tier-3 memcache config needs the UBS IO block device from require_ubsio_disk()")
        # Tier-3 watermarks live in the meta-service config (guide :774-775);
        # the derivation keeps the crossing inside the last pressure prompt.
        config["meta"]["ock.mmc.evict_threshold_high"] = MEMCACHE_EVICT_THRESHOLD_HIGH
        config["meta"]["ock.mmc.evict_threshold_low"] = MEMCACHE_EVICT_THRESHOLD_LOW
        local = config["local"]
        local["ock.mmc.local_service.storage.enabled"] = True
        local["ubsio.disk.path"] = ubsio_disk
        local["ubsio.mem.size_in_gb"] = MEMCACHE_UBSIO_MEM_GB
        local["ubsio.standalone.device_count"] = MEMCACHE_UBSIO_DEVICES
        # The storage tier keeps its own metadata on the raw device (mode,
        # version, slot count/index). Inheriting a layout left by another case
        # is exactly the mismatch the backend refuses at startup, so every
        # tier-3 case starts from a freshly initialised disk instead of relying
        # on whatever ran before it on the same runner.
        local["ubsio.standalone.force_new_disk"] = True
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config=config,
    )


@contextmanager
def _colocation_leg(use_pool: bool, case_name: str, tier_ssd: bool = False, ubsio_disk: str | None = None):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            data_parallel_size=4,
            tensor_parallel_size=4,
            enforce_eager=False,
            max_model_len=COLOCATION_MAX_MODEL_LEN,
            max_num_seqs=16,
            max_num_batched_tokens=COLOCATION_MAX_NUM_BATCHED_TOKENS,
            gpu_memory_utilization=0.92,
            enable_expert_parallel=True,
            quantization="ascend",
            tokenizer_mode="deepseek_v41",
            block_size=128,
            attention_config={"indexer_kv_dtype": "int8"},
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            swa_bounded_replay=False,
            engram_config={"cpu_offload": True, "dp_shared_memory": True},
        )
        if use_pool:
            manager = stack.enter_context(
                SingleNodeMemcacheManager(_build_memcache_config(tier_ssd, ubsio_disk), case_name)
            )
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "1",
                    "use_layerwise": False,
                },
            }
        yield stack.enter_context(
            DPVllmRunner(
                DSV41_MODEL,
                dp_start_timeout=float(os.environ.get("KV_POOL_DP_START_TIMEOUT", "1800")),
                **kwargs,
            )
        )


@pytest.mark.e2e_model(DSV41_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,long_sequence",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W4A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "HCCL_BUFFSIZE": "1024",
        "TASK_QUEUE_ENABLE": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_memcache_colocation() -> None:
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(DSV41_MODEL), trust_remote_code=True)
    prefix = build_pool_accuracy_prompt(tokenizer, COLOCATION_PROMPT_TOKENS, COLOCATION_MAX_MODEL_LEN, secret="7391")

    def accuracy(runner: Any) -> list[float]:
        outputs = runner.generate_greedy([prefix], max_tokens=SECRET_ACC_MAX_TOKENS)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == "7391", answer
        print(f"[kv_pool_acc] secret answer={answer}", flush=True)
        return [1.0]

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=len(prefix),
            prompt_ids=prefix,
            replicas=COLOCATION_REPLICAS,
            lcm_block_size=COLOCATION_LCM_BLOCK_SIZE,
            # Pool-side reusable tokens: whole pages minus the trailing page the
            # engine never exposes.
            min_hit_tokens=expected_pool_hit_tokens(len(prefix), COLOCATION_LCM_BLOCK_SIZE),
            answer_secret="7391",
            tag="nightly-dsv41-flash-colocation",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    run_pool_ab(
        case_name="nightly_dsv41_flash_memcache_colocation",
        pool_first=True,
        build_leg=_colocation_leg,
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prefix,
        token_identity=True,
        acceptance_ratio=None,
        # Perf: 64K tokens per request, both legs reuse the same 59,008-token
        # prefix (90.04%) and recompute the same unique tail. The seed ends one
        # page after the prefix so the pool's last reusable page sits at the
        # shared boundary.
        perf_prompt_tokens=COLOCATION_PERF_PROMPT_TOKENS,
        perf_shared_tokens=COLOCATION_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=COLOCATION_SEED_BLOCK_TOKENS,
        perf_assert_equal_hits=True,
    )


@pytest.mark.e2e_model(DSV41_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,long_sequence",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W4A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "HCCL_BUFFSIZE": "1024",
        "TASK_QUEUE_ENABLE": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_memcache_colocation_ssd() -> None:
    """The colocation case on the three-level HBM -> DRAM -> SSD pool.

    Same engine shape and oracles as the DRAM-only case; the pool adds the
    UBS IO storage tier and the derived eviction watermarks, and the hit
    sequence injects two distinct 64K pressure prompts between R1 and R2 so
    R2/R3 only keep the full expected hit count when the storage tier
    serves the spilled pages back.
    """
    ubsio_disk = require_ubsio_disk()
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(DSV41_MODEL), trust_remote_code=True)
    prefix = build_pool_accuracy_prompt(tokenizer, COLOCATION_PROMPT_TOKENS, COLOCATION_MAX_MODEL_LEN, secret="7391")
    # Distinct 64K prompts from the same builder with different secrets; the
    # answers are never checked - the prompts only push the oldest pages
    # past the eviction watermark.
    pressure_prompts = [
        build_pool_accuracy_prompt(tokenizer, COLOCATION_PROMPT_TOKENS, COLOCATION_MAX_MODEL_LEN, secret=secret)
        for secret in ("5501", "6602")
    ][:SSD_PRESSURE_PROMPTS]
    print(
        f"[kv_pool_ssd] tier3 sizing: dram=6GB/rank evict_high={MEMCACHE_EVICT_THRESHOLD_HIGH} "
        f"evict_low={MEMCACHE_EVICT_THRESHOLD_LOW} pressure={SSD_PRESSURE_PROMPTS} "
        f"ubsio_disk={ubsio_disk} ubsio_devices={MEMCACHE_UBSIO_DEVICES} "
        f"ubsio_mem_gb={MEMCACHE_UBSIO_MEM_GB}",
        flush=True,
    )

    def accuracy(runner: Any) -> list[float]:
        outputs = runner.generate_greedy([prefix], max_tokens=SECRET_ACC_MAX_TOKENS)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == "7391", answer
        print(f"[kv_pool_acc] secret answer={answer}", flush=True)
        return [1.0]

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=len(prefix),
            prompt_ids=prefix,
            replicas=COLOCATION_REPLICAS,
            lcm_block_size=COLOCATION_LCM_BLOCK_SIZE,
            # Pool-side reusable tokens: whole pages minus the trailing page the
            # engine never exposes, served from the DRAM and SSD tiers alike.
            min_hit_tokens=expected_pool_hit_tokens(len(prefix), COLOCATION_LCM_BLOCK_SIZE),
            answer_secret="7391",
            pressure_prompts=pressure_prompts,
            spill_device=ubsio_disk,
            tag="nightly-dsv41-flash-colocation-ssd",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    run_pool_ab(
        case_name="nightly_dsv41_flash_memcache_colocation_ssd",
        pool_first=True,
        build_leg=lambda use_pool, name: _colocation_leg(use_pool, name, tier_ssd=True, ubsio_disk=ubsio_disk),
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prefix,
        token_identity=True,
        acceptance_ratio=None,
        perf_prompt_tokens=COLOCATION_PERF_PROMPT_TOKENS,
        perf_shared_tokens=COLOCATION_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=COLOCATION_SEED_BLOCK_TOKENS,
        perf_assert_equal_hits=True,
        # The three-tier gate is looser than the DRAM-only 0.85 because spilled
        # pages reload through the storage tier, but it still fails a pool that
        # gives up more than a fifth of the control leg's throughput.
        throughput_limit=float(os.environ.get("KV_POOL_DSV41_SSD_TPUT_LIMIT", TIER3_THROUGHPUT_LIMIT)),
    )
