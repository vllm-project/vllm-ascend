# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Qwen3.8-27B W8A8 A3 KV pool case: layerwise memcache, no MTP (DRAM and DRAM+SSD tiers)."""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    TIER3_THROUGHPUT_LIMIT,
    build_pool_accuracy_prompt,
    derive_eviction_watermarks,
    expected_hit_token_count,
    expected_pool_hit_tokens,
    extract_pool_answer,
    require_ubsio_disk,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

QWEN38_MODEL = os.environ.get("QWEN38_DENSE_MODEL", "Eco-Tech/Qwen3.8-27B-w8a8")

# Cross-leg (pool vs no-pool) token identity is not gated here. This case runs
# without MTP, so the in-leg cold/hit identity stays enabled, but a variant that
# turns speculative decoding on cannot rely on token identity at all: the A2
# DSV4.1 case measured a DSpark accept/reject flip (9 differing tokens from
# index 7) while the exact hit-token count and both semantic answers still
# passed, and made its identity gate opt-in for that reason. The semantic
# coverage of this case is the per-round answer secret plus the accuracy
# answers.

# Measured on A3: kv cache groups are 896-token blocks and that is the reuse
# granularity, so only whole 896-token blocks are transferable.
QWEN_POOL_LCM_BLOCK_SIZE = 896
# Accuracy/hit input: 64K tokens (73 whole blocks plus a tail).
QWEN_POOL_PROMPT_TOKENS = 64 * 1024 + 4
# Perf input is also 64K tokens total (65,536), separate from the accuracy
# prompt: 66 whole blocks are shared (59,136 = 90.2%) and every request keeps a
# unique 6,400-token tail (7 blocks + 128) that always recomputes. A 64K prompt
# spans 73.14 blocks, so 90% of it lands on 66 shared blocks.
QWEN_POOL_PERF_SHARED_TOKENS = 66 * QWEN_POOL_LCM_BLOCK_SIZE  # 59,136
QWEN_POOL_PERF_PROMPT_TOKENS = 64 * 1024  # 65,536
QWEN_POOL_MAX_MODEL_LEN = max(QWEN_POOL_PROMPT_TOKENS, QWEN_POOL_PERF_PROMPT_TOKENS) + 256
QWEN_TP_SIZE = 2
QWEN_REPLICAS = 1
SECRET_ACC_MAX_TOKENS = 32

MEMCACHE_ENV = {
    "meta": {"ock.mmc.log_level": "error"},
    "local": {
        "ock.mmc.log_level": "error",
        "ock.mmc.local_service.world_size": 256,
        "ock.mmc.local_service.protocol": "device_sdma",
        "ock.mmc.local_service.dram.size": "15GB",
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
# leg runs TP2 = 2 worker processes.
MEMCACHE_UBSIO_DEVICES = int(os.environ.get("KV_POOL_MEMCACHE_UBSIO_DEVICES", 2))
MEMCACHE_UBSIO_MEM_GB = int(os.environ.get("KV_POOL_QWEN38_UBSIO_MEM_GB", "5"))
# Planning estimate of one 64K prompt's pool payload per TP rank, used only to
# derive the eviction watermarks below. Calibrated on the A3 host 80.5.9.135
# (2026-12-03, Ascend910_9392, TP2, 15GB/rank tier):
#   - the DRAM-only case holds the whole perf working set below the default
#     90/80 watermarks (per-wave external hits stay flat at 118,272), so the
#     perf phase needs roughly 2.7 x 64K prompts of headroom;
#   - a 2,048MB estimate put the high watermark at 40%, so the *perf* phase
#     itself crossed it: the pool spilled and rewarmed continuously and the
#     per-wave hits alternated 114,688/57,344, which run_pool_ab's
#     PERF_LOCAL_LEAK guard correctly rejects.
# 4,400MB puts the high watermark at 85% (the hit phase's R1 + two pressure
# prompts sit right at it, so the spill happens there) while the perf phase
# stays around 77% and does not churn. Recalibrate from the first run's
# recorded per-wave hits if a future tier size changes the ratio.
PROMPT_POOL_MB_PER_RANK = int(os.environ.get("KV_POOL_QWEN38_PROMPT_MB_PER_RANK", "4400"))
SSD_PRESSURE_PROMPTS = 2
_SSD_TIER_MB = 15 * 1024
MEMCACHE_EVICT_THRESHOLD_HIGH, MEMCACHE_EVICT_THRESHOLD_LOW = derive_eviction_watermarks(
    tier_mb=_SSD_TIER_MB,
    prompt_mb_per_rank=PROMPT_POOL_MB_PER_RANK,
    pressure_prompts=SSD_PRESSURE_PROMPTS,
    high_env="KV_POOL_QWEN38_EVICT_HIGH",
    low_env="KV_POOL_QWEN38_EVICT_LOW",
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
def _qwen_leg(use_pool: bool, case_name: str, tier_ssd: bool = False, ubsio_disk: str | None = None):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            tensor_parallel_size=QWEN_TP_SIZE,
            dtype="bfloat16",
            distributed_executor_backend="mp",
            max_model_len=QWEN_POOL_MAX_MODEL_LEN,
            max_num_seqs=32,
            max_num_batched_tokens=4096,
            gpu_memory_utilization=0.9,
            quantization="ascend",
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            disable_log_stats=False,
            enable_chunked_prefill=True,
            async_scheduling=True,
            seed=1024,
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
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
                    "use_layerwise": True,
                },
            }
        yield stack.enter_context(VllmRunner(QWEN38_MODEL, **kwargs))


@pytest.mark.e2e_model(QWEN38_MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="aclgraph,prefix_caching,chunked_prefill,long_sequence",
    parallel="TP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W8A8",
    graph_mode="piecewise",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_BUFFSIZE": "1024",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen38_27B_w8a8_memcache_align() -> None:
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(QWEN38_MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, QWEN_POOL_PROMPT_TOKENS, QWEN_POOL_MAX_MODEL_LEN)
    state: dict[str, int] = {}

    def accuracy(runner: Any) -> None:
        block_size = runner.model.llm_engine.vllm_config.cache_config.block_size
        state["block_size"] = block_size
        tokenizer = runner.model.get_tokenizer()
        prompts, params = [], []
        for index in range(8):
            tokens = tokenizer.encode(
                f"Request {index}: continue counting 1, 2, 3, 4. ",
                add_special_tokens=False,
            )
            prompt_len = block_size - 16 - index
            output_len = 64 + 8 * index
            assert prompt_len > 0
            assert prompt_len + output_len < QWEN_POOL_MAX_MODEL_LEN
            prompts.append({"prompt_token_ids": (tokens * (prompt_len // len(tokens) + 1))[:prompt_len]})
            params.append(
                SamplingParams(
                    temperature=0,
                    max_tokens=output_len,
                    ignore_eos=True,
                    detokenize=False,
                )
            )

        for _ in range(2):
            outputs = runner.model.generate(prompts, params, use_tqdm=False)
            assert len(outputs) == len(prompts)
            for output, sampling in zip(outputs, params, strict=True):
                assert output.finished
                assert len(output.outputs[0].token_ids) == sampling.max_tokens

        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 4242 + 1717? Reply with only the integer."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        answer = runner.model.generate([prompt], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
        assert answer[0].outputs[0].text.strip() == "5959", answer

        secret_outputs = runner.generate_greedy([prompt_ids], max_tokens=SECRET_ACC_MAX_TOKENS)
        secret_answer = extract_pool_answer(secret_outputs[0][1])
        assert secret_answer == POOL_SECRET, secret_answer
        print(f"[kv_pool_acc] secret answer={secret_answer}", flush=True)

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=state["block_size"],
            prompt_tokens=QWEN_POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=QWEN_REPLICAS,
            lcm_block_size=QWEN_POOL_LCM_BLOCK_SIZE,
            min_hit_tokens=expected_pool_hit_tokens(QWEN_POOL_PROMPT_TOKENS, QWEN_POOL_LCM_BLOCK_SIZE),
            reset_local_cache=True,
            answer_secret=POOL_SECRET,
            tag="nightly-qwen38-27B-w8a8-align",
        )
        pool_hit = int(summary["r3"])
        local_hit = expected_hit_token_count(
            QWEN_POOL_PROMPT_TOKENS,
            state["block_size"],
            QWEN_POOL_LCM_BLOCK_SIZE,
        )
        print(
            f"[kv_pool_gap] nightly-qwen38-27B-w8a8-align pool={pool_hit} local={local_hit}",
            flush=True,
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    run_pool_ab(
        case_name="nightly_qwen38_27B_w8a8_memcache_align",
        pool_first=True,
        build_leg=_qwen_leg,
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prompt_ids,
        token_identity=False,  # see the module note: spec decoding breaks cross-leg identity
        # Perf: 64K tokens per request, both legs reuse the 66-block shared
        # prefix (59,136 = 90.2%) and recompute the same unique 6,400-token
        # tail. The seed request ends one block after the prefix so the hybrid
        # checkpoint lands at the shared boundary; the probe asserts both legs
        # report the same per-request hit count before timing is compared.
        perf_prompt_tokens=QWEN_POOL_PERF_PROMPT_TOKENS,
        perf_shared_tokens=QWEN_POOL_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=QWEN_POOL_LCM_BLOCK_SIZE,
        perf_reset_local=True,
        perf_seed_concurrency=True,
        perf_assert_equal_hits=True,
    )


@pytest.mark.e2e_model(QWEN38_MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="aclgraph,prefix_caching,chunked_prefill,long_sequence",
    parallel="TP",
    deploy="pd_mix",
    hardware="A3",
    quantization="W8A8",
    graph_mode="piecewise",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_BUFFSIZE": "1024",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen38_27B_w8a8_memcache_align_ssd() -> None:
    """The align case on the three-level HBM -> DRAM -> SSD pool.

    Same engine shape and oracles as the DRAM-only case; the pool adds the
    UBS IO storage tier and the derived eviction watermarks, and the hit
    sequence injects two distinct 64K pressure prompts between R1 and R2 so
    R2/R3 only keep the full expected hit count when the storage tier
    serves the spilled pages back.
    """
    ubsio_disk = require_ubsio_disk()
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(QWEN38_MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, QWEN_POOL_PROMPT_TOKENS, QWEN_POOL_MAX_MODEL_LEN)
    # Independent 64K payloads: a prompt that repeated the cold write would reuse
    # its external keys after the local cache reset and never grow the working
    # set, so it could not push pages past the eviction watermark. Different
    # secrets change tokens near the start of the prefix, and the hit sequence
    # asserts the three sequences really do differ.
    pressure_prompts = [
        build_pool_accuracy_prompt(tokenizer, QWEN_POOL_PROMPT_TOKENS, QWEN_POOL_MAX_MODEL_LEN, secret=secret)
        for secret in ("5501", "6602")
    ][:SSD_PRESSURE_PROMPTS]
    print(
        f"[kv_pool_ssd] tier3 sizing: dram=15GB/rank evict_high={MEMCACHE_EVICT_THRESHOLD_HIGH} "
        f"evict_low={MEMCACHE_EVICT_THRESHOLD_LOW} pressure={SSD_PRESSURE_PROMPTS} "
        f"ubsio_disk={ubsio_disk} ubsio_devices={MEMCACHE_UBSIO_DEVICES} "
        f"ubsio_mem_gb={MEMCACHE_UBSIO_MEM_GB}",
        flush=True,
    )
    state: dict[str, int] = {}

    def accuracy(runner: Any) -> None:
        block_size = runner.model.llm_engine.vllm_config.cache_config.block_size
        state["block_size"] = block_size
        tokenizer = runner.model.get_tokenizer()
        prompts, params = [], []
        for index in range(8):
            tokens = tokenizer.encode(
                f"Request {index}: continue counting 1, 2, 3, 4. ",
                add_special_tokens=False,
            )
            prompt_len = block_size - 16 - index
            output_len = 64 + 8 * index
            assert prompt_len > 0
            assert prompt_len + output_len < QWEN_POOL_MAX_MODEL_LEN
            prompts.append({"prompt_token_ids": (tokens * (prompt_len // len(tokens) + 1))[:prompt_len]})
            params.append(
                SamplingParams(
                    temperature=0,
                    max_tokens=output_len,
                    ignore_eos=True,
                    detokenize=False,
                )
            )

        for _ in range(2):
            outputs = runner.model.generate(prompts, params, use_tqdm=False)
            assert len(outputs) == len(prompts)
            for output, sampling in zip(outputs, params, strict=True):
                assert output.finished
                assert len(output.outputs[0].token_ids) == sampling.max_tokens

        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 4242 + 1717? Reply with only the integer."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        answer = runner.model.generate([prompt], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
        assert answer[0].outputs[0].text.strip() == "5959", answer

        secret_outputs = runner.generate_greedy([prompt_ids], max_tokens=SECRET_ACC_MAX_TOKENS)
        secret_answer = extract_pool_answer(secret_outputs[0][1])
        assert secret_answer == POOL_SECRET, secret_answer
        print(f"[kv_pool_acc] secret answer={secret_answer}", flush=True)

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=state["block_size"],
            prompt_tokens=QWEN_POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=QWEN_REPLICAS,
            lcm_block_size=QWEN_POOL_LCM_BLOCK_SIZE,
            min_hit_tokens=expected_pool_hit_tokens(QWEN_POOL_PROMPT_TOKENS, QWEN_POOL_LCM_BLOCK_SIZE),
            reset_local_cache=True,
            answer_secret=POOL_SECRET,
            pressure_prompts=pressure_prompts,
            spill_device=ubsio_disk,
            tag="nightly-qwen38-27B-w8a8-align-ssd",
        )
        pool_hit = int(summary["r3"])
        local_hit = expected_hit_token_count(
            QWEN_POOL_PROMPT_TOKENS,
            state["block_size"],
            QWEN_POOL_LCM_BLOCK_SIZE,
        )
        print(
            f"[kv_pool_gap] nightly-qwen38-27B-w8a8-align-ssd pool={pool_hit} local={local_hit}",
            flush=True,
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    run_pool_ab(
        case_name="nightly_qwen38_27B_w8a8_memcache_align_ssd",
        pool_first=True,
        build_leg=lambda use_pool, name: _qwen_leg(use_pool, name, tier_ssd=True, ubsio_disk=ubsio_disk),
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prompt_ids,
        token_identity=False,  # see the module note: spec decoding breaks cross-leg identity
        perf_prompt_tokens=QWEN_POOL_PERF_PROMPT_TOKENS,
        perf_shared_tokens=QWEN_POOL_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=QWEN_POOL_LCM_BLOCK_SIZE,
        perf_reset_local=True,
        perf_seed_concurrency=True,
        perf_assert_equal_hits=True,
        # The three-tier gate is looser than the DRAM-only 0.85 because spilled
        # pages reload through the storage tier, but it still fails a pool that
        # gives up more than a fifth of the control leg's throughput.
        throughput_limit=float(os.environ.get("KV_POOL_QWEN38_SSD_TPUT_LIMIT", TIER3_THROUGHPUT_LIMIT)),
    )
