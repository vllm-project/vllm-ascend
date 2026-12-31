# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Qwen3.8-27B W8A8 A3 KV pool case: layerwise memcache on the HBM -> DRAM -> SSD pool, no MTP."""

from __future__ import annotations

import os
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path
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
    build_pool_watch_prompts,
    expected_hit_token_count,
    expected_pool_hit_tokens,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)
from tests.SIT.cases.features.kv_pool.memcache_ssd import (
    assert_memcache_ssd_tier3,
    build_ssd_pressure_prompt,
    make_memcache_ssd_hit_probe,
)

QWEN38_MODEL = os.environ.get("QWEN38_DENSE_MODEL", "Eco-Tech/Qwen3.8-27B-w8a8")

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
# One 64K prompt is ~4GiB of full-attention KV on this hybrid model; 8 prompts
# cross the 30GB tier's watermark before R2.
QWEN_POOL_SSD_PRESSURE_PROMPTS = 8
QWEN_POOL_SSD_PRESSURE_SETTLE_SECONDS = 10.0
QWEN_POOL_SSD_EVICT_HIGH = 70
QWEN_POOL_SSD_EVICT_LOW = 60

MEMCACHE_ENV: dict[str, dict[str, Any]] = {
    "meta": {
        "ock.mmc.log_level": "error",
        "ock.mmc.evict_threshold_high": QWEN_POOL_SSD_EVICT_HIGH,
        "ock.mmc.evict_threshold_low": QWEN_POOL_SSD_EVICT_LOW,
    },
    "local": {
        "ock.mmc.log_level": "error",
        "ock.mmc.local_service.world_size": 256,
        "ock.mmc.local_service.protocol": "device_sdma",
        "ock.mmc.local_service.dram.size": "15GB",
    },
}

# Host DRAM reserved for the UBSIO write cache in front of the local-disk SSD tier.
MEMCACHE_UBSIO_MEM_GB = 10


def _build_memcache_config(underfs_root: str, metrics_url: str) -> MemcacheKVPoolConfig:
    config = {
        "meta": {
            **MEMCACHE_ENV["meta"],
            "ock.mmc.meta_service.metrics_url": metrics_url,
            # Promote SSD-only keys back to DRAM before the load returns.
            "ock.mmc.storage.prefetch.enabled": True,
            "ock.mmc.storage.pending_wait.timeout": 30000,
        },
        "local": {
            **MEMCACHE_ENV["local"],
            "ock.mmc.local_service.storage.enabled": True,
            "ubsio.mem.size_in_gb": MEMCACHE_UBSIO_MEM_GB,
            "ubsio.wcache.evict_water_level": 0,
            "ubsio.underfs.file_system_type": "local",
            "ubsio.underfs.root_path": underfs_root,
        },
    }
    return MemcacheKVPoolConfig(
        standalone_dram_size=f"{QWEN_TP_SIZE * 15}GB",
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config=config,
    )


@contextmanager
def _qwen_leg(use_pool: bool, case_name: str, underfs_root: str, metrics_url: str):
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
            disable_log_stats=False,
            enable_chunked_prefill=True,
            async_scheduling=True,
            seed=1024,
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        )
        if use_pool:
            manager = stack.enter_context(
                SingleNodeMemcacheManager(_build_memcache_config(underfs_root, metrics_url), case_name)
            )
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "1",
                    "use_layerwise": True,
                    # The layerwise scheduler must wait for the SSD->DRAM rewarm.
                    "use_scheduler_lookup": True,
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
def test_qwen38_27B_w8a8_memcache_align(tmp_path: Path) -> None:
    underfs_root = str(tmp_path / "underfs")
    os.makedirs(underfs_root, exist_ok=True)
    metrics_url = f"http://127.0.0.1:{get_open_port()}"
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(QWEN38_MODEL), trust_remote_code=True)
    accuracy_ids, prompt_ids = build_pool_watch_prompts(tokenizer, QWEN_POOL_PROMPT_TOKENS, QWEN_POOL_MAX_MODEL_LEN)
    case_tag = "nightly-qwen38-27B-w8a8-align"
    pressure_batches = [
        [build_ssd_pressure_prompt(QWEN_POOL_PROMPT_TOKENS, index, f"{case_tag}-hit")]
        for index in range(QWEN_POOL_SSD_PRESSURE_PROMPTS)
    ]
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

        planted_outputs = runner.generate_greedy([accuracy_ids], max_tokens=SECRET_ACC_MAX_TOKENS)
        planted_answer = extract_pool_answer(planted_outputs[0][1])
        assert planted_answer == POOL_SECRET, planted_answer
        print(f"[kv_pool_acc] planted answer_len={len(planted_answer)}", flush=True)

    def hit(runner: Any) -> dict[str, Any]:
        ssd_probe = make_memcache_ssd_hit_probe(
            runner,
            metrics_url,
            underfs_root,
            pressure_batches=pressure_batches,
            pressure_settle_seconds=QWEN_POOL_SSD_PRESSURE_SETTLE_SECONDS,
            reset_local_cache=True,
            reference_prompt_ids=prompt_ids,
            tag=case_tag,
        )
        summary = run_pool_hit_sequence(
            runner,
            block_size=state["block_size"],
            prompt_tokens=QWEN_POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=QWEN_REPLICAS,
            lcm_block_size=QWEN_POOL_LCM_BLOCK_SIZE,
            min_hit_tokens=expected_pool_hit_tokens(len(prompt_ids), QWEN_POOL_LCM_BLOCK_SIZE),
            max_tokens=SECRET_ACC_MAX_TOKENS,
            reset_local_cache=True,
            answer_secret=POOL_SECRET,
            storage_probe=ssd_probe,
            check_cold_miss=True,
            tag=case_tag,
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

    def verify_tier3(runner: Any) -> None:
        assert_memcache_ssd_tier3(
            runner,
            metrics_url=metrics_url,
            underfs_root=underfs_root,
            prompt_tokens=QWEN_POOL_PROMPT_TOKENS,
            readback_prompt_ids=prompt_ids,
            expected_hit_tokens=expected_pool_hit_tokens(len(prompt_ids), QWEN_POOL_LCM_BLOCK_SIZE),
            replicas=QWEN_REPLICAS,
            reset_local_cache=True,
            answer_secret=POOL_SECRET,
            max_tokens=SECRET_ACC_MAX_TOKENS,
            max_pressure_prompts=QWEN_POOL_SSD_PRESSURE_PROMPTS,
            settle_seconds=QWEN_POOL_SSD_PRESSURE_SETTLE_SECONDS,
            tag=case_tag,
        )

    try:
        run_pool_ab(
            case_name="nightly_qwen38_27B_w8a8_memcache_align",
            pool_first=True,
            build_leg=lambda use_pool, name: _qwen_leg(use_pool, name, underfs_root, metrics_url),
            accuracy=accuracy,
            hit=hit,
            prompt_ids=prompt_ids,
            token_identity=False,
            # Perf: 64K/request; both legs reuse 66 blocks (59,136 tokens, 90.2%) plus a
            # unique 6,400-token tail. Seed ends one block after the prefix to align the
            # hybrid checkpoint; both legs must report equal per-request hits before timing.
            perf_prompt_tokens=QWEN_POOL_PERF_PROMPT_TOKENS,
            perf_shared_tokens=QWEN_POOL_PERF_SHARED_TOKENS,
            perf_seed_block_tokens=QWEN_POOL_LCM_BLOCK_SIZE,
            perf_reset_local=True,
            perf_seed_concurrency=True,
            perf_assert_equal_hits=True,
            after_perf=verify_tier3,
        )
    finally:
        shutil.rmtree(underfs_root, ignore_errors=True)
