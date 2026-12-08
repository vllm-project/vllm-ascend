# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 memcache KV-pool A/B watch for Qwen3.6-27B W8A8C8 on two dies.

The A5 nightly suite already serves ``Eco-Tech/Qwen3.6-27B-w8a8c8-mxfp8`` on
the a5-8 runner, so this watch reuses that checkpoint and claims the smallest
full-mesh-capable die pair (TP2). C8 MXFP8 KV cache is only transferable
through the memcache-backed ``AscendStoreConnector``; the single-node 950 pod
uses the in-board full mesh selected by ``TEST_MF_TRANSPORT_FULL_MESH=1``.
"""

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
    build_pool_accuracy_prompt,
    ensure_memcache_transfer,
    run_pool_ab,
    run_pool_hit_sequence,
)
from vllm_ascend.utils import vllm_version_is

MODEL = os.environ.get("QWEN36_POOL_MODEL", "Eco-Tech/Qwen3.6-27B-w8a8c8-mxfp8")

POOL_PROMPT_TOKENS = 16388
# Qwen3.6-27B has 16 x (3 Gated DeltaNet + 1 gated attention) layers; its
# hybrid KV groups share an 896-token lcm. The C8 KV cache requires the
# engine block size to stay at the documented 512-token multiple.
POOL_LCM_BLOCK_SIZE = 896
POOL_BLOCK_SIZE = 512
POOL_PERF_PROMPT_TOKENS = 10 * POOL_LCM_BLOCK_SIZE
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
# Pilot floor: the exact C8 hit-token count is calibrated after the first run.
MIN_POOL_HIT_TOKENS = 8 * POOL_BLOCK_SIZE
CASE_NAME = "qwen36_27b_w8a8c8_tp2_memcache"
# Probe the whole on-board full mesh: the pool's data plane is board-wide even
# when the engine claims two dies, and a missing data plane hangs LocalService
# startup instead of failing.
MEMCACHE_PROBE_RANKS = 8

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
    },
}


def _build_pool_config() -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                # A5 targets the UB path; device_sdma is A3-only.
                "ock.mmc.local_service.protocol": "device_urma",
                "ock.mmc.local_service.dram.size": "4GB",
            },
        },
    )


@contextmanager
def _leg(use_pool: bool, case_name: str):
    """Leg A enables the memcache pool; leg B keeps everything else identical."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            tensor_parallel_size=2,
            quantization="ascend",
            kv_cache_dtype="mxfp8",
            block_size=POOL_BLOCK_SIZE,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=32,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            async_scheduling=True,
            seed=1024,
            disable_log_stats=False,
            **({"mamba_cache_mode": "align"} if vllm_version_is("0.34.0") else {}),
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        )
        if use_pool:
            pool = stack.enter_context(SingleNodeMemcacheManager(_build_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="kvpp,chunked_prefill,prefix_caching",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONHASHSEED": "0",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        # The single-node 950 pod exposes only the in-board mesh; HYBM must
        # select that full-mesh path instead of the out-of-frame scale-out plane.
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen36_27b_w8a8c8_tp2_memcache_pool_ab_a5() -> None:
    # This case only exists for the memcache backend, so a host that cannot pin
    # memory (memlock cap) skips it instead of failing the curated A5 suite.
    if not ensure_memcache_transfer("device_urma", MEMCACHE_PROBE_RANKS, optional=True):
        pytest.skip("memcache data plane unavailable on this pod; qwen3.6 A/B needs it")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        sampling = SamplingParams(temperature=0.0, max_tokens=16)
        outputs = runner.generate(["Hello, my name is"], sampling)
        assert outputs and outputs[0][1] and outputs[0][1][0].strip()

    def _hit(runner) -> dict:
        return run_pool_hit_sequence(
            runner,
            block_size=POOL_BLOCK_SIZE,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            min_hit_tokens=MIN_POOL_HIT_TOKENS,
            reset_local_cache=True,
            check_output=False,
            answer_secret=POOL_SECRET,
            tag="qwen36-a5",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_tokens=POOL_PROMPT_TOKENS,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
        token_identity=False,
        # Single-card pool throughput sits well below an 8-die gate; use the
        # same lower floor as the A2 single-card driver.
        throughput_limit=0.30,
        pool_first=True,
        perf_reset_local=True,
        perf_seed_concurrency=True,
    )
