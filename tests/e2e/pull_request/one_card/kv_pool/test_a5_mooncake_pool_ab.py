# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 mooncake KV-pool A/B watch for GLM-5.3-Flash W8A8 on eight dies.

Uses the 9-layer ``W8A8-MXFP8`` checkpoint shipped in the A5 image, the same
one the A5 PD case loads. GLM-5.3-Flash is a hybrid mamba model whose
layer-group lcm differs from the engine block size, so the hit assertions stay
lower bounds: at least one whole block must come from the pool.

The single-node 950 pod exposes only the in-board mesh/FM ports, so the
mooncake store is pinned to ``PEER2PEER`` instead of the out-of-frame
scale-out plane. KV keeps the default dtype, which is what allows the
AscendStore mooncake backend here.
"""

import os
import threading
import time
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import run_pool_ab, run_pool_hit_sequence
from vllm_ascend.utils import vllm_version_is

MODEL = os.environ.get(
    "GLM_5_3_FLASH_MODEL_PATH",
    "/root/.cache/modelscope/hub/models/vllm-ascend/GLM-5___3-Flash-W8A8-MXFP8-9L-MTP1",
)

TENSOR_PARALLEL_SIZE = 8
POOL_PROMPT_TOKENS = 2048
# The AscendStore worker asserts that every cacheable group's block size is a
# multiple of vLLM's hash_block_size; 128 fails that check on this hybrid
# checkpoint, 512 matches the engine block size the Qwen3.6 pool cases use.
POOL_BLOCK_SIZE = 512
POOL_MAX_MODEL_LEN = POOL_PROMPT_TOKENS + 128
MIN_POOL_HIT_TOKENS = POOL_BLOCK_SIZE
CASE_NAME = "glm53_flash_tp8_mooncake"
# The workflow job allows 120 minutes. A hung pool would hold the a5-8 runner
# that long, so end the case after 20 minutes and keep the partial log.
CASE_TIMEOUT_SECONDS = 20 * 60

POOL_ENV = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTHONHASHSEED": "0",
    "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
    # The pod has no usable out-of-frame scale-out plane; select the in-board
    # full-mesh path for the mooncake store.
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.link_priority":"PEER2PEER"}',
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


def _build_pool_config() -> MooncakeKVPoolConfig:
    # The 9-layer checkpoint holds well under a gigabyte of KV per rank; the
    # 4GiB segment plus a 5GiB local buffer keeps it resident and eviction-free.
    return MooncakeKVPoolConfig(
        master_port=get_open_port(),
        metrics_port=get_open_port(),
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "global_segment_size": "4GB",
            "local_buffer_size": "5GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
        },
    )


def _start_case_timeout(seconds: int) -> None:
    def _watch() -> None:
        time.sleep(seconds)
        print(f"[kv_pool_timeout] case exceeded {seconds}s, exiting", flush=True)
        os._exit(4)

    threading.Thread(name="kv-pool-timeout", target=_watch, daemon=True).start()


@contextmanager
def _leg(use_pool: bool, case_name: str):
    """Leg A enables the mooncake pool; leg B serves the prefix locally."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            quantization="ascend",
            block_size=POOL_BLOCK_SIZE,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_seqs=8,
            max_num_batched_tokens=POOL_MAX_MODEL_LEN,
            gpu_memory_utilization=0.85,
            enforce_eager=True,
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
        )
        if vllm_version_is("0.34.0"):
            # Align the mamba state blocks with the attention blocks so the
            # pool's per-group block size stays hash-aligned.
            kwargs["mamba_cache_mode"] = "align"
        if use_pool:
            pool = stack.enter_context(SingleNodeMooncakeManager(_build_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="kvpp,prefix_caching",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="eager",
)
@patch.dict(os.environ, POOL_ENV)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm53_flash_tp8_mooncake_pool_ab_a5() -> None:
    _start_case_timeout(CASE_TIMEOUT_SECONDS)
    assert os.path.exists(MODEL), f"A5 image checkpoint missing: {MODEL}"

    def _accuracy(runner) -> None:
        sampling = SamplingParams(temperature=0.0, max_tokens=16)
        outputs = runner.generate(["Hello, my name is"], sampling)
        assert outputs and outputs[0][1] and outputs[0][1][0].strip()

    def _hit(runner) -> dict:
        return run_pool_hit_sequence(
            runner,
            block_size=POOL_BLOCK_SIZE,
            prompt_tokens=POOL_PROMPT_TOKENS,
            lcm_block_size=POOL_BLOCK_SIZE,
            min_hit_tokens=MIN_POOL_HIT_TOKENS,
            # MoE greedy output is not token-identical across cold/hit rounds;
            # the hit-token and disjoint-miss guards carry the signal instead.
            check_output=False,
            tag="glm53-a5-mooncake",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_tokens=POOL_PROMPT_TOKENS,
        perf_prompt_tokens=POOL_PROMPT_TOKENS,
        token_identity=False,
        pool_first=True,
        perf_reset_local=True,
    )
