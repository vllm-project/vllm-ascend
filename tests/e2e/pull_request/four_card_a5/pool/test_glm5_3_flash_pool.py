# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pool watch for GLM-5.3-Flash TP8 x DP1 on eight A5 dies.

Verified on 8x Ascend950DT (2026-12-04):

- plain TP8 inference;
- memcache pool with ``use_layerwise=False`` and ``True``; the single-node pod
  has no usable out-of-frame port, so the in-board full mesh is selected with
  ``TEST_MF_TRANSPORT_FULL_MESH=1``;
- mooncake pool with ``use_layerwise=False`` and ``True``; HIXL would select
  the out-of-frame scale-out port by default, so the in-board FM port is selected
  with ``comm_resource_config.link_priority=PEER2PEER``.

Hit assertions are lower bounds (at least one whole block served from the
pool). GLM is a hybrid mamba model whose layer grouping LCM differs from the
engine block size, so the exact hit-token count is not pinned here.
"""

import os
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from vllm import SamplingParams
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig, MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import (
    SingleNodeMemcacheManager,
    SingleNodeMooncakeManager,
)
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    ensure_memcache_transfer,
    run_pool_hit_sequence,
)

MODEL = os.environ.get(
    "GLM_5_3_FLASH_MODEL_PATH",
    # The 9-layer W8A8-MXFP8 checkpoint shipped in the A5 image (same one the
    # PD case uses); the full checkpoint lives outside CI.
    "/root/.cache/modelscope/hub/models/vllm-ascend/GLM-5___3-Flash-W8A8-MXFP8-9L-MTP1",
)


def _model_available() -> bool:
    """Local checkpoint paths must exist; registry ids are resolved by HF."""
    return not MODEL.startswith("/") or os.path.exists(MODEL)


if not _model_available():
    # Announce the gate so the CI runner reports a skipped target as an
    # environment block instead of a green job that never executed a test.
    print(f"[model_gate] GLM-5.3-Flash weights not found at {MODEL}", flush=True)

pytestmark = pytest.mark.skipif(not _model_available(), reason=f"GLM-5.3-Flash weights not found at {MODEL}")

TENSOR_PARALLEL_SIZE = 8
POOL_PROMPT_TOKENS = 2048
POOL_BLOCK_SIZE = 128
POOL_MAX_MODEL_LEN = POOL_PROMPT_TOKENS + 128
# Lower bound for R2/R3: one whole engine block must come from the pool.
MIN_POOL_HIT_TOKENS = POOL_BLOCK_SIZE
OUTPUT_TOKENS = 16

POOL_ENV = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTHONHASHSEED": "0",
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
# The 8-die pod exposes only the in-board mesh/FM ports; the out-of-frame
# parameter-plane path is not usable on a single node.
MEMCACHE_ENV = {"TEST_MF_TRANSPORT_FULL_MESH": "1"}
MOONCAKE_ENV = {
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.link_priority":"PEER2PEER"}',
}


def _build_pool_config(backend: str) -> MemcacheKVPoolConfig | MooncakeKVPoolConfig:
    if backend == "mooncake":
        return MooncakeKVPoolConfig(
            config={
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "4GB",
                "local_buffer_size": "5GB",
                "preferred_segment": False,
                "prefer_alloc_in_same_node": True,
            },
            master_port=get_open_port(),
            metrics_port=get_open_port(),
        )
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_urma",
                "ock.mmc.local_service.dram.size": "4GB",
            },
        },
    )


def _build_manager(backend: str, case_name: str) -> Any:
    pool_config = _build_pool_config(backend)
    if backend == "mooncake":
        assert isinstance(pool_config, MooncakeKVPoolConfig)
        return SingleNodeMooncakeManager(pool_config, case_name)
    assert isinstance(pool_config, MemcacheKVPoolConfig)
    return SingleNodeMemcacheManager(pool_config, case_name)


def _kv_transfer_config(backend: str, use_layerwise: bool) -> dict[str, Any]:
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "backend": backend,
            "lookup_rpc_port": "1",
            "use_layerwise": use_layerwise,
        },
    }


def _runner_kwargs(backend: str, use_layerwise: bool) -> dict[str, Any]:
    return dict(
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        quantization="ascend",
        max_model_len=POOL_MAX_MODEL_LEN,
        gpu_memory_utilization=0.85,
        enforce_eager=True,
        # The pool connector is the only external cache; keep the scheduler
        # local prefix cache off so every R2/R3 hit is a pool hit.
        enable_prefix_caching=False,
        disable_log_stats=False,
        kv_transfer_config=_kv_transfer_config(backend, use_layerwise),
    )


@contextmanager
def _pool_runner(backend: str, use_layerwise: bool):
    case_name = f"glm53flash_tp8_{backend}_lw{int(use_layerwise)}"
    env = dict(POOL_ENV)
    env.update(MEMCACHE_ENV if backend == "memcache" else MOONCAKE_ENV)
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, env))
        if backend == "memcache":
            # Probe the in-board data plane before starting the pool; a broken
            # transport otherwise hangs during KV registration instead of
            # skipping. The gate inherits TEST_MF_TRANSPORT_FULL_MESH here.
            ensure_memcache_transfer("device_urma", TENSOR_PARALLEL_SIZE)
        # mooncake needs no urma_admin topology gate: PEER2PEER deliberately
        # avoids the out-of-frame scale-out topology that urma_admin cannot report.
        manager = stack.enter_context(_build_manager(backend, case_name))
        stack.enter_context(patch.dict(os.environ, manager.server_envs))
        yield stack.enter_context(VllmRunner(MODEL, **_runner_kwargs(backend, use_layerwise)))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="eager",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm5_3_flash_tp8_inference() -> None:
    with patch.dict(os.environ, POOL_ENV):
        runner_kwargs: dict[str, Any] = dict(
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            quantization="ascend",
            max_model_len=POOL_MAX_MODEL_LEN,
            gpu_memory_utilization=0.85,
            enforce_eager=True,
        )
        with VllmRunner(MODEL, **runner_kwargs) as runner:
            outputs = runner.generate(
                ["Hello, my name is"],
                SamplingParams(temperature=0.0, max_tokens=OUTPUT_TOKENS),
            )
            assert outputs and outputs[0][1] and outputs[0][1][0].strip()


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="eager",
)
@pytest.mark.parametrize(
    ("backend", "use_layerwise"),
    [
        ("memcache", False),
        ("memcache", True),
        ("mooncake", False),
        ("mooncake", True),
    ],
    ids=["memcache", "memcache-layerwise", "mooncake", "mooncake-layerwise"],
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm5_3_flash_tp8_pool(backend: str, use_layerwise: bool) -> None:
    tag = f"glm53flash-tp8-{backend}-lw{int(use_layerwise)}"
    with _pool_runner(backend, use_layerwise) as runner:
        summary = run_pool_hit_sequence(
            runner,
            block_size=POOL_BLOCK_SIZE,
            prompt_tokens=POOL_PROMPT_TOKENS,
            lcm_block_size=POOL_BLOCK_SIZE,
            min_hit_tokens=MIN_POOL_HIT_TOKENS,
            # MoE greedy output is not token-identical across cold/hit rounds;
            # the hit-token and R4 isolation guards carry the signal instead.
            check_output=False,
            tag=tag,
        )
        print(
            f"[kv_pool] {tag} r2={summary['r2']:.0f} r3={summary['r3']:.0f} "
            f"expected_hits={summary['expected_hits']:.0f}",
            flush=True,
        )
