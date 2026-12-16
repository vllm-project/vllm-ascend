# SPDX-License-Identifier: Apache-2.0
"""PR-level accuracy guard for the AscendStore KV pool modes."""

import json
import os
import subprocess
import sys
from contextlib import ExitStack

import pytest
import requests
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.multi_node.external_dp.utils import run_standalone_memcache
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free
from vllm_ascend.device.hardware_profile import get_current_hardware_profile

MODEL = "Qwen/Qwen3-0.6B"
PROMPT = "Explain why keeping a record of important events can be useful."

pytestmark = pytest.mark.e2e_model(MODEL)


def _server_args(port: int, kv_transfer_config: dict | None = None) -> list[str]:
    args = [
        "--trust-remote-code",
        "--served-model-name",
        "kv-pool-pr-test",
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "512",
        "--max-num-batched-tokens",
        "512",
        "--max-num-seqs",
        "2",
        "--gpu-memory-utilization",
        "0.7",
        "--seed",
        "42",
        "--enforce-eager",
        "--port",
        str(port),
    ]
    if kv_transfer_config is not None:
        args.extend(["--kv-transfer-config", json.dumps(kv_transfer_config)])
    return args


@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_memcache_layerwise_rejected_for_plain_attention_model() -> None:
    """Plain-GQA models have no layerwise hooks, so startup must reject them.

    Before the rejection, `use_layerwise=true` on this model silently never
    transferred any KV (the per-layer hooks that drive layerwise loads and
    saves are only wired for MLA/SFA/DSA and hybrid-model backends), so an
    output-equality check against the uncached baseline passed vacuously.
    """
    port = get_open_port()
    transfer_config = {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "lookup_rpc_port": "0",
            "backend": "memcache",
            "use_layerwise": True,
        },
    }
    with (
        pytest.raises(RuntimeError),
        RemoteOpenAIServer(
            maybe_model_redirect(MODEL),
            _server_args(port, transfer_config),
            server_port=port,
            auto_port=False,
        ),
    ):
        pass


@pytest.mark.parametrize("use_layerwise", [False], ids=["non-layerwise"])
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_memcache_kv_pool_matches_uncached_output(tmp_path, use_layerwise: bool) -> None:
    """Generated text must match the uncached baseline with the pool enabled."""
    pytest.importorskip("memcache_hybrid")
    baseline_port = get_open_port()
    with RemoteOpenAIServer(
        maybe_model_redirect(MODEL),
        _server_args(baseline_port),
        server_port=baseline_port,
        auto_port=False,
    ) as server:
        baseline_response = requests.post(
            server.url_root + "/v1/completions",
            json={"model": "kv-pool-pr-test", "prompt": PROMPT, "temperature": 0, "max_tokens": 32},
            timeout=180,
        )
        baseline_response.raise_for_status()
        expected = baseline_response.json()["choices"][0]["text"]

    pool_config = MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 2,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "256MB",
            },
        },
    )
    with SingleNodeMemcacheManager(pool_config, f"{tmp_path.name}-{use_layerwise}") as pool:
        port = get_open_port()
        transfer_config = {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "lookup_rpc_port": "0",
                "backend": "memcache",
                "use_layerwise": use_layerwise,
            },
        }
        with RemoteOpenAIServer(
            maybe_model_redirect(MODEL),
            _server_args(port, transfer_config),
            server_port=port,
            auto_port=False,
            env_dict=pool.server_envs,
        ) as server:
            response = requests.post(
                server.url_root + "/v1/completions",
                json={"model": "kv-pool-pr-test", "prompt": PROMPT, "temperature": 0, "max_tokens": 32},
                timeout=180,
            )
            response.raise_for_status()
            assert response.json()["choices"][0]["text"] == expected


def _probe_memcache(env: dict[str, str], mode: str) -> None:
    script = """
import sys
from memcache_hybrid import DistributedObjectStore, ReplicateConfig

mode = sys.argv[1]
store = DistributedObjectStore()
assert store.init(0) == 0
try:
    payload = b"memcache-provider-readiness" * 16
    if mode == "read":
        assert store.get("provider-smoke") == payload
    else:
        config = ReplicateConfig()
        config.replicaNum = 1
        rc = store.put("provider-smoke" if mode == "write" else "no-provider", payload, config)
        assert (rc == 0) == (mode == "write"), (mode, rc)
finally:
    store.close()
"""
    process = subprocess.run(
        [sys.executable, "-c", script, mode],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr


@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_memcache_standalone_provider_registers_and_serves_io(tmp_path) -> None:
    if not get_current_hardware_profile().memcache_requires_standalone:
        pytest.skip("Checks the A3 standalone MemCache deployment.")
    pytest.importorskip("memcache_hybrid")

    pool_config = MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        standalone_dram_size="1GB",
        config={
            "meta": {
                "ock.mmc.log_level": "error",
                "ock.mmc.meta_service.metrics_url": f"http://127.0.0.1:{get_open_port()}",
            },
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 8,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.hbm.size": "0GB",
            },
        },
    )
    pool = SingleNodeMemcacheManager(pool_config, tmp_path.name)
    with ExitStack() as stack:
        stack.callback(pool.cleanup)
        pool.start(start_provider=False)
        _probe_memcache(pool.server_envs, "no-provider")

        assert pool.standalone_config_path is not None
        stack.enter_context(run_standalone_memcache(pool.standalone_config_path, timeout=30))
        _probe_memcache(pool.server_envs, "write")
        _probe_memcache(pool.server_envs, "read")
