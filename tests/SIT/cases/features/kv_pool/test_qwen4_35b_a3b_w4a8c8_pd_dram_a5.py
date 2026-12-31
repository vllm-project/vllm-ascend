# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Compare Qwen4 A5 1P1D with and without external DRAM prefix reuse."""

from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import pytest
import requests
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig, MooncakeKVPoolConfig
from tests.e2e.common.memcache_runtime import ensure_dockerenv_file
from tests.e2e.common.multi_node.external_dp.pool_ab import _PDWatchClient
from tests.e2e.common.multi_node.external_dp.runtime import build_motor_cmd, wait_motor_ready
from tests.e2e.common.multi_node.external_dp.utils import start_logged_process, terminate_process_tree
from tests.e2e.common.multi_node.utils import ProxyServer
from tests.e2e.common.prefix_cache_probe import APCProbeClient, cache_geometry
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager, SingleNodeMooncakeManager
from tests.e2e.common.single_node.single_node_config import SingleNodeConfig, SingleNodeConfigLoader
from tests.e2e.common.single_node.test_single_node import _pd_ports_by_role, _prepare_a5_single_node_pd_comm_resources
from tests.e2e.common.spec_decode import extract_flag_value
from tests.e2e.conftest import RemotePDServer, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_watch_prompts,
    expected_pool_hit_tokens,
    extract_pool_answer,
    run_pool_ab,
    run_pool_hit_sequence,
)

PD_CONFIG = Path(__file__).resolve().parents[2] / "models/configs/Qwen/Qwen4-35B-A3B-W4A8C8-A5-PD.yaml"
POOL_DRAM_SIZE = "32GB"
PROMPT_TOKENS = 64 * 1024
MAX_OUTPUT_TOKENS = 32


def _pool_manager(backend: str, case_name: str):
    if backend == "mooncake":
        return SingleNodeMooncakeManager(
            MooncakeKVPoolConfig(
                master_port=get_open_port(),
                metrics_port=get_open_port(),
                config={
                    "metadata_server": "P2PHANDSHAKE",
                    "protocol": "ascend",
                    "device_name": "",
                    "global_segment_size": POOL_DRAM_SIZE,
                    "local_buffer_size": "1GB",
                    "preferred_segment": False,
                    "prefer_alloc_in_same_node": True,
                    "enable_ssd_offload": False,
                },
            ),
            case_name,
        )
    if backend == "memcache":
        ensure_dockerenv_file()
        return SingleNodeMemcacheManager(
            MemcacheKVPoolConfig(
                meta_service_port=get_open_port(),
                config_store_port=get_open_port(),
                config={
                    "meta": {"ock.mmc.log_level": "info"},
                    "local": {
                        "ock.mmc.log_level": "info",
                        "ock.mmc.local_service.world_size": 256,
                        "ock.mmc.local_service.protocol": "device_urma",
                        "ock.mmc.local_service.dram.size": POOL_DRAM_SIZE,
                        "ock.mmc.local_service.max.dram.size": POOL_DRAM_SIZE,
                    },
                },
            ),
            case_name,
        )
    raise ValueError(f"Unsupported pool backend: {backend}")


def _with_pool(cmd: list[str], backend: str) -> list[str]:
    """Keep the YAML's P-to-D handoff, including its A5 communication resources."""
    args = cmd.copy()
    index = args.index("--kv-transfer-config") + 1
    handoff = json.loads(args[index])
    role = handoff["kv_role"]
    store = {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": {
            "backend": backend,
            "lookup_rpc_port": f"qwen4_{backend}_{role}",
            # Only the prefill engine has prefix caching enabled in the PD recipe.
            "use_layerwise": backend == "memcache" and role == "kv_producer",
        },
    }
    args[index] = json.dumps(
        {
            **handoff,
            "kv_connector": "MultiConnector",
            "kv_connector_extra_config": {"connectors": [handoff, store]},
        }
    )
    return args


@contextmanager
def _pd_leg(config: SingleNodeConfig, backend: str, use_pool: bool, case_name: str, log_dir: Path):
    (prefill_port,), (decode_port,) = _pd_ports_by_role(config.pd_server_cmds)
    env = config.envs.copy()
    with ExitStack() as stack:
        # Discover both A5 endpoints before wrapping MooncakeConnectorV2 in MultiConnector.
        cmds = _prepare_a5_single_node_pd_comm_resources(config.pd_server_cmds, env, config.pd_server_envs, stack)
        if use_pool:
            manager = stack.enter_context(_pool_manager(backend, case_name))
            env.update(manager.server_envs)
            if backend == "memcache":
                env["TEST_MF_TRANSPORT_FULL_MESH"] = "1"
            cmds = [_with_pool(cmd, backend) for cmd in cmds]
        stack.enter_context(
            RemotePDServer(
                vllm_serve_args=cmds,
                env_dict=env,
                env_dicts=config.pd_server_envs,
                # Match the Qwen4 PD nightly allowance for cold A5 compilation.
                max_wait_seconds=5400,
            )
        )
        prefill = ProxyServer("127.0.0.1", prefill_port)
        coordinator = ProxyServer(prefill.host, config.proxy_port)
        cmd = build_motor_cmd(
            coordinator.host,
            coordinator.port,
            f"{prefill.host}:{prefill_port}",
            f"{prefill.host}:{decode_port}",
            "cpcd",
        )
        # Use separate logs for each leg so a previous registration cannot satisfy the readiness check.
        motor_dir = log_dir / case_name
        motor_dir.mkdir(parents=True)
        log_file = motor_dir / "coordinator.log"
        process = start_logged_process(cmd, {"MOTOR_LOG_PATH": str(motor_dir)}, log_file)
        stack.callback(terminate_process_tree, process.pid, kill_group=True)
        wait_motor_ready(process, log_file, coordinator.url_for("v1", "models"), timeout=600)
        yield _PDWatchClient(
            proxy_host=coordinator.host,
            proxy_port=coordinator.port,
            served_model_name=config.model,
            metrics_prefill=[prefill],
            reset_ranks=[prefill],
        )


class _PrefillTokenizer:
    """Use the served Qwen4 tokenizer for the shared raw-token prompt builder."""

    def __init__(self, client: APCProbeClient):
        self.client = client

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return self.client.tokenize(text)


@pytest.mark.parametrize("backend", ("mooncake", "memcache"))
@pytest.mark.e2e_model("Eco-Tech/Qwen4-35B-A3B-w4a8c8-mxfp")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="mtp,kvpp,prefix_caching,chunked_prefill,long_sequence",
    parallel="TP",
    deploy="pd_disaggregation",
    hardware="A5",
    quantization="W4A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen4_35b_a3b_pd_dram(backend: str, tmp_path: Path) -> None:
    (config,) = SingleNodeConfigLoader.from_yaml_cases(str(PD_CONFIG))
    max_len = extract_flag_value(config.pd_server_cmds[0], "--max-model-len")
    assert max_len is not None
    case_name = f"qwen4_35b_a3b_a5_pd_dram_{backend}"
    # The accuracy phase initializes the shared prompt before the A/B hit probes.
    prompt_ids: list[int] = []

    def accuracy(runner: _PDWatchClient) -> None:
        with requests.Session() as session:
            prefill = ProxyServer(runner.proxy_host, runner.metrics_prefill[0].port)
            geometry = cache_geometry(prefill, session)
            assert geometry.enabled
            client = APCProbeClient(prefill, config.model, session)
            accuracy_ids, hit_ids = build_pool_watch_prompts(_PrefillTokenizer(client), PROMPT_TOKENS + 4, int(max_len))
            question = client.tokenize("Question: What is 4242 + 1717?\nAnswer:")
        # Cross the prefill cache boundary during decode using the actual Qwen4 block size.
        boundary = accuracy_ids[: geometry.block_size - 16]
        result = runner._completion(boundary, min_tokens=64, max_tokens=64)
        assert result["usage"]["completion_tokens"] == 64
        answer = runner.generate_greedy([question], MAX_OUTPUT_TOKENS)[0][1]
        assert extract_pool_answer(answer) == "5959", answer
        if prompt_ids:
            assert prompt_ids == hit_ids, "Both PD legs must tokenize the same prompt"
        else:
            prompt_ids.extend(hit_ids)
        outputs = runner.generate_greedy([accuracy_ids], MAX_OUTPUT_TOKENS)
        assert extract_pool_answer(outputs[0][1]) == POOL_SECRET, outputs[0][1]

    def hit(runner: _PDWatchClient) -> dict[str, Any]:
        with requests.Session() as session:
            geometry = cache_geometry(ProxyServer(runner.proxy_host, runner.metrics_prefill[0].port), session)
        assert geometry.enabled
        minimum = expected_pool_hit_tokens(len(prompt_ids), geometry.block_size)
        assert minimum > 0, "The prompt must span at least two cache blocks"
        return run_pool_hit_sequence(
            runner,
            block_size=geometry.block_size,
            lcm_block_size=geometry.block_size,
            min_hit_tokens=minimum,
            prompt_tokens=len(prompt_ids),
            prompt_ids=prompt_ids,
            max_tokens=MAX_OUTPUT_TOKENS,
            check_cold_miss=True,
            reset_local_cache=True,
            answer_secret=POOL_SECRET,
            tag=case_name,
        )

    run_pool_ab(
        case_name=case_name,
        pool_first=False,
        build_leg=lambda use_pool, name: _pd_leg(config, backend, use_pool, name, tmp_path),
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prompt_ids,
        max_tokens=MAX_OUTPUT_TOKENS,
        perf_prompt_tokens=PROMPT_TOKENS,
        perf_reset_local=True,
        perf_seed_concurrency=True,
        perf_assert_equal_hits=True,
        throughput_ratio=0.95,
    )
