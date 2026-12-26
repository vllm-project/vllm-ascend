# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSV4.1-Flash A3 KV pool cases: two-node PD mooncake and single-node DP4 x TP4 colocation."""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import time
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.multi_node.external_dp.external_dp_config import (
    ExternalDPConfigLoader,
)
from tests.e2e.common.multi_node.external_dp.pool_ab import (
    PoolABCase,
    run_pool_ab_case,
)
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    assert_hit_tokens_at_least,
    build_pool_accuracy_prompt,
    expected_hit_token_count,
    expected_pool_hit_tokens,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
    snapshot_metrics,
)

DSV41_MODEL = os.environ.get("DEEPSEEK_V41_MODEL_PATH", "Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8")

PD_MODEL = os.environ.get("DEEPSEEK_V41_PD_MODEL_PATH", DSV41_MODEL)
PD_BLOCK_SIZE = 128
PD_LCM_BLOCK_SIZE = 16384
# Accuracy/hit input: one lcm page plus a 4-token tail.
PD_ACCURACY_TOKENS = PD_LCM_BLOCK_SIZE + 4  # 16,388
# Perf reuses four whole lcm pages (65,536 of 72,817 tokens, 90%).
PD_PERF_SHARED_TOKENS = 4 * PD_LCM_BLOCK_SIZE  # 65,536
PD_PERF_TAIL_TOKENS = PD_PERF_SHARED_TOKENS // 9  # 7,281
PD_PERF_PROMPT_TOKENS = PD_PERF_SHARED_TOKENS + PD_PERF_TAIL_TOKENS  # 72,817
PD_PERF_SEED_BLOCK_TOKENS = PD_BLOCK_SIZE
PD_MAX_MODEL_LEN = max(PD_ACCURACY_TOKENS, PD_PERF_PROMPT_TOKENS) + 128  # 72,945
PD_CONTROL_PORT = 19556

PD_ENV_COMMON = {
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_USE_MODELSCOPE": "true",
    "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "PYTHONHASHSEED": "0",
    # Dev mode exposes /reset_prefix_cache for the A/B watch.
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_HOST_IP": "${LOCAL_IP}",
    "ASCEND_RT_VISIBLE_DEVICES": "${VISIBLE_DEVICES}",
}

# Mooncake needs fabric memory on A3.
PD_MOONCAKE_ENVS = {
    "ASCEND_ENABLE_USE_FABRIC_MEM": "1",
    "ASCEND_AUTO_CONNECT": "1",
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"fabric_memory.max_capacity": "1"}',
}

# The mooncake pool adds the SSD offload tier (HBM -> DRAM -> SSD). The A3
# prefill node runs 16 workers, so keep the per-worker segment small; the 8 x 16
# perf workload still overflows DRAM and evicts the early prompt to SSD.
PD_SSD_DRAM_TIER = "1GB"
PD_SSD_OFFLOAD_ROOT = "/tmp/kv_pool_dsv41_pd_mooncake_ssd"
PD_SSD_SETTLE_SECONDS = 30.0
PD_SSD_GIB = 1024**3
PD_SSD_QUOTA_BYTES = 32 * PD_SSD_GIB
PD_SSD_OFFLOAD_LOCAL_BUFFER_BYTES = PD_SSD_GIB
PD_SSD_OFFLOAD_BUCKET_BYTES = 64 * 1024 * 1024
PD_MOONCAKE_MASTER_EXTRA_ARGS = (
    "--enable_offload=true",
    "--offload_on_evict=true",
    "--offload_force_evict=false",
    "--client_ttl=120",
)
PD_MOONCAKE_OFFLOAD_ENVS = {
    "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES": str(PD_SSD_OFFLOAD_LOCAL_BUFFER_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES": str(PD_SSD_OFFLOAD_BUCKET_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE": str(PD_SSD_QUOTA_BYTES),
    "MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES": str(PD_SSD_QUOTA_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY": "lru",
}

PD_PREFILL_ARGS = [
    "--host",
    "0.0.0.0",
    "--port",
    "${PORT}",
    "--data-parallel-size",
    "${DP_SIZE}",
    "--data-parallel-rank",
    "${DP_RANK}",
    "--data-parallel-address",
    "${DP_ADDRESS}",
    "--data-parallel-rpc-port",
    "${DP_RPC_PORT}",
    "--tensor-parallel-size",
    "${TP_SIZE}",
    "--prefill-context-parallel-size",
    "${CP_SIZE}",
    "--enable-expert-parallel",
    "--seed",
    "1024",
    "--served-model-name",
    "dsv41",
    "--max-model-len",
    str(PD_MAX_MODEL_LEN),
    "--max-num-batched-tokens",
    "16384",
    "--max-num-seqs",
    "16",
    "--speculative-config",
    '{"num_speculative_tokens": 5, "method": "dspark"}',
    "--trust-remote-code",
    "--block-size",
    str(PD_BLOCK_SIZE),
    "--tokenizer-mode",
    "deepseek_v41",
    "--reasoning-parser",
    "deepseek_v41",
    "--tool-call-parser",
    "deepseek_v41",
    "--enable-auto-tool-choice",
    "--safetensors-load-strategy",
    "lazy",
    "--gpu-memory-utilization",
    "0.9",
    "--quantization",
    "ascend",
    "--enforce-eager",
    "--swa-bounded-replay",
    "--no-enable-prefix-caching",
    "--engram-config",
    '{"cpu_offload": true, "dp_shared_memory": true}',
    "--additional-config",
    '{"enable_cpu_binding": true, "enable_fused_mc2": 0, "enable_flashcomm1": false, '
    '"enable_shared_expert_dp": true, "multistream_overlap_shared_expert": false}',
]

PD_DECODE_ARGS = [
    "--host",
    "0.0.0.0",
    "--port",
    "${PORT}",
    "--data-parallel-size",
    "${DP_SIZE}",
    "--data-parallel-rank",
    "${DP_RANK}",
    "--data-parallel-address",
    "${DP_ADDRESS}",
    "--data-parallel-rpc-port",
    "${DP_RPC_PORT}",
    "--tensor-parallel-size",
    "${TP_SIZE}",
    "--prefill-context-parallel-size",
    "${CP_SIZE}",
    "--enable-expert-parallel",
    "--seed",
    "1024",
    "--served-model-name",
    "dsv41",
    "--max-model-len",
    str(PD_MAX_MODEL_LEN),
    "--max-num-batched-tokens",
    "512",
    "--max-num-seqs",
    "72",
    "--async-scheduling",
    "--speculative-config",
    '{"num_speculative_tokens": 5, "method": "dspark"}',
    "--trust-remote-code",
    "--block-size",
    str(PD_BLOCK_SIZE),
    "--tokenizer-mode",
    "deepseek_v41",
    "--reasoning-parser",
    "deepseek_v41",
    "--tool-call-parser",
    "deepseek_v41",
    "--enable-auto-tool-choice",
    "--safetensors-load-strategy",
    "lazy",
    "--gpu-memory-utilization",
    "0.95",
    "--quantization",
    "ascend",
    "--no-enable-prefix-caching",
    "--no-swa-bounded-replay",
    "--compilation-config",
    '{"cudagraph_mode": "FULL_DECODE_ONLY"}',
    "--engram-config",
    '{"cpu_offload": true, "dp_shared_memory": true}',
    "--additional-config",
    '{"ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": false}, '
    '"enable_cpu_binding": true, "multistream_overlap_shared_expert": true, '
    '"recompute_scheduler_enable": true}',
]


def _store_connector(role: str) -> dict[str, Any]:
    """AscendStore connector for the mooncake pool."""
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": {
            "backend": "mooncake",
            "lookup_rpc_port": "1",
            "use_layerwise": False,
        },
    }


def _transfer_config(role: str, kv_port: str, *, attach_store: bool = True) -> str:
    """Keep the P->D layerwise push connector plus an optional mooncake pool store."""
    handoff = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": role,
        "kv_port": kv_port,
        "kv_connector_extra_config": {"use_layerwise": True},
    }
    connectors = [handoff]
    if attach_store:
        connectors.append(_store_connector(role))
    return json.dumps(
        {
            "kv_connector": "MultiConnector",
            "kv_role": role,
            "engine_id": "0" if role == "kv_producer" else "1",
            "kv_connector_extra_config": {"connectors": connectors},
        }
    )


def _pd_commands() -> tuple[list[str], list[str]]:
    # The mooncake pool runs with layerwise storage off.
    prefill = [
        *PD_PREFILL_ARGS,
        "--kv-transfer-config",
        _transfer_config("kv_producer", "30000"),
    ]
    decode = [
        *PD_DECODE_ARGS,
        "--kv-transfer-config",
        # Decode intentionally has no AscendStoreConnector: P opens the pool,
        # D does not, which also avoids the HDK < 26.1.0 assertion.
        _transfer_config("kv_consumer", "31100", attach_store=False),
    ]
    return prefill, decode


def _pd_kv_pool() -> dict[str, Any]:
    return {
        "type": "mooncake",
        "master_port": 5007,
        "metrics_port": 8007,
        "master_extra_args": list(PD_MOONCAKE_MASTER_EXTRA_ARGS),
        "config": {
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "global_segment_size": PD_SSD_DRAM_TIER,
            "enable_ssd_offload": True,
            "ssd_offload_path": PD_SSD_OFFLOAD_ROOT,
            "enable_ssd_prefetch": True,
            "ssd_prefetch_cooldown_sec": 5,
            "ssd_prefetch_dedup_ttl_sec": 30,
        },
    }


def _require_tier3_support() -> None:
    """Fail loudly when the installed Mooncake cannot serve a tier-3 readback."""
    try:
        from mooncake.store import ExistOptions, MooncakeDistributedStore  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - runner-only import
        raise AssertionError(f"mooncake tier3 requires mooncake.store with ExistOptions: {exc}") from exc
    setup = MooncakeDistributedStore.setup
    try:
        has_offload = "enable_ssd_offload" in inspect.signature(setup).parameters
    except (TypeError, ValueError):
        has_offload = "enable_ssd_offload" in (setup.__doc__ or "")
    assert has_offload, "installed Mooncake setup() lacks enable_ssd_offload (need v0.3.11+)"
    try:
        has_prefetch = hasattr(ExistOptions(), "prefetch_to_memory")
    except Exception:
        has_prefetch = False
    assert has_prefetch, (
        "installed Mooncake lacks ExistOptions.prefetch_to_memory (Mooncake#4272); tier-3 readback unusable"
    )


def _ssd_bytes_on_disk(root: str) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(dirpath, filename))
    return total


def _pd_config_mapping() -> dict[str, Any]:
    """Two-node PD deployment: node 0 prefill (DP2 x TP2 x CP4), node 1 decode (DP8 x TP2)."""
    hosts = os.environ.get("KV_POOL_CLUSTER_HOSTS", "")
    cluster_hosts = [host for host in hosts.split(",") if host] or None
    prefill_envs = {
        **PD_ENV_COMMON,
        **PD_MOONCAKE_ENVS,
        **PD_MOONCAKE_OFFLOAD_ENVS,
        "HCCL_BUFFSIZE": "1024",
        "HCCL_OP_EXPANSION_MODE": "AIV",
    }
    decode_envs = {**PD_ENV_COMMON, **PD_MOONCAKE_ENVS, "HCCL_BUFFSIZE": "4096"}
    prefill_cmd, decode_cmd = _pd_commands()
    return {
        "test_name": "DSv41-Flash-PD-Mooncake-KVPool",
        "model": PD_MODEL,
        "num_nodes": 2,
        "npu_per_node": 16,
        "cluster_hosts": cluster_hosts,
        "routing": {
            "type": "disaggregated_prefill",
            "proxy_script": ("examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py"),
            "groups": {"prefiller": [0], "decoder": [1]},
        },
        "config": [
            {
                "node_index": 0,
                "port_start": 17100,
                "dp_rpc_port": 19321,
                "dp_size": 2,
                "dp_size_local": 2,
                "dp_rank_start": 0,
                "tp_size": 2,
                "cp_size": 4,
                "dp_address": "${NODE_0_IP}",
            },
            {
                "node_index": 1,
                "port_start": 17100,
                "dp_rpc_port": 19321,
                "dp_size": 8,
                "dp_size_local": 8,
                "dp_rank_start": 0,
                "tp_size": 2,
                "cp_size": 1,
                "dp_address": "${NODE_1_IP}",
            },
        ],
        "kv_pool": _pd_kv_pool(),
        "templates": [
            {"node_index": 0, "envs": prefill_envs, "server_cmd_template": prefill_cmd},
            {"node_index": 1, "envs": decode_envs, "server_cmd_template": decode_cmd},
        ],
        "benchmarks": {},
    }


def _run_pd_case(case_name: str) -> None:
    _require_tier3_support()
    prefill_cmd, decode_cmd = _pd_commands()
    print(
        f"[kv_pool_dsv41] case={case_name} backend=mooncake "
        f"pool={json.dumps(_pd_kv_pool(), sort_keys=True)}",
        flush=True,
    )
    print(
        f"[kv_pool_dsv41] case={case_name} ssd_dram_tier={PD_SSD_DRAM_TIER} "
        f"offload_envs={json.dumps(PD_MOONCAKE_OFFLOAD_ENVS, sort_keys=True)} "
        f"settle_seconds={PD_SSD_SETTLE_SECONDS}",
        flush=True,
    )
    for role, command in (("prefill", prefill_cmd), ("decode", decode_cmd)):
        kv_transfer_config = command[command.index("--kv-transfer-config") + 1]
        print(
            f"[kv_pool_dsv41] case={case_name} role={role} kv_transfer_config={kv_transfer_config}",
            flush=True,
        )
    print(
        f"[kv_pool_dsv41] case={case_name} prompt_tokens={PD_ACCURACY_TOKENS} "
        f"perf_prompt_tokens={PD_PERF_PROMPT_TOKENS} perf_shared_tokens={PD_PERF_SHARED_TOKENS} "
        f"lcm_block_size={PD_LCM_BLOCK_SIZE} block_size={PD_BLOCK_SIZE} "
        f"max_model_len={PD_MAX_MODEL_LEN} accuracy_max_tokens={SECRET_ACC_MAX_TOKENS}",
        flush=True,
    )
    config = ExternalDPConfigLoader.from_mapping(_pd_config_mapping())

    def verify_tier3(runner: Any) -> None:
        time.sleep(PD_SSD_SETTLE_SECONDS)
        ssd_root = PD_SSD_OFFLOAD_ROOT
        ssd_bytes = _ssd_bytes_on_disk(ssd_root)
        assert ssd_bytes > 0, (
            f"tier3 WRITE/eviction failed: no bytes persisted under {ssd_root} after 8 x 16 requests "
            f"with a {PD_SSD_DRAM_TIER} DRAM tier; check --offload_on_evict, enable_ssd_offload and bucket size"
        )
        print(
            f"[kv_pool_tier3] case={case_name} dram_tier={PD_SSD_DRAM_TIER} "
            f"ssd_bytes={ssd_bytes} offload_envs={json.dumps(PD_MOONCAKE_OFFLOAD_ENVS, sort_keys=True)}",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(PD_MODEL), trust_remote_code=True)
        prompt_ids = build_pool_accuracy_prompt(tokenizer, PD_ACCURACY_TOKENS, PD_MAX_MODEL_LEN, secret=POOL_SECRET)
        before = snapshot_metrics(runner)
        outputs = runner.generate_greedy([prompt_ids], max_tokens=SECRET_ACC_MAX_TOKENS)
        after = snapshot_metrics(runner)
        hits = assert_hit_tokens_at_least(
            before,
            after,
            minimum=expected_hit_token_count(len(prompt_ids), PD_BLOCK_SIZE, PD_LCM_BLOCK_SIZE),
            tag=f"{case_name} tier3-readback",
        )
        answer = extract_pool_answer(outputs[0][1])
        assert answer == POOL_SECRET, f"tier3 readback answer mismatch: {answer!r}"
        print(
            f"[kv_pool_tier3] case={case_name} dram_tier={PD_SSD_DRAM_TIER} "
            f"ssd_bytes={ssd_bytes} readback_hits={hits:.0f} answer={answer} eviction=confirmed",
            flush=True,
        )

    case = PoolABCase(
        case_name=case_name,
        # Accuracy/hit uses the natural-language prompt; perf is constructed.
        prompt_tokens=PD_ACCURACY_TOKENS,
        lcm_block_size=PD_LCM_BLOCK_SIZE,
        control_port=PD_CONTROL_PORT,
        block_size=PD_BLOCK_SIZE,
        accuracy_max_tokens=SECRET_ACC_MAX_TOKENS,
        # DSpark cold/hit generation is not bit-identical across legs.
        check_output=False,
        token_identity=False,
        perf_prompt_tokens=PD_PERF_PROMPT_TOKENS,
        perf_shared_tokens=PD_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=PD_PERF_SEED_BLOCK_TOKENS,
        trim_perf_waves=True,
        # Diagnostic order: start the no-pool control leg first so an engine
        # that cannot come up without the pool is isolated from pool failures.
        pool_first=False,
        after_perf=verify_tier3,
    )
    # The mooncake master inherits the SSD offload tuning from the driver.
    with patch.dict(os.environ, PD_MOONCAKE_OFFLOAD_ENVS):
        run_pool_ab_case(config, case)


@pytest.mark.e2e_model(PD_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,long_sequence",
    parallel="DP,TP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="W4A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_pd_mooncake_64k() -> None:
    _run_pd_case("nightly_dsv41_flash_pd_mooncake_64k")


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


def _build_memcache_config() -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config=MEMCACHE_ENV,
        standalone_dram_size="96GB",  # 16 workers x 6GB
    )


@contextmanager
def _colocation_leg(use_pool: bool, case_name: str):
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
            manager = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_config(), case_name))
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
        token_identity=False,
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
