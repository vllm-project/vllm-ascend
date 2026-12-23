# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""GLM-5.3-Flash W8A8 A3 KV pool case: two-node PD with the mooncake backend (DRAM and DRAM+SSD tiers)."""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from tests.e2e.common.multi_node.external_dp.external_dp_config import (
    ExternalDPConfigLoader,
)
from tests.e2e.common.multi_node.external_dp.pool_ab import (
    PoolABCase,
    run_pool_ab_case,
)
from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import TIER3_THROUGHPUT_LIMIT

GLM53_MODEL = os.environ.get("GLM53_FLASH_PD_MODEL_PATH", "Eco-Tech/GLM-5.3-Flash-w8a8")

# Pool transfer granularity on A3: 1152-token blocks.
GLM53_LCM_BLOCK_SIZE = 1152
# Accuracy/hit input: ~130K tokens aligned to the prefill chunk.
GLM53_PROMPT_TOKENS = 130180
GLM53_CONTROL_PORT = 19558

# Perf input: 128K per request with a 90% prefix hit. 102 whole blocks
# (117,504 = 89.6%) are shared; the seed ends one block past the prefix.
GLM53_PERF_PROMPT_TOKENS = 128 * 1024
GLM53_PERF_SHARED_TOKENS = 102 * GLM53_LCM_BLOCK_SIZE  # 117,504
GLM53_PERF_SEED_BLOCK_TOKENS = GLM53_LCM_BLOCK_SIZE

# --- Tier-3 (DRAM + SSD) supplement ----------------------------------------
# PR #24542's tier-3 pattern, moved onto the two-node PD mooncake pool: the
# pool keeps the same two-node deployment, engines and oracles, and adds
# mooncake's SSD offload storage tier (mooncake.json ``enable_ssd_offload`` /
# ``ssd_offload_path`` / ``enable_ssd_prefetch``, master
# ``--enable_offload=true`` through ``master_extra_args`` - without the
# master flag every worker's disk-segment mount fails with UNABLE_OFFLOAD).
# The hit sequence decodes GLM53_PD_SSD_PRESSURE_PROMPTS distinct 130K cold
# prompts between R1 and R2. The DRAM segment is sized from the hit-phase
# working set so that R1 plus the pressure prompts cross the master's
# eviction_high_watermark_ratio (0.9, the harness default) during the last
# pressure prompt: the shared prefix - the LRU victim set - spills to the SSD
# tier, and R2/R3 keep the full expected hit count only when the storage tier
# serves the spilled pages back.
#
# Pool topology: the SSD case attaches the pool store on the prefill node
# only and the decode node keeps the P->D push connector alone. A store on
# the decode node would neither look up nor write (``kv_consumer`` with the
# lookup disabled), so the pool holds exactly the prefill ranks' segments and
# the per-rank sizing below describes the whole pool. It also leaves the
# decode node without the ``kv_consumer`` role that needs HDK 26.1.0 or later
# on non-A5 devices (#25842), which is why the DRAM-only case is not
# scheduled on A3 (#26417) while this one can be.
#
# Planning payload of one 130K prompt per prefill rank: the A2
# GLM-5.3-Flash anchor measured ~600MB/rank for a 16K prompt (TP8); 130K
# scales that ~8x while the PD prefill shards across 16 ranks instead of 8,
# landing at ~2.4GB/rank as the planning constant. It is env-overridable and
# unmeasured on this deployment: recalibrate it from the first run's
# master/worker "Mem Storage / SSD Storage" lines, the segment derivation
# below re-derives automatically. The perf phase shares the 117,504-token
# prefix plus per-wave unique tails (~2.5 prompt units) and must stay below
# the 0.9 watermark or it spills and rewarms every wave - the same churn
# shape PR #24542 calibrated away on the Qwen3.8 tier-3 case; retune the
# segment if the first run's per-wave hits are not flat.
GLM53_PD_SSD_PROMPT_MB_PER_RANK = int(os.environ.get("KV_POOL_GLM53_PD_SSD_PROMPT_MB_PER_RANK", "2400"))
GLM53_PD_SSD_PRESSURE_PROMPTS = int(os.environ.get("KV_POOL_GLM53_PD_SSD_PRESSURE_PROMPTS", "2"))
# Settle window after the pressure prompts: mooncake queues its SSD offload
# writes off the put path, so the disk replica needs the window before R2
# reads the prefix back (the A2 GLM tier-3 cases settle 30s).
GLM53_PD_SSD_SETTLE_SECONDS = float(os.environ.get("KV_POOL_GLM53_PD_SSD_SETTLE_S", "30"))
# Root of the SSD offload tier: both nodes' mooncake managers create and
# probe it before any rank starts, and every contributing rank writes into
# its own rank_<id> subdirectory. Point it at a host-visible mount to
# inspect what actually lands on the device.
GLM53_PD_SSD_OFFLOAD_ROOT = os.environ.get("KV_POOL_GLM53_PD_SSD_ROOT", "/tmp/kv_pool_pd_mooncake_ssd")
# Utilization the full hit-phase working set is meant to reach: above the
# 0.9 eviction watermark (decisive crossing, ~5 points of headroom) but below
# overflow, so the crossing happens exactly during the last pressure prompt.
GLM53_PD_SSD_TARGET_CROSS_PERCENT = 95
_PD_SSD_WORKING_SET_MB = GLM53_PD_SSD_PROMPT_MB_PER_RANK * (1 + GLM53_PD_SSD_PRESSURE_PROMPTS)
_PD_SSD_DERIVED_SEGMENT_MB = -(-_PD_SSD_WORKING_SET_MB * 100 // GLM53_PD_SSD_TARGET_CROSS_PERCENT)
GLM53_PD_SSD_SEGMENT = os.environ.get("KV_POOL_GLM53_PD_SSD_SEGMENT", "") or f"{_PD_SSD_DERIVED_SEGMENT_MB}MB"


def _pd_ssd_segment_mb(spec: str) -> int:
    """Parse a mooncake segment size like ``7579MB`` / ``8GB`` into MB."""
    text = spec.strip().upper()
    scales = (("GB", 1024), ("MB", 1), ("KB", 1 / 1024), ("B", 1 / 1024**2))
    for suffix, scale in scales:
        if text.endswith(suffix):
            return int(float(text[: -len(suffix)].strip()) * scale)
    raise ValueError(f"cannot parse mooncake segment size {spec!r}; use e.g. 7579MB or 8GB")


# A payload estimate that no longer matches the deployment collapses the
# crossing the same way a mismatched tier does: below the watermark the SSD
# read path stays armed-but-idle and the case proves nothing about it; above
# overflow the pool rejects further puts. Say it once instead of letting a
# silent mismatch resurface as an intermittent zero-hit round.
_PD_SSD_CROSS_PERCENT = _PD_SSD_WORKING_SET_MB * 100 / _pd_ssd_segment_mb(GLM53_PD_SSD_SEGMENT)
if not 91 <= _PD_SSD_CROSS_PERCENT < 100:
    print(
        f"[kv_pool_ssd] tier3 sizing WARNING: the {GLM53_PD_SSD_PRESSURE_PROMPTS + 1}-prompt working set "
        f"({_PD_SSD_WORKING_SET_MB}MB) reaches {_PD_SSD_CROSS_PERCENT:.1f}% of the "
        f"{GLM53_PD_SSD_SEGMENT} segment; the master's eviction_high_watermark_ratio is 0.9, so the "
        "pressure prompts may not spill (or the segment may overflow). Recalibrate "
        "KV_POOL_GLM53_PD_SSD_PROMPT_MB_PER_RANK from this run's 'Mem Storage' lines before trusting "
        "a tier-3 verdict.",
        flush=True,
    )

# Looser A/B throughput gate for the tier-3 leg: spilled pages reload through
# the storage tier, which costs throughput without being a pool defect.
GLM53_PD_SSD_TPUT_LIMIT = float(os.environ.get("KV_POOL_GLM53_PD_SSD_TPUT_LIMIT", str(TIER3_THROUGHPUT_LIMIT)))
# Distinct ports for the tier-3 leg: cluster-wide pool ports and the
# driver/follower control channel both stay clear of the tier-2 case.
GLM53_PD_SSD_CONTROL_PORT = 19559

GLM53_ENV_COMMON = {
    "VLLM_SERVER_DEV_MODE": "1",  # Expose the local prefix-cache reset endpoint for the pool leg.
    "VLLM_USE_MODELSCOPE": "true",
    "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "PYTHONHASHSEED": "0",
    "TORCH_EXTENSIONS_DIR": "/tmp/torch_extensions/glm53",
    "VLLM_HOST_IP": "${LOCAL_IP}",
    "ASCEND_RT_VISIBLE_DEVICES": "${VISIBLE_DEVICES}",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "HCCL_BUFFSIZE": "1024",
}

# Mooncake needs fabric memory on A3.
GLM53_MOONCAKE_ENVS = {
    "ASCEND_ENABLE_USE_FABRIC_MEM": "1",
    "ASCEND_AUTO_CONNECT": "1",
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"fabric_memory.max_capacity": "1"}',
}

GLM53_PREFILL_ARGS = [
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
    "glm",
    "--safetensors-load-strategy",
    "prefetch",
    "--max-num-seqs",
    "32",
    "--max-model-len",
    "132096",
    # 14 x lcm(1152): aligned prefill chunks keep the cold/hit outputs identical.
    "--max-num-batched-tokens",
    "16128",
    "--trust-remote-code",
    "--quantization",
    "ascend",
    "--limit-mm-per-prompt",
    '{"image":1}',
    "--gpu-memory-utilization",
    "0.92",
    "--tool-call-parser",
    "glm47",
    "--reasoning-parser",
    "glm47",
    "--enable-auto-tool-choice",
    "--kv-cache-dtype",
    "int8",
    "--prefix-cache-retention-interval",
    "None",
    "--enforce-eager",
    "--mamba-ssm-cache-dtype",
    "bfloat16",
    "--enable-prefix-caching",
    "--additional-config",
    '{"enable_shared_expert_dp": true, "enable_fused_mc2": 0}',
]

GLM53_DECODE_ARGS = [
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
    "--enable-expert-parallel",
    "--seed",
    "1024",
    "--served-model-name",
    "glm",
    "--safetensors-load-strategy",
    "prefetch",
    "--max-num-seqs",
    "40",
    "--max-model-len",
    "132096",
    "--max-num-batched-tokens",
    "240",
    "--trust-remote-code",
    "--quantization",
    "ascend",
    "--limit-mm-per-prompt",
    '{"image":1}',
    "--gpu-memory-utilization",
    "0.92",
    "--tool-call-parser",
    "glm47",
    "--reasoning-parser",
    "glm47",
    "--enable-auto-tool-choice",
    "--kv-cache-dtype",
    "int8",
    "--mamba-ssm-cache-dtype",
    "bfloat16",
    "--compilation-config",
    '{"cudagraph_mode": "FULL_DECODE_ONLY"}',
    "--enable-prefix-caching",
    "--additional-config",
    '{"multistream_overlap_shared_expert": true, '
    '"scheduler_config": {"recompute_scheduler_enable": true}, '
    '"enable_shared_expert_dp": true}',
]


def _store_connector(role: str) -> dict[str, Any]:
    """AscendStore connector with the mooncake backend; pool layerwise stays off."""
    extra: dict[str, Any] = {
        "backend": "mooncake",
        "use_layerwise": False,
        "lookup_rpc_port": "1",
    }
    if role == "kv_consumer":
        extra["enable_lookup"] = False
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": extra,
    }


def _transfer_config(role: str, kv_port: str, *, pool_store: bool = True) -> str:
    """P->D layerwise push connector, plus the mooncake pool store unless ``pool_store`` is off."""
    connectors: list[dict[str, Any]] = [
        {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": role,
            "kv_port": kv_port,
            "kv_connector_extra_config": {"use_layerwise": True},
        }
    ]
    if pool_store:
        connectors.append(_store_connector(role))
    return json.dumps(
        {
            "kv_connector": "MultiConnector",
            "kv_role": role,
            "engine_id": "0" if role == "kv_producer" else "1",
            "kv_connector_extra_config": {"connectors": connectors},
        }
    )


def _kv_pool_mapping(tier_ssd: bool) -> dict[str, Any]:
    """Mooncake pool block; the tier-3 variant adds the SSD offload storage tier."""
    if not tier_ssd:
        return {
            "type": "mooncake",
            "master_port": 5007,
            "metrics_port": 8007,
            "config": {
                "metadata_server": "P2PHANDSHAKE",
                "protocol": "ascend",
                "global_segment_size": "16GB",
            },
        }
    return {
        "type": "mooncake",
        "master_port": 5008,
        "metrics_port": 8008,
        # The master must advertise offload availability or every worker's
        # disk-segment mount fails with UNABLE_OFFLOAD and the store init
        # aborts (the one-card mooncake tier-3 case carries the same flag).
        "master_extra_args": ["--enable_offload=true"],
        "config": {
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            # Tier-3 sizing: see the derivation block above
            # GLM53_PD_SSD_SEGMENT.
            "global_segment_size": GLM53_PD_SSD_SEGMENT,
            # SSD offload "Mode A" (mooncake_backend): every contributing
            # rank writes into its own rank_<id> subdirectory under this root;
            # the external-DP mooncake manager creates and probes the root on
            # both nodes before any rank starts.
            "enable_ssd_offload": True,
            "ssd_offload_path": GLM53_PD_SSD_OFFLOAD_ROOT,
            # The SSD -> DRAM prefetch on exists checks is what makes the SSD
            # read path usable (kvcache-ai/Mooncake#4272); the cooldown and
            # dedup knobs match the validated one-card tier-3 configuration.
            "enable_ssd_prefetch": True,
            "ssd_prefetch_cooldown_sec": 5,
            "ssd_prefetch_dedup_ttl_sec": 30,
        },
    }


def _config_mapping(tier_ssd: bool = False) -> dict[str, Any]:
    """Two-node PD: node 0 prefill (DP2 x CP8), node 1 decode (DP8 x TP2)."""
    hosts = os.environ.get("KV_POOL_CLUSTER_HOSTS", "")
    cluster_hosts = [host for host in hosts.split(",") if host] or None
    envs = {**GLM53_ENV_COMMON, **GLM53_MOONCAKE_ENVS}
    return {
        "test_name": "GLM53-Flash-PD-Mooncake-KVPool-SSD" if tier_ssd else "GLM53-Flash-PD-Mooncake-KVPool",
        "model": GLM53_MODEL,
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
                "port_start": 9081,
                "dp_rpc_port": 12325,
                "dp_size": 2,
                "dp_size_local": 2,
                "dp_rank_start": 0,
                "tp_size": 1,
                "cp_size": 8,
                "dp_address": "${NODE_0_IP}",
            },
            {
                "node_index": 1,
                "port_start": 9900,
                "dp_rpc_port": 12325,
                "dp_size": 8,
                "dp_size_local": 8,
                "dp_rank_start": 0,
                "tp_size": 2,
                "cp_size": 1,
                "dp_address": "${NODE_1_IP}",
            },
        ],
        "kv_pool": _kv_pool_mapping(tier_ssd),
        "templates": [
            {
                "node_index": 0,
                "envs": dict(envs),
                "server_cmd_template": [
                    *GLM53_PREFILL_ARGS,
                    "--kv-transfer-config",
                    _transfer_config("kv_producer", "26680"),
                ],
            },
            {
                "node_index": 1,
                "envs": dict(envs),
                "server_cmd_template": [
                    *GLM53_DECODE_ARGS,
                    "--kv-transfer-config",
                    # The tier-3 case pools on the prefill node only; see the
                    # pool topology note next to the tier-3 constants.
                    _transfer_config("kv_consumer", "26580", pool_store=not tier_ssd),
                ],
            },
        ],
        "benchmarks": {},
    }


@pytest.mark.e2e_model(GLM53_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,long_sequence",
    parallel="DP,TP,PCP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm53_flash_pd_mooncake_128k() -> None:
    config = ExternalDPConfigLoader.from_mapping(_config_mapping(tier_ssd=False))
    case = PoolABCase(
        case_name="nightly_glm53_flash_pd_mooncake_128k",
        # Accuracy/hit uses the natural-language prompt; perf is constructed.
        prompt_tokens=GLM53_PROMPT_TOKENS,
        lcm_block_size=GLM53_LCM_BLOCK_SIZE,
        control_port=GLM53_CONTROL_PORT,
        # Hybrid checkpoints exist only at block boundaries, so gate the floor.
        hit_lower_bound=True,
        reset_pool_leg_local_cache=True,
        # H3 is exempt; accuracy, hit and perf gates stay on.
        check_output=False,
        token_identity=False,
        perf_prompt_tokens=GLM53_PERF_PROMPT_TOKENS,
        perf_shared_tokens=GLM53_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=GLM53_PERF_SEED_BLOCK_TOKENS,
        # Trim the highest and lowest per-wave throughput before averaging.
        trim_perf_waves=True,
    )
    run_pool_ab_case(config, case)


@pytest.mark.e2e_model(GLM53_MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,long_sequence",
    parallel="DP,TP,PCP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm53_flash_pd_mooncake_128k_ssd() -> None:
    """The PD mooncake case on the three-level HBM -> DRAM(segment) -> SSD pool.

    Same engines, oracles and pool placement as ``test_glm53_flash_pd_mooncake_128k``
    on the prefill node; the pool adds mooncake's SSD offload storage tier
    (segment sized from the hit-phase working set, ``--enable_offload`` master,
    SSD -> DRAM prefetch), and the hit sequence decodes two distinct 130K
    pressure prompts between R1 and R2 so R2/R3 only keep the full expected hit
    count when the storage tier serves the spilled pages back. The decode node
    carries the P->D transfer connector only: the pool lives on the prefill
    node, where every watched hit, save and perf number is produced. The runner
    must provide a Mooncake build with SSD support (>= 0.3.11 plus
    kvcache-ai/Mooncake#4272 prefetch; older images skip cleanly) and space on
    the offload root.
    """
    config = ExternalDPConfigLoader.from_mapping(_config_mapping(tier_ssd=True))
    case = PoolABCase(
        case_name="nightly_glm53_flash_pd_mooncake_128k_ssd",
        prompt_tokens=GLM53_PROMPT_TOKENS,
        lcm_block_size=GLM53_LCM_BLOCK_SIZE,
        control_port=GLM53_PD_SSD_CONTROL_PORT,
        # Hybrid checkpoints exist only at block boundaries, so gate the floor.
        hit_lower_bound=True,
        # The pool leg keeps the local prefix cache enabled and resets it per
        # round, exactly like the DRAM-only case above.
        reset_pool_leg_local_cache=True,
        # H3 is exempt; accuracy, hit and perf gates stay on.
        check_output=False,
        token_identity=False,
        perf_prompt_tokens=GLM53_PERF_PROMPT_TOKENS,
        perf_shared_tokens=GLM53_PERF_SHARED_TOKENS,
        perf_seed_block_tokens=GLM53_PERF_SEED_BLOCK_TOKENS,
        trim_perf_waves=True,
        # Tier-3 supplement (PR #24542's pattern): two distinct cold prompts
        # push the shared prefix past the 0.9 eviction watermark into the SSD
        # tier before R2; the settle window waits for mooncake's asynchronous
        # offload write-back.
        pressure_prompts=GLM53_PD_SSD_PRESSURE_PROMPTS,
        pressure_settle_seconds=GLM53_PD_SSD_SETTLE_SECONDS,
        # Looser than the DRAM-only 0.85: spilled pages reload through the
        # storage tier, which costs throughput without being a pool defect.
        throughput_limit=GLM53_PD_SSD_TPUT_LIMIT,
    )
    print(
        f"[kv_pool_ssd] nightly_glm53_flash_pd_mooncake_128k_ssd tier3 sizing: "
        f"segment={GLM53_PD_SSD_SEGMENT}/rank working_set={_PD_SSD_WORKING_SET_MB}MB "
        f"pressure={GLM53_PD_SSD_PRESSURE_PROMPTS} evict_high=0.9 "
        f"ssd_offload_root={GLM53_PD_SSD_OFFLOAD_ROOT}",
        flush=True,
    )
    run_pool_ab_case(config, case)
