# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DeepSeek-V4.1-Flash A5 KV pool case: two-node 1P1D with the mooncake backend and the SSD offload tier.

The single-node DP8 tier-3 sibling of this pattern ran in the PR suite
(#25579, 2026-12-28/30); this case moves the storage-tier coverage onto the
nightly two-node 1P1D deployment: node 0 prefill (DP8 x TP1, DSpark), node 1
decode (DP8 x TP1, DSpark), the pool store on the prefill node only, and the
shared prefix read back from the SSD tier after the DRAM segments evict it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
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

MODEL = os.environ.get("DEEPSEEK_V4_1_FLASH_MODEL_PATH", "deepseek-ai/DeepSeek-V4.1-Flash-1017")

DP_SIZE = 8

# Pool granularity on A5: 16384-token blocks (the single-node DP8 case's value).
LCM_BLOCK_SIZE = 16384
# Hit input: eight whole blocks plus a tail, so the exact hit count is 131072.
PROMPT_TOKENS = 8 * LCM_BLOCK_SIZE + 4
MAX_MODEL_LEN = 132096
# Perf input: two blocks plus a 2/9 tail -> a 90% partial hit, same shape as the
# single-node case.
PERF_PROMPT_TOKENS = 2 * LCM_BLOCK_SIZE + 2 * LCM_BLOCK_SIZE // 9
PERF_SHARED_TOKENS = 2 * LCM_BLOCK_SIZE
PERF_SEED_BLOCK_TOKENS = LCM_BLOCK_SIZE
POOL_SECRET = "8"

# --- Tier-3 (DRAM + SSD) sizing ---------------------------------------------
# Mode A (mooncake_backend): every put also writes a disk replica under the
# offload root, so the spill is on disk from the start. What the pressure
# prompts must cross is the DRAM eviction watermark, which the master
# evaluates against the WHOLE pool: the passing single-node DP8 run of
# 2026-12-30 (512MB segments, eight ranks, watermark 0.25) showed the first
# SSD bytes at ~1.10GB of total allocation and the first evictions at
# ~1.31GB, i.e. the master evicts once the total crosses roughly the
# watermark share of the 4GB aggregate, not per segment. The proxy spreads
# one request per prompt over the eight prefill ranks, and the measured
# payload of one 131K prompt is ~20.3MB (the same run printed 81MB per
# four-prompt round per rank), so R1 plus the default pressure count lands
# at ~1.5GB total - past the observed eviction band with room on both
# sides. The eviction is LRU, so the R1 prefix - the oldest object - is
# what drops to the SSD tier, and R2/R3 must read it back.
SEGMENT = "512MB"
EVICTION_HIGH_WATERMARK_RATIO = 0.25
# Measured pool payload of one 131K prompt (the 2026-12-30 run); recalibrate
# from the run's printed per-round dram_bytes delta if the crossing fails.
PROMPT_MB_DEFAULT = 20
# (1 + 72) prompts x ~20MB = ~1.5GB total, past the observed ~1.0-1.3GB
# eviction band of the 4GB aggregate at the 0.25 watermark.
PRESSURE_PROMPTS_DEFAULT = 72
# Mooncake queues its SSD writes off the put path; the settle window lets the
# disk replica of the last pressure prompts finish before R2 reads.
SETTLE_SECONDS_DEFAULT = 30
OFFLOAD_ROOT_DEFAULT = "/tmp/kv_pool_pd_mooncake_ssd"
# Crossing band, in percent of the TOTAL pool capacity (the basis the master
# uses): above the observed ~25-32% eviction band with margin, below the
# point where the pool rejects puts.
CROSS_PERCENT_RANGE = (34, 80)

KNOB_PROMPT_MB_PER_RANK = "KV_POOL_DSV41_PD_SSD_PROMPT_MB_PER_RANK"
KNOB_PRESSURE_PROMPTS = "KV_POOL_DSV41_PD_SSD_PRESSURE_PROMPTS"
KNOB_SETTLE_SECONDS = "KV_POOL_DSV41_PD_SSD_SETTLE_S"
KNOB_TPUT_LIMIT = "KV_POOL_DSV41_PD_SSD_TPUT_LIMIT"
KNOB_SEGMENT = "KV_POOL_DSV41_PD_SSD_SEGMENT"
KNOB_OFFLOAD_ROOT = "KV_POOL_DSV41_PD_SSD_ROOT"

MB_PER_UNIT = 1024
_SEGMENT_UNIT_MB = (
    ("TB", MB_PER_UNIT * MB_PER_UNIT),
    ("GB", MB_PER_UNIT),
    ("MB", 1),
    ("KB", 1 / MB_PER_UNIT),
    ("B", 1 / (MB_PER_UNIT * MB_PER_UNIT)),
)

# Distinct from the A3 tier-3 case's control port: the two cases never share a
# cluster, but the port also shows up in the log tail of every driver.
CONTROL_PORT = 19561

ENV_COMMON = {
    # Expose the local prefix-cache reset endpoint; the pool leg resets the
    # local cache before every round so a hit must come from the pool.
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_USE_MODELSCOPE": "true",
    "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "PYTHONHASHSEED": "0",
    "VLLM_HOST_IP": "${LOCAL_IP}",
    "ASCEND_RT_VISIBLE_DEVICES": "${VISIBLE_DEVICES}",
    # DP8 settings mirrored from the known-good A5 PD configuration (#28467)
    # and the single-node DP8 case.
    "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
    "HCCL_CONNECT_TIMEOUT": "1200",
    "HCCL_EXEC_TIMEOUT": "2040",
    "VLLM_RPC_TIMEOUT": "3600000",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "30000",
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
}

# Pool-store envs for the prefill node only (the decode node carries no
# store worker): the 950DT in-board full-mesh path for the mooncake store
# and the per-rank SSD offload quotas, both carried over from the passing
# single-node tier-3 case.
PREFILL_POOL_ENVS = {
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.link_priority":"PEER2PEER"}',
    "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
    "MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES": str(20 * 1024**3),
    "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE": str(20 * 1024**3),
    "MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY": "lru",
}

PREFILL_ARGS = [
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
    "--max-model-len",
    str(MAX_MODEL_LEN),
    # 4096 keeps the chunked prefill aligned with the 16384-token pool blocks;
    # DSpark still yields whole reusable blocks.
    "--max-num-batched-tokens",
    "4096",
    "--max-num-seqs",
    "32",
    "--gpu-memory-utilization",
    "0.9",
    "--block-size",
    "128",
    "--engram-config",
    '{"cpu_offload":true,"dp_shared_memory":true}',
    "--quantization",
    "deepseek_v4_fp8",
    "--tokenizer-mode",
    "deepseek_v41",
    "--trust-remote-code",
    "--enable-prefix-caching",
    "--enforce-eager",
    "--speculative-config",
    '{"num_speculative_tokens":5,"method":"dspark"}',
    "--additional-config",
    '{"multistream_overlap_shared_expert":true,"combine_quant_mode":4}',
]

DECODE_ARGS = [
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
    "--max-model-len",
    str(MAX_MODEL_LEN),
    "--max-num-batched-tokens",
    "1024",
    "--max-num-seqs",
    "64",
    "--gpu-memory-utilization",
    "0.92",
    "--block-size",
    "128",
    "--engram-config",
    '{"cpu_offload":true,"dp_shared_memory":true}',
    "--quantization",
    "deepseek_v4_fp8",
    "--tokenizer-mode",
    "deepseek_v41",
    "--trust-remote-code",
    "--async-scheduling",
    "--enable-prefix-caching",
    "--compilation-config",
    '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
    "--speculative-config",
    '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":false}',
    "--additional-config",
    '{"multistream_overlap_shared_expert":true,"combine_quant_mode":4,'
    '"scheduler_config":{"recompute_scheduler_enable":true}}',
]


def _store_connector(role: str) -> dict[str, Any]:
    """AscendStore connector with the mooncake backend; pool layerwise stays off."""
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": {
            "backend": "mooncake",
            "use_layerwise": False,
            "lookup_rpc_port": "1",
        },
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


def _segment_mb(spec: str) -> int:
    """Parse a mooncake segment size such as ``512MB`` or ``1GB`` into MB."""
    text = spec.strip().upper()
    for suffix, unit_mb in _SEGMENT_UNIT_MB:
        if text.endswith(suffix):
            mb = float(text[: -len(suffix)].strip()) * unit_mb
            if mb >= 1:
                return int(mb)
            break
    raise ValueError(f"mooncake segment size {spec!r} must be a positive size such as 512MB or 1GB")


@dataclass(frozen=True)
class PdSsdSizing:
    """Tier-3 pool sizing, read from the ``KV_POOL_DSV41_PD_SSD_*`` knobs."""

    prompt_mb_per_rank: int
    pressure_prompts: int
    settle_seconds: float
    offload_root: str
    throughput_limit: float
    segment: str

    @property
    def total_prompt_mb(self) -> float:
        """Total pool payload of R1 plus the pressure prompts, across the pool."""
        return (1 + self.pressure_prompts) * self.prompt_mb_per_rank

    @property
    def cross_percent(self) -> float:
        """Share of the TOTAL pool capacity the hit-phase working set fills.

        The master evaluates the eviction watermark against the whole
        pool (the 2026-12-30 run), not per segment, so the crossing is
        checked on the same basis.
        """
        return self.total_prompt_mb * 100 / (_segment_mb(self.segment) * DP_SIZE)


def _knob(name: str, default: float | int, cast: Callable[[str], Any]) -> Any:
    """Read one sizing knob, failing with a message that names it."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return cast(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a valid number") from exc


def _pd_ssd_sizing() -> PdSsdSizing:
    """Read the ``KV_POOL_DSV41_PD_SSD_*`` knobs and report the sizing.

    Called from the case so an invalid knob fails this test alone, not the
    collection of the whole module.
    """
    prompt_mb = _knob(KNOB_PROMPT_MB_PER_RANK, PROMPT_MB_DEFAULT, int)
    pressure_prompts = _knob(KNOB_PRESSURE_PROMPTS, PRESSURE_PROMPTS_DEFAULT, int)
    segment = os.environ.get(KNOB_SEGMENT) or SEGMENT
    try:
        sizing = PdSsdSizing(
            prompt_mb_per_rank=prompt_mb,
            pressure_prompts=pressure_prompts,
            settle_seconds=_knob(KNOB_SETTLE_SECONDS, SETTLE_SECONDS_DEFAULT, float),
            offload_root=os.environ.get(KNOB_OFFLOAD_ROOT) or OFFLOAD_ROOT_DEFAULT,
            throughput_limit=_knob(KNOB_TPUT_LIMIT, TIER3_THROUGHPUT_LIMIT, float),
            segment=segment,
        )
        cross_percent = sizing.cross_percent
    except ValueError as exc:
        raise ValueError(f"{KNOB_SEGMENT}: {exc}") from exc
    print(
        f"[kv_pool_ssd] tier3 sizing: segment={sizing.segment}/rank "
        f"prompts={1 + sizing.pressure_prompts} pressure={sizing.pressure_prompts} "
        f"total={sizing.total_prompt_mb:.0f}MB cross={cross_percent:.1f}% "
        f"evict_high={EVICTION_HIGH_WATERMARK_RATIO} "
        f"ssd_offload_root={sizing.offload_root}",
        flush=True,
    )
    # A payload estimate that no longer matches the deployment moves the
    # crossing the same way a mismatched segment does: below the eviction
    # point the pressure prompts never evict the prefix and the storage-tier
    # gate fails; at the top of the segment the pool rejects further puts.
    low, high = CROSS_PERCENT_RANGE
    if not low <= cross_percent < high:
        print(
            f"[kv_pool_ssd] tier3 sizing WARNING: the working set "
            f"({sizing.total_prompt_mb:.0f}MB over {DP_SIZE} x {sizing.segment} segments) reaches "
            f"{cross_percent:.1f}% of the total pool; the master's "
            f"eviction_high_watermark_ratio is {EVICTION_HIGH_WATERMARK_RATIO}, so the pressure "
            f"prompts may not evict the shared prefix. Recalibrate {KNOB_PROMPT_MB_PER_RANK}, "
            f"{KNOB_PRESSURE_PROMPTS} or {KNOB_SEGMENT}.",
            flush=True,
        )
    return sizing


def _kv_pool_mapping(sizing: PdSsdSizing) -> dict[str, Any]:
    """Mooncake pool block with the SSD offload storage tier."""
    return {
        "type": "mooncake",
        "master_port": 5008,
        "metrics_port": 8008,
        # The master must advertise offload availability or every worker's
        # disk-segment mount fails with UNABLE_OFFLOAD (the single-node tier-3
        # case carries the same flag).
        "master_extra_args": ["--enable_offload=true"],
        # Lowered eviction watermark: the crossing stays within reach of the
        # default pressure count (see the sizing note next to the tier-3
        # constants). Plumbed as a mapping field so the harness replaces its
        # own default flag instead of relying on a duplicate-flag override.
        "eviction_high_watermark_ratio": EVICTION_HIGH_WATERMARK_RATIO,
        "config": {
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "global_segment_size": sizing.segment,
            "local_buffer_size": "512MB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
            # SSD offload "Mode A" (mooncake_backend): every contributing rank
            # writes into its own rank_<id> subdirectory under this root; the
            # external-DP mooncake manager creates and probes the root on both
            # nodes before any rank starts.
            "enable_ssd_offload": True,
            "ssd_offload_path": sizing.offload_root,
            # The SSD -> DRAM prefetch on exists checks is what makes the SSD
            # read path usable (kvcache-ai/Mooncake#4272); the cooldown and
            # dedup knobs match the validated tier-3 configurations.
            "enable_ssd_prefetch": True,
            "ssd_prefetch_cooldown_sec": 5,
            "ssd_prefetch_dedup_ttl_sec": 30,
        },
    }


def _config_mapping(sizing: PdSsdSizing) -> dict[str, Any]:
    """Two-node 1P1D: node 0 prefill (DP8 x TP1), node 1 decode (DP8 x TP1)."""
    hosts = os.environ.get("KV_POOL_CLUSTER_HOSTS", "")
    cluster_hosts = [host for host in hosts.split(",") if host] or None
    envs = dict(ENV_COMMON)
    return {
        "test_name": "DeepSeek-V4.1-Flash-A5-PD-Mooncake-KVPool-SSD",
        "model": MODEL,
        "num_nodes": 2,
        "npu_per_node": 8,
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
                "dp_size": DP_SIZE,
                "dp_size_local": DP_SIZE,
                "dp_rank_start": 0,
                "tp_size": 1,
                "dp_address": "${NODE_0_IP}",
            },
            {
                "node_index": 1,
                "port_start": 9900,
                "dp_rpc_port": 12325,
                "dp_size": DP_SIZE,
                "dp_size_local": DP_SIZE,
                "dp_rank_start": 0,
                "tp_size": 1,
                "dp_address": "${NODE_1_IP}",
            },
        ],
        "kv_pool": _kv_pool_mapping(sizing),
        "templates": [
            {
                "node_index": 0,
                "envs": {**envs, **PREFILL_POOL_ENVS},
                "server_cmd_template": [
                    *PREFILL_ARGS,
                    "--kv-transfer-config",
                    _transfer_config("kv_producer", "26680"),
                ],
            },
            {
                "node_index": 1,
                "envs": dict(envs),
                "server_cmd_template": [
                    *DECODE_ARGS,
                    "--kv-transfer-config",
                    # The case pools on the prefill node only: a store on the
                    # decode node would neither look up nor write
                    # (``kv_consumer`` with the lookup disabled).
                    _transfer_config("kv_consumer", "26580", pool_store=False),
                ],
            },
        ],
        "benchmarks": {},
    }


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,dspark",
    parallel="DP,TP",
    deploy="pd_disaggregation",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_a5_pd_mooncake_ssd_offload_readback() -> None:
    """The 1P1D mooncake case on the three-level HBM -> DRAM(segment) -> SSD pool.

    The two-node deployment keeps its engines and the load-balance proxy, and
    the pool store lives on the prefill node, where every watched hit, save
    and perf number is produced; the decode node carries the P->D transfer
    connector only. The pool adds mooncake's SSD offload storage tier (Mode A
    disk replicas, ``--enable_offload`` master, lowered eviction watermark,
    SSD -> DRAM prefetch), and the hit sequence decodes distinct cold prompts
    between R1 and R2 so R2/R3 only keep the full expected hit count when the
    storage tier serves the prefix back after the DRAM eviction. The pool leg
    only passes when the storage tier took part in this leg: an offload
    completed before R2, and the master served or promoted SSD objects during
    R2/R3. The runner must provide a Mooncake build with SSD support
    (>= 0.3.11 plus kvcache-ai/Mooncake#4272 prefetch) and space on the
    offload root.
    """
    # Sizing, and the validation of its knobs, happens here rather than at
    # import so that an invalid knob value fails this case alone.
    sizing = _pd_ssd_sizing()
    config = ExternalDPConfigLoader.from_mapping(_config_mapping(sizing))
    case = PoolABCase(
        case_name="nightly_dsv41_flash_a5_pd_mooncake_ssd",
        prompt_tokens=PROMPT_TOKENS,
        lcm_block_size=LCM_BLOCK_SIZE,
        control_port=CONTROL_PORT,
        secret=POOL_SECRET,
        # Hybrid checkpoints exist only at block boundaries, so gate the floor.
        hit_lower_bound=True,
        # The pool leg keeps the local prefix cache enabled and resets it per round.
        reset_pool_leg_local_cache=True,
        # H3 is exempt (DSpark's speculative verify can shift tokens); the
        # answer-secret check stays on for every round.
        check_output=False,
        token_identity=False,
        perf_prompt_tokens=PERF_PROMPT_TOKENS,
        perf_shared_tokens=PERF_SHARED_TOKENS,
        perf_seed_block_tokens=PERF_SEED_BLOCK_TOKENS,
        trim_perf_waves=True,
        # Tier-3 supplement: distinct cold prompts evict the shared prefix
        # from the DRAM segment before R2; the settle window waits for
        # mooncake's asynchronous disk replica writes.
        pressure_prompts=sizing.pressure_prompts,
        pressure_settle_seconds=sizing.settle_seconds,
        # The storage tier must have been written before R2 and read during
        # R2/R3 of this leg; see the case docstring.
        require_storage_tier_io=True,
        # Looser than the two-tier limit: spilled pages reload through the
        # storage tier, which costs throughput without being a pool defect.
        throughput_limit=sizing.throughput_limit,
    )
    run_pool_ab_case(config, case)
