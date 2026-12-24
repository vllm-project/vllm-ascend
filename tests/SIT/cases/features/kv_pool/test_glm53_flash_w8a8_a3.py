# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""GLM-5.3-Flash W8A8 A3 KV pool case: two-node PD with the mooncake backend (DRAM and DRAM+SSD tiers)."""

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

GLM53_MODEL = os.environ.get("GLM53_FLASH_PD_MODEL_PATH", "Eco-Tech/GLM-5.3-Flash-w8a8")

# Pool transfer granularity on A3: 1152-token blocks.
GLM53_LCM_BLOCK_SIZE = 1152
# Accuracy/hit input: ~130K tokens aligned to the prefill chunk.
GLM53_PROMPT_TOKENS = 130180
GLM53_CONTROL_PORT = 19558
# The secret number both cases plant in the shared prefix. The PD harness
# default that the DRAM-only case used before was 7391. Both cases now plant
# the single digit that the other KV pool watches in the repository use, so
# that the continuation the model has to produce is one token, and so that
# the two cases differ in the storage tier alone. The answer check is the
# shared one and is unchanged.
GLM53_POOL_SECRET = "8"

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
# The hit sequence decodes PD_SSD_PRESSURE_PROMPTS_DEFAULT distinct 130K cold
# prompts between R1 and R2. The DRAM segment is sized from the hit-phase
# working set so that R1 plus the pressure prompts cross the master's
# eviction_high_watermark_ratio (0.9, the harness default) during the last
# pressure prompt: the shared prefix - the LRU victim set - spills to the SSD
# tier, and R2/R3 keep the full expected hit count only when the storage tier
# serves the spilled pages back.
#
# Pool topology: both cases attach the pool store on the prefill node only;
# the decode node keeps the P->D push connector alone. A store on the decode
# node would neither look up nor write (``kv_consumer`` with the lookup
# disabled), so the pool holds exactly the prefill ranks' segments and the
# per-rank sizing below describes the whole pool. Without a store on the
# decode node there is also no ``kv_consumer`` pool worker there, the role
# that needs HDK 26.1.0 or later on non-A5 devices (#25842), so both cases run
# on the A3 nightly runners before that HDK. #26417 took the DRAM-only entry
# out of the nightly matrix for that gate; this returns it on the prefill-only
# pool, trading away the case's decode-side pooling coverage until the runners
# are upgraded.
#
# Pool payload of one 130K prompt per prefill rank. Each prefill rank
# registers its whole unified KV cache with the pool: 67 layer regions at 528
# bytes per token (the pool worker's startup log on this deployment), about
# 35 KB per token, so one prompt holds up to 4.4 GiB per rank. That is the
# default. An earlier planning estimate of 2.4 GB left room for only 1.6
# prompts per segment: the nightly runs of 2026-12-23 filled the pool during
# the pressure prompts, evicted most of the shared prefix, and answered
# wrongly in R2. The default is an upper bound; the run prints the measured
# payload on its "R1" storage-tier line, so lower the knob to that number if
# the pool then stays short of the eviction watermark and the storage-tier
# gate reports that nothing was offloaded. Sixteen prefill ranks mount the
# segment, about 224 GiB of host memory with the default sizing. After the hit
# phase the perf phase
# writes further prompts and the pool evicts by least-recent use; the shared
# prefix is touched by every wave, so what it evicts then are the old unique
# tails (PR #24542 saw the same phase stay flat on the Qwen3.8 tier-3 case).
# The knobs are read, and the segment derived from them, when the case runs
# (``_pd_ssd_sizing``), not at import: an invalid knob value then fails this case
# with a message naming the knob instead of aborting the collection of the
# whole module.
PERCENT = 100
MB_PER_UNIT = 1024
PD_SSD_POOL_BYTES_PER_TOKEN = 67 * 528
PD_SSD_PROMPT_MB_PER_RANK_DEFAULT = -(-GLM53_PROMPT_TOKENS * PD_SSD_POOL_BYTES_PER_TOKEN // (MB_PER_UNIT * MB_PER_UNIT))
PD_SSD_PRESSURE_PROMPTS_DEFAULT = 2
# Settle window after the pressure prompts: mooncake queues its SSD offload
# writes off the put path, so the disk replica needs the window before R2
# reads the prefix back (the A2 GLM tier-3 cases settle 30s).
PD_SSD_SETTLE_SECONDS_DEFAULT = 30
# Root of the SSD offload tier: every prefill rank writes into its own
# rank_<id> subdirectory under it. The mooncake manager creates the root and
# removes what an earlier leg left in those subdirectories before any rank
# starts. Point it at a host-visible mount to inspect what lands on the device.
PD_SSD_OFFLOAD_ROOT_DEFAULT = "/tmp/kv_pool_pd_mooncake_ssd"
# Share of one prefill rank's mounted segment that the hit-phase working set
# is meant to fill: the middle of the band between the master's 0.9 eviction
# watermark and a full segment, so that the pressure prompts cross the
# watermark during the last one with room on both sides. Segments mount in
# whole GiB, so the achieved share lies next to this value; the run checks it
# against PD_SSD_CROSS_PERCENT_RANGE.
PD_SSD_TARGET_CROSS_PERCENT = 94
# Crossing band, in percent of the segment, that the sizing is expected to
# land in: the 0.9 watermark with a point of margin on each side.
PD_SSD_CROSS_PERCENT_RANGE = (91, 100)
# Mooncake segment units, in MiB.
_PD_SSD_SEGMENT_UNIT_MB = (
    ("TB", MB_PER_UNIT * MB_PER_UNIT),
    ("GB", MB_PER_UNIT),
    ("MB", 1),
    ("KB", 1 / MB_PER_UNIT),
    ("B", 1 / (MB_PER_UNIT * MB_PER_UNIT)),
)

KNOB_PROMPT_MB_PER_RANK = "KV_POOL_GLM53_PD_SSD_PROMPT_MB_PER_RANK"
KNOB_PRESSURE_PROMPTS = "KV_POOL_GLM53_PD_SSD_PRESSURE_PROMPTS"
KNOB_SETTLE_SECONDS = "KV_POOL_GLM53_PD_SSD_SETTLE_S"
KNOB_TPUT_LIMIT = "KV_POOL_GLM53_PD_SSD_TPUT_LIMIT"
KNOB_SEGMENT = "KV_POOL_GLM53_PD_SSD_SEGMENT"
KNOB_OFFLOAD_ROOT = "KV_POOL_GLM53_PD_SSD_ROOT"


@dataclass(frozen=True)
class PdSsdSizing:
    """Tier-3 pool sizing of the SSD case, read from the ``KV_POOL_GLM53_PD_SSD_*`` knobs."""

    prompt_mb_per_rank: int
    pressure_prompts: int
    settle_seconds: float
    offload_root: str
    throughput_limit: float
    # Mooncake segment size per prefill rank: derived from the working set,
    # or the ``KV_POOL_GLM53_PD_SSD_SEGMENT`` override.
    segment: str

    @property
    def working_set_mb(self) -> int:
        """Pool payload of the shared prefix plus the pressure prompts, per prefill rank."""
        return self.prompt_mb_per_rank * (1 + self.pressure_prompts)

    @property
    def cross_percent(self) -> float:
        """Share of one prefill rank's segment that the hit-phase working set fills."""
        return self.working_set_mb * PERCENT / _pd_ssd_segment_mb(self.segment)


def _pd_ssd_segment_mb(spec: str) -> int:
    """Parse a mooncake segment size such as ``7579MB`` or ``8GB`` into MB."""
    text = spec.strip().upper()
    for suffix, unit_mb in _PD_SSD_SEGMENT_UNIT_MB:
        if text.endswith(suffix):
            mb = float(text[: -len(suffix)].strip()) * unit_mb
            if mb >= 1:
                return int(mb)
            break
    raise ValueError(f"mooncake segment size {spec!r} must be a positive size such as 7579MB or 8GB")


def _pd_ssd_number(name: str, default: float | int, cast: Callable[[str], Any]) -> Any:
    """Read one sizing knob, failing with a message that names it."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return cast(raw)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a valid number") from exc


def _pd_ssd_segment_gb(working_set_mb: int) -> int:
    """Whole GiB whose mounted size brings the working set closest to the target share.

    The store mounts whole GiB: a 7579MB segment was mounted as 7 GiB (the
    worker log of the 2026-12-23 runs shows the target and the mounted size),
    so the segment is chosen in the unit that is actually mounted.
    """
    exact_gb = working_set_mb * PERCENT / (PD_SSD_TARGET_CROSS_PERCENT * MB_PER_UNIT)
    return max(1, int(exact_gb + 0.5))


def _pd_ssd_sizing() -> PdSsdSizing:
    """Read the ``KV_POOL_GLM53_PD_SSD_*`` knobs, derive the segment and report the sizing.

    Called from the case so that nothing here can break the collection of the
    module. A knob that is not a number, or a segment override that does not
    parse, raises ``ValueError`` naming the knob.
    """
    prompt_mb = _pd_ssd_number(KNOB_PROMPT_MB_PER_RANK, PD_SSD_PROMPT_MB_PER_RANK_DEFAULT, int)
    pressure_prompts = _pd_ssd_number(KNOB_PRESSURE_PROMPTS, PD_SSD_PRESSURE_PROMPTS_DEFAULT, int)
    derived_segment_gb = _pd_ssd_segment_gb(prompt_mb * (1 + pressure_prompts))
    try:
        sizing = PdSsdSizing(
            prompt_mb_per_rank=prompt_mb,
            pressure_prompts=pressure_prompts,
            settle_seconds=_pd_ssd_number(KNOB_SETTLE_SECONDS, PD_SSD_SETTLE_SECONDS_DEFAULT, float),
            offload_root=os.environ.get(KNOB_OFFLOAD_ROOT) or PD_SSD_OFFLOAD_ROOT_DEFAULT,
            throughput_limit=_pd_ssd_number(KNOB_TPUT_LIMIT, TIER3_THROUGHPUT_LIMIT, float),
            segment=os.environ.get(KNOB_SEGMENT) or f"{derived_segment_gb}GB",
        )
        cross_percent = sizing.cross_percent
    except ValueError as exc:
        raise ValueError(f"{KNOB_SEGMENT}: {exc}") from exc
    print(
        f"[kv_pool_ssd] tier3 sizing: segment={sizing.segment}/rank "
        f"working_set={sizing.working_set_mb}MB pressure={sizing.pressure_prompts} "
        f"cross={cross_percent:.1f}% evict_high=0.9 ssd_offload_root={sizing.offload_root}",
        flush=True,
    )
    # A payload estimate that no longer matches the deployment collapses the
    # crossing the same way a mismatched segment does: below the watermark the
    # pressure prompts spill nothing and the storage tier stays idle (the
    # storage-tier gate of the case then fails); at or above the full segment
    # the pool rejects further puts. Say it here rather than leaving the
    # sizing line to be misread.
    low, high = PD_SSD_CROSS_PERCENT_RANGE
    if not low <= cross_percent < high:
        print(
            f"[kv_pool_ssd] tier3 sizing WARNING: the {pressure_prompts + 1}-prompt working set "
            f"({sizing.working_set_mb}MB) reaches {cross_percent:.1f}% of the {sizing.segment} segment; "
            f"the master's eviction_high_watermark_ratio is 0.9, so the pressure prompts may not spill "
            f"(or the segment may overflow). Recalibrate {KNOB_PROMPT_MB_PER_RANK}, "
            f"{KNOB_PRESSURE_PROMPTS} or {KNOB_SEGMENT}.",
            flush=True,
        )
    return sizing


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


def _kv_pool_mapping(tier_ssd: bool = False, sizing: PdSsdSizing | None = None) -> dict[str, Any]:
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
    if sizing is None:
        raise ValueError("the tier-3 pool block needs the sizing that _pd_ssd_sizing() returns")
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
            "global_segment_size": sizing.segment,
            # SSD offload "Mode A" (mooncake_backend): every contributing
            # rank writes into its own rank_<id> subdirectory under this root;
            # the external-DP mooncake manager creates and probes the root on
            # both nodes before any rank starts.
            "enable_ssd_offload": True,
            "ssd_offload_path": sizing.offload_root,
            # The SSD -> DRAM prefetch on exists checks is what makes the SSD
            # read path usable (kvcache-ai/Mooncake#4272); the cooldown and
            # dedup knobs match the validated one-card tier-3 configuration.
            "enable_ssd_prefetch": True,
            "ssd_prefetch_cooldown_sec": 5,
            "ssd_prefetch_dedup_ttl_sec": 30,
        },
    }


def _config_mapping(tier_ssd: bool = False, sizing: PdSsdSizing | None = None) -> dict[str, Any]:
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
        "kv_pool": _kv_pool_mapping(tier_ssd, sizing),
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
                    # Both cases pool on the prefill node only; see the pool
                    # topology note next to the tier-3 constants.
                    _transfer_config("kv_consumer", "26580", pool_store=False),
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
        secret=GLM53_POOL_SECRET,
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
    node, where every watched hit, save and perf number is produced. The pool
    leg only passes when the storage tier took part in this leg: an offload
    completed before R2, and the master served or promoted SSD objects during
    R2/R3. A hit count that a DRAM-only run could have produced is not enough.
    The runner must provide a Mooncake build with SSD support (>= 0.3.11 plus
    kvcache-ai/Mooncake#4272 prefetch; older images skip cleanly) and space on
    the offload root.
    """
    # Sizing, and the validation of its knobs, happens here rather than at
    # import so that an invalid knob value fails this case alone.
    sizing = _pd_ssd_sizing()
    config = ExternalDPConfigLoader.from_mapping(_config_mapping(tier_ssd=True, sizing=sizing))
    case = PoolABCase(
        case_name="nightly_glm53_flash_pd_mooncake_128k_ssd",
        prompt_tokens=GLM53_PROMPT_TOKENS,
        lcm_block_size=GLM53_LCM_BLOCK_SIZE,
        control_port=GLM53_PD_SSD_CONTROL_PORT,
        secret=GLM53_POOL_SECRET,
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
        # Tier-3 supplement (PR #24542's pattern): distinct cold prompts push
        # the shared prefix past the 0.9 eviction watermark into the SSD tier
        # before R2; the settle window waits for mooncake's asynchronous
        # offload write-back.
        pressure_prompts=sizing.pressure_prompts,
        pressure_settle_seconds=sizing.settle_seconds,
        # The storage tier must have been written before R2 and read during
        # R2/R3 of this leg; see the case docstring.
        require_storage_tier_io=True,
        # Looser than the DRAM-only 0.85: spilled pages reload through the
        # storage tier, which costs throughput without being a pool defect.
        throughput_limit=sizing.throughput_limit,
    )
    run_pool_ab_case(config, case)
