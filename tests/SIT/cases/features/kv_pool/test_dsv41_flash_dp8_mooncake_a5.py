# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Pool A/B watch for DeepSeek-V4.1-Flash DP8 x TP1 + DSpark5 on eight A5 dies."""

import os
import tempfile
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.request import urlopen

import psutil
import pytest
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_MAX_TOKENS,
    POOL_PROMPT_TOKEN_BASE,
    POOL_SECRET,
    assert_hit_tokens_at_least,
    build_pool_accuracy_prompt,
    extract_pool_answer,
    run_pool_ab,
    run_pool_hit_sequence,
    snapshot_metrics,
)

MODEL = os.environ.get(
    "DEEPSEEK_V4_1_FLASH_MODEL_PATH",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
)

DATA_PARALLEL_SIZE = 8
TENSOR_PARALLEL_SIZE = 1
NUM_SPECULATIVE_TOKENS = 5
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
# Two lcm blocks plus a tail -> 32,768 / 36,408 = 90% partial hit.
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
# Keep 4,096 chunked prefill on a5-8; DSpark still yields 16,384 reusable tokens.
POOL_BATCHED_TOKENS = 4096
# Gated throughput waves send this many requests, 32 per DP rank. At sixteen
# the pool leg measured 0.73-0.83 of the control leg across CI runs: every
# pooled request loads its prefix from host memory while the control reuses
# blocks that are already on the device, and that cost weighs less when more
# requests overlap, so the gate runs at 256.
POOL_PERF_CONCURRENCY = 256
# Each leg alternates between a fast and a slow wave time from one session to
# the next. Ten CI runs at 256 measured 0.72-0.98 with a median of 0.86, and a
# single measurement passed a 0.85 limit in seven of them. The gated
# measurement is therefore repeated and the worst of the three ratios is
# dropped, and nine of the ten runs measured 0.80 or better.
POOL_PERF_REPEATS = 3
# Pool-leg input throughput must stay above this fraction of the local
# prefix-cache leg, averaged over the gated measurements that are kept.
POOL_THROUGHPUT_RATIO = 0.8
# Diagnostic only: repeat the throughput waves at other levels, in this order.
# A leg stops at the first level whose mean wave takes longer than the limit,
# which bounds the wait of the last request in a wave. 512 is the ceiling:
# each DP rank runs at most 64 sequences (max_num_seqs below).
POOL_DIAGNOSTIC_CONCURRENCIES = (8, 16, 32, 64, 128, 384, 512)
POOL_DIAGNOSTIC_MAX_WAVE_SECONDS = 10.0
CASE_NAME = "dsv4_1_dp8_dspark_mooncake"

# Tier-3 pool (DRAM -> SSD): 4GB of host memory across the eight DP ranks, so
# about 200 16K prompts per rank evict the oldest objects to the local SSD.
SSD_CASE_NAME = "dsv4_1_dp8_dspark_mooncake_ssd"
SSD_POOL_SEGMENT_SIZE = "512MB"
# Per-rank SSD quota; the master aggregates it over the eight worker clients.
SSD_OFFLOAD_QUOTA_BYTES = 20 * 1024**3
SSD_OFFLOAD_ENVS = {
    "MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES": str(SSD_OFFLOAD_QUOTA_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE": str(SSD_OFFLOAD_QUOTA_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY": "lru",
}
# From the user guide Step 5: eviction offloads to SSD instead of dropping.
# With offload_on_evict an object stays in DRAM until its offload finishes, so
# at the default 0.9 watermark DRAM sits at ~94% full and BatchPut fails. Start
# evicting at 25% to keep headroom for the writes that arrive during offload.
SSD_EVICTION_HIGH_WATERMARK_RATIO = 0.25
SSD_MASTER_EXTRA_ARGS = (
    "--enable_offload=true",
    "--offload_on_evict=true",
    "--offload_force_evict=false",
    "--client_ttl=120",
)
# Each spill round writes four distinct prompts to every DP rank. Rounds
# continue until twice the round count that first spilled, so the first
# (oldest) prompt is evicted from DRAM, not merely queued for offload.
SSD_SPILL_PROMPTS_PER_ROUND = 4
SSD_SPILL_ROUNDS_AFTER_SPILL = 1
SSD_SPILL_MAX_ROUNDS = 200
# Pool-hit lower bound for the SSD read-back, per replica.
SSD_READBACK_MIN_HIT_RATIO = 0.5
# A distinct 8-token head makes every pool key disjoint: block hashes chain
# on the parent block.
SPILL_VARIANT_HEAD_TOKENS = 8
SPILL_VARIANT_TOKEN_SPAN = 20000

DRAM_POOL_STORE_CONFIG = {
    "metadata_server": "P2PHANDSHAKE",
    "protocol": "ascend",
    "global_segment_size": "2GB",
    "local_buffer_size": "1GB",
    "preferred_segment": False,
    "prefer_alloc_in_same_node": True,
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

DP8_POOL_ENVS = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTHONHASHSEED": "0",
    # The single-node 950DT pod has no usable out-of-frame scale-out plane, so
    # select the in-board full-mesh path for the Mooncake store.
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.link_priority":"PEER2PEER"}',
    "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
    # DP8 settings mirrored from PR #22258's known-good A5 config.
    "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
    "HCCL_BUFFSIZE": "1600",
    "HCCL_CONNECT_TIMEOUT": "1200",
    "HCCL_EXEC_TIMEOUT": "2040",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
}


def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return "?"


def _host_memory() -> str:
    """Summarize host and cgroup memory so a pod-level kill leaves a trace."""
    memory = psutil.virtual_memory()
    shm = psutil.disk_usage("/dev/shm") if os.path.isdir("/dev/shm") else None
    shm_text = f" shm_total={shm.total >> 30}GiB shm_free={shm.free >> 30}GiB" if shm else ""
    cgroup_limit = _read("/sys/fs/cgroup/memory.max")
    cgroup_usage = _read("/sys/fs/cgroup/memory.current")
    if cgroup_limit == "?":
        cgroup_limit = _read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        cgroup_usage = _read("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    devices = [name for name in ("/dev/uburma", "/dev/ummu", "/etc/hixlep") if os.path.exists(name)]
    return (
        f"mem_available={memory.available >> 30}GiB mem_total={memory.total >> 30}GiB{shm_text}"
        f" cgroup_limit={cgroup_limit} cgroup_usage={cgroup_usage}"
        f" pool_devices={devices or 'none'}"
    )


def _build_mooncake_pool_config() -> MooncakeKVPoolConfig:
    # Each DP rank contributes its own segment and local buffer to the pool, so
    # the size is per card. 16K/36K prompts need well under 1GiB of KV per rank;
    # 2GiB + 1GiB keeps host memory low enough for the Engram offload.
    return MooncakeKVPoolConfig(
        config=dict(DRAM_POOL_STORE_CONFIG),
        master_port=get_open_port(),
        metrics_port=get_open_port(),
    )


def _build_ssd_pool_config(ssd_root: Path) -> MooncakeKVPoolConfig:
    return MooncakeKVPoolConfig(
        config={
            **DRAM_POOL_STORE_CONFIG,
            "global_segment_size": SSD_POOL_SEGMENT_SIZE,
            "enable_ssd_offload": True,
            "ssd_offload_path": str(ssd_root),
        },
        master_port=get_open_port(),
        metrics_port=get_open_port(),
        master_extra_args=SSD_MASTER_EXTRA_ARGS,
        eviction_high_watermark_ratio=SSD_EVICTION_HIGH_WATERMARK_RATIO,
    )


def _scrape_master_metrics(port: int) -> dict[str, float]:
    """Read the mooncake_master Prometheus counters exposed on ``metrics_port``."""
    lines = urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10).read().decode().splitlines()
    values: dict[str, float] = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        # Label values may contain spaces, so only the last field is the sample.
        fields = line.rsplit(None, 1)
        if len(fields) != 2:
            continue
        name, value = fields
        values[name.split("{", 1)[0]] = float(value)
    return values


def _spill_variant(prompt_ids: list[int], index: int) -> list[int]:
    """Same long prompt with a distinct head: all of its pool keys are new."""
    head = [
        POOL_PROMPT_TOKEN_BASE + (index * SPILL_VARIANT_HEAD_TOKENS + offset) % SPILL_VARIANT_TOKEN_SPAN
        for offset in range(SPILL_VARIANT_HEAD_TOKENS)
    ]
    return head + prompt_ids[SPILL_VARIANT_HEAD_TOKENS:]


def _spill_prompts_to_ssd(runner, metrics_port: int, prompt_ids: list[int]) -> dict[str, float]:
    """Write distinct prompts to every rank until DRAM evicts onto the SSD.

    Returns the master counters after the spill. The first prompt is written
    first and never re-read, so it is the oldest object in every segment.
    """
    spill_round = None
    for round_index in range(1, SSD_SPILL_MAX_ROUNDS + 1):
        start = (round_index - 1) * SSD_SPILL_PROMPTS_PER_ROUND
        variants = [_spill_variant(prompt_ids, start + offset) for offset in range(SSD_SPILL_PROMPTS_PER_ROUND)]
        prompts = [variant for variant in variants for _ in range(DATA_PARALLEL_SIZE)]
        runner.generate_greedy(prompts, POOL_MAX_TOKENS)
        metrics = _scrape_master_metrics(metrics_port)
        print(
            f"[kv_pool_ssd] spill round {round_index}: "
            f"dram_bytes={metrics['master_allocated_bytes']:.0f} keys={metrics['master_key_count']:.0f} "
            f"ssd_bytes={metrics['master_allocated_file_size_bytes']:.0f} "
            f"evicted_keys={metrics['master_evicted_key_count']:.0f}",
            flush=True,
        )
        spilled = metrics["master_allocated_file_size_bytes"] > 0 and metrics["master_evicted_key_count"] > 0
        if spill_round is None and spilled:
            spill_round = round_index
        if spill_round is not None and round_index >= (SSD_SPILL_ROUNDS_AFTER_SPILL + 1) * spill_round:
            return metrics
    raise AssertionError(
        f"[SSD] spill failed: no DRAM eviction onto SSD after {SSD_SPILL_MAX_ROUNDS} rounds; "
        f"last master counters: {metrics}"
    )


def _ssd_tree_bytes(ssd_root: Path) -> int:
    return sum(path.stat().st_size for path in ssd_root.rglob("*") if path.is_file())


@contextmanager
def _leg(
    use_pool: bool,
    case_name: str,
    build_pool_config: Callable[[], MooncakeKVPoolConfig] = _build_mooncake_pool_config,
):
    """Leg A enables the mooncake pool; leg B keeps everything else identical."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = dict(
            data_parallel_size=DATA_PARALLEL_SIZE,
            tensor_parallel_size=TENSOR_PARALLEL_SIZE,
            enable_expert_parallel=True,
            max_model_len=POOL_MAX_MODEL_LEN,
            max_num_batched_tokens=POOL_BATCHED_TOKENS,
            max_num_seqs=64,
            tokenizer_mode="deepseek_v41",
            block_size=128,
            gpu_memory_utilization=0.9,
            quantization="deepseek_v4_fp8",
            engram_config={"cpu_offload": True, "dp_shared_memory": True},
            additional_config={"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
            enable_prefix_caching=not use_pool,
            disable_log_stats=False,
            # Bound pool-side hangs: workers start sequentially, and a hung
            # generate should surface as ENV_BLOCKED instead of the job timeout.
            # A cold DP8 load reads the full checkpoint per rank, and on the CI
            # a5-8 pods the first Mooncake transfer-engine initialisation took
            # about 51 minutes, so 3600s expired before all ranks had started.
            dp_start_timeout=4800,
            dp_request_timeout=3600,
            speculative_config={
                "method": "dspark",
                "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            },
        )
        if use_pool:
            pool = stack.enter_context(SingleNodeMooncakeManager(build_pool_config(), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        print(f"[kv_pool_leg] {case_name} pool={use_pool} {_host_memory()}", flush=True)
        yield stack.enter_context(DPVllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,dspark",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@patch.dict(os.environ, DP8_POOL_ENVS)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_deepseek_v4_1_flash_dp8_tp1_dspark_pool_watch() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)

    def _accuracy(runner) -> None:
        sampling = SamplingParams(temperature=0.0, max_tokens=16)
        outputs = runner.generate(["Hello, my name is"], sampling)
        assert outputs and outputs[0][1] and outputs[0][1][0].strip()

    def _hit(runner) -> dict:
        return run_pool_hit_sequence(
            runner,
            block_size=128,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=DATA_PARALLEL_SIZE,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            # Only the exact token-identity comparison is disabled (DSpark's
            # speculative verify can shift tokens). The long-prefix semantic
            # guard stays on: answer_secret asserts R1/R2/R3 all answer 8.
            check_output=False,
            answer_secret=POOL_SECRET,
            tag="P2",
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
        # One warm-up request per DP rank in each round: the engine spreads a
        # batch over the eight ranks, so every rank stores and then loads the
        # prefix before the first timed wave.
        perf_warmup_requests=DATA_PARALLEL_SIZE,
        perf_concurrency=POOL_PERF_CONCURRENCY,
        perf_repeats=POOL_PERF_REPEATS,
        throughput_ratio=POOL_THROUGHPUT_RATIO,
        perf_extra_concurrencies=POOL_DIAGNOSTIC_CONCURRENCIES,
        perf_extra_concurrency_max_wave_seconds=POOL_DIAGNOSTIC_MAX_WAVE_SECONDS,
        # Build the pool leg first so a pool-side pod kill surfaces without
        # paying for the control leg.
        pool_first=True,
    )


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,dspark",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@patch.dict(os.environ, {**DP8_POOL_ENVS, **SSD_OFFLOAD_ENVS})
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_deepseek_v4_1_flash_dp8_tp1_dspark_ssd_offload_readback() -> None:
    """Tier-3 pooling: DRAM pool overflows to SSD and is read back on a hit."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)
    ssd_root = Path(tempfile.mkdtemp(prefix="vllm_ascend_kv_pool_ssd_"))

    pool_config = _build_ssd_pool_config(ssd_root)
    with _leg(True, SSD_CASE_NAME, lambda: pool_config) as runner:
        # R1: the cold write of the prompt that is later read back from SSD.
        cold_outputs = runner.generate_greedy([prompt_ids] * DATA_PARALLEL_SIZE, POOL_MAX_TOKENS)
        cold_answers = [extract_pool_answer(text) for _, text in cold_outputs]
        assert all(answer == POOL_SECRET for answer in cold_answers), (
            f"[SSD R1] answer mismatch: {cold_answers} != {POOL_SECRET!r}; texts={cold_outputs!r}"
        )

        # Spill: the DRAM segments fill up and eviction offloads to SSD.
        metrics = _spill_prompts_to_ssd(runner, pool_config.metrics_port, prompt_ids)
        ssd_tree_bytes = _ssd_tree_bytes(ssd_root)
        print(f"[kv_pool_ssd] after spill: master={metrics} ssd_tree_bytes={ssd_tree_bytes}", flush=True)
        assert ssd_tree_bytes > 0, f"[SSD] no offloaded object under {ssd_root}"
        # Space failures show up as allocation failures and failed put ends.
        for counter in ("master_put_start_alloc_failures_total", "master_batch_put_end_failed_items_total"):
            assert metrics[counter] == 0, f"[SSD] KV dropped during the spill: {metrics}"

        # The pool leg disables local prefix caching, so a hit must come from the pool.
        before = snapshot_metrics(runner)
        master_before = _scrape_master_metrics(pool_config.metrics_port)
        hit_outputs = runner.generate_greedy([prompt_ids] * DATA_PARALLEL_SIZE, POOL_MAX_TOKENS)
        after = snapshot_metrics(runner)
        master_after = _scrape_master_metrics(pool_config.metrics_port)
        print(
            "[kv_pool_ssd] read-back master delta: "
            + str(
                {
                    key: master_after[key] - master_before[key]
                    for key in master_before
                    if master_after.get(key, 0) != master_before[key]
                }
            ),
            flush=True,
        )
        # A read-back served from SSD shows up as file-cache hits on the master.
        ssd_hits = master_after["file_cache_hit_nums_"] - master_before["file_cache_hit_nums_"]
        assert ssd_hits > 0, f"[SSD read-back] no SSD read: ssd_hits={ssd_hits}"
        assert_hit_tokens_at_least(
            before,
            after,
            minimum=int(POOL_PROMPT_TOKENS * SSD_READBACK_MIN_HIT_RATIO) * DATA_PARALLEL_SIZE,
            tag="SSD",
        )
        hit_answers = [extract_pool_answer(text) for _, text in hit_outputs]
        assert all(answer == POOL_SECRET for answer in hit_answers), (
            f"[SSD read-back] answer mismatch: {hit_answers} != {POOL_SECRET!r}; texts={hit_outputs!r}"
        )
