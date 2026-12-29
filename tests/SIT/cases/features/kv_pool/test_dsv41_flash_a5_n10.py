# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 N10: DeepSeek-V4.1-Flash DP8 x TP1 mooncake three-tier perf watch.

Single-node A5 (8x Ascend950DT). DP8 x TP1 / EP8 keeps every collective group
at 8 ranks, avoiding the HCCL 4/2-rank ``AicpuAllGatherSoleMeshConcur``
second-link hang. The mooncake HIXL TransferEngine uses UBoE endpoints
(``comm_resource_config.protocol_desc=["uboe:device"]``); on A5 single-node
DSV4.1 DP8 multi-process ``PEER2PEER`` only fits single-process TP8 and hangs
store setup.

Coverage:
- pool A/B: leg A = mooncake pool on, local prefix cache off; leg B = pool
  off, local prefix cache on;
- DSpark5 speculative decoding, expert parallel, Engram CPU offload, decode
  graph, 90% shared-prefix perf waves and throughput A >= 0.80 x B;
- accuracy: secret-number prompt, greedy answer must match;
- pool hit: R1 cold write -> R2/R3 repeat hits -> R4 disjoint miss;
- tier-3: mooncake master ``offload_on_evict`` spills DRAM segments to the
  local SSD directory, then the readback proves an SSD hit, master
  file-cache hits, the answer and the hit-token floor, with no dropped KV.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.request import urlopen

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_MAX_TOKENS,
    POOL_PROMPT_TOKEN_BASE,
    POOL_SECRET,
    TIER3_THROUGHPUT_LIMIT,
    assert_hit_tokens_at_least,
    build_pool_accuracy_prompt,
    extract_pool_answer,
    resolve_model_path,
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
POOL_BLOCK_SIZE = 128
POOL_LCM_BLOCK_SIZE = 16384
POOL_PROMPT_TOKENS = POOL_LCM_BLOCK_SIZE + 4
# Two lcm blocks plus a 2/9 tail -> 32,768 / 36,408 = 90% shared prefix.
POOL_PERF_PROMPT_TOKENS = 2 * POOL_LCM_BLOCK_SIZE + 2 * POOL_LCM_BLOCK_SIZE // 9
POOL_PERF_SHARED_TOKENS = 2 * POOL_LCM_BLOCK_SIZE
POOL_MAX_MODEL_LEN = max(POOL_PROMPT_TOKENS, POOL_PERF_PROMPT_TOKENS) + 128
POOL_BATCHED_TOKENS = 4096
POOL_PERF_CONCURRENCY = 256
POOL_PERF_REPEATS = 3
POOL_PERF_WARMUP_REQUESTS = DATA_PARALLEL_SIZE
CASE_NAME = "a5_dsv41_dp8_mooncake_tier3_perf"

# Tier-3 pool (DRAM -> SSD): 512MB per rank (4GB across eight DP ranks), so
# the spill rounds evict the oldest objects to the local SSD directory.
SSD_POOL_SEGMENT_SIZE = "512MB"
SSD_OFFLOAD_QUOTA_BYTES = 20 * 1024**3
# The default 1GiB staging buffer overflows when several 36K-token prompts
# offload/read back concurrently; size it above the round's working set.
SSD_OFFLOAD_LOCAL_BUFFER_BYTES = 4 * 1024**3
SSD_OFFLOAD_BUCKET_BYTES = 64 * 1024**2
SSD_OFFLOAD_ENVS = {
    "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES": str(SSD_OFFLOAD_LOCAL_BUFFER_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES": str(SSD_OFFLOAD_BUCKET_BYTES),
    "MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES": str(SSD_OFFLOAD_QUOTA_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE": str(SSD_OFFLOAD_QUOTA_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY": "lru",
}
# With offload_on_evict an object stays in DRAM until its offload finishes, so
# evicting at 25% keeps headroom for writes that arrive during offload.
SSD_EVICTION_HIGH_WATERMARK_RATIO = 0.25
SSD_MASTER_EXTRA_ARGS = (
    "--enable_offload=true",
    "--offload_on_evict=true",
    "--offload_force_evict=false",
    "--client_ttl=120",
)
SSD_SPILL_PROMPTS_PER_ROUND = 4
SSD_SPILL_ROUNDS_AFTER_SPILL = 1
SSD_SPILL_MAX_ROUNDS = 200
SSD_READBACK_MIN_HIT_RATIO = 0.5
SPILL_VARIANT_HEAD_TOKENS = 8
SPILL_VARIANT_TOKEN_SPAN = 20000

POOL_ENV = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTHONHASHSEED": "0",
    # A5 single-node DSV4.1 DP8 multi-process pool needs UBoE endpoints.
    "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.protocol_desc":["uboe:device"]}',
    "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
    "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
    "HCCL_BUFFSIZE": "1600",
    "HCCL_CONNECT_TIMEOUT": "1200",
    "HCCL_EXEC_TIMEOUT": "2040",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
    "PYTORCH_NPU_ALLOC_CONF": "pinned_mem_register:True",
}
TIER3_ENV = {**POOL_ENV, **SSD_OFFLOAD_ENVS}

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "backend": "mooncake",
        "lookup_rpc_port": "1",
        "use_layerwise": False,
    },
}


HCCN_CONF = Path("/etc/hccn.conf")
HCCN_TOOL = Path("/usr/local/Ascend/driver/tools/hccn_tool")
HCCN_PROBE_ARGS = ("-g", "-ip", "-i", "0", "-d", "bond0")
HCCN_SHIM_SCRIPT = """#!/bin/bash
DEVID=""; BOND=""
while [ $# -gt 0 ]; do
  case "$1" in
    -g|-ip) shift ;;
    -i) DEVID="${2:-}"; shift 2 ;;
    -d) BOND="${2:-}"; shift 2 ;;
    *) shift ;;
  esac
done
[ -z "$DEVID" ] && DEVID=0
if [ -n "$BOND" ]; then
  IDX=${BOND#bond}
  [ "$IDX" != "$DEVID" ] && { echo "Invalid input: The device name is invalid, please check." >&2; exit 1; }
fi
ADDR=$(grep -m1 -E "^address_${DEVID}=" /etc/hccn.conf | cut -d= -f2)
[ -z "$ADDR" ] && { echo "hccn_tool shim: no address_${DEVID} in /etc/hccn.conf" >&2; exit 1; }
echo "ipaddr:${ADDR}"
echo "netmask:255.255.255.0"
"""


def _probe_hccn_tool(tool: Path) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            [str(tool), *HCCN_PROBE_ARGS],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except Exception as exc:
        print(f"[kv_pool_uboe] probe {tool} exec failed: {exc}", flush=True)
        return None


def _prepare_a5_uboe_runtime() -> None:
    """Make HIXL's UBoE endpoint generator able to read device addresses."""
    conf_exists = HCCN_CONF.exists()
    conf_size = HCCN_CONF.stat().st_size if conf_exists else -1
    print(f"[kv_pool_uboe] /etc/hccn.conf exists={conf_exists} size={conf_size}", flush=True)
    if conf_exists and conf_size > 0:
        print(f"[kv_pool_uboe] /etc/hccn.conf:\n{HCCN_CONF.read_text(errors='replace')[:2000]}", flush=True)
    for extra in ("/etc/hccl_rootinfo.json", "/usr/local/Ascend/driver/topo/950/atlas_850_1.json"):
        path = Path(extra)
        print(
            f"[kv_pool_uboe] {extra} exists={path.exists()} "
            f"size={path.stat().st_size if path.exists() else -1}",
            flush=True,
        )

    candidates = [HCCN_TOOL, Path("/usr/local/Ascend/ascend-toolkit/latest/tools/hccn_tool")]
    which = shutil.which("hccn_tool")
    if which:
        candidates.append(Path(which))
    for tool in candidates:
        if not tool.exists():
            print(f"[kv_pool_uboe] {tool} missing", flush=True)
            continue
        result = _probe_hccn_tool(tool)
        if result is None:
            continue
        print(
            f"[kv_pool_uboe] {tool} rc={result.returncode} "
            f"out={result.stdout.strip()!r} err={result.stderr.strip()[:300]!r}",
            flush=True,
        )
        if result.returncode == 0 and "ipaddr:" in result.stdout:
            print(f"[kv_pool_uboe] hccn_tool already works via {tool}", flush=True)
            return

    if not conf_exists or conf_size == 0:
        rootinfo = Path("/etc/hccl_rootinfo.json")
        if rootinfo.exists():
            text = rootinfo.read_text(errors="replace")
            print(
                f"[kv_pool_uboe] rootinfo has plane_uboe={'plane_uboe' in text} "
                f"has_20_0={'20.0.' in text} len={len(text)}",
                flush=True,
            )
        raise AssertionError(
            "A5 UBoE requires /etc/hccn.conf with address_<dev> entries; file is missing or empty "
            "and no working hccn_tool was found in the runner container"
        )

    shim_path = Path("/tmp/hccn_tool_uboe_shim")
    shim_path.write_text(HCCN_SHIM_SCRIPT, encoding="utf-8")
    shim_path.chmod(0o755)
    target = HCCN_TOOL
    installed = False
    if target.exists():
        mount = subprocess.run(
            ["mount", "--bind", str(shim_path), str(target)],
            capture_output=True,
            text=True,
        )
        print(
            f"[kv_pool_uboe] bind mount rc={mount.returncode} err={mount.stderr.strip()[:300]!r}",
            flush=True,
        )
        installed = mount.returncode == 0
    if not installed:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not target.is_symlink():
            backup = Path("/tmp") / f"hccn_tool.orig.{os.getpid()}"
            if not backup.exists():
                shutil.copy2(target, backup)
        shutil.copyfile(shim_path, target)
        target.chmod(0o755)
        installed = True
        print(f"[kv_pool_uboe] replaced {target} with shim", flush=True)
    result = _probe_hccn_tool(target)
    assert result is not None and result.returncode == 0 and "ipaddr:" in result.stdout, (
        f"hccn_tool shim still fails: rc={result.returncode if result else None}, "
        f"out={result.stdout.strip() if result else ''!r}, "
        f"err={result.stderr.strip()[:300] if result else ''!r}"
    )
    print(f"[kv_pool_uboe] shim ready: {result.stdout.strip()}", flush=True)


def _build_mooncake_pool_config(ssd_root: Path) -> MooncakeKVPoolConfig:
    return MooncakeKVPoolConfig(
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "global_segment_size": SSD_POOL_SEGMENT_SIZE,
            "local_buffer_size": "1GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
            "enable_ssd_offload": True,
            "ssd_offload_path": str(ssd_root),
            "enable_ssd_prefetch": True,
            "ssd_prefetch_cooldown_sec": 5,
            "ssd_prefetch_dedup_ttl_sec": 30,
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


def _spill_prompts_to_ssd(runner: Any, metrics_port: int, prompt_ids: list[int]) -> dict[str, float]:
    """Write distinct prompts to every rank until DRAM evicts onto the SSD."""
    spill_round = None
    metrics: dict[str, float] = {}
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
def _leg(use_pool: bool, case_name: str, ssd_root: Path, state: dict[str, Any]):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = {
            "data_parallel_size": DATA_PARALLEL_SIZE,
            "tensor_parallel_size": TENSOR_PARALLEL_SIZE,
            "enable_expert_parallel": True,
            "max_model_len": POOL_MAX_MODEL_LEN,
            "max_num_batched_tokens": POOL_BATCHED_TOKENS,
            "max_num_seqs": 64,
            "tokenizer_mode": "deepseek_v41",
            "block_size": 128,
            "gpu_memory_utilization": 0.90,
            "quantization": "deepseek_v4_fp8",
            "engram_config": {"cpu_offload": True, "dp_shared_memory": True},
            "additional_config": {
                "multistream_overlap_shared_expert": True,
                "combine_quant_mode": 4,
            },
            "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            "enable_prefix_caching": not use_pool,
            "disable_log_stats": False,
            "dp_start_timeout": float(os.environ.get("A5_POOL_DP_START_TIMEOUT", "4800")),
            "dp_request_timeout": float(os.environ.get("A5_POOL_DP_REQUEST_TIMEOUT", "3600")),
            "speculative_config": {
                "method": "dspark",
                "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            },
        }
        if use_pool:
            pool_config = _build_mooncake_pool_config(ssd_root)
            state["pool_config"] = pool_config
            pool = stack.enter_context(SingleNodeMooncakeManager(pool_config, case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        print(f"[kv_pool_leg] {case_name} pool={use_pool}", flush=True)
        yield stack.enter_context(DPVllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,dspark,chunked_prefill,long_sequence",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@patch.dict(os.environ, TIER3_ENV)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_a5_mooncake_perf(tmp_path: Path) -> None:
    _prepare_a5_uboe_runtime()
    ssd_root = tmp_path / "ssd_offload"
    ssd_root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, POOL_PROMPT_TOKENS, POOL_MAX_MODEL_LEN)
    state: dict[str, Any] = {}

    def accuracy(runner: Any) -> list[float]:
        outputs = runner.generate_greedy([prompt_ids], max_tokens=32)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == POOL_SECRET, answer
        print(f"[kv_pool_acc] case={CASE_NAME} secret answer={answer}", flush=True)
        return [1.0]

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=POOL_BLOCK_SIZE,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            replicas=DATA_PARALLEL_SIZE,
            lcm_block_size=POOL_LCM_BLOCK_SIZE,
            # DSpark's speculative verify can shift tokens; keep the semantic
            # secret-answer guard and the exact hit-token / R4 checks.
            check_output=False,
            answer_secret=POOL_SECRET,
            tag="nightly-a5-n10",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    def verify_tier3(runner: Any) -> None:
        pool_config = state["pool_config"]
        metrics = _spill_prompts_to_ssd(runner, pool_config.metrics_port, prompt_ids)
        ssd_tree_bytes = _ssd_tree_bytes(ssd_root)
        print(
            f"[kv_pool_ssd] case={CASE_NAME} after spill: master={metrics} ssd_tree_bytes={ssd_tree_bytes}",
            flush=True,
        )
        assert ssd_tree_bytes > 0, f"[SSD] no offloaded object under {ssd_root}"
        for counter in ("master_put_start_alloc_failures_total", "master_batch_put_end_failed_items_total"):
            assert metrics[counter] == 0, f"[SSD] KV dropped during the spill: {metrics}"

        # The pool leg disables local prefix caching, so a hit must come from the pool.
        before = snapshot_metrics(runner)
        master_before = _scrape_master_metrics(pool_config.metrics_port)
        hit_outputs = runner.generate_greedy([prompt_ids] * DATA_PARALLEL_SIZE, POOL_MAX_TOKENS)
        after = snapshot_metrics(runner)
        master_after = _scrape_master_metrics(pool_config.metrics_port)
        ssd_hits = master_after["file_cache_hit_nums_"] - master_before["file_cache_hit_nums_"]
        assert ssd_hits > 0, f"[SSD read-back] no SSD read: ssd_hits={ssd_hits}"
        hits = assert_hit_tokens_at_least(
            before,
            after,
            minimum=int(POOL_PROMPT_TOKENS * SSD_READBACK_MIN_HIT_RATIO) * DATA_PARALLEL_SIZE,
            tag=f"{CASE_NAME} SSD readback",
        )
        hit_answers = [extract_pool_answer(text) for _, text in hit_outputs]
        assert all(answer == POOL_SECRET for answer in hit_answers), (
            f"[SSD read-back] answer mismatch: {hit_answers} != {POOL_SECRET!r}; texts={hit_outputs!r}"
        )
        print(
            f"[kv_pool_ssd] case={CASE_NAME} readback ssd_hits+{ssd_hits:.0f} hits={hits:.0f} "
            f"answer_ok ssd_tree_bytes={ssd_tree_bytes}",
            flush=True,
        )

    try:
        run_pool_ab(
            case_name=CASE_NAME,
            build_leg=lambda use_pool, leg_name: _leg(use_pool, leg_name, ssd_root, state),
            accuracy=accuracy,
            hit=hit,
            prompt_tokens=POOL_PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            token_identity=False,
            pool_first=True,
            perf_prompt_tokens=POOL_PERF_PROMPT_TOKENS,
            perf_shared_tokens=POOL_PERF_SHARED_TOKENS,
            perf_seed_block_tokens=POOL_BLOCK_SIZE,
            perf_warmup_requests=POOL_PERF_WARMUP_REQUESTS,
            perf_concurrency=POOL_PERF_CONCURRENCY,
            perf_repeats=POOL_PERF_REPEATS,
            throughput_ratio=TIER3_THROUGHPUT_LIMIT,
            after_perf=verify_tier3,
        )
    finally:
        shutil.rmtree(ssd_root, ignore_errors=True)
