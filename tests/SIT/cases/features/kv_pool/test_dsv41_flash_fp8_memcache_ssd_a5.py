# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSV4.1 A5 DP8 x TP1 three-level (HBM -> DRAM -> UnderFS file) Memcache watch.

The pool leg uses a 4 GB DRAM tier per rank with watermarks below the documented
70/60 and the UBS IO UnderFS local-directory file backend (no raw block device).
The A/B throughput comparison runs first, on a clean DRAM tier: a light hit
sequence warms the pool, then the timed perf waves measure pool vs local
prefix-caching control. Running the eviction load before perf would leave the
DRAM tier full and thrash the pool leg through UnderFS rewarm, so the heavy load
is deferred to after_perf. There a load of 1024 distinct 16K prefixes over 4096
requests overflows the tier, Memcache evicts to UnderFS, and the tier-3 probe
asserts the eviction/flush counters and the UnderFS files, then clears the local
prefix cache and reads a small prompt back through the SSD->DRAM rewarm path.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import requests
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    assert_hit_tokens_at_least,
    build_load_prompts,
    build_pool_accuracy_prompt,
    expected_pool_hit_tokens,
    extract_pool_answer,
    reset_local_prefix_cache,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
    run_pool_load,
    snapshot_metrics,
)

MODEL = os.environ.get("DEEPSEEK_V4_1_FLASH_MODEL_PATH", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
DP_SIZE = 8
BLOCK_SIZE = 128
PROMPT_TOKENS = 64 * 1024 + 4
# The readback prompt stays small enough that its rewarm fits the free headroom
# of the 4GB-per-rank DRAM tier without transient allocation failures.
TIER3_PROMPT_TOKENS = 6 * 1024 + 4
PERF_PROMPT_TOKENS = 64 * 1024
PERF_SHARED_TOKENS = 461 * BLOCK_SIZE
MAX_MODEL_LEN = 141312
MAX_OUTPUT_TOKENS = 32
START_TIMEOUT_SECONDS = 4800.0
REQUEST_TIMEOUT_SECONDS = 3000.0
SECRET = "7391"

# --- Storage tier -----------------------------------------------------------
# UBS IO memory buffer in front of the UnderFS local-directory file backend.
SSD_BUFFER_GB = 10
# Sized so the fixed 64K perf working set fits the DRAM headroom between the
# eviction watermarks: a 1GB tier thrashes during perf and the pool leg loses
# ~44% throughput to UnderFS rewarm. 4GB keeps the perf phase DRAM-resident so
# the A/B throughput gate is fair, while the scaled load below still overflows
# the tier and exercises the SSD path.
MEMCACHE_DRAM_SIZE = "4GB"
# Eviction starts above 65% of the DRAM tier and stops at 55%. With the
# documented 70/60 the load below leaves the tier exactly at the high
# watermark without any eviction, so the storage tier is never read back.
MEMCACHE_EVICT_THRESHOLD_HIGH = 65
MEMCACHE_EVICT_THRESHOLD_LOW = 55
# 1024 prefixes of 16K tokens store more than the whole DRAM tier (32 GB) holds,
# and every wave requests each prefix once at an in-flight concurrency of 1024.
LOAD_PROMPT_TOKENS = 16 * 1024
LOAD_PREFIXES = 1024
LOAD_REQUESTS = 4096
LOAD_MAX_OUTPUT_TOKENS = 8
# Spilled pages reload through the storage tier, which costs throughput without
# being a pool defect, so the three-tier gate is looser than the DRAM-only one.
TIER3_THROUGHPUT_RATIO = 0.80
TIER3_DRAIN_TIMEOUT_S = 120
METRICS_PORT = get_open_port()
TAG = "a5-dsv41-fp8-memcache-ssd-dp8"
CASE_NAME = "a5_dsv41_flash_fp8_memcache_ssd_dp8"


def _prepare_a5_memcache_runtime() -> None:
    """Make the nightly runner able to start MemCache UBS IO on A5.

    The e2e workflow pre-provisions these through run_selected_tests.sh, while
    the nightly single-node workflow runs pytest directly. ``/.dockerenv`` is
    already covered by the session fixture in tests/SIT/conftest.py.
    """
    lib_dir = Path("/usr/lib/aarch64-linux-gnu")
    if not (lib_dir / "libcrypto.so").exists() and (lib_dir / "libcrypto.so.3").is_file():
        link_dir = Path("/tmp") / f"ubsio-openssl-{os.getpid()}"
        link_dir.mkdir(parents=True, exist_ok=True)
        for name, target_name in (("libcrypto.so", "libcrypto.so.3"), ("libssl.so", "libssl.so.3")):
            target = lib_dir / target_name
            if target.is_file():
                link = link_dir / name
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(target)
        inherited = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = f"{link_dir}{os.pathsep}{inherited}" if inherited else str(link_dir)

    kernel_rel = "opp/vendors/cust/op_impl/aicpu/hybm/config/libcann_hybm_kernel.json"
    if not any(Path("/usr/local/Ascend").glob(f"cann*/{kernel_rel}")):
        env = dict(os.environ)
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        subprocess.run(
            ["mfcli", "kernel", "install", "--soc-version", "A5", "--install-for-all"],
            env=env,
            check=False,
        )
        assert any(Path("/usr/local/Ascend").glob(f"cann*/{kernel_rel}")), (
            "mfcli kernel install did not provide libcann_hybm_kernel.json for A5"
        )


def _read_memcache_metrics() -> dict[str, float]:
    response = requests.get(f"http://127.0.0.1:{METRICS_PORT}/metrics", timeout=30)
    response.raise_for_status()
    values: dict[str, float] = {}
    for line in response.text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, _, value = line.rpartition(" ")
        try:
            values[name.strip()] = float(value)
        except ValueError:
            continue
    return values


def _metric(metrics: dict[str, float], *names: str) -> float:
    for name in names:
        if name in metrics:
            return metrics[name]
    return 0.0


def _delta(before: dict[str, float], after: dict[str, float], *names: str) -> float:
    return _metric(after, *names) - _metric(before, *names)


def _underfs_files(root: str) -> tuple[int, int]:
    file_count = 0
    total_bytes = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            try:
                total_bytes += os.path.getsize(os.path.join(dirpath, filename))
            except OSError:
                continue
            file_count += 1
    return file_count, total_bytes


@contextmanager
def _memcache_ssd_leg(use_pool: bool, case_name: str, underfs_root: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = {
            "data_parallel_size": DP_SIZE,
            "tensor_parallel_size": 1,
            # The layerwise scheduler defers requests while MetaService rewarms
            # SSD-only keys into DRAM; this requires the mp executor.
            "distributed_executor_backend": "mp",
            "enable_expert_parallel": True,
            "tokenizer_mode": "deepseek_v41",
            "quantization": "deepseek_v4_fp8",
            "seed": 1024,
            "max_model_len": MAX_MODEL_LEN,
            "max_num_seqs": 32,
            "max_num_batched_tokens": 4096,
            "gpu_memory_utilization": 0.9,
            "block_size": BLOCK_SIZE,
            "enable_prefix_caching": not use_pool,
            "enable_chunked_prefill": True,
            "disable_log_stats": False,
            "enforce_eager": False,
            "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            "engram_config": {"cpu_offload": True, "dp_shared_memory": True},
            "swa_bounded_replay": False,
            "speculative_config": {"method": "dspark", "num_speculative_tokens": 5},
            "additional_config": {"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
        }
        if use_pool:
            config = MemcacheKVPoolConfig(
                meta_service_port=get_open_port(),
                config_store_port=get_open_port(),
                config={
                    "meta": {
                        "ock.mmc.log_level": "info",
                        "ock.mmc.evict_threshold_high": MEMCACHE_EVICT_THRESHOLD_HIGH,
                        "ock.mmc.evict_threshold_low": MEMCACHE_EVICT_THRESHOLD_LOW,
                        "ock.mmc.meta_service.metrics_url": f"http://127.0.0.1:{METRICS_PORT}",
                        # Layerwise scheduler waits for SSD -> DRAM prefetch only when this is on.
                        "ock.mmc.storage.prefetch.enabled": True,
                        "ock.mmc.storage.pending_wait.timeout": 30000,
                    },
                    "local": {
                        "ock.mmc.log_level": "info",
                        "ock.mmc.local_service.world_size": 256,
                        # A5 targets the UB path; device_sdma is A3-only.
                        "ock.mmc.local_service.protocol": "device_urma",
                        "ock.mmc.local_service.dram.size": MEMCACHE_DRAM_SIZE,
                        "ock.mmc.local_service.max.dram.size": MEMCACHE_DRAM_SIZE,
                        # Third tier: UBS IO local-directory file backend (UnderFS).
                        "ock.mmc.local_service.storage.enabled": True,
                        # One UBS IO slot per DRAM-enabled LocalService (DP ranks);
                        # required even with the UnderFS file backend, otherwise UBSIO
                        # falls back to a single standalone disk slot and init fails.
                        "ubsio.standalone.device_count": DP_SIZE,
                        "ubsio.mem.size_in_gb": SSD_BUFFER_GB,
                        "ubsio.underfs.file_system_type": "local",
                        "ubsio.underfs.root_path": underfs_root,
                    },
                },
            )
            manager = stack.enter_context(SingleNodeMemcacheManager(config, case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "1",
                    "use_layerwise": True,
                    "use_scheduler_lookup": True,
                },
            }
        yield stack.enter_context(
            DPVllmRunner(
                MODEL,
                dp_start_timeout=START_TIMEOUT_SECONDS,
                dp_request_timeout=REQUEST_TIMEOUT_SECONDS,
                **kwargs,
            )
        )


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="prefix_caching,chunked_prefill,long_sequence,dspark",
    parallel="DP,TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="FP8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "PYTHONHASHSEED": "0",
        "OMP_PROC_BIND": "false",
        "OMP_NUM_THREADS": "10",
        "HCCL_BUFFSIZE": "1600",
        "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
        # This A5 host has no super-plane; MemFabric must use the die1 mesh.
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "MF_HYBM_ENABLE_4K_PAGE": "1",
        "HCCL_CONNECT_TIMEOUT": "1200",
        "HCCL_EXEC_TIMEOUT": "3600",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
        "VLLM_ENGINE_READY_TIMEOUT_S": "4800",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_fp8_memcache_ssd_dp8(tmp_path: Path) -> None:
    _prepare_a5_memcache_runtime()
    underfs_root = str(tmp_path / "underfs")
    os.makedirs(underfs_root, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, PROMPT_TOKENS, MAX_MODEL_LEN, secret=SECRET)
    tier3_prompt_ids = build_pool_accuracy_prompt(tokenizer, TIER3_PROMPT_TOKENS, MAX_MODEL_LEN, secret=SECRET)
    load_prompts = build_load_prompts(LOAD_PREFIXES, LOAD_PROMPT_TOKENS)
    state: dict[str, Any] = {}

    def accuracy(runner: Any) -> None:
        outputs = runner.generate_greedy([prompt_ids] * DP_SIZE, max_tokens=MAX_OUTPUT_TOKENS)
        assert len(outputs) == DP_SIZE
        answers = [extract_pool_answer(text) for _, text in outputs]
        assert answers == [SECRET] * DP_SIZE, answers
        tier3_outputs = runner.generate_greedy([tier3_prompt_ids] * DP_SIZE, max_tokens=MAX_OUTPUT_TOKENS)
        tier3_answers = [extract_pool_answer(text) for _, text in tier3_outputs]
        assert tier3_answers == [SECRET] * DP_SIZE, tier3_answers
        print(f"[kv_pool_acc] dsv41-a5 memcache-ssd answers={answers} tier3 answers={tier3_answers}", flush=True)

    def hit(runner: Any) -> dict[str, Any]:
        # Light hit sequence only: keep the DRAM tier clean so the perf waves
        # below measure the pool without load residue thrashing it. The heavy
        # eviction load runs in verify_tier3 (after_perf), after the A/B gate.
        summary = run_pool_hit_sequence(
            runner,
            block_size=BLOCK_SIZE,
            prompt_tokens=len(prompt_ids),
            prompt_ids=prompt_ids,
            replicas=DP_SIZE,
            max_tokens=MAX_OUTPUT_TOKENS,
            lcm_block_size=BLOCK_SIZE,
            min_hit_tokens=expected_pool_hit_tokens(len(prompt_ids), BLOCK_SIZE),
            check_output=False,
            answer_secret=SECRET,
            tag=TAG,
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    def verify_tier3(runner: Any) -> None:
        # Drive eviction AFTER the perf waves so the A/B throughput gate above
        # ran on a clean DRAM tier. This load overflows the tier to UnderFS.
        metrics_before = _read_memcache_metrics()
        state["evict_before"] = _metric(metrics_before, "memcache_evict_operations_total")
        state["flush_before"] = _metric(metrics_before, "memcache_flush_bytes_total")
        result = run_pool_load(
            runner,
            prompts=load_prompts,
            requests=LOAD_REQUESTS,
            max_tokens=LOAD_MAX_OUTPUT_TOKENS,
            tag=TAG,
        )
        assert result["pool_hits"] > 0, f"[{TAG}] the pool served no hit in {result['hit_waves']} hit waves"
        print(
            f"[kv_pool_ssd] {TAG} load done: requests={LOAD_REQUESTS} prefixes={LOAD_PREFIXES} "
            f"pool_hits=+{result['pool_hits']:.0f} ssd_hits=+{result['ssd_hits']:.0f} "
            f"elapsed_s={result['elapsed']:.1f}",
            flush=True,
        )
        expected_hits = expected_pool_hit_tokens(len(tier3_prompt_ids), BLOCK_SIZE) * DP_SIZE
        deadline = time.monotonic() + TIER3_DRAIN_TIMEOUT_S
        metrics = _read_memcache_metrics()
        flush_bytes = _metric(metrics, "memcache_flush_bytes_total")
        file_count, bytes_on_disk = _underfs_files(underfs_root)
        while time.monotonic() < deadline and (flush_bytes <= 0 or bytes_on_disk <= 0 or file_count <= 0):
            time.sleep(5)
            metrics = _read_memcache_metrics()
            flush_bytes = _metric(metrics, "memcache_flush_bytes_total")
            file_count, bytes_on_disk = _underfs_files(underfs_root)
        flush_blobs = _metric(metrics, "memcache_flush_blobs_total")
        evictions = _metric(metrics, "memcache_evict_operations_total")
        evict_delta = evictions - state["evict_before"]
        flush_delta = flush_bytes - state["flush_before"]
        assert evictions > 0 and evict_delta > 0, (
            f"tier3 eviction failed: memcache_evict_operations_total={evictions} delta={evict_delta}; "
            f"the workload did not evict DRAM blocks to the UnderFS tier"
        )
        assert flush_bytes > 0 and flush_blobs > 0 and flush_delta > 0, (
            f"tier3 flush failed: memcache_flush_bytes_total={flush_bytes} delta={flush_delta}, "
            f"memcache_flush_blobs_total={flush_blobs}, evictions={evictions}"
        )
        assert file_count > 0 and bytes_on_disk > 0, (
            f"tier3 UnderFS directory {underfs_root} has no flushed data: files={file_count}, bytes={bytes_on_disk}"
        )
        print(
            f"[kv_pool_tier3] case={CASE_NAME} evict+{evict_delta:.0f} flush+{flush_delta:.0f} "
            f"flush_blobs={flush_blobs:.0f} files={file_count} bytes={bytes_on_disk}",
            flush=True,
        )

        # Let any post-load eviction settle so the DRAM tier has headroom for
        # the readback rewarm.
        while time.monotonic() < deadline and _metric(_read_memcache_metrics(), "memcache_evict_running") != 0:
            time.sleep(1)

        reset_local_prefix_cache(runner)
        before_memcache = _read_memcache_metrics()
        before_pool = snapshot_metrics(runner)
        outputs = runner.generate_greedy([tier3_prompt_ids] * DP_SIZE, MAX_OUTPUT_TOKENS)
        after_memcache = _read_memcache_metrics()
        after_pool = snapshot_metrics(runner)
        answers = [extract_pool_answer(text) for _, text in outputs]
        rewarm_delta = _delta(before_memcache, after_memcache, "memcache_rewarm_total")
        rewarm_bytes = _delta(before_memcache, after_memcache, "memcache_rewarm_bytes_total")
        ssd_hits = _delta(before_memcache, after_memcache, "memcache_get_hits_ssd_total")
        rewarm_failures = _delta(before_memcache, after_memcache, "memcache_rewarm_failed_total")
        print(
            f"[kv_pool_tier3] case={CASE_NAME} readback answers={answers} rewarm+{rewarm_delta:.0f} "
            f"rewarm_bytes+{rewarm_bytes:.0f} ssd_hits+{ssd_hits:.0f} rewarm_fail+{rewarm_failures:.0f}",
            flush=True,
        )
        hits = assert_hit_tokens_at_least(
            before_pool,
            after_pool,
            minimum=expected_hits,
            tag=f"{CASE_NAME} tier3-readback",
        )
        assert answers == [SECRET] * DP_SIZE, f"tier3 readback answer mismatch: {answers}"
        assert rewarm_delta > 0 or ssd_hits > 0, (
            f"tier3 readback did not rewarm from the UnderFS file backend: "
            f"rewarm={rewarm_delta}, ssd_hits={ssd_hits}, hits={hits}"
        )
        assert rewarm_bytes > 0 or ssd_hits > 0, (
            f"tier3 readback rewarmed no bytes: rewarm_bytes={rewarm_bytes}, ssd_hits={ssd_hits}"
        )
        assert rewarm_failures == 0, f"tier3 readback had failed rewarm operations: {rewarm_failures}"
        print(
            f"[kv_pool_tier3] case={CASE_NAME} readback_hits={hits:.0f} rewarm+{rewarm_delta:.0f} "
            f"rewarm_bytes+{rewarm_bytes:.0f} ssd_hits+{ssd_hits:.0f} answers={answers} eviction=confirmed",
            flush=True,
        )
        # Informational DRAM/SSD recall statistics for analysis (no assertion).
        dram_hits = _delta(before_memcache, after_memcache, "memcache_get_hits_dram_total")
        print(
            f"[kv_pool_tier3] case={CASE_NAME} recall stats readback_hit_tokens={hits:.0f} "
            f"dram_hits+{dram_hits:.0f} ssd_hits+{ssd_hits:.0f} rewarm+{rewarm_delta:.0f} "
            f"rewarm_bytes+{rewarm_bytes:.0f}",
            flush=True,
        )

    try:
        run_pool_ab(
            case_name=CASE_NAME,
            pool_first=True,
            build_leg=lambda use_pool, name: _memcache_ssd_leg(use_pool, name, underfs_root),
            accuracy=accuracy,
            hit=hit,
            prompt_ids=prompt_ids,
            max_tokens=MAX_OUTPUT_TOKENS,
            token_identity=False,
            perf_prompt_tokens=PERF_PROMPT_TOKENS,
            perf_shared_tokens=PERF_SHARED_TOKENS,
            perf_seed_block_tokens=BLOCK_SIZE,
            perf_assert_equal_hits=True,
            throughput_ratio=TIER3_THROUGHPUT_RATIO,
            after_perf=verify_tier3,
        )
    finally:
        shutil.rmtree(underfs_root, ignore_errors=True)
