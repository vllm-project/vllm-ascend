# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 N14: GLM-5.3-Flash TP8 three-tier memcache pool watch (130K prefix).

Single-node A5 (8x Ascend950DT). The case stacks the pool with the features
this model and platform expose: hybrid Mamba, a 130K long prompt, MTP5
speculative decoding on a FULL_DECODE_ONLY decode graph, expert parallel,
prefix caching, chunked prefill, async scheduling and the MemCache three-level
pool (HBM -> DRAM -> UBSIO local-directory file backend). The external pool
runs ``device_urma`` with the full-mesh transport, layerwise mode and the
scheduler lookup path that waits for SSD -> DRAM prefetch.

The A/B runner checks pool vs local-prefix throughput, MTP acceptance per
position and the R1-R4 hit sequence. Both legs keep the local prefix cache
enabled because the GLM hybrid Mamba block alignment requires it; the pool leg
resets its local cache before every round so measured hits come from the
external store, while the control leg is the local prefix-cache baseline.
Distinct pressure prompts then push the shared 130K prefix past the DRAM
eviction watermark into the file backend; R2/R3 must still hit the shared
prefix, and the post-perf readback must report rewarm bytes, zero failed
rewarm operations and the expected answer.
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
from vllm import SamplingParams
from vllm.utils.network_utils import get_open_port
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_PROMPT_TOKEN_BASE,
    POOL_PROMPT_TOKEN_SPAN,
    POOL_SECRET,
    TIER3_THROUGHPUT_LIMIT,
    assert_hit_tokens_at_least,
    build_pool_accuracy_prompt,
    expected_pool_hit_tokens,
    extract_pool_answer,
    reset_local_prefix_cache,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
    snapshot_metrics,
)
from tests.e2e.pull_request.one_card.model_runner_v2.utils import calculate_acceptance_per_pos

MODEL = os.environ.get(
    "GLM_5_3_FLASH_MODEL_PATH",
    "Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8",
)
TP_SIZE = 8
# GLM-5.3-Flash hybrid pool checkpoints exist at 1152-token block boundaries.
CACHE_ALIGNMENT_TOKENS = 1152
ACCURACY_PROMPT_TOKENS = 130 * 1024
TIER3_PROMPT_TOKENS = 8 * 1024 + 4
PERF_PROMPT_TOKENS = 128 * 1024
PERF_SHARED_TOKENS = 102 * CACHE_ALIGNMENT_TOKENS  # 117,504 (~90%)
PERF_SEED_BLOCK_TOKENS = CACHE_ALIGNMENT_TOKENS
MAX_MODEL_LEN = ACCURACY_PROMPT_TOKENS + 256
MAX_OUTPUT_TOKENS = 32
CONCURRENCY = 16
BOUNDARY_REQUESTS = 8
BOUNDARY_PROMPT_HEADROOM = 16
BOUNDARY_OUTPUT_TOKENS = 64
BOUNDARY_OUTPUT_STEP = 8
MTP_NUM_SPECULATIVE_TOKENS = 5
MTP_CONFIG = {
    "method": "deepseek_mtp",
    "num_speculative_tokens": MTP_NUM_SPECULATIVE_TOKENS,
    "enforce_eager": True,
}
# MTP masks the trailing speculative Mamba blocks when the pool saves a
# checkpoint, so the pool probe legitimately hits fewer blocks than the local
# probe; allow that bounded difference in the A/B hit comparison.
PERF_HIT_TOLERANCE_TOKENS = MTP_NUM_SPECULATIVE_TOKENS * CACHE_ALIGNMENT_TOKENS
ACCEPTANCE_AB_RATIO = 0.65
CASE_NAME = "a5_glm53_flash_tp8_memcache_tier3_130k"
# Each of the 8 TP workers runs a LocalService; 2GB each gives the unified
# pool a 16GiB DRAM tier. MLA KV is replicated across TP ranks and saved once
# per block by rotating leaders, so one 133K prompt adds about 1.08GiB to the
# pool; the 24 pressure prompts (~26GiB) exceed the tier and force eviction.
MEMCACHE_DRAM_SIZE = "2GB"
UBSIO_MEM_SIZE_GB = 10
TIER3_DRAIN_TIMEOUT_S = 300
PRESSURE_PROMPTS = 24
PRESSURE_SETTLE_SECONDS = 5.0
PRESSURE_SEED_BASE = 55000
METRICS_PORT = get_open_port()
CONTAINER_KEYWORDS = ("kubepods", "containerd", "docker", "crio", "lxc")
DOCKERENV_FILE = Path("/.dockerenv")

POOL_ENV = {
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTHONHASHSEED": "0",
    "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
    "TEST_MF_TRANSPORT_FULL_MESH": "1",
    "MF_HYBM_ENABLE_4K_PAGE": "1",
    "PYTORCH_NPU_ALLOC_CONF": "pinned_mem_register:True",
    "HCCL_BUFFSIZE": "1024",
    "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
    "HCCL_CONNECT_TIMEOUT": "1200",
    "HCCL_EXEC_TIMEOUT": "2040",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
}

POOL_KV_TRANSFER_CONFIG = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "fail",
    "kv_connector_extra_config": {
        "backend": "memcache",
        "lookup_rpc_port": "1",
        "use_layerwise": True,
        # The layerwise scheduler defers requests while MetaService rewarms
        # SSD-only keys into DRAM; this requires the mp executor.
        "use_scheduler_lookup": True,
    },
}


def _running_in_container() -> bool:
    try:
        with open("/proc/1/cgroup", encoding="utf-8") as cgroup:
            if any(keyword in cgroup.read() for keyword in CONTAINER_KEYWORDS):
                return True
    except OSError:
        pass
    try:
        with open("/proc/self/mountinfo", encoding="utf-8") as mountinfo:
            root_mount = next(line.split() for line in mountinfo if line.split()[4] == "/")
    except (OSError, StopIteration):
        return False
    return root_mount[root_mount.index("-") + 1] == "overlay"


def _prepare_a5_memcache_runtime() -> None:
    """Make the nightly runner able to start MemCache tier3 on A5."""
    if not DOCKERENV_FILE.exists() and _running_in_container():
        DOCKERENV_FILE.touch()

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


def _build_memcache_pool_config(underfs_root: str) -> MemcacheKVPoolConfig:
    return MemcacheKVPoolConfig(
        meta_service_port=get_open_port(),
        config_store_port=get_open_port(),
        config={
            "meta": {
                "ock.mmc.log_level": "info",
                "ock.mmc.meta_service.metrics_url": f"http://127.0.0.1:{METRICS_PORT}",
                # With SSD enabled, 70/60 keep ~6.4GiB headroom on the 16GiB
                # DRAM tier for 133K-prompt rewarm (~3.5GiB); defaults 90/80
                # leave only ~3.2GiB and rewarm allocations fail.
                "ock.mmc.evict_threshold_high": 70,
                "ock.mmc.evict_threshold_low": 60,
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
                # Third tier: UBS IO local-directory file backend (UnderFS).
                "ock.mmc.local_service.storage.enabled": True,
                # One standalone disk slot per DRAM-enabled LocalService (TP ranks).
                "ubsio.standalone.device_count": TP_SIZE,
                "ubsio.mem.size_in_gb": UBSIO_MEM_SIZE_GB,
                "ubsio.underfs.file_system_type": "local",
                "ubsio.underfs.root_path": underfs_root,
            },
        },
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


def _build_pressure_prompts(tokens: int) -> list[list[int]]:
    """Distinct cold prompts that share no token blocks with the shared prefix."""
    prompts: list[list[int]] = []
    for index in range(PRESSURE_PROMPTS):
        seed = PRESSURE_SEED_BASE + index * 131
        prompts.append([POOL_PROMPT_TOKEN_BASE + (seed + pos * 13) % POOL_PROMPT_TOKEN_SPAN for pos in range(tokens)])
    return prompts


@contextmanager
def _leg(use_pool: bool, case_name: str, underfs_root: str, state: dict[str, Any]):
    """Leg A enables the memcache tier3 pool; leg B keeps everything else identical."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = {
            "tensor_parallel_size": TP_SIZE,
            "distributed_executor_backend": "mp",
            "dtype": "bfloat16",
            "quantization": "ascend",
            "gpu_memory_utilization": 0.85,
            "max_model_len": MAX_MODEL_LEN,
            "max_num_seqs": CONCURRENCY,
            "max_num_batched_tokens": 8192,
            # GLM hybrid Mamba block alignment requires prefix caching enabled;
            # the pool leg resets its local cache every round so hits stay pool-only.
            "enable_prefix_caching": True,
            "disable_hybrid_kv_cache_manager": False,
            "disable_log_stats": False,
            "enable_chunked_prefill": True,
            "async_scheduling": True,
            "enable_expert_parallel": True,
            "kv_cache_dtype": "fp8",
            "attention_config": {"indexer_kv_dtype": "fp8"},
            "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            "speculative_config": MTP_CONFIG,
            "additional_config": {
                "enable_cpu_binding": True,
                "ascend_compilation_config": {"enable_static_kernel": False},
            },
            "seed": 1024,
        }
        if use_pool:
            pool = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_pool_config(underfs_root), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        state["pool_metrics_active"] = use_pool
        state["leg"] = "A" if use_pool else "B"
        print(f"[kv_pool_leg] {case_name} pool={use_pool}", flush=True)
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="kvpp,prefix_caching,chunked_prefill,long_sequence,mtp,aclgraph",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(os.environ, POOL_ENV)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_glm53_flash_a5_memcache_ssd_130k(tmp_path: Path) -> None:
    _prepare_a5_memcache_runtime()
    underfs_root = str(tmp_path / "underfs")
    os.makedirs(underfs_root, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, ACCURACY_PROMPT_TOKENS, MAX_MODEL_LEN)
    tier3_prompt_ids = build_pool_accuracy_prompt(tokenizer, TIER3_PROMPT_TOKENS, MAX_MODEL_LEN)
    pressure_prompts = _build_pressure_prompts(ACCURACY_PROMPT_TOKENS)
    state: dict[str, Any] = {}

    def _mtp_acceptance_per_pos(runner: Any, leg: str) -> list[float]:
        metrics = runner.model.get_metrics()
        num_drafts = sum(float(metric.value) for metric in metrics if metric.name == "vllm:spec_decode_num_drafts")
        assert num_drafts > 0, "MTP acceptance metrics missing: no drafts recorded"
        rates = calculate_acceptance_per_pos(metrics, MTP_NUM_SPECULATIVE_TOKENS, Counter, Vector)
        assert len(rates) == MTP_NUM_SPECULATIVE_TOKENS, f"unexpected acceptance positions: {rates}"
        assert any(rate > 0 for rate in rates), f"MTP accepted no tokens: {rates}"
        print(f"[kv_pool_acceptance] case={CASE_NAME} leg={leg} rates={rates} drafts={num_drafts:.0f}", flush=True)
        return rates

    def accuracy(runner: Any) -> list[float]:
        if state.get("pool_metrics_active") and "evict_before" not in state:
            metrics_before = _read_memcache_metrics()
            state["evict_before"] = _metric(metrics_before, "memcache_evict_operations_total")
            state["flush_before"] = _metric(metrics_before, "memcache_flush_bytes_total")
        block_size = runner.model.llm_engine.vllm_config.cache_config.block_size
        state["block_size"] = block_size
        assert CACHE_ALIGNMENT_TOKENS % block_size == 0, (
            f"Revalidate A5 cache alignment: block_size={block_size}, alignment={CACHE_ALIGNMENT_TOKENS}"
        )
        tokenizer = runner.model.get_tokenizer()
        prompts, params = [], []
        for index in range(BOUNDARY_REQUESTS):
            tokens = tokenizer.encode(f"Request {index}: continue counting 1, 2, 3, 4. ", add_special_tokens=False)
            prompt_len = block_size - BOUNDARY_PROMPT_HEADROOM - index
            assert prompt_len > 0
            assert prompt_len + BOUNDARY_OUTPUT_TOKENS + BOUNDARY_OUTPUT_STEP * index < MAX_MODEL_LEN
            prompts.append({"prompt_token_ids": (tokens * (prompt_len // len(tokens) + 1))[:prompt_len]})
            params.append(
                SamplingParams(
                    temperature=0,
                    max_tokens=BOUNDARY_OUTPUT_TOKENS + BOUNDARY_OUTPUT_STEP * index,
                    ignore_eos=True,
                    detokenize=False,
                )
            )
        for _ in range(2):
            outputs = runner.model.generate(prompts, params, use_tqdm=False)
            assert len(outputs) == len(prompts)
            for output, sampling in zip(outputs, params, strict=True):
                assert output.finished
                assert len(output.outputs[0].token_ids) == sampling.max_tokens

        secret_outputs = runner.generate_greedy([prompt_ids], max_tokens=MAX_OUTPUT_TOKENS)
        answer = extract_pool_answer(secret_outputs[0][1])
        assert answer == POOL_SECRET, answer
        tier3_outputs = runner.generate_greedy([tier3_prompt_ids], max_tokens=MAX_OUTPUT_TOKENS)
        tier3_answer = extract_pool_answer(tier3_outputs[0][1])
        assert tier3_answer == POOL_SECRET, tier3_answer
        print(f"[kv_pool_acc] case={CASE_NAME} secret answer={answer} tier3 answer={tier3_answer}", flush=True)
        return _mtp_acceptance_per_pos(runner, state.get("leg", "?"))

    def hit(runner: Any) -> dict[str, Any]:
        probe_state: dict[str, Any] = {}

        def storage_probe(stage: str) -> None:
            metrics = _read_memcache_metrics()
            if stage == "after_r1":
                probe_state["evict_after_r1"] = _metric(metrics, "memcache_evict_operations_total")
                probe_state["flush_after_r1"] = _metric(metrics, "memcache_flush_bytes_total")
                return
            if stage == "before_r2":
                deadline = time.monotonic() + TIER3_DRAIN_TIMEOUT_S
                evict_delta = 0.0
                flush_delta = 0.0
                file_count = 0
                bytes_on_disk = 0
                while time.monotonic() < deadline:
                    metrics = _read_memcache_metrics()
                    evict_delta = _metric(metrics, "memcache_evict_operations_total") - probe_state["evict_after_r1"]
                    flush_delta = _metric(metrics, "memcache_flush_bytes_total") - probe_state["flush_after_r1"]
                    file_count, bytes_on_disk = _underfs_files(underfs_root)
                    if evict_delta > 0 and flush_delta > 0 and file_count > 0 and bytes_on_disk > 0:
                        break
                    time.sleep(5)
                assert evict_delta > 0, (
                    f"tier3 pressure did not evict DRAM blocks: evict_delta={evict_delta}; "
                    "increase PRESSURE_PROMPTS or adjust the DRAM tier"
                )
                assert flush_delta > 0 and file_count > 0 and bytes_on_disk > 0, (
                    f"tier3 pressure did not flush to UnderFS: flush_delta={flush_delta}, "
                    f"files={file_count}, bytes={bytes_on_disk}"
                )
                # Let in-flight eviction drain to the low watermark before R2
                # reads the evicted prefix back.
                while time.monotonic() < deadline and _metric(_read_memcache_metrics(), "memcache_evict_running") != 0:
                    time.sleep(1)
                metrics = _read_memcache_metrics()
                probe_state["before_r2_memcache"] = metrics
                print(
                    f"[kv_pool_tier3] case={CASE_NAME} pressure evict+{evict_delta:.0f} "
                    f"flush+{flush_delta:.0f} files={file_count} bytes={bytes_on_disk}",
                    flush=True,
                )
                return
            if stage == "after_r3":
                before = probe_state["before_r2_memcache"]
                rewarm_delta = _delta(before, metrics, "memcache_rewarm_total")
                rewarm_bytes = _delta(before, metrics, "memcache_rewarm_bytes_total")
                ssd_hits = _delta(before, metrics, "memcache_get_hits_ssd_total")
                rewarm_failures = _delta(before, metrics, "memcache_rewarm_failed_total")
                print(
                    f"[kv_pool_tier3] case={CASE_NAME} hit readback rewarm+{rewarm_delta:.0f} "
                    f"rewarm_bytes+{rewarm_bytes:.0f} ssd_hits+{ssd_hits:.0f} rewarm_fail+{rewarm_failures:.0f}",
                    flush=True,
                )
                assert rewarm_delta > 0 or ssd_hits > 0, (
                    f"tier3 hit readback did not rewarm from the file backend: "
                    f"rewarm={rewarm_delta}, ssd_hits={ssd_hits}"
                )
                assert rewarm_bytes > 0 or ssd_hits > 0, (
                    f"tier3 hit readback rewarmed no bytes: rewarm_bytes={rewarm_bytes}, ssd_hits={ssd_hits}"
                )
                assert rewarm_failures == 0, f"tier3 hit readback had failed rewarm operations: {rewarm_failures}"

        expected_hits = expected_pool_hit_tokens(len(prompt_ids), CACHE_ALIGNMENT_TOKENS)
        summary = run_pool_hit_sequence(
            runner,
            block_size=state["block_size"],
            prompt_tokens=len(prompt_ids),
            prompt_ids=prompt_ids,
            lcm_block_size=CACHE_ALIGNMENT_TOKENS,
            min_hit_tokens=expected_hits,
            reset_local_cache=True,
            answer_secret=POOL_SECRET,
            pressure_prompts=pressure_prompts,
            pressure_settle_seconds=PRESSURE_SETTLE_SECONDS,
            storage_probe=storage_probe,
            tag="nightly-a5-n14",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    def verify_tier3(runner: Any) -> None:
        expected_hits = expected_pool_hit_tokens(len(tier3_prompt_ids), CACHE_ALIGNMENT_TOKENS)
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
            "the workload did not evict DRAM blocks to the UnderFS tier"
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

        while time.monotonic() < deadline and _metric(_read_memcache_metrics(), "memcache_evict_running") != 0:
            time.sleep(1)

        reset_local_prefix_cache(runner)
        before_memcache = _read_memcache_metrics()
        before_pool = snapshot_metrics(runner)
        outputs = runner.generate_greedy([tier3_prompt_ids], MAX_OUTPUT_TOKENS)
        after_memcache = _read_memcache_metrics()
        after_pool = snapshot_metrics(runner)
        answer = extract_pool_answer(outputs[0][1])
        rewarm_delta = _delta(before_memcache, after_memcache, "memcache_rewarm_total")
        rewarm_bytes = _delta(before_memcache, after_memcache, "memcache_rewarm_bytes_total")
        ssd_hits = _delta(before_memcache, after_memcache, "memcache_get_hits_ssd_total")
        rewarm_failures = _delta(before_memcache, after_memcache, "memcache_rewarm_failed_total")
        print(
            f"[kv_pool_tier3] case={CASE_NAME} readback answer={answer!r} rewarm+{rewarm_delta:.0f} "
            f"rewarm_bytes+{rewarm_bytes:.0f} ssd_hits+{ssd_hits:.0f} rewarm_fail+{rewarm_failures:.0f}",
            flush=True,
        )
        hits = assert_hit_tokens_at_least(
            before_pool,
            after_pool,
            minimum=expected_hits,
            tag=f"{CASE_NAME} tier3-readback",
        )
        assert answer == POOL_SECRET, f"tier3 readback answer mismatch: {answer!r}"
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
            f"rewarm_bytes+{rewarm_bytes:.0f} ssd_hits+{ssd_hits:.0f} answer={answer} eviction=confirmed",
            flush=True,
        )

    try:
        run_pool_ab(
            case_name=CASE_NAME,
            pool_first=True,
            build_leg=lambda use_pool, leg_name: _leg(use_pool, leg_name, underfs_root, state),
            accuracy=accuracy,
            hit=hit,
            prompt_ids=prompt_ids,
            perf_prompt_tokens=PERF_PROMPT_TOKENS,
            perf_shared_tokens=PERF_SHARED_TOKENS,
            perf_seed_block_tokens=PERF_SEED_BLOCK_TOKENS,
            perf_reset_local=True,
            perf_seed_concurrency=True,
            perf_assert_equal_hits=True,
            perf_hit_tolerance_tokens=PERF_HIT_TOLERANCE_TOKENS,
            throughput_ratio=TIER3_THROUGHPUT_LIMIT,
            acceptance_ratio=ACCEPTANCE_AB_RATIO,
            after_perf=verify_tier3,
        )
    finally:
        shutil.rmtree(underfs_root, ignore_errors=True)
