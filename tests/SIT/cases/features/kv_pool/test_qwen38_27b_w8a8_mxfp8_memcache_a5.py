# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Nightly memcache KV-pool A/B watch for Qwen3.8-27B W8A8-MXFP8 TP1 on A5.

This nightly case mirrors the memcache A5 e2e watch and additionally requires
the three-level pool eviction path to be exercised by the workload: DRAM tier
blocks are evicted and flushed to the UBS IO local-directory file backend
(UnderFS), then read back through SSD->DRAM rewarm after clearing the local
prefix cache. The old prompt is deliberately sized to fit the DRAM headroom so
each rewarm round completes with zero failed rewarm attempts.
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

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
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

MODEL = "Eco-Tech/Qwen3.8-27B-w8a8-mxfp8"
TP_SIZE = 1
# The A5 TP1 checkpoint reports hash/LCM granularity 896.
CACHE_ALIGNMENT_TOKENS = 896
ACCURACY_PROMPT_TOKENS = 64 * 1024 + 4
# The tier-3 readback prompt stays small enough that its rewarm fits in the
# free headroom of the 16GB DRAM tier without transient allocation failures.
TIER3_PROMPT_TOKENS = 6 * 1024 + 4
PERF_PROMPT_TOKENS = 64 * 1024
PERF_SHARED_TOKENS = 66 * CACHE_ALIGNMENT_TOKENS
MAX_MODEL_LEN = 133120
MAX_OUTPUT_TOKENS = 32
CONCURRENCY = 16
BOUNDARY_REQUESTS = 8
BOUNDARY_PROMPT_HEADROOM = 16
BOUNDARY_OUTPUT_TOKENS = 64
BOUNDARY_OUTPUT_STEP = 8
CASE_NAME = "qwen38_27b_tp1_memcache_eviction_a5"
MEMCACHE_DRAM_SIZE = "16GB"
UBSIO_MEM_SIZE_GB = 10
TIER3_DRAIN_TIMEOUT_S = 120
METRICS_PORT = get_open_port()
CONTAINER_KEYWORDS = ("kubepods", "containerd", "docker", "crio", "lxc")
DOCKERENV_FILE = Path("/.dockerenv")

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
    """Make the nightly runner able to start MemCache on A5.

    The e2e workflow pre-provisions these through run_selected_tests.sh, while
    the nightly single-node workflow runs pytest directly.
    """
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


@contextmanager
def _leg(use_pool: bool, case_name: str, underfs_root: str, state: dict[str, Any]):
    """Leg A enables the memcache pool; leg B keeps everything else identical."""
    with ExitStack() as stack:
        kwargs: dict[str, Any] = {
            "tensor_parallel_size": TP_SIZE,
            "distributed_executor_backend": "mp",
            "dtype": "bfloat16",
            "quantization": "ascend",
            "language_model_only": True,
            "gpu_memory_utilization": 0.85,
            "max_model_len": MAX_MODEL_LEN,
            "max_num_seqs": CONCURRENCY,
            "max_num_batched_tokens": 4096,
            "enable_prefix_caching": True,
            "disable_hybrid_kv_cache_manager": False,
            "disable_log_stats": False,
            "enable_chunked_prefill": True,
            "async_scheduling": True,
            "seed": 1024,
            "compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"},
            "additional_config": {
                "enable_cpu_binding": True,
                "ascend_compilation_config": {"enable_static_kernel": False},
            },
        }
        if use_pool:
            pool = stack.enter_context(SingleNodeMemcacheManager(_build_memcache_pool_config(underfs_root), case_name))
            stack.enter_context(patch.dict(os.environ, pool.server_envs))
            kwargs["kv_transfer_config"] = POOL_KV_TRANSFER_CONFIG
        state["pool_metrics_active"] = use_pool
        print(f"[kv_pool_leg] {case_name} pool={use_pool}", flush=True)
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="aclgraph,prefix_caching,chunked_prefill,long_sequence",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONHASHSEED": "0",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "HCCL_BUFFSIZE": "512",
        "OMP_NUM_THREADS": "1",
        "MF_HYBM_ENABLE_4K_PAGE": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen38_27b_w8a8_mxfp8_memcache_tier3_eviction_a5(tmp_path: Path) -> None:
    _prepare_a5_memcache_runtime()
    underfs_root = str(tmp_path / "underfs")
    os.makedirs(underfs_root, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, ACCURACY_PROMPT_TOKENS, MAX_MODEL_LEN)
    tier3_prompt_ids = build_pool_accuracy_prompt(tokenizer, TIER3_PROMPT_TOKENS, MAX_MODEL_LEN)
    state: dict[str, Any] = {}

    def accuracy(runner: Any) -> None:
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

        question = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 4242 + 1717? Reply with only the integer."}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        answers = runner.model.generate([question], SamplingParams(temperature=0, max_tokens=MAX_OUTPUT_TOKENS))
        assert answers[0].outputs[0].text.strip() == "5959", answers
        secret_outputs = runner.generate_greedy([prompt_ids], max_tokens=MAX_OUTPUT_TOKENS)
        answer = extract_pool_answer(secret_outputs[0][1])
        assert answer == POOL_SECRET, answer
        tier3_outputs = runner.generate_greedy([tier3_prompt_ids], max_tokens=MAX_OUTPUT_TOKENS)
        tier3_answer = extract_pool_answer(tier3_outputs[0][1])
        assert tier3_answer == POOL_SECRET, tier3_answer
        print(f"[kv_pool_acc] case={CASE_NAME} secret answer={answer} tier3 answer={tier3_answer}", flush=True)

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=state["block_size"],
            prompt_tokens=len(prompt_ids),
            prompt_ids=prompt_ids,
            lcm_block_size=CACHE_ALIGNMENT_TOKENS,
            min_hit_tokens=expected_pool_hit_tokens(len(prompt_ids), CACHE_ALIGNMENT_TOKENS),
            reset_local_cache=True,
            answer_secret=POOL_SECRET,
            tag="qwen38-a5-memcache-eviction",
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

        # Let any post-perf eviction settle so the DRAM tier has headroom for
        # the readback rewarm.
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
            perf_seed_block_tokens=CACHE_ALIGNMENT_TOKENS,
            perf_reset_local=True,
            perf_seed_concurrency=True,
            perf_assert_equal_hits=True,
            after_perf=verify_tier3,
        )
    finally:
        shutil.rmtree(underfs_root, ignore_errors=True)
