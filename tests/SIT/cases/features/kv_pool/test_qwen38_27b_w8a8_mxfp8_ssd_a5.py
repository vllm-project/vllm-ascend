"""A5 TP1 Qwen3.8 Mooncake/Memcache SSD A/B watch.

Memcache reinitializes the dedicated 1 TiB UBS IO loop device.
Mooncake requires an SSD filesystem at MOONCAKE_SSD_ROOT; it uses a unique
directory per run, retained until container removal when /tmp is not a bind
mount or volume. /tmp must be disk-backed, not tmpfs. Do not format/mount the raw UBS IO
loop device for Mooncake. Both cases keep the DRAM workload and 95% gate;
neither forces SSD eviction or asserts SSD read-back.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig, MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager, SingleNodeMooncakeManager
from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    expected_pool_hit_tokens,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = os.environ.get("QWEN38_DENSE_MODEL", "/home/weight/Qwen3.8-27B-w8a8-mxfp8")
# Both backend runs in /home/c00893695/qwen38.log report hash/LCM size 896
# on this A5 TP1 checkpoint. Revalidate this constant for another topology.
CACHE_ALIGNMENT_TOKENS = 896
ACCURACY_PROMPT_TOKENS = 64 * 1024 + 4
PERF_PROMPT_TOKENS = 64 * 1024
PERF_SHARED_TOKENS = 66 * CACHE_ALIGNMENT_TOKENS
MAX_MODEL_LEN = 133120
MAX_OUTPUT_TOKENS = 32
CONCURRENCY = 16
BOUNDARY_REQUESTS = 8
BOUNDARY_PROMPT_HEADROOM = 16
BOUNDARY_OUTPUT_TOKENS = 64
BOUNDARY_OUTPUT_STEP = 8

SSD_DEVICE = Path("/dev/loop0")
SSD_BACKING_FILES = frozenset({"/home/ubsio_disk_1T.img", "/data/ubsio_disk_1T.img"})
SSD_SIZE_BYTES = 1024**4
SECTOR_SIZE_BYTES = 512
SSD_LOCAL_SERVICES = 1
SSD_BUFFER_GB = 10
LEG_CLEANUP_TIMEOUT_SECONDS = 180
GIBIBYTE = 1024**3
MOONCAKE_SSD_ROOT = Path("/tmp/mooncake_ssd")
MOONCAKE_SSD_BUDGET_BYTES = 100 * GIBIBYTE
MOONCAKE_SSD_MIN_FREE_BYTES = MOONCAKE_SSD_BUDGET_BYTES + 10 * GIBIBYTE
SSD_PREFETCH_COOLDOWN_SECONDS = 5
SSD_PREFETCH_DEDUP_TTL_SECONDS = 30


def _validate_ssd_device() -> None:
    if not SSD_DEVICE.is_block_device():
        pytest.fail(f"Map the dedicated UBS IO loop device into the container: {SSD_DEVICE}")
    sys_device = Path("/sys/class/block") / SSD_DEVICE.name
    backing_file = sys_device / "loop/backing_file"
    if not backing_file.is_file():
        pytest.fail(f"Expected a dedicated loop device, got {SSD_DEVICE}")
    backing_path = "/" + backing_file.read_text().strip().lstrip("/")
    if backing_path not in SSD_BACKING_FILES:
        pytest.fail(f"Refusing to reinitialize {SSD_DEVICE}: unexpected backing file {backing_path}")
    size_bytes = int((sys_device / "size").read_text()) * SECTOR_SIZE_BYTES
    if size_bytes != SSD_SIZE_BYTES:
        pytest.fail(f"Expected a 1 TiB loop device, got {size_bytes} bytes")
    if (sys_device / "loop/dio").read_text().strip() != "1":
        pytest.fail(f"Enable direct I/O on {SSD_DEVICE} before running this case")
    device_number = (sys_device / "dev").read_text().strip()
    for mount in Path("/proc/self/mountinfo").read_text().splitlines():
        if mount.split()[2] == device_number:
            pytest.fail(f"Refusing to reinitialize mounted device {SSD_DEVICE}")
    probe = subprocess.run(["blkid", "-p", str(SSD_DEVICE)], capture_output=True, text=True, check=False)
    if probe.returncode != 2:
        pytest.fail(
            f"Expected an unused cache device without filesystem/partition signatures: "
            f"{SSD_DEVICE}, blkid exit={probe.returncode}, {probe.stdout} {probe.stderr}"
        )


def _new_mooncake_ssd_directory(case_name: str) -> str:
    # Use a separate directory per run; do not delete user-provided roots.
    if MOONCAKE_SSD_ROOT.resolve() != MOONCAKE_SSD_ROOT:
        pytest.fail(f"Use an absolute SSD directory without symlinks: {MOONCAKE_SSD_ROOT}")
    MOONCAKE_SSD_ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(MOONCAKE_SSD_ROOT).free < MOONCAKE_SSD_MIN_FREE_BYTES:
        pytest.fail(f"Insufficient free space for the Mooncake SSD budget at {MOONCAKE_SSD_ROOT}")
    directory = tempfile.mkdtemp(prefix=f"{case_name}_", dir=MOONCAKE_SSD_ROOT)
    print(f"[kv_pool_ssd] Mooncake offload directory: {directory}", flush=True)
    return directory


def _pool_manager(backend: str, case_name: str):
    if backend == "mooncake":
        return SingleNodeMooncakeManager(
            MooncakeKVPoolConfig(
                master_port=get_open_port(),
                metrics_port=get_open_port(),
                master_extra_args=(
                    "--enable_offload=true",
                    "--offload_on_evict=true",
                    "--offload_force_evict=false",
                ),
                config={
                    "metadata_server": "P2PHANDSHAKE",
                    "protocol": "ascend",
                    "device_name": "",
                    "global_segment_size": "16GB",
                    "local_buffer_size": "1GB",
                    "preferred_segment": False,
                    "prefer_alloc_in_same_node": True,
                    "enable_ssd_offload": True,
                    "ssd_offload_path": _new_mooncake_ssd_directory(case_name),
                    "enable_ssd_prefetch": True,
                    "ssd_prefetch_cooldown_sec": SSD_PREFETCH_COOLDOWN_SECONDS,
                    "ssd_prefetch_dedup_ttl_sec": SSD_PREFETCH_DEDUP_TTL_SECONDS,
                },
            ),
            case_name,
        )
    if backend == "memcache":
        return SingleNodeMemcacheManager(
            MemcacheKVPoolConfig(
                meta_service_port=get_open_port(),
                config_store_port=get_open_port(),
                config={
                    "meta": {
                        "ock.mmc.log_level": "info",
                        "ock.mmc.evict_threshold_high": 70,
                        "ock.mmc.evict_threshold_low": 60,
                    },
                    "local": {
                        "ock.mmc.log_level": "info",
                        "ock.mmc.local_service.world_size": 256,
                        "ock.mmc.local_service.protocol": "device_urma",
                        "ock.mmc.local_service.dram.size": "16GB",
                        "ock.mmc.local_service.max.dram.size": "16GB",
                        "ock.mmc.local_service.storage.enabled": True,
                        "ubsio.disk.path": str(SSD_DEVICE),
                        "ubsio.mem.size_in_gb": SSD_BUFFER_GB,
                        "ubsio.standalone.device_count": SSD_LOCAL_SERVICES,
                        "ubsio.standalone.force_new_disk": True,
                    },
                },
            ),
            case_name,
        )
    raise ValueError(f"Unsupported pool backend: {backend}")


@contextmanager
@wait_until_npu_memory_free(target_free_percentage=0.8, max_wait_seconds=LEG_CLEANUP_TIMEOUT_SECONDS)
def _qwen_ssd_leg(backend: str, use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = {
            "tensor_parallel_size": 1,
            "dtype": "bfloat16",
            "quantization": "ascend",
            "language_model_only": True,
            "gpu_memory_utilization": 0.85,
            "max_model_len": MAX_MODEL_LEN,
            "max_num_seqs": CONCURRENCY,
            "max_num_batched_tokens": 4096,
            "enable_prefix_caching": True,
            "mamba_cache_mode": "align",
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
            if backend == "mooncake":
                stack.enter_context(
                    patch.dict(
                        os.environ,
                        {
                            "MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES": str(MOONCAKE_SSD_BUDGET_BYTES),
                            "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE": str(MOONCAKE_SSD_BUDGET_BYTES),
                            "MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY": "lru",
                            "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES": str(GIBIBYTE),
                        },
                    )
                )
            manager = stack.enter_context(_pool_manager(backend, case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": {
                    "backend": backend,
                    "lookup_rpc_port": "1",
                    "use_layerwise": backend == "memcache",
                },
            }
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


@pytest.mark.parametrize("backend", ("mooncake", "memcache"))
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
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "PYTHONHASHSEED": "0",
        "HCCL_BUFFSIZE": "512",
        "OMP_NUM_THREADS": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen38_w8a8_mxfp8_pool_ssd_ab(backend: str) -> None:
    if backend == "memcache":
        _validate_ssd_device()
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, ACCURACY_PROMPT_TOKENS, MAX_MODEL_LEN)
    state: dict[str, int] = {}

    def accuracy(runner: Any) -> None:
        block_size = runner.model.llm_engine.vllm_config.cache_config.block_size
        state["block_size"] = block_size
        assert (
            CACHE_ALIGNMENT_TOKENS % block_size == 0
        ), f"Revalidate A5 cache alignment: block_size={block_size}, alignment={CACHE_ALIGNMENT_TOKENS}"
        tokenizer = runner.model.get_tokenizer()
        prompts, params = [], []
        for index in range(BOUNDARY_REQUESTS):
            tokens = tokenizer.encode(f"Request {index}: continue counting 1, 2, 3, 4. ", add_special_tokens=False)
            prompt_len = block_size - BOUNDARY_PROMPT_HEADROOM - index
            assert prompt_len > 0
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
        print(f"[kv_pool_acc] backend={backend} secret answer={answer}", flush=True)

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
            tag=f"a5-qwen38-{backend}-ssd",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    def build_leg(use_pool: bool, case_name: str):
        return _qwen_ssd_leg(backend, use_pool, case_name)

    run_pool_ab(
        case_name=f"a5_qwen38_w8a8_mxfp8_{backend}_ssd",
        pool_first=True,
        build_leg=build_leg,
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prompt_ids,
        token_identity=False,
        perf_prompt_tokens=PERF_PROMPT_TOKENS,
        perf_shared_tokens=PERF_SHARED_TOKENS,
        perf_seed_block_tokens=CACHE_ALIGNMENT_TOKENS,
        perf_reset_local=True,
        perf_seed_concurrency=True,
        perf_assert_equal_hits=True,
        throughput_ratio=0.95,
    )
