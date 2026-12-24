# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Diagnostic copy of the DSV4.1 A5 DP8 x TP1 Memcache watch from PR #24858.

A Nightly-A5 run reproduces the engine start hang of runs 48945645962 and 49711298681 and
prints the stacks of the hung processes. Before the engines start, the case also reports
what the Memcache backend guide expects from the container, applies the documented launch
settings that the original case leaves out, and runs the repository's KV pool environment
check. It is not meant to be merged.
"""

from __future__ import annotations

import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.common.stack_dump import find_stack_dump_tools
from tests.e2e.conftest import DPVllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    build_pool_accuracy_prompt,
    expected_pool_hit_tokens,
    extract_pool_answer,
    resolve_model_path,
    run_pool_ab,
    run_pool_hit_sequence,
)

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
DP_SIZE = 8
BLOCK_SIZE = 128
PROMPT_TOKENS = 64 * 1024 + 4
PERF_PROMPT_TOKENS = 64 * 1024
PERF_SHARED_TOKENS = 461 * BLOCK_SIZE
MAX_MODEL_LEN = 141312
MAX_OUTPUT_TOKENS = 32
SPECULATIVE_TOKENS = 5
START_TIMEOUT_SECONDS = 4800.0
REQUEST_TIMEOUT_SECONDS = 3000.0
SECRET = "7391"
MEMCACHE_DRAM_GB = 10

# The nightly image ships neither tool, and the workflow that runs this case is taken from
# `main`, so a pull request cannot add them to its install step.
_STACK_DUMP_INSTALL = (
    ("py-spy", [[sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "py-spy"]]),
    ("gdb", [["apt-get", "update"], ["apt-get", "install", "-y", "gdb"]]),
)


def _install_stack_dump_tools() -> None:
    """Install the tools that `DPVllmRunner` uses to dump the stacks of a timed-out worker."""
    for tool, commands in _STACK_DUMP_INSTALL:
        if shutil.which(tool) is not None:
            continue
        if shutil.which(commands[0][0]) is None:
            print(f"[diag] {tool} is missing and {commands[0][0]} is not available to install it", flush=True)
            continue
        for command in commands:
            print(f"[diag] installing {tool}: {' '.join(command)}", flush=True)
            subprocess.run(command, check=False)
    print(f"[diag] stack dump tools: {[tool for tool, _, _ in find_stack_dump_tools()]}", flush=True)


# What the Memcache backend guide expects for Ascend 950PR&950DT: paths mounted into the
# container and variables that the launch environment exports.
DOCUMENTED_MOUNTS = (
    "/dev/ummu",
    "/dev/uburma",
    "/usr/bin/urma_admin",
    "/lib/route.conf",
    "/etc/hccl_rootinfo.json",
    "/etc/hccn.conf",
)
DOCUMENTED_ENVS = (
    "ASCEND_LOCAL_COMM_RES",
    "PYTHONHASHSEED",
    "VLLM_USE_V2_MODEL_RUNNER",
    "HCCL_OP_EXPANSION_MODE",
    "HCCL_BUFFSIZE",
    "HCCL_CONNECT_TIMEOUT",
    "HCCL_EXEC_TIMEOUT",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS",
    "OMP_PROC_BIND",
    "OMP_NUM_THREADS",
    "PYTORCH_NPU_ALLOC_CONF",
)
# The environment that the image and the workflow hand to pytest, taken before the case
# patches anything.
CONTAINER_ENV = dict(os.environ)
ENVCHECK = Path(__file__).resolve().parents[5] / "examples" / "kvpool_envcheck" / "kvpool_envcheck.py"


def _apply_documented_env() -> None:
    """Export what the 950DT Memcache launch scripts export and the original case leaves out.

    The worker processes are spawned after this point and inherit the result.
    """
    os.environ.setdefault("ASCEND_LOCAL_COMM_RES", '{"version":"1.3"}')
    spec = importlib.util.find_spec("memcache_hybrid")
    if spec is None or not spec.submodule_search_locations:
        return
    library = Path(spec.submodule_search_locations[0]) / "lib"
    paths = [path for path in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if path]
    if library.is_dir() and str(library) not in paths:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([str(library), *paths])
        print(f"[diag] added {library} to LD_LIBRARY_PATH", flush=True)


def _report_documented_prerequisites() -> None:
    """Print what the Memcache backend guide expects and what this run provides.

    `container` is the value that the image and the workflow handed to pytest, and
    `effective` is the value that the worker processes inherit.
    """
    for path in DOCUMENTED_MOUNTS:
        print(f"[diag] mount {path}: {'present' if os.path.exists(path) else 'MISSING'}", flush=True)
    prefixes = ("MMC_", "ASCEND_", "MF_", "TEST_MF_")
    names = set(DOCUMENTED_ENVS)
    names.update(name for name in (*CONTAINER_ENV, *os.environ) if name.startswith(prefixes))
    for name in sorted(names):
        container = CONTAINER_ENV.get(name, "<unset>")
        effective = os.environ.get(name, "<unset>")
        print(f"[diag] env {name}: container={container}, effective={effective}", flush=True)


def _run_envcheck() -> None:
    """Run the repository's KV pool environment check with the settings of this case."""
    command = [
        sys.executable,
        str(ENVCHECK),
        "--hardware",
        "A5",
        "--backend",
        "memcache",
        "--managed-memory-mb",
        str(DP_SIZE * MEMCACHE_DRAM_GB * 1024),
        "--deployment-mode",
        "single-node",
        "--link-type",
        "ub",
    ]
    print(f"[diag] running {shlex.join(command)}", flush=True)
    try:
        # Exit codes: 0 passed, 10 warnings, 20 blocking issues, 2 input or rule error.
        result = subprocess.run(command, check=False, timeout=600)
        print(f"[diag] kvpool_envcheck exit code {result.returncode}", flush=True)
    except subprocess.TimeoutExpired:
        print("[diag] kvpool_envcheck did not finish within 600s", flush=True)


def _print_file(path: Path, tail: int | None = None) -> None:
    """Print a file, or only its last `tail` lines, when it exists."""
    if not path.is_file():
        print(f"[diag] {path} does not exist", flush=True)
        return
    lines = path.read_text(errors="replace").splitlines()
    print(f"[diag] {path}:\n" + "\n".join(lines[-tail:] if tail else lines), flush=True)


@contextmanager
def _memcache_leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        kwargs: dict[str, Any] = {
            "data_parallel_size": DP_SIZE,
            "tensor_parallel_size": 1,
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
            "speculative_config": {"method": "dspark", "num_speculative_tokens": SPECULATIVE_TOKENS},
            "additional_config": {"multistream_overlap_shared_expert": True, "combine_quant_mode": 4},
        }
        if use_pool:
            config = MemcacheKVPoolConfig(
                meta_service_port=get_open_port(),
                config_store_port=get_open_port(),
                config={
                    "meta": {
                        "ock.mmc.log_level": "info",
                        # Required by the Memcache backend guide and absent from the original case.
                        "ock.mmc.meta_service.metrics_url": f"http://127.0.0.1:{get_open_port()}",
                    },
                    "local": {
                        "ock.mmc.log_level": "info",
                        "ock.mmc.local_service.world_size": 256,
                        "ock.mmc.local_service.protocol": "device_urma",
                        "ock.mmc.local_service.dram.size": f"{MEMCACHE_DRAM_GB}GB",
                        "ock.mmc.local_service.max.dram.size": f"{MEMCACHE_DRAM_GB}GB",
                    },
                },
            )
            manager = stack.enter_context(SingleNodeMemcacheManager(config, case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            for name in ("mmc-meta.conf", "mmc-local.conf"):
                _print_file(manager.runtime_dir / name)
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": {
                    "backend": "memcache",
                    "lookup_rpc_port": "1",
                    "use_layerwise": False,
                },
            }
        runner = stack.enter_context(
            DPVllmRunner(
                MODEL,
                dp_start_timeout=START_TIMEOUT_SECONDS,
                dp_request_timeout=REQUEST_TIMEOUT_SECONDS,
                **kwargs,
            )
        )
        try:
            yield runner
        finally:
            if use_pool:
                # What the MetaService saw during a hang is only recorded in its own log.
                _print_file(manager.log_path, tail=60)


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
        "HCCL_CONNECT_TIMEOUT": "1200",
        "HCCL_EXEC_TIMEOUT": "3600",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3000",
        "VLLM_ENGINE_READY_TIMEOUT_S": "4800",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_dsv41_flash_fp8_memcache_dp8() -> None:
    _install_stack_dump_tools()
    _apply_documented_env()
    _report_documented_prerequisites()
    _run_envcheck()
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, PROMPT_TOKENS, MAX_MODEL_LEN, secret=SECRET)

    def accuracy(runner: Any) -> None:
        outputs = runner.generate_greedy([prompt_ids] * DP_SIZE, max_tokens=MAX_OUTPUT_TOKENS)
        assert len(outputs) == DP_SIZE
        answers = [extract_pool_answer(text) for _, text in outputs]
        assert answers == [SECRET] * DP_SIZE, answers
        print(f"[kv_pool_acc] dsv41-a5 memcache answers={answers}", flush=True)

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=BLOCK_SIZE,
            prompt_tokens=len(prompt_ids),
            prompt_ids=prompt_ids,
            replicas=DP_SIZE,
            max_tokens=MAX_OUTPUT_TOKENS,
            lcm_block_size=BLOCK_SIZE,
            min_hit_tokens=expected_pool_hit_tokens(len(prompt_ids), BLOCK_SIZE),
            # Keep DSpark enabled, as in the YAML. Validate the semantic answer
            # on all replicas rather than requiring identical draft-dependent
            # output token streams (the shared helper supports DSpark this way).
            check_output=False,
            answer_secret=SECRET,
            tag="a5-dsv41-fp8-memcache-dp8",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    run_pool_ab(
        case_name="a5_dsv41_flash_fp8_memcache_dp8",
        pool_first=True,
        build_leg=_memcache_leg,
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prompt_ids,
        max_tokens=MAX_OUTPUT_TOKENS,
        token_identity=False,
        perf_prompt_tokens=PERF_PROMPT_TOKENS,
        perf_shared_tokens=PERF_SHARED_TOKENS,
        perf_seed_block_tokens=BLOCK_SIZE,
        perf_assert_equal_hits=True,
        throughput_ratio=0.90,
    )
