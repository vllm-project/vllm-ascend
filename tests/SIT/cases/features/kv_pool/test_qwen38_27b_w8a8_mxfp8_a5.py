# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 TP1 Qwen3.8 W8A8-MXFP8 pool watch, using PR #22099's shared A/B runner."""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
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

MODEL = "Eco-Tech/Qwen3.8-27B-w8a8-mxfp8"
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


def _print_env_diagnostics() -> None:
    """Print host facts that decide whether memcache/HYBM can initialize here."""
    for path in ("/etc/hccn.conf", "/usr/local/Ascend/driver/version.info"):
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                lines = handle.read().splitlines()
        except OSError as exc:
            print(f"[kv_pool_diag] {path}: unreadable ({exc})", flush=True)
            continue
        print(f"[kv_pool_diag] {path}: {len(lines)} lines", flush=True)
        for line in lines[:10]:
            print(f"[kv_pool_diag]   {line}", flush=True)


def _pool_manager(backend: str, case_name: str):
    if backend == "mooncake":
        return SingleNodeMooncakeManager(
            MooncakeKVPoolConfig(
                master_port=get_open_port(),
                metrics_port=get_open_port(),
                config={
                    "metadata_server": "P2PHANDSHAKE",
                    "protocol": "ascend",
                    "device_name": "",
                    "global_segment_size": "16GB",
                    "local_buffer_size": "1GB",
                    "preferred_segment": False,
                    "prefer_alloc_in_same_node": True,
                    "enable_ssd_offload": False,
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
                    "meta": {"ock.mmc.log_level": "debug"},
                    "local": {
                        "ock.mmc.log_level": "debug",
                        "ock.mmc.local_service.world_size": 256,
                        "ock.mmc.local_service.protocol": "device_urma",
                        "ock.mmc.local_service.dram.size": "16GB",
                        "ock.mmc.local_service.max.dram.size": "16GB",
                    },
                },
            ),
            case_name,
        )
    raise ValueError(f"Unsupported pool backend: {backend}")


@contextmanager
def _qwen_leg(backend: str, use_pool: bool, case_name: str):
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
            manager = stack.enter_context(_pool_manager(backend, case_name))
            server_envs = dict(manager.server_envs)
            # A runner may supply physical endpoint resources. Do not replace
            # them with auto-discovery, matching test_glm5_3_flash_pd.py.
            if backend == "memcache" and not any(
                name in os.environ for name in ("ASCEND_LOCAL_COMM_RES", "ASCEND_GLOBAL_RESOURCE_CONFIG")
            ):
                server_envs["ASCEND_LOCAL_COMM_RES"] = '{"version":"1.3"}'
            stack.enter_context(patch.dict(os.environ, server_envs))
            # Debug aid: prove the transport overrides reach the engine env.
            print(
                f"[kv_pool_env] backend={backend} "
                f"FULL_MESH={os.environ.get('TEST_MF_TRANSPORT_FULL_MESH')} "
                f"HYBM_4K_PAGE={os.environ.get('MF_HYBM_ENABLE_4K_PAGE')} "
                f"LOCAL_COMM_RES={os.environ.get('ASCEND_LOCAL_COMM_RES')}",
                flush=True,
            )
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": {
                    "backend": backend,
                    "lookup_rpc_port": "1",
                    # The memcache GVA (layerwise) data plane hangs during
                    # local-service init on this driver (right after the HYBM
                    # GVA precheck); use the non-layerwise BM path instead.
                    "use_layerwise": False,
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
        # Single-node device_urma peer2net/CLOS route selection hangs the
        # memcache local service on A5; force the on-board full-mesh path.
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
        # The full-mesh data plane also requires 4K HYBM pages; without this
        # the memcache local service hangs right after the HYBM GVA precheck.
        "MF_HYBM_ENABLE_4K_PAGE": "1",
        # memfabric's only transport-layer downgrade switch: use the legacy
        # indirect device RDMA transport manager instead of the V4 path.
        "TRANSPORT_MANAGER": "INDIRECT",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen38_w8a8_mxfp8_pool_ab(backend: str) -> None:
    _print_env_diagnostics()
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
            tag=f"a5-qwen38-{backend}",
        )
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    def build_leg(use_pool: bool, case_name: str):
        return _qwen_leg(backend, use_pool, case_name)

    run_pool_ab(
        case_name=f"a5_qwen38_w8a8_mxfp8_{backend}",
        pool_first=False,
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
