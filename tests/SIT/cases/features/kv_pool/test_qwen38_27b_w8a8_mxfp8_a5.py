# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 TP1 Qwen3.8-27B W8A8-MXFP8 three-level (HBM -> DRAM -> SSD) mooncake
pool A/B nightly cases.

The e2e case covers the non-layerwise, non-speculative baseline. This nightly
file stacks the pool with the features it does not cover: the layerwise data
plane and MTP speculative decoding. Both variants shrink the DRAM segment so
the fixed 8-wave workload evicts blocks onto the SSD tier, then verify bytes on
disk and a cold-prompt readback from tier 3 after clearing the local cache.
"""

from __future__ import annotations

import contextlib
import inspect
import os
import shutil
import tempfile
import time
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.utils.network_utils import get_open_port
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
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
from tests.e2e.pull_request.one_card.model_runner_v2.utils import calculate_acceptance_per_pos

MODEL = "Eco-Tech/Qwen3.8-27B-w8a8-mxfp8"
# The A5 TP1 checkpoint reports hash/LCM granularity 896; revalidate this
# constant when the checkpoint or topology changes.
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
CASE_PREFIX = "a5_qwen38_w8a8_mxfp8_mooncake_tier3"
MTP_NUM_SPECULATIVE_TOKENS = 3
MTP_CONFIG = {"method": "mtp", "num_speculative_tokens": MTP_NUM_SPECULATIVE_TOKENS}
THROUGHPUT_RATIO = {"layerwise": 0.85, "mtp": 0.85}
# Pool leg MTP acceptance per draft position must stay within 35% of the
# no-pool control leg, matching the repo's existing MTP pool case standard.
ACCEPTANCE_AB_RATIO = 0.65
GIBIBYTE = 1024**3
# The old 2-tier case used 16GB; keep that as the DRAM tier so the shared
# 64K prompt and concurrent waves have headroom (8GB rejected puts with -200
# once offload-on-evict pinned memory). The 8-wave workload still turns over
# well above 16GB and evicts early prompts onto SSD; the 96GiB SSD quota keeps
# the early target prompt resident on the SSD tier.
MOONCAKE_DRAM_TIER = "16GB"
MOONCAKE_SSD_QUOTA_BYTES = 96 * GIBIBYTE
MOONCAKE_OFFLOAD_BUCKET_BYTES = 64 * 1024 * 1024
# A 64K hybrid prompt suspends ~4.2GB on the SSD read path; the default 1GiB
# staging buffer returns BUFFER_OVERFLOW, so size it above one full prompt.
MOONCAKE_OFFLOAD_LOCAL_BUFFER_BYTES = 8 * GIBIBYTE
MOONCAKE_OFFLOAD_DRAIN_S = 30
MASTER_OFFLOAD_ARGS = (
    "--enable_offload=true",
    "--offload_on_evict=true",
    "--offload_force_evict=false",
    "--client_ttl=120",
)
MOONCAKE_OFFLOAD_ENV = {
    "MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES": str(MOONCAKE_OFFLOAD_LOCAL_BUFFER_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES": str(MOONCAKE_OFFLOAD_BUCKET_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE": str(MOONCAKE_SSD_QUOTA_BYTES),
    "MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES": str(MOONCAKE_SSD_QUOTA_BYTES),
    "MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY": "lru",
}


def _require_tier3_support() -> None:
    """Fail loudly when the installed Mooncake cannot serve a tier-3 readback."""
    try:
        from mooncake.store import ExistOptions, MooncakeDistributedStore  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - runner-only import
        raise AssertionError(f"mooncake tier3 requires mooncake.store with ExistOptions: {exc}") from exc
    setup = MooncakeDistributedStore.setup
    try:
        has_offload = "enable_ssd_offload" in inspect.signature(setup).parameters
    except (TypeError, ValueError):
        has_offload = "enable_ssd_offload" in (setup.__doc__ or "")
    assert has_offload, "installed Mooncake setup() lacks enable_ssd_offload (need v0.3.11+)"
    try:
        has_prefetch = hasattr(ExistOptions(), "prefetch_to_memory")
    except Exception:
        has_prefetch = False
    assert has_prefetch, (
        "installed Mooncake lacks ExistOptions.prefetch_to_memory (Mooncake#4272); tier-3 readback unusable"
    )


def _new_ssd_offload_root(case_name: str) -> str:
    base_root = os.environ.get("QWEN38_POOL_SSD_ROOT") or tempfile.gettempdir()
    os.makedirs(base_root, exist_ok=True)
    return tempfile.mkdtemp(prefix=f"{case_name}_mooncake_ssd_", dir=base_root)


def _ssd_bytes_on_disk(root: str) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(dirpath, filename))
    return total


def _build_mooncake_pool_config(case_name: str) -> tuple[MooncakeKVPoolConfig, str]:
    ssd_root = _new_ssd_offload_root(case_name)
    config = MooncakeKVPoolConfig(
        master_port=get_open_port(),
        metrics_port=get_open_port(),
        master_extra_args=MASTER_OFFLOAD_ARGS,
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            "global_segment_size": MOONCAKE_DRAM_TIER,
            "local_buffer_size": "1GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
            "enable_ssd_offload": True,
            "ssd_offload_path": ssd_root,
            "enable_ssd_prefetch": True,
            "ssd_prefetch_cooldown_sec": 5,
            "ssd_prefetch_dedup_ttl_sec": 30,
        },
    )
    return config, ssd_root


@contextmanager
def _leg(variant: str, use_pool: bool, case_name: str, state: dict[str, Any]):
    """Leg A enables the mooncake pool; leg B keeps everything else identical."""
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
        if variant == "mtp":
            kwargs["speculative_config"] = MTP_CONFIG
        if use_pool:
            config, ssd_root = _build_mooncake_pool_config(case_name)
            state["ssd_root"] = ssd_root
            state["leg"] = "A"
            stack.callback(shutil.rmtree, ssd_root, ignore_errors=True)
            stack.enter_context(patch.dict(os.environ, MOONCAKE_OFFLOAD_ENV))
            manager = stack.enter_context(SingleNodeMooncakeManager(config, case_name))
            stack.enter_context(patch.dict(os.environ, manager.server_envs))
            kwargs["kv_transfer_config"] = {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_both",
                "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": {
                    "backend": "mooncake",
                    "lookup_rpc_port": "1",
                    "use_layerwise": variant == "layerwise",
                },
            }
        else:
            state["leg"] = "B"
        yield stack.enter_context(VllmRunner(MODEL, **kwargs))


def _run_case(variant: str) -> None:
    _require_tier3_support()
    case_name = f"{CASE_PREFIX}_{variant}"
    strict_output = variant == "layerwise"
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(MODEL), trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, ACCURACY_PROMPT_TOKENS, MAX_MODEL_LEN)
    state: dict[str, Any] = {}

    def _mtp_acceptance_per_pos(runner: Any, leg: str) -> list[float]:
        metrics = runner.model.get_metrics()
        num_drafts = sum(float(metric.value) for metric in metrics if metric.name == "vllm:spec_decode_num_drafts")
        assert num_drafts > 0, "MTP acceptance metrics missing: no drafts recorded"
        rates = calculate_acceptance_per_pos(metrics, MTP_NUM_SPECULATIVE_TOKENS, Counter, Vector)
        assert len(rates) == MTP_NUM_SPECULATIVE_TOKENS, f"unexpected acceptance positions: {rates}"
        assert any(rate > 0 for rate in rates), f"MTP accepted no tokens: {rates}"
        print(
            f"[kv_pool_acceptance] case={case_name} leg={leg} rates={rates} drafts={num_drafts:.0f}",
            flush=True,
        )
        return rates

    def accuracy(runner: Any) -> list[float] | None:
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
        print(f"[kv_pool_acc] case={case_name} secret answer={answer}", flush=True)
        if variant == "mtp":
            return _mtp_acceptance_per_pos(runner, state.get("leg", "?"))
        return None

    def hit(runner: Any) -> dict[str, Any]:
        summary = run_pool_hit_sequence(
            runner,
            block_size=state["block_size"],
            prompt_tokens=len(prompt_ids),
            prompt_ids=prompt_ids,
            lcm_block_size=CACHE_ALIGNMENT_TOKENS,
            min_hit_tokens=expected_pool_hit_tokens(len(prompt_ids), CACHE_ALIGNMENT_TOKENS),
            reset_local_cache=True,
            check_output=strict_output,
            answer_secret=POOL_SECRET,
            tag=f"a5-qwen38-{variant}",
        )
        state["expected_tokens"] = summary["hit_outputs"][0]
        summary["hit_outputs"] = summary["hit_outputs"][:1]
        return summary

    def verify_tier3(runner: Any) -> None:
        ssd_root = state["ssd_root"]
        time.sleep(MOONCAKE_OFFLOAD_DRAIN_S)
        ssd_bytes = _ssd_bytes_on_disk(ssd_root)
        assert ssd_bytes > 0, (
            f"tier3 WRITE/eviction failed: no bytes persisted under {ssd_root} after 8 x 16 requests "
            f"with a {MOONCAKE_DRAM_TIER} DRAM tier; check --offload_on_evict, enable_ssd_offload and bucket size"
        )
        reset_local_prefix_cache(runner)
        before = snapshot_metrics(runner)
        outputs = runner.generate_greedy([prompt_ids], MAX_OUTPUT_TOKENS)
        after = snapshot_metrics(runner)
        hits = assert_hit_tokens_at_least(
            before,
            after,
            minimum=expected_pool_hit_tokens(len(prompt_ids), CACHE_ALIGNMENT_TOKENS),
            tag=f"{case_name} tier3-readback",
        )
        answer = extract_pool_answer(outputs[0][1])
        assert answer == POOL_SECRET, f"tier3 readback answer mismatch: {answer!r}"
        if strict_output:
            assert list(outputs[0][0]) == state["expected_tokens"], "tier3 readback tokens differ from cold hit outputs"
        print(
            f"[kv_pool_tier3] case={case_name} dram_tier={MOONCAKE_DRAM_TIER} "
            f"ssd_bytes={ssd_bytes} readback_hits={hits:.0f} answer={answer} eviction=confirmed",
            flush=True,
        )

    run_pool_ab(
        case_name=case_name,
        pool_first=False,
        build_leg=lambda use_pool, leg_name: _leg(variant, use_pool, leg_name, state),
        accuracy=accuracy,
        hit=hit,
        prompt_ids=prompt_ids,
        token_identity=strict_output,
        perf_prompt_tokens=PERF_PROMPT_TOKENS,
        perf_shared_tokens=PERF_SHARED_TOKENS,
        perf_seed_block_tokens=CACHE_ALIGNMENT_TOKENS,
        perf_reset_local=True,
        perf_seed_concurrency=True,
        perf_assert_equal_hits=True,
        throughput_ratio=THROUGHPUT_RATIO[variant],
        acceptance_ratio=ACCEPTANCE_AB_RATIO if variant == "mtp" else None,
        after_perf=verify_tier3,
    )


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="aclgraph,prefix_caching,chunked_prefill,long_sequence",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="piecewise",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "PYTHONHASHSEED": "0",
        "HCCL_BUFFSIZE": "512",
        "OMP_NUM_THREADS": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen38_27b_w8a8_mxfp8_pool_ab_layerwise() -> None:
    _run_case("layerwise")


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="aclgraph,prefix_caching,chunked_prefill,long_sequence,mtp",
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
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        "PYTHONHASHSEED": "0",
        "HCCL_BUFFSIZE": "512",
        "OMP_NUM_THREADS": "1",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen38_27b_w8a8_mxfp8_pool_ab_mtp() -> None:
    _run_case("mtp")
