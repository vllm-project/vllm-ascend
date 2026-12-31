# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Qwen3.8-27B-w8a8 KV pool A/B on a single-node PD deployment."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import pytest
import requests
from transformers import AutoTokenizer
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.multi_node.external_dp.utils import (
    terminate_process_tree,
    wait_http_ready,
)
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMooncakeManager
from tests.e2e.conftest import RemotePDServer, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import (
    POOL_SECRET,
    build_pool_accuracy_prompt,
    extract_pool_answer,
    run_pool_ab,
    run_pool_hit_sequence,
)

POOL_MODEL = os.environ.get("QWEN38_PD_MODEL_PATH", "Eco-Tech/Qwen3.8-27B-w8a8")
SERVED_MODEL = "qwen38-27b"

TP_SIZE = 2
BLOCK_SIZE = 896
LCM_BLOCK_SIZE = 896
PROMPT_TOKENS = 16388
PERF_PROMPT_TOKENS = 10 * LCM_BLOCK_SIZE
MAX_MODEL_LEN = max(PROMPT_TOKENS, PERF_PROMPT_TOKENS) + 128
PREFILL_MAX_NUM_SEQS = 16
PREFILL_MAX_NUM_BATCHED_TOKENS = 4096
DECODE_MAX_NUM_SEQS = 32
DECODE_MAX_NUM_BATCHED_TOKENS = 512

READY_TIMEOUT_S = float(os.environ.get("KV_POOL_PD_READY_TIMEOUT_S", "2800"))
REQUEST_TIMEOUT_S = float(os.environ.get("KV_POOL_PD_REQUEST_TIMEOUT_S", "1800"))
PROXY_READY_TIMEOUT_S = 600
# Ranks turn healthy before the KV transfer backend finishes mounting its host
# segment; the first request sent earlier than this can read a partial transfer.
LEG_SETTLE_S = float(os.environ.get("KV_POOL_PD_LEG_SETTLE_S", "60"))
METRIC_SETTLE_INTERVAL_S = 0.5
METRIC_SETTLE_TIMEOUT_S = 8.0
PROXY_SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "examples"
    / "disaggregated_prefill_v1"
    / "load_balance_proxy_layerwise_server_example.py"
)

CASE_NAME = "qwen38_tp2_pd_mooncake_pool_watch"

os.environ.setdefault("HCCL_INTRA_PCIE_ENABLE", "0")
os.environ.setdefault("HCCL_INTRA_ROCE_ENABLE", "1")

MTP_CONFIG = {"method": "qwen3_5_mtp", "num_speculative_tokens": 3}
COMPILATION_CONFIG = {"cudagraph_mode": "FULL_DECODE_ONLY"}

SERVER_ENV = {
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_KV_CACHE_LAYOUT": "HND",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_RPC_TIMEOUT": "3600000",
    "VLLM_ENGINE_READY_TIMEOUT_S": "36000",
    "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "30000",
    "VLLM_MOONCAKE_CONNECTOR_TIMEOUT": "1800",
    # Cover the Ascend write budget (33s per attempt, retried twice) so a batch
    # transfer cannot report completion while the target buffer is still being
    # written.
    "MC_TRANSFER_TIMEOUT": "120",
    "HCCL_BUFFSIZE": "1024",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "OMP_PROC_BIND": "false",
    "OMP_NUM_THREADS": "10",
}


def _build_mooncake_pool_config() -> MooncakeKVPoolConfig:
    return MooncakeKVPoolConfig(
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "global_segment_size": "2GB",
            "local_buffer_size": "5GB",
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
        },
        master_port=get_open_port(),
        metrics_port=get_open_port(),
    )


def _store_connector(role: str) -> dict[str, Any]:
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": role,
        "kv_connector_extra_config": {
            "backend": "mooncake",
            "lookup_rpc_port": "1",
            "use_layerwise": False,
        },
    }


def _transfer_config(role: str, kv_port: str, *, use_pool: bool) -> str:
    handoff = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": role,
        "kv_port": kv_port,
        "kv_connector_extra_config": {"use_layerwise": True},
    }
    if not use_pool:
        return json.dumps(handoff)
    return json.dumps(
        {
            "kv_connector": "MultiConnector",
            "kv_role": role,
            "kv_port": kv_port,
            "kv_connector_extra_config": {"connectors": [handoff, _store_connector(role)]},
        }
    )


def _common_args(port: int, role: str, *, use_pool: bool, kv_port: str) -> list[str]:
    return [
        POOL_MODEL,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--served-model-name",
        SERVED_MODEL,
        "--trust-remote-code",
        "--tensor-parallel-size",
        str(TP_SIZE),
        "--quantization",
        "ascend",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        "0.9",
        "--speculative-config",
        json.dumps(MTP_CONFIG),
        "--kv-transfer-config",
        _transfer_config(role, kv_port, use_pool=use_pool),
    ]


def _prefill_args(port: int, *, use_pool: bool, kv_port: str) -> list[str]:
    """Prefill node: eager, wide chunks.

    Both legs keep the local prefix cache on because the hybrid Mamba state
    only aligns with the KV block size when prefix caching is enabled. The
    pool leg clears it before every measured request instead.
    """
    return [
        *_common_args(port, "kv_producer", use_pool=use_pool, kv_port=kv_port),
        "--max-num-seqs",
        str(PREFILL_MAX_NUM_SEQS),
        "--max-num-batched-tokens",
        str(PREFILL_MAX_NUM_BATCHED_TOKENS),
        "--enforce-eager",
        "--enable-prefix-caching",
    ]


def _decode_args(port: int, *, use_pool: bool, kv_port: str) -> list[str]:
    """Decode node: one spec step per schedule and FULL_DECODE_ONLY graphs.

    Both legs keep the decode local prefix cache on so the hybrid Mamba state
    uses the attention block size. The case clears it before every measured
    request, so a decode-side hit cannot stand in for the prefill or pool hit.
    """
    return [
        *_common_args(port, "kv_consumer", use_pool=use_pool, kv_port=kv_port),
        "--max-num-seqs",
        str(DECODE_MAX_NUM_SEQS),
        "--max-num-batched-tokens",
        str(DECODE_MAX_NUM_BATCHED_TOKENS),
        "--async-scheduling",
        "--compilation-config",
        json.dumps(COMPILATION_CONFIG),
        "--enable-prefix-caching",
    ]


class _PDRunner:
    """Greedy generation through the PD proxy plus engine counters."""

    def __init__(
        self,
        proxy_url: str,
        prefill_port: int,
        decode_port: int,
        *,
        reset_prefill: bool,
        reset_decode: bool,
    ) -> None:
        self._url = f"{proxy_url}/v1/completions"
        self._prefill = f"http://127.0.0.1:{prefill_port}"
        self._decode = f"http://127.0.0.1:{decode_port}"
        self._reset_prefill = reset_prefill
        self._reset_decode = reset_decode

    def _request(self, prompt: Any, max_tokens: int) -> tuple[list[int], str]:
        response = requests.post(
            self._url,
            json={
                "model": SERVED_MODEL,
                "prompt": prompt,
                "temperature": 0.0,
                "ignore_eos": True,
                "return_token_ids": True,
                "max_tokens": max_tokens,
            },
            timeout=REQUEST_TIMEOUT_S,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        return list(choice["prompt_token_ids"]) + list(choice["token_ids"]), choice["text"]

    def generate_greedy(self, prompts: list[Any], max_tokens: int) -> list[tuple[list[int], str]]:
        if self._reset_decode and not self._reset_engine(self._decode):
            print("[kv_pool] decode local prefix cache reset failed; D hits may pollute this leg", flush=True)
        with ThreadPoolExecutor(max_workers=min(len(prompts), 16)) as executor:
            return list(executor.map(lambda prompt: self._request(prompt, max_tokens), prompts))

    @staticmethod
    def _reset_engine(base_url: str) -> bool:
        response = requests.post(
            f"{base_url}/reset_prefix_cache",
            params={"reset_running_requests": True, "reset_external": False},
            timeout=60,
        )
        response.raise_for_status()
        return bool(response.json().get("success"))

    def reset_prefix_cache(self, *, reset_running_requests: bool = False, reset_connector: bool = False) -> bool:
        """Reset the prefill node's local cache, never the pool or the decode cache."""
        if not self._reset_prefill:
            return True
        response = requests.post(
            f"{self._prefill}/reset_prefix_cache",
            params={
                "reset_running_requests": reset_running_requests,
                "reset_external": reset_connector,
            },
            timeout=60,
        )
        response.raise_for_status()
        return bool(response.json().get("success"))

    @staticmethod
    def _scrape(base_url: str) -> dict[str, float]:
        text = requests.get(f"{base_url}/metrics", timeout=60).text
        metrics: dict[str, float] = {}
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            name, _, value = line.rpartition(" ")
            name = name.split("{", 1)[0]
            if name.endswith("_total"):
                name = name[: -len("_total")]
            try:
                metrics[name] = metrics.get(name, 0.0) + float(value)
            except ValueError:
                continue
        return metrics

    def _snapshot(self) -> dict[str, float]:
        metrics = self._scrape(self._prefill)
        decode = self._scrape(self._decode)
        name = "vllm:prefix_cache_hits"
        metrics[name] = metrics.get(name, 0.0) + decode.get(name, 0.0)
        return metrics

    def get_metrics(self) -> dict[str, float]:
        counters = ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries", "vllm:external_prefix_cache_hits")
        previous = self._snapshot()
        deadline = time.monotonic() + METRIC_SETTLE_TIMEOUT_S
        while time.monotonic() < deadline:
            time.sleep(METRIC_SETTLE_INTERVAL_S)
            current = self._snapshot()
            if all(current.get(name) == previous.get(name) for name in counters):
                return current
            previous = current
        return previous


@contextmanager
def _layerwise_proxy(prefill_port: int, decode_port: int):
    """The push connector is decoder-first and dispatches prefill by metaserver."""
    port = get_open_port()
    command = [
        sys.executable,
        str(PROXY_SCRIPT),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--prefiller-hosts",
        "127.0.0.1",
        "--prefiller-ports",
        str(prefill_port),
        "--decoder-hosts",
        "127.0.0.1",
        "--decoder-ports",
        str(decode_port),
    ]
    process = subprocess.Popen(command, start_new_session=True)
    try:
        wait_http_ready(f"http://127.0.0.1:{port}/healthcheck", timeout=PROXY_READY_TIMEOUT_S)
        yield f"http://127.0.0.1:{port}"
    finally:
        terminate_process_tree(process.pid)


@contextmanager
def _leg(use_pool: bool, case_name: str):
    with ExitStack() as stack:
        env = dict(SERVER_ENV)
        if use_pool:
            manager = stack.enter_context(SingleNodeMooncakeManager(_build_mooncake_pool_config(), case_name))
            env.update(manager.server_envs)
        kv_port = str(get_open_port())
        prefill_port, decode_port = get_open_port(), get_open_port()
        stack.enter_context(
            RemotePDServer(
                [
                    _prefill_args(prefill_port, use_pool=use_pool, kv_port=kv_port),
                    _decode_args(decode_port, use_pool=use_pool, kv_port=kv_port),
                ],
                env_dict=env,
                max_wait_seconds=READY_TIMEOUT_S,
            )
        )
        proxy_url = stack.enter_context(_layerwise_proxy(prefill_port, decode_port))
        time.sleep(LEG_SETTLE_S)
        yield _PDRunner(
            proxy_url,
            prefill_port,
            decode_port,
            reset_prefill=use_pool,
            reset_decode=True,
        )


@pytest.mark.e2e_model(POOL_MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="mtp,kvpp,prefix_caching,chunked_prefill",
    parallel="TP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free()
def test_qwen38_w8a8_pd_mooncake_pool_ab() -> None:
    tokenizer = AutoTokenizer.from_pretrained(POOL_MODEL, trust_remote_code=True)
    prompt_ids = build_pool_accuracy_prompt(tokenizer, PROMPT_TOKENS, MAX_MODEL_LEN)

    def _accuracy(runner: _PDRunner) -> None:
        outputs = runner.generate_greedy([prompt_ids], 32)
        answer = extract_pool_answer(outputs[0][1])
        assert answer == POOL_SECRET, answer

    def _hit(runner: _PDRunner) -> dict[str, Any]:
        return run_pool_hit_sequence(
            runner,
            block_size=BLOCK_SIZE,
            prompt_tokens=PROMPT_TOKENS,
            prompt_ids=prompt_ids,
            lcm_block_size=LCM_BLOCK_SIZE,
            reset_local_cache=True,
            answer_secret=POOL_SECRET,
            check_output=False,
            tag="qwen38-pd-mooncake",
        )

    run_pool_ab(
        case_name=CASE_NAME,
        build_leg=_leg,
        accuracy=_accuracy,
        hit=_hit,
        prompt_ids=prompt_ids,
        perf_prompt_tokens=PERF_PROMPT_TOKENS,
        token_identity=False,
        trim_perf_waves=True,
        # The pool leg clears the prefill local cache before every measured
        # request, and both legs clear the decode local cache, so A hits can
        # only come from the pool and B hits only from the prefill cache.
        perf_reset_local=True,
        perf_seed_concurrency=True,
        perf_assert_equal_hits=True,
        pool_first=True,
    )


@pytest.mark.e2e_model(POOL_MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="mtp,prefix_caching",
    parallel="TP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free()
def test_qwen38_w8a8_pd_layerwise_native_apis() -> None:
    """Messages and Responses complete the D-to-metaserver-to-P round trip on real engines."""
    text = "Count from one to ten in English."
    cases = {
        "messages": ({"max_tokens": 16, "messages": [{"role": "user", "content": text}]}, {"message_stop"}),
        "responses": ({"max_output_tokens": 16, "input": text}, {"response.completed", "response.incomplete"}),
    }
    with _leg(use_pool=False, case_name="qwen38_tp2_pd_layerwise_native_apis") as runner:
        base_url = runner._url.removesuffix("/completions")
        models = requests.get(f"{base_url}/models", timeout=60)
        models.raise_for_status()
        assert SERVED_MODEL in [model["id"] for model in models.json()["data"]]

        for api, (body, final_types) in cases.items():
            for stream in (False, True):
                # A request ID mismatch leaves D waiting for KV, so do not use
                # the long timeout of the 16K-token pool requests.
                response = requests.post(
                    f"{base_url}/{api}",
                    json={"model": SERVED_MODEL, "temperature": 0.0, "stream": stream, **body},
                    timeout=300,
                )
                assert response.status_code == 200, response.text
                if stream:
                    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
                    assert events[-1]["type"] in final_types, events[-1]
                else:
                    assert response.json()["usage"]["output_tokens"] > 0
