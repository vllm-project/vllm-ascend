# SPDX-License-Identifier: Apache-2.0
"""V4.1 Flash FP8 A5 mixed serving, scaled from the eight-card SIT recipe.

Use one DP4/TP1/EP4 server and the complete 1017 checkpoint, including real
Engram tables. Short requests check serving, not GPQA accuracy/performance.
"""

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import requests
import yaml
from prometheus_client.parser import text_string_to_metric_families
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free

RECIPE = Path(__file__).resolve().parents[3] / "SIT/cases/models/configs/DeepSeek/DeepSeek_V41_Flash_FP8_A5_Mixed.yaml"
MODEL_NAME = "deepseek-v41-mixed-test"
DP_SIZE = 4
OUTPUT_TOKENS = 16
DRAFT_TOKENS = 5


def check_checkpoint(model):
    """Fail before startup if the runner lacks the indexed full checkpoint."""
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
        assert (model / name).is_file(), f"Missing V4.1 Flash checkpoint file: {model / name}; sync the A5 cache"
    config = json.loads((model / "config.json").read_text())
    text_config = config.get("text_config", config)
    assert "deepseek_v41" in text_config["model_type"], text_config["model_type"]
    assert text_config["engram_layer_ids"], "The mixed case must retain real Engram tables"
    assert any(text_config["compress_ratios"]), "The mixed case must retain compressed attention"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    assert index["weight_map"] and index["metadata"]["total_size"] > 0
    assert any("mtp" in name.split(".") for name in index["weight_map"]), "DSpark weights are required"
    for shard in set(index["weight_map"].values()):
        path = model / shard
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty checkpoint shard: {path}"
    return text_config["vocab_size"]


def serving_config(port):
    """Keep the SIT feature settings, bounding resources for the A5 PR runner."""
    recipe = yaml.safe_load(RECIPE.read_text())["test_cases"][0]
    args = list(recipe["server_cmd"])
    for flag, value in {
        "--host": "127.0.0.1",
        "--port": str(port),
        "--data-parallel-size": str(DP_SIZE),
        "--max-model-len": "2048",
        "--max-num-batched-tokens": "512",
        "--max-num-seqs": "4",
    }.items():
        args[args.index(flag) + 1] = value
    args += [
        "--served-model-name",
        MODEL_NAME,
        "--data-parallel-size-local",
        str(DP_SIZE),
        "--load-format",
        "safetensors",
        "--safetensors-load-strategy",
        "lazy",
        "--worker-extension-cls",
        "tests.e2e.common.deepseek_v41_mixed.DeepSeekV41MixedWorker",
        "--kv-cache-memory-bytes",
        str(1024**3),
        "--seed",
        "0",
        "--generation-config",
        "vllm",
        "--limit-mm-per-prompt",
        json.dumps({"image": 0}),
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
    ]
    # Use the runner's allocation, never the recipe's eight physical devices.
    devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3").split(",")[:DP_SIZE]
    devices = [device.strip() for device in devices]
    assert len(devices) == DP_SIZE and len(set(devices)) == DP_SIZE and all(devices), devices
    env = {key: str(value) for key, value in recipe["envs"].items()}
    env.update(
        SERVER_PORT=str(port),
        ASCEND_RT_VISIBLE_DEVICES=",".join(devices),
        VLLM_SERVER_DEV_MODE="1",  # Enables the test worker RPC extension.
        VLLM_BATCH_INVARIANT="0",  # Exercise chunked prefill and prefix reuse.
    )
    return Path(recipe["model"]), args, env


class DeepSeekV41MixedServer(RemoteOpenAIServer):
    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            # A constructor failure never enters the context manager.
            if hasattr(self, "proc"):
                self._terminate_server()
            raise


def rpc(url, method):
    response = requests.post(url + "/collective_rpc", json={"method": method}, timeout=60)
    response.raise_for_status()
    return [
        item for result in response.json()["results"] for item in (result if isinstance(result, list) else [result])
    ]


def check_workers(url, environment):
    workers = rpc(url, "v41_mixed_inspect")
    assert len(workers) == DP_SIZE and {worker["dp_rank"] for worker in workers} == set(range(DP_SIZE))
    assert {str(worker["physical_device"]) for worker in workers} == set(
        environment["ASCEND_RT_VISIBLE_DEVICES"].split(",")
    )
    for worker in workers:
        assert worker["visible_devices"] == environment["ASCEND_RT_VISIBLE_DEVICES"]
        assert tuple(worker[key] for key in ("tp", "dp", "ep")) == (1, DP_SIZE, DP_SIZE)
        assert not worker["has_kv_transfer"]
        assert worker["quantization"] == "deepseek_v4_fp8"
        assert worker["has_engram"] and worker["engram_offload"] and worker["engram_shared"]
        assert worker["has_speculator"] and worker["spec_method"] == "dspark"
        assert worker["draft_tokens"] == DRAFT_TOKENS
        assert worker["prefix_caching"] and worker["graph_mode"] == "FULL_DECODE_ONLY"


def complete(url, length, rank, vocab_size):
    response = requests.post(
        url + "/v1/completions",
        headers={"X-data-parallel-rank": str(rank)},
        json={
            "model": MODEL_NAME,
            "prompt": [10 + i % 1000 for i in range(length)],
            "temperature": 0,
            "max_tokens": OUTPUT_TOKENS,
            "ignore_eos": True,
            "logprobs": 1,
            "return_token_ids": True,
            "cache_salt": f"v41-mixed-{length}-{rank}",
        },
        timeout=600,
    )
    assert response.ok, f"HTTP {response.status_code}: {response.text}"
    result = response.json()
    assert result["usage"]["completion_tokens"] == OUTPUT_TOKENS
    assert len(result["choices"]) == 1
    choice = result["choices"][0]
    assert choice["finish_reason"] == "length"
    assert len(choice["token_ids"]) == OUTPUT_TOKENS
    assert all(0 <= token < vocab_size for token in choice["token_ids"])
    logs = choice["logprobs"]
    assert len(logs["tokens"]) == len(logs["token_logprobs"]) == OUTPUT_TOKENS
    assert all(math.isfinite(value) for value in logs["token_logprobs"])
    return result


def check_drafts(url):
    """Allow asynchronous metric publication, requiring drafts on all engines."""
    deadline = time.monotonic() + 30
    while True:
        response = requests.get(url + "/metrics", timeout=60)
        response.raise_for_status()
        counts = {
            sample.labels["engine"]: sample.value
            for family in text_string_to_metric_families(response.text)
            for sample in family.samples
            if sample.name == "vllm:spec_decode_num_drafts_total"
        }
        if len(counts) == DP_SIZE and all(value > 0 for value in counts.values()):
            return
        assert time.monotonic() < deadline, f"All mixed engines must draft tokens: {counts}"
        time.sleep(0.5)


@pytest.mark.e2e_model("deepseek-ai/DeepSeek-V4.1-Flash-1017")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="dspark,aclgraph,chunked_prefill,prefix_caching,cpu_offloading,logprobs,mixed_lengths",
    parallel="DP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization="MXFP4,MXFP8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free()
def test_deepseek_v41_flash_mixed():
    """Cover all DP ranks, chunk/SWA boundaries, prefix reuse and chat serving."""
    port = get_open_port()
    model, args, environment = serving_config(port)
    vocab_size = check_checkpoint(model)
    url = f"http://127.0.0.1:{port}"
    with DeepSeekV41MixedServer(
        str(model),
        args,
        server_host="127.0.0.1",
        server_port=port,
        auto_port=False,
        env_dict=environment,
        max_wait_seconds=2800,
    ):
        check_workers(url, environment)
        rpc(url, "v41_mixed_probe")
        response = requests.post(
            url + "/v1/completions",
            json={"model": MODEL_NAME, "prompt": "Hello", "max_tokens": -1},
            timeout=60,
        )
        assert response.status_code == 400, response.text
        for rank in range(DP_SIZE):
            complete(url, 128, rank, vocab_size)
        with ThreadPoolExecutor(max_workers=DP_SIZE) as pool:
            futures = [
                pool.submit(complete, url, length, index % DP_SIZE, vocab_size)
                for index, length in enumerate((127, 129, 511, 512, 513, 1153))
            ]
            for future in futures:
                future.result()
        reused = complete(url, 1153, 1, vocab_size)
        assert reused["usage"]["prompt_tokens_details"]["cached_tokens"] > 128, reused
        response = requests.post(
            url + "/v1/chat/completions",
            json={
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": "What is 1 + 1?"}],
                "temperature": 0,
                "max_tokens": OUTPUT_TOKENS,
                "ignore_eos": True,
            },
            timeout=600,
        )
        assert response.ok, response.text
        chat = response.json()
        assert chat["usage"]["completion_tokens"] == OUTPUT_TOKENS
        choice = chat["choices"][0]
        assert choice["finish_reason"] == "length" and choice["message"]["role"] == "assistant"
        assert any(choice["message"].get(key) for key in ("content", "reasoning", "reasoning_content")), chat
        records = rpc(url, "v41_mixed_records")
        assert len(records) == DP_SIZE and {worker["dp_rank"] for worker in records} == set(range(DP_SIZE))
        assert all(worker["graph_replays"] > 0 for worker in records), records
        check_drafts(url)
