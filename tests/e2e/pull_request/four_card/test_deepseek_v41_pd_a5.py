# SPDX-License-Identifier: Apache-2.0
"""V4.1 Flash A5 DP2/EP2 prefill -> DP2/EP2 decode functional serving.

Use the cached, complete 1017 checkpoint and its real Engram tables. These
short requests check serving and hybrid KV transfer, not model accuracy.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.deepseek_v41_pd_utils import DeepSeekV41PDServer, rpc, serving_env
from tests.e2e.common.deepseek_v41_pd_utils import hixl_log_envs_fixture as hixl_log_envs_fixture
from tests.e2e.common.deepseek_v41_pd_utils import resolve_pd_resources_fixture as resolve_pd_resources_fixture
from tests.e2e.common.glm53flash_pd_checks import check_completion
from tests.e2e.conftest import wait_until_npu_memory_free

MODEL_PATH = Path("/root/.cache/modelscope/hub/models/deepseek-ai/DeepSeek-V4.1-Flash-1017")
MODEL_NAME = "deepseek-v41-pd-test"
OUTPUT_TOKENS = 16
DRAFT_TOKENS = 5


def check_checkpoint(model):
    """Fail before discovery if the runner lacks the indexed full checkpoint."""
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
        assert (model / name).is_file(), f"Missing V4.1 Flash checkpoint file: {model / name}; sync the A5 cache"
    config = json.loads((model / "config.json").read_text())
    text_config = config.get("text_config", config)
    assert "deepseek_v41" in text_config["model_type"], text_config["model_type"]
    assert text_config["engram_layer_ids"], "The P/D case must retain real Engram tables"
    assert any(text_config["compress_ratios"]), "The P/D case must retain compressed attention"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    assert index["weight_map"] and index["metadata"]["total_size"] > 0
    assert any("mtp" in name.split(".") for name in index["weight_map"]), "DSpark weights are required"
    for shard in set(index["weight_map"].values()):
        path = model / shard
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty checkpoint shard: {path}"


def serve_args(port, kv_port, producer, eager, prefix_caching, comm_resources):
    topology = {
        "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 1},
        "decode": {"dp_size": 2, "tp_size": 1, "pcp_size": 1},
        "ascend_local_comm_res_path": str(comm_resources),
    }
    args = [
        str(MODEL_PATH),
        "--served-model-name",
        MODEL_NAME,
        "--port",
        str(port),
        "--load-format",
        "safetensors",
        "--safetensors-load-strategy",
        "lazy",
        "--worker-extension-cls",
        "tests.e2e.common.deepseek_v41_pd.DeepSeekV41PDWorker",
        "--dtype",
        "bfloat16",
        "--quantization",
        "deepseek_v4_fp8",
        "--tokenizer-mode",
        "deepseek_v41",
        "--tensor-parallel-size",
        "1",
        "--data-parallel-size",
        "2",
        "--data-parallel-size-local",
        "2",
        "--enable-expert-parallel",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "512",
        "--block-size",
        "128",
        "--kv-cache-memory-bytes",
        str(1024**3),
        "--seed",
        "0",
        "--generation-config",
        "vllm",
        "--limit-mm-per-prompt",
        json.dumps({"image": 0}),
        "--enable-chunked-prefill",
        "--enable-prompt-tokens-details",
        "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching",
        "--engram-config",
        json.dumps({"cpu_offload": True, "dp_shared_memory": True}),
        "--speculative-config",
        json.dumps(
            {
                "method": "dspark",
                "num_speculative_tokens": DRAFT_TOKENS,
                "enforce_eager": True,
            }
        ),
        "--additional-config",
        json.dumps({"enable_cpu_binding": False, "enable_fused_mc2": 0}),
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "MooncakeHybridConnector",
                "kv_role": "kv_producer" if producer else "kv_consumer",
                "kv_port": kv_port,
                "kv_connector_extra_config": topology,
            }
        ),
    ]
    if prefix_caching:
        args.append("--swa-bounded-replay")
    if producer or eager:
        args.append("--enforce-eager")
    else:
        args += [
            "--compilation-config",
            json.dumps(
                {
                    "cudagraph_mode": "FULL_DECODE_ONLY",
                    "cudagraph_capture_sizes": [6, 12, 24],
                }
            ),
        ]
    return args


def complete(url, prompt, dp_rank, **kwargs):
    response = requests.post(
        url + "/v1/completions",
        headers={"X-data-parallel-rank": str(dp_rank)},
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "temperature": 0,
            "max_tokens": OUTPUT_TOKENS,
            "ignore_eos": True,
            "logprobs": 1,
            "return_token_ids": True,
            **kwargs,
        },
        timeout=600,
    )
    assert response.ok, f"HTTP {response.status_code}: {response.text}"
    return response.json()


def check_workers(url, role_start, discovery, resources, eager, prefix_caching):
    workers = rpc(url, "v41_pd_inspect")
    assert len(workers) == 2
    assert {worker["dp_rank"] for worker in workers} == {0, 1}
    probes = discovery["probes"][role_start : role_start + 2]
    assert {worker["physical_device"] for worker in workers} == {probe["physical"] for probe in probes}
    for worker in workers:
        assert worker["visible_devices"] == ",".join(discovery["assigned"][role_start : role_start + 2])
        resource_file = resources / f"ub_endpoint_npu_{worker['physical_device']}.json"
        assert worker["comm_resources"] == json.loads(resource_file.read_text())
        assert tuple(worker[key] for key in ("tp", "pcp", "dp", "ep")) == (1, 1, 2, 2)
        assert worker["connector"] == "MooncakeHybridConnector"
        assert worker["role"] == ("kv_producer" if role_start == 0 else "kv_consumer")
        assert worker["has_engram"] and worker["engram_offload"] and worker["engram_shared"]
        assert worker["has_speculator"] and worker["spec_method"] == "dspark"
        assert worker["draft_tokens"] == DRAFT_TOKENS
        assert worker["prefix_caching"] == prefix_caching
        assert worker["graph_mode"] == ("NONE" if role_start == 0 or eager else "FULL_DECODE_ONLY")


def check_drafts(url):
    """Wait for asynchronous metric publication and require drafts on both engines."""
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
        if len(counts) == 2 and all(value > 0 for value in counts.values()):
            return
        assert time.monotonic() < deadline, f"Both decode engines must draft tokens: {counts}"
        time.sleep(0.5)


@pytest.mark.parametrize("eager,prefix_caching", [(True, False), (False, True)], ids=["eager", "graph-prefix"])
@pytest.mark.e2e_model("deepseek-ai/DeepSeek-V4.1-Flash-1017")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="dspark,chunked_prefill,prefix_caching,cpu_offloading,logprobs,mixed_lengths",
    parallel="DP,EP",
    deploy="pd_disaggregation",
    hardware="A5",
    quantization="MXFP4,MXFP8",
    graph_mode="eager,full_decode_only",
)
@wait_until_npu_memory_free()
def test_deepseek_v41_flash_pd(eager, prefix_caching, hixl_log_envs, resolve_pd_resources):
    """Exercise both decode ranks, SWA/chunk boundaries, concurrency and recovery."""
    check_checkpoint(MODEL_PATH)
    environment = serving_env()
    environment.update(HCCL_OP_EXPANSION_MODE="CCU_SCHED", HCCL_BUFFSIZE="1024", VLLM_BATCH_INVARIANT="0")
    resources = resolve_pd_resources(environment)
    discovery = json.loads((resources.parent / "discovery.json").read_text())
    p_port, d_port = get_open_port(), get_open_port()
    p_url, d_url = f"http://127.0.0.1:{p_port}", f"http://127.0.0.1:{d_port}"
    servers = [
        serve_args(p_port, 26770, True, eager, prefix_caching, resources),
        serve_args(d_port, 26970, False, eager, prefix_caching, resources),
    ]
    with DeepSeekV41PDServer(servers, env_dict=environment, env_dicts=hixl_log_envs, max_wait_seconds=2800):
        for url, start in ((p_url, 0), (d_url, 2)):
            check_workers(url, start, discovery, resources, eager, prefix_caching)
        rpc(d_url, "v41_pd_probe")
        response = requests.post(
            d_url + "/v1/completions",
            json={"model": MODEL_NAME, "prompt": "Hello", "max_tokens": -1},
            timeout=60,
        )
        assert response.status_code == 400, response.text

        def generate(length, rank):
            prompt = [10 + i % 1000 for i in range(length)]
            salt = f"v41-pd-{length}-{rank}"
            prefill = complete(
                p_url,
                prompt,
                rank,
                max_tokens=1,
                cache_salt=salt,
                kv_transfer_params={"do_remote_decode": True},
            )
            transfer = prefill.get("kv_transfer_params")
            assert transfer and transfer.get("do_remote_prefill"), prefill
            assert any(transfer.get("remote_block_ids", [])), transfer
            result = complete(d_url, prompt, rank, cache_salt=salt, kv_transfer_params=transfer)
            check_completion(result, OUTPUT_TOKENS)
            assert len(result["choices"]) == 1
            tokens = result["choices"][0]["token_ids"]
            assert len(tokens) == OUTPUT_TOKENS and all(0 <= token < 129280 for token in tokens)
            return rank, transfer["remote_request_id"], prefill

        requests_done = [generate(128, rank) for rank in (0, 1)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(generate, length, index % 2) for index, length in enumerate((127, 129, 511, 512, 513, 1153))
            ]
            requests_done += [future.result() for future in futures]
        # Probe successful reads before a repeated request can take a local
        # full-prefix shortcut. Every cold transfer must reach its decode rank.
        records = rpc(d_url, "v41_pd_records")
        assert len(records) == 2 and {worker["dp_rank"] for worker in records} == {0, 1}
        for worker in records:
            transfers = worker["transfers"]
            expected = {request for rank, request, _ in requests_done if rank == worker["dp_rank"]}
            assert expected <= {record["remote_request_id"] for record in transfers}, worker
            assert all(len(record["blocks_per_group"]) > 1 for record in transfers), worker
            if not eager:
                assert worker["graph_replays"] > 0, worker
        check_drafts(d_url)
        if prefix_caching:
            _, _, reused = generate(1153, 1)
            assert reused["usage"]["prompt_tokens_details"]["cached_tokens"] > 128, reused
