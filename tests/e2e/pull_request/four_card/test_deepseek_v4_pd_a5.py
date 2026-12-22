# SPDX-License-Identifier: Apache-2.0
"""V4 Flash A5 PCP2/EP2 prefill -> DP2/EP2 decode, following GLM PR #22314.

Use a prebuilt eight-layer 0731 checkpoint to limit memory use during DSpark
startup. Keep all three draft blocks for functional P/D and graph coverage.
"""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.glm53flash_pd_checks import check_completion
from tests.e2e.conftest import wait_until_npu_memory_free

# Reuse #22314's model-independent startup cleanup, HIXL discovery/retry and
# log fixtures without changing the GLM files or importing its test function.
from tests.e2e.pull_request.four_card.test_glm5_3_flash_pd import FlashPDServer, rpc, serving_env
from tests.e2e.pull_request.four_card.test_glm5_3_flash_pd import hixl_log_envs as hixl_log_envs
from tests.e2e.pull_request.four_card.test_glm5_3_flash_pd import (
    resolve_flash_pd_resources as resolve_flash_pd_resources,
)

MODEL_PATH = Path("/root/.cache/modelscope/hub/models/vllm-ascend/DeepSeek-V4-Flash-0731-8L-DSpark")
MODEL_NAME = "deepseek-v4-pd-test"
OUTPUT_TOKENS = 16
DRAFT_TOKENS = 5
SOURCE_LAYERS = (0, 1, 2, 3, 4, 40, 41, 42)


def check_checkpoint(model):
    """Check the offline crop before HIXL discovery without reading 39 GiB of weights."""
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "reduction_manifest.json"):
        path = model / name
        assert path.is_file() and path.stat().st_size, f"Missing {path}. Sync the prebuilt 8L DSpark cache on A5."

    manifest = json.loads((model / "reduction_manifest.json").read_bytes())
    assert manifest["source_model"] == "deepseek-ai/DeepSeek-V4-Flash-0731"
    assert manifest["source_layers"] == list(SOURCE_LAYERS)

    config = json.loads((model / "config.json").read_bytes())
    # Source layers 40-42 become 5-7. The last three ratios belong to mtp.0-2,
    # whose on-disk keys and draft depth are independent of the NextN count.
    expected = {
        "model_type": "deepseek_v4",
        "num_hidden_layers": len(SOURCE_LAYERS),
        "num_hash_layers": 3,
        "num_nextn_predict_layers": 1,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "hidden_size": 4096,
        "vocab_size": 129280,
        "compress_ratios": [0, 0, 4, 128, 4, 4, 128, 4, 0, 0, 0],
        "dspark_target_layer_ids": [5, 6, 7],
        "dspark_block_size": DRAFT_TOKENS,
        "dspark_markov_rank": 256,
        "expert_dtype": "fp4",
        "quantization_config": {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
        },
    }
    for key, value in expected.items():
        assert config.get(key) == value, f"Unexpected 8L checkpoint {key}: {config.get(key)}"
    assert config.get("n_mtp_layers", config.get("dspark_num_mtp_layers", 3)) == 3

    raw_index = (model / "model.safetensors.index.json").read_bytes()
    assert hashlib.sha256(raw_index).hexdigest() == manifest["index_sha256"], "8L checkpoint index checksum mismatch"
    index = json.loads(raw_index)
    weights = index["weight_map"]
    assert index["metadata"]["total_size"] == 41_616_332_016
    assert len(weights) == 17_283
    assert {int(k.split(".")[1]) for k in weights if k.startswith("layers.")} == set(range(len(SOURCE_LAYERS)))
    assert {int(k.split(".")[1]) for k in weights if k.startswith("mtp.")} == {0, 1, 2}
    assert sum(k.startswith("mtp.") for k in weights) == 4_705
    sizes = manifest["shard_sizes"]
    assert len(sizes) == 13 and set(sizes) == set(weights.values())
    for shard, size in sizes.items():
        path = model / shard
        assert path.is_file() and path.stat().st_size == size > 0, f"Missing or wrong-sized checkpoint shard: {path}"
    return config["vocab_size"]


def serve_args(port, kv_port, producer, eager, prefix_caching, resources):
    topology = {
        "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 2},
        "decode": {"dp_size": 2, "tp_size": 1, "pcp_size": 1},
        "ascend_local_comm_res_path": str(resources),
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
        "tests.e2e.common.deepseek_v4_pd.DeepSeekV4PDWorker",
        "--quantization",
        "deepseek_v4_fp8",
        "--tokenizer-mode",
        "deepseek_v4",
        "--trust-remote-code",
        "--kv-cache-dtype",
        "fp8",
        "--attention-config.indexer_kv_dtype",
        "fp8",
        "--tensor-parallel-size",
        "1",
        "--prefill-context-parallel-size",
        "2" if producer else "1",
        "--data-parallel-size",
        "1" if producer else "2",
        "--data-parallel-size-local",
        "1" if producer else "2",
        "--enable-expert-parallel",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "512",
        "--block-size",
        "32",
        "--kv-cache-memory-bytes",
        str(1024**3),
        "--gpu-memory-utilization",
        "0.9",
        "--seed",
        "1024",
        "--generation-config",
        "vllm",
        "--limit-mm-per-prompt",
        json.dumps({"image": 0, "video": 0}),
        "--enable-chunked-prefill",
        "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching",
        "--speculative-config",
        json.dumps({"method": "dspark", "num_speculative_tokens": DRAFT_TOKENS, "enforce_eager": producer or eager}),
        "--additional-config",
        json.dumps({"enable_cpu_binding": False, "enable_fused_mc2": 0}),
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_producer" if producer else "kv_consumer",
                "kv_port": kv_port,
                "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": topology,
            }
        ),
    ]
    if producer or eager:
        args.append("--enforce-eager")
    else:
        args += [
            "--compilation-config",
            json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [6, 12, 24]}),
        ]
    return args


def complete(url, prompt, dp_rank=None, **kwargs):
    response = requests.post(
        url + "/v1/completions",
        headers={"X-data-parallel-rank": str(dp_rank)} if dp_rank is not None else {},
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


def check_workers(url, producer, discovery, resources, eager, prefix_caching):
    workers = rpc(url, "v4_pd_inspect")
    expected = (1, 2, 1, 2) if producer else (1, 1, 2, 2)
    start = 0 if producer else 2
    assert len(workers) == 2
    assert {worker["dp_rank"] for worker in workers} == set(range(expected[2]))
    assert {worker["physical_device"] for worker in workers} == {
        probe["physical"] for probe in discovery["probes"][start : start + 2]
    }
    for worker in workers:
        assert worker["visible_devices"] == ",".join(discovery["assigned"][start : start + 2])
        resource_file = resources / f"ub_endpoint_npu_{worker['physical_device']}.json"
        assert worker["comm_resources"] == json.loads(resource_file.read_text())
        assert tuple(worker[key] for key in ("tp", "pcp", "dp", "ep")) == expected
        assert worker["connector"] == "MooncakeConnectorV2"
        assert worker["role"] == ("kv_producer" if producer else "kv_consumer")
        assert worker["quantization"] == "deepseek_v4_fp8" and worker["kv_dtype"] == "fp8"
        assert worker["has_speculator"] and worker["spec_method"] == "dspark"
        assert worker["num_hidden_layers"] == len(SOURCE_LAYERS), worker
        assert worker["draft_tokens"] == DRAFT_TOKENS
        assert worker["prefix_caching"] == prefix_caching
        assert worker["graph_mode"] == ("NONE" if producer or eager else "FULL_DECODE_ONLY")


def check_drafts(url):
    """Require DSpark activity on both decode engines after metric publication."""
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
        if len(counts) == 2 and all(count > 0 for count in counts.values()):
            return
        assert time.monotonic() < deadline, f"Both decode engines must draft tokens: {counts}"
        time.sleep(0.5)


@pytest.mark.parametrize("eager,prefix_caching", [(True, False), (False, True)], ids=["eager", "graph-prefix"])
@pytest.mark.e2e_model("vllm-ascend/DeepSeek-V4-Flash-0731-8L-DSpark")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="dspark,aclgraph,chunked_prefill,prefix_caching,logprobs,mixed_lengths",
    parallel="PCP,DP,EP",
    deploy="pd_disaggregation",
    hardware="A5",
    quantization="MXFP4,MXFP8",
    graph_mode="eager,full_decode_only",
)
@wait_until_npu_memory_free()
def test_deepseek_v4_pcp2_dp2(eager, prefix_caching, request):
    """Check cold P/D transfers, both decode ranks, concurrency and graph replay."""
    vocab_size = check_checkpoint(MODEL_PATH)
    log_envs = request.getfixturevalue("hixl_log_envs")
    resolve_resources = request.getfixturevalue("resolve_flash_pd_resources")
    environment = serving_env()
    environment.update(HCCL_OP_EXPANSION_MODE="CCU_SCHED", HCCL_BUFFSIZE="1024", VLLM_BATCH_INVARIANT="0")
    resources = resolve_resources(environment)
    discovery = json.loads((resources.parent / "discovery.json").read_text())
    p_port, d_port = get_open_port(), get_open_port()
    p_url, d_url = f"http://127.0.0.1:{p_port}", f"http://127.0.0.1:{d_port}"
    servers = [
        serve_args(p_port, 26770, True, eager, prefix_caching, resources),
        serve_args(d_port, 26970, False, eager, prefix_caching, resources),
    ]
    with FlashPDServer(servers, env_dict=environment, env_dicts=log_envs, max_wait_seconds=2800):
        for url, producer in ((p_url, True), (d_url, False)):
            check_workers(url, producer, discovery, resources, eager, prefix_caching)
        rpc(d_url, "v4_pd_probe")
        response = requests.post(
            d_url + "/v1/completions",
            json={"model": MODEL_NAME, "prompt": "Hello", "max_tokens": -1},
            timeout=60,
        )
        assert response.status_code == 400, response.text

        def generate(length, rank):
            prompt = [10 + index % 1000 for index in range(length)]
            salt = f"v4-pd-{length}-{rank}"
            prefill = complete(
                p_url, prompt, max_tokens=1, cache_salt=salt, kv_transfer_params={"do_remote_decode": True}
            )
            transfer = prefill.get("kv_transfer_params")
            assert transfer and transfer.get("do_remote_prefill"), prefill
            assert any(transfer.get("remote_block_ids", [])), transfer
            result = complete(d_url, prompt, rank, cache_salt=salt, kv_transfer_params=transfer)
            check_completion(result, OUTPUT_TOKENS)
            assert len(result["choices"]) == 1
            tokens = result["choices"][0]["token_ids"]
            assert len(tokens) == OUTPUT_TOKENS and all(0 <= token < vocab_size for token in tokens)
            return rank, transfer["remote_request_id"]

        requests_done = [generate(128, rank) for rank in (0, 1)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(generate, length, index % 2)
                for index, length in enumerate((31, 32, 33, 127, 129, 511, 512, 513, 1153))
            ]
            requests_done += [future.result() for future in futures]
        records = rpc(d_url, "v4_pd_records")
        assert len(records) == 2 and {worker["dp_rank"] for worker in records} == {0, 1}
        for worker in records:
            transfers = worker["transfers"]
            expected = {request for rank, request in requests_done if rank == worker["dp_rank"]}
            assert expected <= {record["remote_request_id"] for record in transfers}, worker
            assert all(not record["failed"] and any(record["blocks_per_group"]) for record in transfers), worker
            assert worker["read_bytes"] > 0, worker
            if not eager:
                assert worker["graphs"]["target"] > 0 and worker["graphs"]["draft"] > 0, worker
        check_drafts(d_url)
