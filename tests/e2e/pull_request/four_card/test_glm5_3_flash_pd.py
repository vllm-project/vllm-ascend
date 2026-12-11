# SPDX-License-Identifier: Apache-2.0
"""PCP2/EP2 producer and DP2/EP2 consumer, using a real nine-layer Flash checkpoint.

This is functional coverage, not checkpoint accuracy or MTP acceptance quality.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import requests
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.a5_pd_utils import A5PDServer, rpc, serving_env
from tests.e2e.common.a5_pd_utils import hixl_log_envs_fixture as hixl_log_envs_fixture
from tests.e2e.common.a5_pd_utils import resolve_pd_resources_fixture as resolve_pd_resources_fixture
from tests.e2e.common.glm53flash_pd_checks import check_checkpoint, check_completion, check_state_pulls
from tests.e2e.conftest import wait_until_npu_memory_free

MODEL_PATH = Path("/root/.cache/modelscope/hub/models/vllm-ascend/GLM-5___3-Flash-W8A8-MXFP8-9L-MTP1")
MODEL_NAME = "flash-pd-test"
OUTPUT_TOKENS = 16
MTP_TOKENS = 5


def serve_args(model, port, kv_port, producer, eager, prefix_caching, comm_resources):
    topology = {
        "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 2},
        "decode": {"dp_size": 2, "tp_size": 1, "pcp_size": 1},
        "ascend_local_comm_res_path": str(comm_resources),
    }
    args = [
        str(model),
        "--served-model-name",
        MODEL_NAME,
        "--port",
        str(port),
        "--load-format",
        "safetensors",
        "--worker-extension-cls",
        "tests.e2e.common.glm53flash_pd.FlashPDWorker",
        "--dtype",
        "bfloat16",
        "--quantization",
        "ascend",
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
        "--enable-expert-parallel",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "512",
        "--block-size",
        "128",
        "--num-gpu-blocks-override",
        "64",
        "--gpu-memory-utilization",
        "0.8",
        "--seed",
        "1024",
        "--generation-config",
        "vllm",
        "--limit-mm-per-prompt",
        json.dumps({"image": 0, "video": 0}),
        "--enable-chunked-prefill",
        "--use-replayssm",
        "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching",
        "--speculative-config",
        json.dumps(
            {"method": "deepseek_mtp", "num_speculative_tokens": MTP_TOKENS, "enforce_eager": producer or eager}
        ),
        "--additional-config",
        json.dumps(
            {
                "enable_cpu_binding": False,
                "enable_fused_mc2": 0,
            }
        ),
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_producer" if producer else "kv_consumer",
                "kv_port": kv_port,
                "kv_connector_extra_config": topology,
            }
        ),
    ]
    if producer or eager:
        args.append("--enforce-eager")
    else:
        args += [
            "--compilation-config",
            json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4, 8, 16]}),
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
            "return_tokens_as_token_ids": True,
            **kwargs,
        },
        timeout=180,
    )
    assert response.ok, f"HTTP {response.status_code}: {response.text}"
    result = response.json()
    assert "error" not in result, result
    return result


@pytest.mark.parametrize("eager,prefix_caching", [(True, False), (False, True)], ids=["eager", "graph-prefix"])
@pytest.mark.e2e_model(str(MODEL_PATH))
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="mtp,chunked_prefill,prefix_caching,logprobs",
    parallel="PCP,DP,EP",
    deploy="pd_disaggregation",
    hardware="A5",
    quantization="W8A8",
    graph_mode="eager,full_decode_only",
)
@wait_until_npu_memory_free()
def test_glm53flash_pcp2_dp2(eager, prefix_caching, hixl_log_envs, resolve_pd_resources):
    check_checkpoint(MODEL_PATH)
    environment = serving_env()
    comm_resources = resolve_pd_resources(environment)
    discovery = json.loads((comm_resources.parent / "discovery.json").read_text())
    p_port, d_port = get_open_port(), get_open_port()
    p_url, d_url = f"http://127.0.0.1:{p_port}", f"http://127.0.0.1:{d_port}"
    servers = [
        serve_args(MODEL_PATH, p_port, 26770, True, eager, prefix_caching, comm_resources),
        serve_args(MODEL_PATH, d_port, 26970, False, eager, prefix_caching, comm_resources),
    ]
    with A5PDServer(
        servers,
        env_dict=environment,
        env_dicts=hixl_log_envs,
        max_wait_seconds=900,
    ):
        for url, expected in ((p_url, (1, 2, 1, 2)), (d_url, (1, 1, 2, 2))):
            workers = rpc(url, "flash_pd_inspect")
            assert workers
            assert len(workers) == 2
            assert {worker["dp_rank"] for worker in workers} == set(range(expected[2]))
            role_start = 0 if url == p_url else 2
            role_probes = discovery["probes"][role_start : role_start + 2]
            assert {worker["physical_device"] for worker in workers} == {probe["physical"] for probe in role_probes}
            for worker in workers:
                assert worker["visible_devices"] == ",".join(discovery["assigned"][role_start : role_start + 2])
                resource_file = comm_resources / f"ub_endpoint_npu_{worker['physical_device']}.json"
                assert worker["comm_resources"] == json.loads(resource_file.read_text())
                assert tuple(worker[key] for key in ("tp", "pcp", "dp", "ep")) == expected
                assert worker["kda_heads"] == [64 // expected[1]] * 7
                assert worker["replayssm"] and worker["has_speculator"]
                assert worker["mtp_tokens"] == MTP_TOKENS
                assert worker["kv_dtype"] == "fp8"
                assert "AscendW8A8MXFP8DynamicFusedMoEMethod" in worker["quant_methods"]
                assert worker["prefix_caching"] == prefix_caching
                assert worker["graph_mode"] == ("NONE" if url == p_url or eager else "FULL_DECODE_ONLY")
        rpc(d_url, "flash_pd_probe")

        def generate(length, dp_rank=0):
            prompt = [10 + i % 1000 for i in range(length)]
            prefill = complete(
                p_url,
                prompt,
                max_tokens=1,
                cache_salt=f"flash-pd-{length}-{dp_rank}",
                kv_transfer_params={"do_remote_decode": True},
            )
            transfer = prefill.get("kv_transfer_params")
            assert transfer and transfer.get("do_remote_prefill"), prefill
            assert any(transfer.get("remote_block_ids", [])), transfer
            result = complete(d_url, prompt, dp_rank=dp_rank, kv_transfer_params=transfer)
            check_completion(result, OUTPUT_TOKENS)
            return result

        for rank in (0, 1):
            generate(128, rank)
        check_state_pulls(rpc(d_url, "flash_pd_records"))
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(generate, length, index % 2) for index, length in enumerate([127, 129, 511, 512, 513])
            ]
            for future in futures:
                future.result()
        records = rpc(d_url, "flash_pd_records")
        assert all(worker["copies"] for worker in records), "Both decode DP ranks must receive remote state"
        check_state_pulls(records)
