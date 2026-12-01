# SPDX-License-Identifier: Apache-2.0
"""PCP2/EP2 producer and DP2/EP2 consumer, using a real nine-layer Flash checkpoint.

Functional coverage and mode-specific P/D serving-throughput floors, not
checkpoint accuracy or MTP acceptance quality. Baselines use main CI samples;
runner placement and vLLM-version differences still affect comparisons.
"""

import json
import math
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest
import requests
from vllm.utils.network_utils import get_ip, get_open_port

from tests.e2e.common.glm53flash_comm_res import prepare_comm_resources
from tests.e2e.common.glm53flash_pd_checks import check_checkpoint, check_completion, check_state_pulls
from tests.e2e.common.multi_node.utils import get_net_interface
from tests.e2e.conftest import RemotePDServer, wait_until_npu_memory_free

MODEL_PATH = Path("/root/.cache/modelscope/hub/models/vllm-ascend/GLM-5___3-Flash-W8A8-MXFP8-9L-MTP1")
MODEL_NAME = "flash-pd-test"
OUTPUT_TOKENS = 16
MTP_TOKENS = 5
PERF_INPUT_TOKENS = 524
PERF_OUTPUT_TOKENS = 128
PERF_CONCURRENCY = 4
WARMUP_REQUESTS = 8
MEASURED_REQUESTS = 64
# Per-mode minima from main jobs in runs 46562102824 and 46566984307 at
# head 503b69b11. Retain the slower eager sample that failed the previous floor.
EAGER_THROUGHPUT_BASELINE = 80.95267926618551
GRAPH_THROUGHPUT_BASELINE = 340.36148705424506
THROUGHPUT_THRESHOLD = 0.95


def serving_env():
    # Match the shared PD helper's Mooncake library lookup and the distributed
    # launcher's NIC binding. HTTP clients can still use loopback.
    host_ip = os.environ.get("VLLM_HOST_IP") or os.environ.get("HCCL_IF_IP") or get_ip()
    interface = get_net_interface(host_ip)
    # HIXL uses the CANN GE logging module. Preserve other module settings.
    log_levels = [
        item
        for item in os.environ.get("ASCEND_MODULE_LOG_LEVEL", "").split(":")
        if item and item.partition("=")[0] != "GE"
    ]
    env = {
        "LD_LIBRARY_PATH": f"/usr/local/lib:{os.environ.get('LD_LIBRARY_PATH', '')}",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_LOGGING_LEVEL": "INFO",
        "ASCEND_MODULE_LOG_LEVEL": ":".join([*log_levels, "GE=1"]),
        # Keep serving plogs on disk, outside the Actions console log limit.
        "ASCEND_SLOG_PRINT_TO_STDOUT": "0",
        "TEST_MF_TRANSPORT_FULL_MESH": "1",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
        "VLLM_HOST_IP": host_ip,
        "HCCL_IF_IP": host_ip,
        "HCCL_SOCKET_IFNAME": interface,
        "GLOO_SOCKET_IFNAME": interface,
        "TP_SOCKET_IFNAME": interface,
    }
    # A runner may supply physical endpoint resources. Do not replace them
    # with auto-discovery, as in run_pd_disaggregation's A5 setup.
    if not any(name in os.environ for name in ("ASCEND_LOCAL_COMM_RES", "ASCEND_GLOBAL_RESOURCE_CONFIG")):
        env["ASCEND_LOCAL_COMM_RES"] = '{"version":"1.3"}'
    transport_keys = (
        "ASCEND_LOCAL_COMM_RES",
        "ASCEND_GLOBAL_RESOURCE_CONFIG",
        "MC_ASCEND_GLOBAL_RESOURCE_CONFIG",
        "HCCL_INTRA_ROCE_ENABLE",
        "TEST_MF_TRANSPORT_FULL_MESH",
        "ASCEND_MODULE_LOG_LEVEL",
        "ASCEND_SLOG_PRINT_TO_STDOUT",
    )
    print(
        "Flash PD communication setup:",
        {
            "host_ip": host_ip,
            "interface": interface,
            **{key: env.get(key, os.environ.get(key)) for key in transport_keys},
        },
        flush=True,
    )
    return env


@pytest.fixture
def hixl_log_envs(tmp_path, eager):
    # The existing selected-tests artifact step collects this prefix, even
    # after a test failure. A fresh directory isolates each parametrized case.
    runner_temp = os.environ.get("RUNNER_TEMP")
    mode = "eager" if eager else "graph-prefix"
    log_root = (
        Path(tempfile.mkdtemp(prefix=f"selected-tests-glm53flash-hixl-{mode}-", dir=runner_temp))
        if runner_temp
        else tmp_path
    )
    environments = []
    for role in ("prefill", "decode"):
        path = log_root / role
        path.mkdir(parents=True, exist_ok=True)
        environments.append({"ASCEND_PROCESS_LOG_PATH": str(path)})
    print("Flash PD HIXL log directories:", environments, flush=True)
    return environments


class FlashPDServer(RemotePDServer):
    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            # A constructor failure never enters the context manager.
            self._terminate_server()
            raise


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
        "--mamba-cache-mode",
        "align" if prefix_caching else "none",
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


def rpc(url, method, *args):
    response = requests.post(url + "/collective_rpc", json={"method": method, "args": list(args)}, timeout=60)
    response.raise_for_status()
    return [
        item for result in response.json()["results"] for item in (result if isinstance(result, list) else [result])
    ]


def measure_pd(p_url, d_url, phase, count, output_dir, baseline):
    """Time complete P -> D requests, excluding warmup and service startup."""

    def generate(index):
        started = time.perf_counter()
        prompt = [10 + (index + offset) % 1000 for offset in range(PERF_INPUT_TOKENS)]
        # Prevent cache reuse between requests/phases while retaining prefix
        # caching as a tested feature. Both roles use the same request salt.
        salt = f"flash-pd-perf-{phase}-{index}"
        prefill = complete(
            p_url,
            prompt,
            max_tokens=1,
            cache_salt=salt,
            kv_transfer_params={"do_remote_decode": True},
        )
        transfer = prefill.get("kv_transfer_params")
        assert transfer and transfer.get("do_remote_prefill"), prefill
        assert any(transfer.get("remote_block_ids", [])), transfer
        result = complete(
            d_url,
            prompt,
            dp_rank=index % 2,
            max_tokens=PERF_OUTPUT_TOKENS,
            cache_salt=salt,
            kv_transfer_params=transfer,
        )
        check_completion(result, PERF_OUTPUT_TOKENS)
        assert result["usage"]["prompt_tokens"] == PERF_INPUT_TOKENS, result["usage"]
        return {
            "index": index,
            "dp_rank": index % 2,
            "input_tokens": result["usage"]["prompt_tokens"],
            "output_tokens": result["usage"]["completion_tokens"],
            "elapsed_seconds": time.perf_counter() - started,
        }

    results, failures = [], []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=PERF_CONCURRENCY) as pool:
        futures = {pool.submit(generate, index): index for index in range(count)}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:
                failures.append({"index": futures[future], "error": repr(error)})
    duration = time.perf_counter() - started
    assert math.isfinite(duration) and duration > 0
    # Count only validated decode output; the producer's one token is excluded.
    total_output = sum(result["output_tokens"] for result in results)
    summary = {
        "phase": phase,
        "duration_seconds": duration,
        "requested": count,
        "completed": len(results),
        "failed": len(failures),
        "concurrency": PERF_CONCURRENCY,
        "total_input_tokens": sum(result["input_tokens"] for result in results),
        "total_output_tokens": total_output,
        "output_tokens_per_second": total_output / duration,
        "baseline_output_tokens_per_second": baseline,
        "regression_threshold": THROUGHPUT_THRESHOLD,
        "minimum_output_tokens_per_second": baseline * THROUGHPUT_THRESHOLD,
    }
    (output_dir / f"performance-{phase}.json").write_text(
        json.dumps(
            {**summary, "requests": sorted(results, key=lambda row: row["index"]), "failures": failures}, indent=2
        )
    )
    print("Flash PD benchmark:", json.dumps(summary), flush=True)
    assert not failures and len(results) == count, summary
    assert summary["total_input_tokens"] == count * PERF_INPUT_TOKENS
    assert total_output == count * PERF_OUTPUT_TOKENS
    assert {result["dp_rank"] for result in results} == {0, 1}
    return summary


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
def test_glm53flash_pcp2_dp2(eager, prefix_caching, hixl_log_envs):
    check_checkpoint(MODEL_PATH)
    environment = serving_env()
    log_root = Path(hixl_log_envs[0]["ASCEND_PROCESS_LOG_PATH"]).parent
    comm_resources = prepare_comm_resources(log_root / "discovery", environment)
    discovery = json.loads((comm_resources.parent / "discovery.json").read_text())
    p_port, d_port = get_open_port(), get_open_port()
    p_url, d_url = f"http://127.0.0.1:{p_port}", f"http://127.0.0.1:{d_port}"
    servers = [
        serve_args(MODEL_PATH, p_port, 26770, True, eager, prefix_caching, comm_resources),
        serve_args(MODEL_PATH, d_port, 26970, False, eager, prefix_caching, comm_resources),
    ]
    with FlashPDServer(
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
        rpc(d_url, "flash_pd_probe")
        baseline = EAGER_THROUGHPUT_BASELINE if eager else GRAPH_THROUGHPUT_BASELINE
        measure_pd(p_url, d_url, "warmup", WARMUP_REQUESTS, log_root, baseline)
        measured = measure_pd(p_url, d_url, "measured", MEASURED_REQUESTS, log_root, baseline)
        records = rpc(d_url, "flash_pd_records")
        assert all(worker["copies"] for worker in records), "Both decode DP ranks must receive remote state"
        check_state_pulls(records)
        assert measured["output_tokens_per_second"] >= baseline * THROUGHPUT_THRESHOLD, measured
