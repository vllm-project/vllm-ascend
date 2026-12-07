# SPDX-License-Identifier: Apache-2.0
"""Real cropped Flash checkpoint: colocated PCP2/DP2 serving and throughput."""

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

from tests.e2e.common.glm53flash_nopd import check_checkpoint, check_completion, serve_args
from tests.e2e.common.multi_node.utils import get_net_interface
from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free

MODEL_PATH = Path("/root/.cache/modelscope/hub/models/vllm-ascend/GLM-5___3-Flash-W8A8-MXFP8-9L-MTP1")
MODEL_NAME = "flash-crop-nopd"
MTP_TOKENS = 5
INPUT_TOKENS = 524
OUTPUT_TOKENS = 128
CONCURRENCY = 4
WARMUP_REQUESTS = 8
MEASURED_REQUESTS = 64
# Minimum of five completed non-PD local samples; provenance and differences
# are recorded beside this test. This is an initial floor, not a matched A/B.
MIN_OUTPUT_TOKENS_PER_SECOND = 82.9855


class FlashServer(RemoteOpenAIServer):
    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            if hasattr(self, "proc"):
                self._terminate_server()
            raise


def serving_env():
    host_ip = os.environ.get("VLLM_HOST_IP") or os.environ.get("HCCL_IF_IP") or get_ip()
    interface = get_net_interface(host_ip)
    return {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_LOGGING_LEVEL": "INFO",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_BUFFSIZE": "400",
        "VLLM_HOST_IP": host_ip,
        "HCCL_IF_IP": host_ip,
        "HCCL_SOCKET_IFNAME": interface,
        "GLOO_SOCKET_IFNAME": interface,
        "TP_SOCKET_IFNAME": interface,
    }


def complete(url, length, output_tokens, index, phase, logprobs=False):
    start = time.perf_counter()
    response = requests.post(
        url + "/v1/completions",
        headers={"X-data-parallel-rank": str(index % 2)},
        json={
            "model": MODEL_NAME,
            "prompt": [10 + (index + offset) % 1000 for offset in range(length)],
            "max_tokens": output_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "cache_salt": f"flash-nopd-{phase}-{index}",
            **({"logprobs": 1, "return_tokens_as_token_ids": True} if logprobs else {}),
        },
        timeout=180,
    )
    response.raise_for_status()
    result = response.json()
    check_completion(result, output_tokens, logprobs)
    assert result["usage"]["prompt_tokens"] == length, result["usage"]
    return {
        "index": index,
        "dp_rank": index % 2,
        "input_tokens": result["usage"]["prompt_tokens"],
        "output_tokens": result["usage"]["completion_tokens"],
        "elapsed_seconds": time.perf_counter() - start,
    }


def measure(url, phase, count, output_dir):
    """Measure aggregate output tokens over wall time; failed requests fail CI."""
    results, failures = [], []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {
            pool.submit(complete, url, INPUT_TOKENS, OUTPUT_TOKENS, index, phase): index for index in range(count)
        }
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:
                failures.append({"index": futures[future], "error": repr(error)})
    duration = time.perf_counter() - start
    total_output = sum(result["output_tokens"] for result in results)
    assert math.isfinite(duration) and duration > 0
    summary = {
        "phase": phase,
        "duration_seconds": duration,
        "requested": count,
        "completed": len(results),
        "failed": len(failures),
        "concurrency": CONCURRENCY,
        "total_input_tokens": sum(result["input_tokens"] for result in results),
        "total_output_tokens": total_output,
        "output_tokens_per_second": total_output / duration,
        "historical_floor": MIN_OUTPUT_TOKENS_PER_SECOND,
        "requests": sorted(results, key=lambda row: row["index"]),
        "failures": failures,
    }
    (output_dir / f"{phase}.json").write_text(json.dumps(summary, indent=2))
    print("Flash non-PD benchmark:", json.dumps(summary), flush=True)
    assert not failures and len(results) == count, summary
    assert summary["total_input_tokens"] == count * INPUT_TOKENS
    assert total_output == count * OUTPUT_TOKENS
    return summary


def inspect_workers(url, eager):
    response = requests.post(url + "/collective_rpc", json={"method": "flash_nopd_inspect"}, timeout=60)
    response.raise_for_status()
    workers = [worker for group in response.json()["results"] for worker in group]
    print("Flash non-PD workers:", workers, flush=True)
    assert len(workers) == 4
    assert {(w["dp_rank"], w["pcp_rank"]) for w in workers} == {(0, 0), (0, 1), (1, 0), (1, 1)}
    for worker in workers:
        assert (worker["tp"], worker["pcp"], worker["dp"], worker["ep"]) == (1, 2, 2, 4)
        assert worker["kv_transfer_config"] is None, "This test must not enable PD transfer"
        assert worker["kda_heads"] == [32] * 7
        assert worker["replayssm"] and worker["has_speculator"]
        assert worker["mtp_tokens"] == MTP_TOKENS
        assert worker["kv_dtype"] == "fp8"
        assert "AscendW8A8MXFP8DynamicFusedMoEMethod" in worker["quant_methods"]
        assert worker["prefix_caching"] == (not eager)
        assert worker["graph_mode"] == ("NONE" if eager else "FULL_DECODE_ONLY")
    return workers


@pytest.mark.parametrize("eager", [True, False], ids=["eager", "graph-prefix"])
@pytest.mark.e2e_model(str(MODEL_PATH))
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="mtp,chunked_prefill,prefix_caching,logprobs",
    parallel="PCP,DP,EP",
    deploy="single_node",
    hardware="A5",
    quantization="W8A8",
    graph_mode="eager,full_decode_only",
)
@wait_until_npu_memory_free()
def test_glm53flash_nopd_throughput(eager, tmp_path):
    check_checkpoint(MODEL_PATH)
    mode = "eager" if eager else "graph-prefix"
    runner_temp = os.environ.get("RUNNER_TEMP")
    output_dir = (
        Path(tempfile.mkdtemp(prefix=f"selected-tests-flash-nopd-{mode}-", dir=runner_temp))
        if runner_temp
        else tmp_path
    )
    port = get_open_port()
    url = f"http://127.0.0.1:{port}"
    args = [*serve_args(MODEL_NAME, MTP_TOKENS, eager), "--port", str(port)]
    env = serving_env()
    print("Flash non-PD launch:", {"args": args, "env": env, "artifacts": str(output_dir)}, flush=True)
    with FlashServer(str(MODEL_PATH), args, server_port=port, auto_port=False, env_dict=env, max_wait_seconds=900):
        workers = inspect_workers(url, eager)
        (output_dir / "workers.json").write_text(json.dumps(workers, indent=2))
        for rank in (0, 1):
            for index, length in enumerate((127, 128, 129, 511, 512, 513)):
                complete(url, length, 16, index * 2 + rank, "boundary", logprobs=True)
        measure(url, "warmup", WARMUP_REQUESTS, output_dir)
        measured = measure(url, "measured", MEASURED_REQUESTS, output_dir)
        assert measured["output_tokens_per_second"] >= MIN_OUTPUT_TOKENS_PER_SECOND, measured
