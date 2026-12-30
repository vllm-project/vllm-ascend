# SPDX-License-Identifier: Apache-2.0
"""HY4.1-Flash on four Ascend 950s: one DP2 prefill group and one DP2 decode group."""

import json
import logging
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_ip

from tests.e2e.common.multi_node.external_dp.utils import start_logged_process, terminate_process_tree
from tests.e2e.common.multi_node.utils import get_net_interface
from tests.e2e.conftest import wait_until_npu_memory_free
from vllm_ascend.utils import vllm_version_is

PREFILL = "Eco-Tech/Hy4.1-flash-w4a4c8-mxfp4"
DECODE = "Eco-Tech/Hy4.1-flash-w4a8c8-mxfp"
MODEL = "hy4.1-flash"
P_PORTS = (19100, 19101)
D_PORTS = (19200, 19201)
PROXY = 1999


def server_args(host, device, rank, prefill):
    topology = dict(tp_size=1, dp_size=2, pcp_size=1, dcp_size=1)
    transfer = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer" if prefill else "kv_consumer",
        "kv_port": 32000 if prefill else 32100,
        "engine_id": "hy41-prefill" if prefill else "hy41-decode",
        "kv_buffer_device": "npu",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {
            "prefill": {**topology, "pp_size": 1},
            "decode": topology,
            "transfer_backend": "memfabric",
            "memfabric_transfer_protocol": "sdma",
        },
    }
    additional = {
        "enable_mlapo": False,
        "enable_fused_mc2": 0,
        "multistream_overlap_shared_expert": True,
        "enable_flashcomm1": False,
        "ascend_compilation_config": {"enable_npugraph_ex": False},
    }
    if prefill:
        additional["enable_shared_expert_dp"] = True
        role_args = ["--enforce-eager", "--compilation-config", '{"mode":0,"cudagraph_mode":"NONE"}']
    else:
        additional["scheduler_config"] = {"recompute_scheduler_enable": True}
        compilation = {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 2, 3, 4],
            "max_decode_cudagraph_capture_tokens": 24,
        }
        role_args = [
            "--cudagraph-metrics",
            "--compilation-config",
            json.dumps(compilation),
            "--speculative-config",
            '{"method":"dfly","num_speculative_tokens":5}',
        ]
    # fmt: off
    return [
        "vllm", "serve", maybe_model_redirect(PREFILL if prefill else DECODE),
        "--host", host, "--port", str((P_PORTS if prefill else D_PORTS)[rank]),
        "--device-ids", device, "--served-model-name", MODEL,
        "--tensor-parallel-size", "1", "--prefill-context-parallel-size", "1",
        "--pipeline-parallel-size", "1", "--api-server-count", "1",
        "--data-parallel-size", "2", "--data-parallel-size-local", "1",
        "--data-parallel-external-lb", "--data-parallel-rank", str(rank),
        "--data-parallel-address", "127.0.0.1",
        "--data-parallel-rpc-port", "25644" if prefill else "25645",
        "--tool-call-parser", "hy_v4", "--reasoning-parser", "hy_v4", "--enable-auto-tool-choice",
        "--engram-config", '{"cpu_offload":true,"dp_shared_memory":true}',
        "--max-num-seqs", "4", "--max-model-len", "8192", "--max-num-batched-tokens", "4096",
        "--enable-expert-parallel", "--trust-remote-code", "--limit-mm-per-prompt", '{"image":1,"video":0}',
        "--quantization", "ascend", "--dtype", "bfloat16", "--kv-cache-dtype", "fp8",
        "--attention_config.indexer_kv_dtype", "fp8", "--gpu-memory-utilization", "0.85",
        "--enable-prefix-caching", "--no-disable-hybrid-kv-cache-manager", "--seed", "1024",
        "--kv-transfer-config", json.dumps(transfer), "--additional-config", json.dumps(additional),
        *role_args,
    ]
    # fmt: on


def decode_metrics(session, host):
    totals: Counter[str] = Counter()
    for port in D_PORTS:
        response = session.get(f"http://{host}:{port}/metrics", timeout=10)
        response.raise_for_status()
        for family in text_string_to_metric_families(response.text):
            for sample in family.samples:
                if sample.name.startswith(("vllm:mooncake_", "vllm:spec_decode_")):
                    totals[sample.name] += sample.value
    return totals


def check_reply(host, code):
    prompt = f"Confirmation code: {code}. " + "This is background text. " * 120
    prompt += "\nReply with only the confirmation code given at the start."
    with requests.Session() as client:
        client.trust_env = False
        response = client.post(
            f"http://{host}:{PROXY}/v1/chat/completions",
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 256,
                "chat_template_kwargs": {"reasoning_effort": "no_think"},
            },
            timeout=180,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        assert choice["finish_reason"] == "stop" and (choice["message"]["content"] or "").strip() == code, choice


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="HY4.1-Flash with DFly requires vLLM main")
@pytest.mark.e2e_model(PREFILL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="spec_decode,prefix_caching",
    parallel="DP,EP",
    deploy="pd_disaggregation",
    hardware="A5",
    quantization="W4A8",
    graph_mode="eager,full_decode_only",
)
@wait_until_npu_memory_free()
def test_hy41_flash_pd(tmp_path):
    host = os.getenv("VLLM_HOST_IP") or os.getenv("HCCL_IF_IP") or get_ip()
    nic = get_net_interface(host)
    devices = os.getenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3").split(",")[:4]
    assert len(set(devices)) == 4, devices
    env = {
        "ASCEND_RT_VISIBLE_DEVICES": ",".join(devices),
        "VLLM_HOST_IP": host,
        "HCCL_IF_IP": host,
        "HCCL_SOCKET_IFNAME": nic,
        "GLOO_SOCKET_IFNAME": nic,
        "VLLM_USE_MODELSCOPE": "true",
        "ASCEND_ENABLE_USE_FABRIC_MEM": "1",
        "MF_CONFIG_STORE_PORT_START": "42000",
        "MF_CONFIG_STORE_PORT_END": "43000",
        "MF_DEVICE_URMA_ENABLE_UBOE": "0",
        "HCCL_BUFFSIZE": "1024",
        "HCCL_CONNECT_TIMEOUT": "180",
        "HCCL_OP_EXPANSION_MODE": "CCU_MS",
        "HCCL_USE_NET_LAYER": "0",
        "ACL_OP_INIT_MODE": "2",
        "VLLM_USE_FASTOKENS": "1",
        "PYTHONHASHSEED": "0",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        "OMP_NUM_THREADS": "4",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    }
    with ExitStack() as stack, requests.Session() as session:
        session.trust_env = False
        processes = {}

        def launch(port, cmd, overrides):
            log = tmp_path / f"{port}.log"
            proc = start_logged_process(cmd, overrides, log)
            stack.callback(terminate_process_tree, proc.pid, kill_group=True)
            processes[port] = (proc, log)

        def wait_ready(ports, path, timeout):
            pending = set(ports)
            deadline = time.monotonic() + timeout
            while pending and time.monotonic() < deadline:
                for port, (proc, log) in processes.items():
                    if proc.poll() is not None:
                        pytest.fail(f"{port} exited with {proc.returncode}: {log.read_text(errors='replace')[-4000:]}")
                    if port in pending:
                        try:
                            if session.get(f"http://{host}:{port}/{path}", timeout=3).ok:
                                pending.remove(port)
                        except requests.RequestException:
                            pass
                time.sleep(2)
            assert not pending, f"Startup timeout on {pending}, see {tmp_path}"

        for i, port in enumerate((*P_PORTS, *D_PORTS)):
            prefill, rank = i < 2, i % 2
            base = (48000 if prefill else 47000) + 100 * rank
            # --device-ids indexes the visible list, which may start at a nonzero physical ID.
            launch(port, server_args(host, str(i), rank, prefill), {**env, "HCCL_IF_BASE_PORT": str(base)})
        wait_ready((*P_PORTS, *D_PORTS), "health", 1800)
        launch(
            PROXY,
            [
                sys.executable,
                "-m",
                "coord",
                "--host",
                host,
                "--port",
                str(PROXY),
                "--dispatch-mode",
                "cpcd",
                "--prefill",
                f"{host}:{P_PORTS[0]},{P_PORTS[1]}",
                "--decode",
                f"{host}:{D_PORTS[0]},{D_PORTS[1]}",
            ],
            {},
        )
        wait_ready([PROXY], "v1/models", 120)

        before = decode_metrics(session, host)
        codes = ["ASCEND7236", "ASCEND7237"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(check_reply, [host] * len(codes), codes))

        # Engine metrics are exported asynchronously.
        failure_metric = "vllm:mooncake_num_failed_transfers_total"
        for _ in range(30):
            delta = decode_metrics(session, host)
            # Counter returns zero for missing keys, and subtract can insert them.
            if failure_metric not in delta:
                time.sleep(1)
                continue
            delta.subtract(before)
            assert delta[failure_metric] == 0, delta
            if (
                delta["vllm:mooncake_bytes_transferred_count"] >= len(codes)
                and delta["vllm:mooncake_bytes_transferred_sum"] > 0
                and delta["vllm:spec_decode_num_drafts_total"] > 0
                and delta["vllm:spec_decode_num_accepted_tokens_total"] > 0
            ):
                logging.info("Decode metric deltas: %s", delta)
                return
            time.sleep(1)
        if failure_metric not in delta:
            pytest.fail(f"Missing decode metric: {failure_metric}")
        pytest.fail(f"Missing KV transfer or DFly activity: {delta}")
