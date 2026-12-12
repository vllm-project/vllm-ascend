# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

"""Four-card E2E: E+P+D with MooncakeLayerwise KV transfer through the proxy."""

from __future__ import annotations

import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest
import regex as re
import requests
from prometheus_client.parser import text_string_to_metric_families
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.epd.epd_servers import LayerwiseEpdProxy
from tests.e2e.common.kv_pool.config import MooncakeKVPoolConfig
from tests.e2e.common.single_node.kv_pool_runtime import create_single_node_kv_pool_manager
from tests.e2e.conftest import RemoteEPDServer, wait_until_npu_memory_free
from tests.e2e.pull_request.two_card.epd.epd_utils import (
    assert_outputs_equal,
    chat_completions_url,
    collect_baseline,
    ec_transfer_config,
    encoder_server_args,
    image_payload,
    image_urls,
    post_chat_request,
    snapshot_ec_files,
    temporary_ec_storage,
    wait_until,
)

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
MAX_MODEL_LEN = 10000
MOONCAKE_SEGMENT_SIZE = "1GB"


class _HandoffServers(RemoteEPDServer):
    """Compare TP=1 sender and receiver events with the IDs returned to the clients."""

    def __init__(self, *args, **kwargs):
        self.sent: Counter[str] = Counter()
        self.received: Counter[str] = Counter()
        self._event_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def _observe_output_line(self, line: str, prefix: str) -> None:
        super()._observe_output_line(line, prefix)
        if "Sending transmitting signal b'done_sending_msg'" in line:
            events = self.sent
        elif "Number of completed KV cache recv requests:" in line:
            events = self.received
        else:
            return
        # The engine can append an internal suffix after the proxy's UUID.
        ids = re.findall(r"chatcmpl-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", line)
        with self._event_lock:
            events.update(ids)


def _kv_transfer_config(role: str, kv_port: int) -> str:
    return json.dumps(
        {
            "kv_connector": "MooncakeLayerwiseConnector",
            "kv_role": role,
            "kv_port": str(kv_port),
            "kv_connector_extra_config": {
                "use_ascend_direct": True,
                "prefill": {"dp_size": 1, "tp_size": 1},
                "decode": {"dp_size": 1, "tp_size": 1},
            },
        }
    )


def _encoder_args(encode_port: int, shared_storage_path: str) -> list[str]:
    return encoder_server_args(MODEL, encode_port, shared_storage_path) + [
        "--trust-remote-code",
        "--enable-request-id-headers",
    ]


def _prefill_args(prefill_port: int, shared_storage_path: str, kv_port: int) -> list[str]:
    return [
        "--shutdown-timeout",
        "30",
        "--port",
        str(prefill_port),
        "--model",
        MODEL,
        "--trust-remote-code",
        "--enable-request-id-headers",
        "--gpu-memory-utilization",
        "0.7",
        "--enforce-eager",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-batched-tokens",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        "128",
        "--limit-mm-per-prompt",
        json.dumps({"image": 2, "video": 0}),
        "--ec-transfer-config",
        ec_transfer_config("ec_consumer", shared_storage_path),
        "--kv-transfer-config",
        _kv_transfer_config("kv_producer", kv_port),
    ]


def _decode_args(decode_port: int, kv_port: int) -> list[str]:
    return [
        "--shutdown-timeout",
        "30",
        "--port",
        str(decode_port),
        "--model",
        MODEL,
        "--trust-remote-code",
        "--enable-request-id-headers",
        "--gpu-memory-utilization",
        "0.7",
        "--enforce-eager",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-batched-tokens",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        "128",
        "--limit-mm-per-prompt",
        json.dumps({"image": 2, "video": 0}),
        "--kv-transfer-config",
        _kv_transfer_config("kv_consumer", kv_port),
    ]


def _layerwise_proxy(encode_port: int, prefill_port: int, decode_port: int, env: dict[str, str]) -> LayerwiseEpdProxy:
    proxy_port = get_open_port()
    args = [
        "--host",
        "127.0.0.1",
        "--port",
        str(proxy_port),
        "--encoder-hosts",
        "127.0.0.1",
        "--encoder-ports",
        str(encode_port),
        "--prefiller-hosts",
        "127.0.0.1",
        "--prefiller-ports",
        str(prefill_port),
        "--decoder-hosts",
        "127.0.0.1",
        "--decoder-ports",
        str(decode_port),
    ]
    return LayerwiseEpdProxy(args, env_dict=env, server_host="127.0.0.1", max_wait_seconds=120)


def _mooncake_manager():
    config = MooncakeKVPoolConfig(
        config={
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "ascend",
            "device_name": "",
            "global_segment_size": MOONCAKE_SEGMENT_SIZE,
            "local_buffer_size": MOONCAKE_SEGMENT_SIZE,
            "preferred_segment": False,
            "prefer_alloc_in_same_node": True,
            "enable_ssd_offload": False,
        },
        master_port=get_open_port(),
        metrics_port=get_open_port(),
    )
    return create_single_node_kv_pool_manager(config, "n6b_epd_1e1p1d")


def _remote_kv_hits(port: int) -> float:
    response = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=5)
    response.raise_for_status()
    return sum(
        sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == "vllm:external_prefix_cache_hits_total"
    )


@pytest.mark.e2e_model("Qwen/Qwen3-VL-8B-Instruct")
@pytest.mark.e2e_coverage(
    arch="multimodal",
    feature="",
    parallel="",
    deploy="epd",
    hardware="A3",
    quantization="BF16",
    graph_mode="eager",
)
@wait_until_npu_memory_free()
def test_1e1p1d_matches_baseline() -> None:
    # Different images with the same instruction expose swapped handoffs.
    payloads = [
        {**image_payload([url], "Describe this image briefly.", max_tokens=16), "model": MODEL}
        for url in image_urls()[::2]
    ]
    baseline = collect_baseline(payloads, model=MODEL)
    assert len(set(baseline)) == len(payloads), "baseline captions must distinguish the inputs"

    manager = _mooncake_manager()
    with temporary_ec_storage("1e1p1d") as shared_storage_path, manager:
        env = {
            **manager.server_envs,
            "PYTHONHASHSEED": "0",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_LOGGING_LEVEL": "INFO",
        }
        encode_port = get_open_port()
        prefill_port = get_open_port()
        decode_port = get_open_port()
        kv_port = get_open_port()
        server_args = [
            _encoder_args(encode_port, shared_storage_path),
            _prefill_args(prefill_port, shared_storage_path, kv_port),
            _decode_args(decode_port, kv_port),
        ]
        with (
            _HandoffServers(vllm_serve_args=server_args, env_dict=env) as servers,
            _layerwise_proxy(encode_port, prefill_port, decode_port, env) as proxy,
        ):
            url = chat_completions_url(proxy.port)
            rejected = post_chat_request(url, {**payloads[0], "n": 2, "temperature": 1.0})
            assert rejected.status_code == 400, rejected.text
            assert not snapshot_ec_files(shared_storage_path), "unsupported fan-out reached the encoder"
            before = _remote_kv_hits(decode_port)
            with ThreadPoolExecutor(max_workers=len(payloads)) as pool:
                responses = list(pool.map(lambda payload: post_chat_request(url, payload), payloads))
            for response in responses:
                assert response.status_code == 200, response.text
            assert len(snapshot_ec_files(shared_storage_path)) == len(payloads), "expected one EC file per image"
            wait_until(
                lambda: _remote_kv_hits(decode_port) > before,
                timeout=30,
                description="decode consuming remote prefill KV tokens",
            )

    # Read the final counters only after the process output readers have joined.
    ids = Counter(response.json()["id"] for response in responses)
    assert len(ids) == len(payloads)
    assert servers.sent == servers.received == ids
    for index, (response, expected) in enumerate(zip(responses, baseline, strict=True)):
        output = response.json()["choices"][0]["message"]["content"]
        assert_outputs_equal(output, expected, context=f"E+P+D concurrent image {index}")
