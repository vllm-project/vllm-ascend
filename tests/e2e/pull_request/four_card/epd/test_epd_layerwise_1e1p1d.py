# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

"""Four-card E2E: E+P+D with MooncakeLayerwise KV transfer through the proxy."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import regex as re
import requests
from vllm.assets.image import ImageAsset
from vllm.multimodal.utils import encode_image_url
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port, get_open_ports_list

from tests.e2e.common.epd.layerwise_utils import HOST, LayerwiseEpdProxy, kv_transfer_config, remote_kv_hits, wait_until
from tests.e2e.conftest import RemoteEPDServer, wait_until_npu_memory_free

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
EC_LOAD_HASH = re.compile(r"Success load encoder cache for hash ((?:content:)?[0-9a-f]+)\b")


class _HandoffServers(RemoteEPDServer):
    """Record prefill cache loads and TP=1 KV handoffs from the server output."""

    def __init__(self, *args, **kwargs):
        self.prefill_loads: Counter[str] = Counter()
        self.sent: Counter[str] = Counter()
        self.received: Counter[str] = Counter()
        self._event_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def _observe_output_line(self, line: str, prefix: str) -> None:
        super()._observe_output_line(line, prefix)
        if prefix.strip() == "[VLLM_1]" and "Success load encoder cache for hash " in line:
            # ECExampleConnector logs after the tensor has entered P's encoder cache.
            hashes = EC_LOAD_HASH.findall(line)
            with self._event_lock:
                # ECExampleConnector stores a digest of each logged media ID.
                self.prefill_loads.update("id-" + hashlib.sha256(key.encode()).hexdigest() for key in hashes)
            return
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


def _server_args(
    port: int,
    *,
    ec_role: str | None = None,
    storage: str | None = None,
    kv_role: str | None = None,
    kv_port: int | None = None,
) -> list[str]:
    encoder = ec_role == "ec_producer"
    args = [
        "--model",
        maybe_model_redirect(MODEL),
        "--served-model-name",
        MODEL,
        "--host",
        HOST,
        "--port",
        str(port),
        "--shutdown-timeout",
        "30",
        "--enable-request-id-headers",
        "--enforce-eager",
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        "0.35" if encoder else "0.7",
        "--max-model-len",
        "10000",
        "--max-num-batched-tokens",
        "10000",
        "--max-num-seqs",
        "1" if encoder else "8",
        "--limit-mm-per-prompt",
        '{"image":1,"video":0}',
    ]
    if ec_role:
        config = {
            "ec_connector": "ECExampleConnector",
            "ec_role": ec_role,
            "ec_connector_extra_config": {"shared_storage_path": storage},
        }
        args += ["--ec-transfer-config", json.dumps(config)]
        if encoder:
            args += ["--mm-encoder-only", "--no-enable-prefix-caching"]
        else:
            log = {"debug": ["vllm_ascend.patch.platform.patch_example_connector"]}
            args += ["--additional-config", json.dumps({"runtime_config": {"ascend_log": log}})]
    if kv_role and kv_port:
        args += ["--kv-transfer-config", kv_transfer_config(kv_role, kv_port)]
    return args


def _image_request(name: str) -> dict:
    image = ImageAsset(name).pil_image.convert("RGB").resize((448, 448))
    content = [
        {"type": "image_url", "image_url": {"url": encode_image_url(image)}},
        {"type": "text", "text": "Describe this image briefly."},
    ]
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 16,
    }


def _chat(port: int, body: dict) -> requests.Response:
    return requests.post(f"http://{HOST}:{port}/v1/chat/completions", json=body, timeout=180)


def _text(response: requests.Response) -> str:
    assert response.status_code == 200, response.text
    text = response.json()["choices"][0]["message"]["content"]
    assert text, response.text
    return text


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
    payloads = [_image_request(name) for name in ("stop_sign", "cherry_blossom")]
    env = {"PYTHONHASHSEED": "0", "VLLM_LOGGING_LEVEL": "INFO"}
    with RemoteEPDServer(_server_args(get_open_port()), server_host=HOST, env_dict=env) as server:
        baseline = [_text(_chat(server.port, body)) for body in payloads]
    assert len(set(baseline)) == len(payloads), "baseline captions must distinguish the inputs"

    encode, prefill, decode, p_kv, d_kv, proxy_port = get_open_ports_list(6)
    with TemporaryDirectory(prefix="layerwise_epd_", dir="/dev/shm") as storage:
        args = [
            _server_args(encode, ec_role="ec_producer", storage=storage),
            _server_args(prefill, ec_role="ec_consumer", storage=storage, kv_role="kv_producer", kv_port=p_kv),
            _server_args(decode, kv_role="kv_consumer", kv_port=d_kv),
        ]
        with (
            _HandoffServers(args, server_host=HOST, env_dict=env) as servers,
            LayerwiseEpdProxy(prefill, decode, proxy_port, encode=encode) as proxy,
        ):
            rejected = _chat(proxy.port, {**payloads[0], "n": 2, "temperature": 1.0})
            assert rejected.status_code == 400, rejected.text
            assert not list(Path(storage).rglob("*.safetensors")), "unsupported fan-out reached the encoder"
            before = remote_kv_hits(decode)
            with ThreadPoolExecutor(max_workers=len(payloads)) as pool:
                responses = list(pool.map(lambda body: _chat(proxy.port, body), payloads))
            assert [_text(response) for response in responses] == baseline
            ec_files = list(Path(storage).rglob("*.safetensors"))
            assert len(ec_files) == len(payloads), "expected one EC file per image"
            wait_until(
                lambda: remote_kv_hits(decode) > before,
                timeout=30,
                description="decode consuming remote prefill KV tokens",
            )

    # Inspect final handoff evidence only after the subprocess pipes have drained.
    assert servers.prefill_loads == Counter(path.parent.name for path in ec_files), "P must load every EC file from E"
    ids = Counter(response.json()["id"] for response in responses)
    assert len(ids) == len(payloads)
    assert servers.sent == servers.received == ids
