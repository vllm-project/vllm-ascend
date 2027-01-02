# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0
"""MRV2 ECExampleConnector deployments using the repository's EPD test servers."""

import json
import os
import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from subprocess import Popen

import psutil
import regex as re
import requests
from vllm.assets.image import ImageAsset
from vllm.multimodal.utils import encode_image_url
from vllm.utils.network_utils import get_open_port

from examples.disaggregated_encoder.replay_pull import ec_cache_key, ec_file_key
from tests.e2e.conftest import DisaggEpdProxy, RemoteEPDServer

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_MODEL_LEN = 4096
HOST = "127.0.0.1"


def server_args(port: int, model: str = MODEL, storage: str | None = None, *, encoder: bool = False) -> list[str]:
    """Keep identical sampling limits for baseline, E, PD, P and D."""
    args = [
        model,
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
        "0.35" if encoder else "0.75",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-batched-tokens",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        "1" if encoder else "8",
        "--limit-mm-per-prompt",
        '{"image":2,"video":0}',
        "--no-enable-prefix-caching",
    ]
    if storage:
        ec = {
            "ec_connector": "ECExampleConnector",
            "ec_role": "ec_producer" if encoder else "ec_consumer",
            "ec_connector_extra_config": {"shared_storage_path": storage},
        }
        args.extend(["--ec-transfer-config", json.dumps(ec)])
        if encoder:
            args.append("--mm-encoder-only")
        else:
            log = {"debug": ["vllm_ascend.patch.platform.patch_example_connector"]}
            args.extend(["--additional-config", json.dumps({"runtime_config": {"ascend_log": log}})])
    return args


def stop_service(proc: Popen) -> None:
    """Check the SIGTERM path before the test infrastructure's forced cleanup can hide a leak."""
    assert proc.poll() is None, f"Service {proc.pid} exited early with {proc.returncode}"
    children = psutil.Process(proc.pid).children(recursive=True)
    proc.terminate()
    assert proc.wait(timeout=50) in (0, -signal.SIGTERM)
    _, alive = psutil.wait_procs(children, timeout=10)
    assert not alive, f"Surviving workers of {proc.pid}: {alive}"


class EPDServers(RemoteEPDServer):
    """Keep EC and KV handoff evidence until both output readers have drained."""

    def __init__(self, args: list[list[str]]):
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        self.devices = visible.split(",") if visible else [str(i) for i in range(len(args))]
        assert len(self.devices) >= len(args), f"Need {len(args)} NPUs, got {self.devices}"
        self.readers: list[threading.Thread] = []
        self.loads: list[str] = []
        self.allocations: list[str] = []
        self.pulls: list[tuple[str, str]] = []
        self.errors: list[str] = []
        env = {"PYTHONHASHSEED": "0", "VLLM_LOGGING_LEVEL": "INFO"}
        try:
            super().__init__(args, server_host=HOST, env_dict=env)
        except BaseException:
            self._terminate_server()
            raise

    def _start_server_with_prefix(self, server_cmd, env_dict, log_prefix):
        # RemoteEPDServer numbers its TP=1 servers from zero, even on a shared host.
        env = {**env_dict, "ASCEND_RT_VISIBLE_DEVICES": self.devices[len(self._proc_list)]}
        return super()._start_server_with_prefix(server_cmd, env, log_prefix)

    def _poll(self) -> int | None:
        for proc in self._proc_list:
            if proc.poll() is not None:
                raise RuntimeError(f"Service {proc.pid} exited during startup with {proc.returncode}")
        return None

    def _read_output(self, pipe, prefix):
        self.readers.append(threading.current_thread())
        with pipe:
            for line in pipe:
                print(f"{prefix}: {line}", end="")
                if prefix.strip() == "[VLLM_1]":
                    hashes = re.findall(r"Success load encoder cache for hash (\S+)", line)
                    self.loads.extend(map(ec_cache_key, hashes))
                    self.allocations.extend(
                        re.findall(r"Delaying free of [1-9]\d* blocks for request (chatcmpl-[\w-]+)", line)
                    )
                if prefix.strip() == "[VLLM_2]":
                    self.pulls.extend(
                        re.findall(
                            r"KV cache transfer for request (chatcmpl-[\w-]+) took [\d.]+ ms\. "
                            r"bytes [1-9]\d* local_request_id (chatcmpl-[\w-]+)",
                            line,
                        )
                    )
                if re.search(
                    r"force killing|sending SIGKILL count=[1-9]|Force freed expired request|unregistration failed", line
                ):
                    self.errors.append(line)

    def stop_encoder(self) -> None:
        stop_service(self._proc_list[0])
        self._proc_list.pop(0)

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if exc_type is None:
                for proc in reversed(self._proc_list):
                    stop_service(proc)
        finally:
            super().__exit__(exc_type, exc_val, exc_tb)
        for reader in self.readers:
            reader.join(timeout=5)
            assert not reader.is_alive()
        assert not self.errors, self.errors


@contextmanager
def proxy(
    encode: int, decode: int, prefill: int | None = None, *, mode: str = "single", timeout: int = 60
) -> Iterator[int]:
    port = get_open_port()
    args = [
        "--host",
        HOST,
        "--port",
        str(port),
        "--encode-servers-urls",
        f"http://{HOST}:{encode}",
        "--prefill-servers-urls",
        f"http://{HOST}:{prefill}" if prefill else "disable",
        "--decode-servers-urls",
        f"http://{HOST}:{decode}",
        "--encoder-dispatch-mode",
        mode,
        "--encode-timeout-seconds",
        str(timeout),
    ]
    with DisaggEpdProxy(args, server_host=HOST, max_wait_seconds=120) as server:
        assert requests.get(server.url_for("health"), timeout=10).status_code == 200
        yield port
        stop_service(server._proc_list[0])


def metrics(port: int) -> str:
    response = requests.get(f"http://{HOST}:{port}/metrics", timeout=10)
    response.raise_for_status()
    return response.text


def ec_hashes(storage: str) -> set[str]:
    return {ec_file_key(path) for path in Path(storage).rglob("*.safetensors")}


def images() -> list[str]:
    urls = []
    for name in ("stop_sign", "cherry_blossom"):
        image = ImageAsset(name).pil_image.convert("RGB").resize((448, 448))
        urls.extend([encode_image_url(image), encode_image_url(image.rotate(90))])
    return urls


def payload(*urls: str, model: str = MODEL, text: str = "Describe this image briefly.") -> dict:
    content = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
    return {
        "model": model,
        "messages": [{"role": "user", "content": [*content, {"type": "text", "text": text}]}],
        "max_tokens": 16,
        "temperature": 0.0,
        "seed": 42,
    }


def post(port: int, body: dict, request_id: str | None = None, *, timeout: int = 180) -> requests.Response:
    headers = {"x-request-id": request_id} if request_id else None
    return requests.post(f"http://{HOST}:{port}/v1/chat/completions", json=body, headers=headers, timeout=timeout)


def complete(port: int, body: dict, request_id: str | None = None) -> str:
    response = post(port, body, request_id)
    assert response.status_code == 200, response.text
    result = response.json()
    if request_id:
        assert result["id"] == f"chatcmpl-{request_id}"
    output = result["choices"][0]["message"]["content"]
    assert output, result
    return output


def baseline(requests: list[dict]) -> list[str]:
    port = get_open_port()
    with EPDServers([server_args(port, requests[0]["model"])]):
        return [complete(port, body) for body in requests]
