# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0
"""Withhold a real encoder reply, disconnect E and restart it without restarting PD."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tempfile import TemporaryDirectory
from threading import Event, Thread

import pytest
import requests
from vllm.utils.network_utils import get_open_ports_list

from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.two_card.epd.epd_utils import (
    HOST,
    EPDServers,
    baseline,
    complete,
    ec_hashes,
    images,
    metrics,
    payload,
    post,
    proxy,
    server_args,
)


def _check_encoder_retry(encode: int, pd: int, body: dict, expected: str) -> None:
    attempts: list[tuple[str, bytes]] = []
    first_result = []
    release = Event()

    class DelayedReply(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            rid = self.headers["x-request-id"]
            first = not attempts
            attempts.append((rid, data))
            headers = {"x-request-id": rid, "Content-Type": "application/json"}
            with requests.post(f"http://{HOST}:{encode}{self.path}", data=data, headers=headers, timeout=30) as reply:
                if first:
                    first_result.append(reply.status_code)
                    release.wait(30)
                    return
                self.send_response(reply.status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(reply.content)

    with ThreadingHTTPServer((HOST, 0), DelayedReply) as relay:
        relay.daemon_threads = False  # Join both handlers before reading their results.
        thread = Thread(target=relay.serve_forever)
        thread.start()
        try:
            with proxy(relay.server_port, pd, timeout=8) as port:
                assert complete(port, body, "epd-retry") == expected
                lines = metrics(port).splitlines()
                assert 'epd_requests_total{stage="encode",status="timeout"} 1' in lines
                assert 'epd_retries_total{stage="encode"} 1' in lines
                assert 'epd_requests_total{stage="encode",status="ok"} 1' in lines
                assert 'epd_requests_total{stage="decode",status="ok"} 1' in lines
        finally:
            release.set()
            relay.shutdown()
            thread.join()
    assert first_result == [200]
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert attempts[0][0] == "epd-retry"


@pytest.mark.e2e_model("Qwen/Qwen2.5-VL-7B-Instruct")
@pytest.mark.e2e_coverage(
    arch="multimodal", feature="", parallel="", deploy="epd", hardware="A3", quantization="BF16", graph_mode="eager"
)
@wait_until_npu_memory_free()
def test_encoder_restart_recovers() -> None:
    warmup, fresh = [payload(url) for url in images()[::2]]
    expected = baseline([fresh])[0]
    encode, pd = get_open_ports_list(2)
    with TemporaryDirectory(dir="/dev/shm") as storage:
        encoder = server_args(encode, storage=storage, encoder=True)
        args = [encoder, server_args(pd, storage=storage)]
        with EPDServers(args) as servers, proxy(encode, pd) as port:
            output = complete(port, warmup)
            _check_encoder_retry(encode, pd, warmup, output)
            assert len(ec_hashes(storage)) == 1

            servers.stop_encoder()
            assert requests.get(f"http://{HOST}:{port}/health", timeout=10).status_code == 503
            response = post(port, fresh, timeout=10)
            assert response.status_code == 502, response.text
            lines = metrics(port).splitlines()
            assert 'epd_requests_total{stage="encode",status="connection"} 3' in lines
            assert 'epd_retries_total{stage="encode"} 2' in lines
            assert 'epd_requests_total{stage="decode",status="ok"} 1' in lines

            with EPDServers([encoder]):
                assert requests.get(f"http://{HOST}:{port}/health", timeout=10).status_code == 200
                assert complete(port, fresh) == expected
                hashes = ec_hashes(storage)
                assert len(hashes) == 2
    assert set(servers.loads) == hashes
