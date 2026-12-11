# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

"""Real NPU decode failure and recovery through the layerwise EPD proxy.

The local prefill double returns 503, withholds its response, acknowledges
without transferring KV, or sends a real FAILED notification on D's control
socket. Decode runs the real model and MooncakeLayerwiseConnector; the recovery
check also runs real prefill. Text skips E, so no encoder process is needed.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import msgspec
import psutil
import pytest
import requests
import zmq
from prometheus_client.parser import text_string_to_metric_families
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.epd.epd_servers import RemoteEPDServer
from tests.e2e.common.serving.remote_openai_server import RemoteOpenAIServer
from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.two_card.epd.epd_utils import wait_until

MODEL = "Qwen/Qwen3-0.6B"
KV_TIMEOUT_SECONDS = 10
PREFILL_TIMEOUT_SECONDS = 2
CLIENT_TIMEOUT_SECONDS = 15
ENGINE_EXIT_TIMEOUT_SECONDS = 30
TREE_EXIT_TIMEOUT_SECONDS = 15
SHUTDOWN_TIMEOUT_SECONDS = 30
DIAGNOSTIC_TIMEOUT_SECONDS = 5
CONTROL_TIMEOUT_MILLISECONDS = 5000
PROXY_SCRIPT = (
    Path(__file__).parents[5] / "examples" / "epd_disaggregated" / "epd_load_balance_proxy_layerwise_server_example.py"
)

pytestmark = [
    pytest.mark.e2e_model(MODEL),
    pytest.mark.e2e_coverage(
        arch="dense", feature="", parallel="", deploy="epd", hardware="A3", quantization="BF16", graph_mode="eager"
    ),
]


class _CapturedServers(RemoteEPDServer):
    """Retain actual subprocess output so the fail-closed reason is asserted."""

    def __init__(self, *args, **kwargs):
        self.output: list[str] = []
        self._output_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def _observe_output_line(self, line: str, prefix: str) -> None:
        super()._observe_output_line(line, prefix)
        with self._output_lock:
            self.output.append(line)


@dataclass
class _PrefillFault:
    mode: str
    received: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)
    requests: list[dict] = field(default_factory=list)
    control_finished: threading.Event = field(default_factory=threading.Event)
    control_errors: list[str] = field(default_factory=list)


def _send_transfer_failed(params: dict) -> None:
    # This uses the real control protocol without writing any remote KV memory.
    with zmq.Context() as context, context.socket(zmq.REQ) as socket:
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SNDTIMEO, CONTROL_TIMEOUT_MILLISECONDS)
        socket.setsockopt(zmq.RCVTIMEO, CONTROL_TIMEOUT_MILLISECONDS)
        socket.connect(f"tcp://{params['remote_host']}:{params['remote_port']}")
        socket.send(msgspec.msgpack.encode((b"failed_sending_msg", params["request_id"])))
        assert socket.recv() == b"ACK", "D did not acknowledge the injected FAILED notification"


@contextmanager
def _fault_prefill(mode: str) -> Iterator[tuple[int, _PrefillFault]]:
    state = _PrefillFault(mode)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state.requests.append(json.loads(body))
            state.received.set()
            if state.mode == "timeout":
                # The test releases this thread only after observing the error.
                state.release.wait()
            status = 200 if state.mode in ("missing_done", "transfer_failed") else 503
            response = json.dumps({} if status == 200 else {"error": {"message": "injected prefill failure"}}).encode()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
                self.wfile.flush()
            if state.mode == "transfer_failed":
                try:
                    _send_transfer_failed(state.requests[-1]["kv_transfer_params"])
                except Exception as error:
                    state.control_errors.append(repr(error))
                finally:
                    state.control_finished.set()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, state
    finally:
        state.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive(), "fault HTTP server did not stop"


def _server_args(port: int, role: str, kv_port: int) -> list[str]:
    kv_config = {
        "kv_connector": "MooncakeLayerwiseConnector",
        "kv_role": role,
        "kv_port": kv_port,
        "kv_connector_extra_config": {
            "use_ascend_direct": True,
            "prefill": {"tp_size": 1, "dp_size": 1},
            "decode": {"tp_size": 1, "dp_size": 1},
        },
    }
    return [
        "--model",
        maybe_model_redirect(MODEL),
        "--served-model-name",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--enforce-eager",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "4",
        "--gpu-memory-utilization",
        "0.3",
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--enable-request-id-headers",
        "--shutdown-timeout",
        str(SHUTDOWN_TIMEOUT_SECONDS),
        "--kv-transfer-config",
        json.dumps(kv_config),
        "--additional-config",
        json.dumps(
            {
                "kv_transfer_timeout_seconds": KV_TIMEOUT_SECONDS,
                "ascend_compilation_config": {"fuse_norm_quant": False},
            }
        ),
    ]


@contextmanager
def _layerwise_proxy(prefill_port: int, decode_port: int) -> Iterator[int]:
    port = get_open_port()
    command = [
        sys.executable,
        str(PROXY_SCRIPT),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--prefiller-hosts",
        "127.0.0.1",
        "--prefiller-ports",
        str(prefill_port),
        "--decoder-hosts",
        "127.0.0.1",
        "--decoder-ports",
        str(decode_port),
        "--prefill-timeout-seconds",
        str(PREFILL_TIMEOUT_SECONDS),
        "--max-retries",
        "1",
    ]
    helper = RemoteOpenAIServer.__new__(RemoteOpenAIServer)
    helper.proc = subprocess.Popen(command)
    try:
        helper._wait_for_multiple_servers([("127.0.0.1", f"http://127.0.0.1:{port}/healthcheck")], timeout=60)
        yield port
    finally:
        result = helper._terminate_process_tree(helper.proc)
        assert not result.alive_pids, f"proxy process tree still alive: {result}"
        assert not result.killed_pids, f"proxy required SIGKILL: {result}"


def _is_alive(process: psutil.Process) -> bool:
    with contextlib.suppress(psutil.NoSuchProcess):
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    return False


def _process_tree(servers: RemoteEPDServer) -> list[psutil.Process]:
    return [psutil.Process(pid) for pid in servers.instance_pids(include_children=True)]


def _assert_tree_stopped(processes: list[psutil.Process]) -> None:
    wait_until(
        lambda: not any(_is_alive(process) for process in processes),
        timeout=TREE_EXIT_TIMEOUT_SECONDS,
        description=f"process tree cleanup: {[process.pid for process in processes]}",
    )


def _assert_no_forced_shutdown(servers: _CapturedServers) -> None:
    servers.assert_no_forced_shutdown()
    output = "".join(servers.output)
    for marker in ("AclrtUnmapMem", "corrupted double-linked list"):
        assert marker not in output, f"server shutdown reported {marker!r}; see the complete subprocess log"


def _chat(port: int, timeout: float = CLIENT_TIMEOUT_SECONDS) -> requests.Response:
    return requests.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "What is the capital of France? Answer with the city only."}],
            "temperature": 0,
            "seed": 42,
            "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=(3, timeout),
    )


def _assert_restarted_pd_recovers() -> None:
    prefill_port, decode_port = get_open_port(), get_open_port()
    with _CapturedServers(
        [
            _server_args(prefill_port, "kv_producer", get_open_port()),
            _server_args(decode_port, "kv_consumer", get_open_port()),
        ],
        server_host="127.0.0.1",
    ) as servers:
        processes = _process_tree(servers)
        with _layerwise_proxy(prefill_port, decode_port) as proxy_port:
            response = _chat(proxy_port)
            assert response.status_code == 200, response.text
            assert response.json()["choices"][0]["message"]["content"], response.text
            metrics = requests.get(f"http://127.0.0.1:{decode_port}/metrics", timeout=5)
            metrics.raise_for_status()
            hits = sum(
                sample.value
                for family in text_string_to_metric_families(metrics.text)
                for sample in family.samples
                if sample.name == "vllm:external_prefix_cache_hits_total"
            )
            assert hits > 0, "restarted D did not consume remote prefill KV"
            # D may finish before the callback HTTP response. A late cancelled
            # callback must not bring down an engine with completed KV receive.
            time.sleep(PREFILL_TIMEOUT_SECONDS + 1)
            assert servers._poll() is None, "the successful handoff stopped a restarted server"
            repeated = _chat(proxy_port)
            assert repeated.status_code == 200, repeated.text
            assert repeated.json()["choices"][0]["message"]["content"], repeated.text
            print(f"layerwise restart recovered: output={response.text}, remote_kv_hits={hits}")
    _assert_tree_stopped(processes)
    _assert_no_forced_shutdown(servers)


@pytest.mark.parametrize(
    ("mode", "expected_statuses"),
    [
        pytest.param("http503", (503,), id="http503"),
        pytest.param("timeout", (504,), id="timeout"),
        pytest.param("missing_done", (500, 502), id="missing_done"),
        pytest.param("transfer_failed", (500, 502), id="transfer_failed"),
    ],
)
@wait_until_npu_memory_free()
def test_layerwise_prefill_failure_stops_decode(
    mode: str, expected_statuses: tuple[int, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    decode_port = get_open_port()
    with _fault_prefill(mode) as (prefill_port, fault):
        # A nonzero engine/API exit is expected for fail-closed handling. Observe
        # EngineCore exiting itself before context teardown sends any signal.
        with _CapturedServers(
            [_server_args(decode_port, "kv_consumer", get_open_port())],
            server_host="127.0.0.1",
            assert_clean_exit=False,
        ) as servers:
            processes = _process_tree(servers)
            engines = [process for process in processes if "EngineCore" in process.name() + " ".join(process.cmdline())]
            assert engines, "could not identify the real decode EngineCore process"
            with _layerwise_proxy(prefill_port, decode_port) as proxy_port:
                client_deadline = ENGINE_EXIT_TIMEOUT_SECONDS if mode == "missing_done" else CLIENT_TIMEOUT_SECONDS
                started = time.monotonic()
                response = _chat(proxy_port, timeout=client_deadline)
                elapsed = time.monotonic() - started
                assert fault.received.is_set(), "real D did not trigger the prefill callback"
                assert response.status_code in expected_statuses, response.text
                assert elapsed < client_deadline, f"client error took {elapsed:.3f}s"
                assert len(fault.requests) == 1, "prefill failure was replayed after dispatch"
                assert fault.requests[0]["kv_transfer_params"]["do_remote_decode"]
                if mode == "transfer_failed":
                    assert fault.control_finished.wait(CONTROL_TIMEOUT_MILLISECONDS / 1000)
                    assert not fault.control_errors, fault.control_errors
                wait_until(
                    lambda: all(not _is_alive(engine) for engine in engines),
                    timeout=ENGINE_EXIT_TIMEOUT_SECONDS,
                    description="decode EngineCore fail-closed exit before stop()",
                )
                diagnostic = {
                    "missing_done": "KV receive timed out",
                    "transfer_failed": "KV transfer failed",
                }.get(mode, "stopping the decode engine")
                wait_until(
                    lambda: diagnostic in "".join(servers.output),
                    timeout=DIAGNOSTIC_TIMEOUT_SECONDS,
                    description=f"decode fail-closed diagnostic: {diagnostic}",
                )
                print(
                    f"layerwise {mode}: HTTP {response.status_code} after {elapsed:.3f}s; "
                    f"EngineCore {[engine.pid for engine in engines]} stopped before teardown"
                )
        # Fail-closed is allowed to exit nonzero; teardown still must not need
        # SIGKILL or leave surviving descendants after that expected failure.
        for result in servers.shutdown_results.values():
            assert not result.killed_pids, f"failed decode required SIGKILL: {result}"
            assert not result.alive_pids, f"failed decode descendants survived teardown: {result}"
        print(f"layerwise {mode} shutdown evidence: {servers.shutdown_results}")
        _assert_tree_stopped(processes)
        _assert_no_forced_shutdown(servers)
    if mode == "http503":
        _assert_restarted_pd_recovers()
