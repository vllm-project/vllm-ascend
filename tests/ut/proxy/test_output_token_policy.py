"""CPU HTTP contracts for the standalone proxy's opt-in output budget policy."""

import contextlib
import json
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

PROXY = Path(__file__).resolve().parents[3] / "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"
ROUTES = ["/v1/completions", "/v1/chat/completions"]


@contextlib.contextmanager
def running_proxy(flags, tmp_path):
    """Use real proxy HTTP handlers and record both backend request bodies."""
    received = []
    replies = []

    class Backend(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def send(self, body, media="application/json", reply=None):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            reply = reply or {}
            if reply.get("fragmented"):
                boundaries = [0, 1, 8, len(data) // 2, len(data)]
                for start, end in zip(boundaries, boundaries[1:]):
                    self.wfile.write(data[start:end])
                    self.wfile.flush()
                    time.sleep(0.03)
            elif pause := reply.get("pause"):
                first, done = data.rsplit(b"data: [DONE]", 1)
                self.wfile.write(first)
                self.wfile.flush()
                pause.wait(timeout=10)
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self.wfile.write(b"data: [DONE]" + done)
            else:
                self.wfile.write(data)

        def do_GET(self):
            self.send({"data": [{"id": "test-model"}]})

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            role = "prefill" if self.server is servers[0] else "decode"
            received.append((role, data))
            chat = "/chat/" in self.path
            reply = replies.pop(0) if role == "decode" and replies else {}
            choice = {"index": 0, "finish_reason": "stop", "stop_reason": reply.get("stop_reason")}
            if chat:
                choice["delta" if data.get("stream") else "message"] = {"content": "OK", "role": "assistant"}
            else:
                choice["text"] = "OK"
            response = {"choices": [choice], "usage": {"prompt_tokens": 4}}
            if reply.get("tokens", 1) is not None:
                response["usage"]["completion_tokens"] = reply.get("tokens", 1)
            if "usage" in reply:
                response["usage"] = reply["usage"]
            if role == "decode" and data.get("stream"):
                prefix = b""
                if reply.get("leading_content"):
                    leading = {"choices": [{"index": 0, "finish_reason": None}]}
                    leading["choices"][0].update({"delta": {"content": "A"}} if chat else {"text": "A"})
                    prefix = b"data: " + json.dumps(leading).encode() + b"\n\n"
                self.send(
                    prefix + b"data: " + json.dumps(response).encode() + b"\n\ndata: [DONE]\n\n",
                    "text/event-stream",
                    reply,
                )
            else:
                self.send(response, reply=reply)

    servers = [ThreadingHTTPServer(("127.0.0.1", 0), Backend) for _ in range(2)]
    for server in servers:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log = (tmp_path / f"proxy-{port}.log").open("w")
    process = subprocess.Popen(
        [
            sys.executable,
            str(PROXY),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--prefiller-hosts",
            "127.0.0.1",
            "--prefiller-ports",
            str(servers[0].server_port),
            "--decoder-hosts",
            "127.0.0.1",
            "--decoder-ports",
            str(servers[1].server_port),
            *flags,
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
            for _ in range(100):
                if process.poll() is not None:
                    pytest.fail((tmp_path / f"proxy-{port}.log").read_text())
                try:
                    if client.get("/healthcheck").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
            else:
                pytest.fail("proxy startup timed out")
            yield client, received, replies
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        log.close()
        for server in servers:
            server.shutdown()
            server.server_close()


@pytest.fixture(scope="module")
def policy_server(tmp_path_factory):
    with running_proxy(
        ["--default-max-tokens", "16", "--max-output-tokens", "64"], tmp_path_factory.mktemp("output-policy")
    ) as server:
        yield server


@pytest.fixture
def policy(policy_server):
    client, requests, replies = policy_server
    requests.clear()
    replies.clear()
    return client, requests, replies


def payload(route, stream=False, **budget):
    body = {"model": "test-model", "stream": stream, **budget}
    body.update({"messages": [{"role": "user", "content": "hello"}]} if "/chat/" in route else {"prompt": "hello"})
    return body


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "budget,expected",
    [
        ({}, 16),
        ({"max_tokens": None}, 16),
        ({"max_tokens": 8}, 8),
        ({"max_completion_tokens": 64}, 64),
        ({"max_tokens": 5, "max_completion_tokens": 9}, 9),
    ],
)
def test_normalized_budget_reaches_decode(policy, route, stream, budget, expected):
    client, requests, _ = policy
    response = client.post(route, json=payload(route, stream, **budget))
    assert response.status_code == 200
    assert "OK" in response.text
    pre, decode = [body for _, body in requests]
    assert pre["max_tokens"] == 1
    assert decode["max_tokens"] == expected
    assert "max_completion_tokens" not in decode
    assert len(requests) == 2


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("value", [0, -1, True, "8", 1.5, 65])
def test_invalid_budget_rejected_before_any_backend(policy, route, field, value):
    client, requests, _ = policy
    response = client.post(route, json=payload(route, **{field: value}))
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == field
    assert requests == []


@pytest.mark.parametrize(
    "flags,budget,expected",
    [
        ([], {}, {}),
        ([], {"max_tokens": 65536}, {"max_tokens": 65536}),
        (["--max-output-tokens", "32"], {}, {"max_tokens": 32}),
        (["--default-max-tokens", "16"], {"max_tokens": 65536}, {"max_tokens": 65536}),
    ],
)
def test_policy_modes(tmp_path, flags, budget, expected):
    with running_proxy(flags, tmp_path) as (client, requests, _):
        response = client.post(ROUTES[0], json=payload(ROUTES[0], **budget))
        assert response.status_code == 200
        actual = {
            key: value for key, value in requests[-1][1].items() if key in {"max_tokens", "max_completion_tokens"}
        }
        assert actual == expected


@pytest.mark.parametrize("route", ROUTES)
def test_disabled_stream_preserves_null_usage(tmp_path, route):
    with running_proxy([], tmp_path) as (client, _, replies):
        replies.append({"usage": None})
        response = client.post(route, json=payload(route, True, max_tokens=8))
        assert response.status_code == 200
        frames = decoded_response(response, True)
        assert frames and frames[0]["usage"] is None


@pytest.mark.parametrize(
    "flags",
    [
        ["--default-max-tokens", "0"],
        ["--max-output-tokens", "-1"],
        ["--default-max-tokens", "65", "--max-output-tokens", "64"],
    ],
)
def test_invalid_startup_limits(flags):
    result = subprocess.run([sys.executable, str(PROXY), *flags], capture_output=True, timeout=15)
    assert result.returncode == 2
    assert b"unrecognized arguments" not in result.stderr


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("stream", [False, True])
def test_recompute_subtracts_reported_tokens(policy, route, stream):
    client, requests, replies = policy
    replies.extend([{"stop_reason": "recomputed", "tokens": 3}, {"tokens": 1}])
    response = client.post(route, json=payload(route, stream, max_completion_tokens=8))
    assert response.status_code == 200
    assert "error" not in response.text
    assert [body["max_tokens"] for role, body in requests if role == "decode"] == [8, 5]
    assert all("max_completion_tokens" not in body for _, body in requests)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tokens", [None, 8, True, -1, 9, "3"])
def test_recompute_cannot_restart_without_remaining_budget(policy, route, stream, tokens):
    client, requests, replies = policy
    replies.append({"stop_reason": "recomputed", "tokens": tokens})
    response = client.post(route, json=payload(route, stream, max_tokens=8))
    assert response.status_code == 200
    assert ('"length"' if type(tokens) is int and tokens == 8 else "error") in response.text
    assert len([role for role, _ in requests if role == "decode"]) == 1


def decoded_response(response, stream):
    if not stream:
        return [response.json()]
    lines = [line.removeprefix("data: ") for line in response.text.splitlines() if line.startswith("data: ")]
    assert lines.count("[DONE]") == 1
    assert lines[-1] == "[DONE]"
    return [json.loads(line) for line in lines[:-1]]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("exhausted", [False, True])
def test_multiple_recomputes_keep_cumulative_budget(policy, route, stream, exhausted):
    client, requests, replies = policy
    replies.extend(
        [
            {"stop_reason": "recomputed", "tokens": 3},
            {"stop_reason": "recomputed", "tokens": 2},
            {"stop_reason": "recomputed" if exhausted else None, "tokens": 3},
        ]
    )
    response = client.post(route, json=payload(route, stream, max_completion_tokens=8))
    frames = decoded_response(response, stream)
    assert all("error" not in frame for frame in frames)
    assert frames[-1]["choices"][0]["finish_reason"] == ("length" if exhausted else "stop")
    if stream:
        assert (
            "".join(
                frame["choices"][0].get("delta", {}).get("content", frame["choices"][0].get("text", ""))
                for frame in frames
            )
            == "OKOKOK"
        )
    assert [body["max_tokens"] for role, body in requests if role == "decode"] == [8, 5, 3]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("recomputed", [False, True])
def test_fragmented_backend_response_is_well_formed(policy, route, stream, recomputed):
    client, requests, replies = policy
    replies.append({"fragmented": True, "stop_reason": "recomputed" if recomputed else None, "tokens": 3})
    response = client.post(route, json=payload(route, stream, max_tokens=8))
    frames = decoded_response(response, stream)
    assert frames
    assert all("error" not in frame for frame in frames)
    assert all(frame["choices"][0].get("stop_reason") != "recomputed" for frame in frames)
    assert [body["max_tokens"] for role, body in requests if role == "decode"] == ([8, 5] if recomputed else [8])


@pytest.mark.parametrize("route", ROUTES)
def test_coalesced_frames_are_forwarded_once(policy, route):
    client, _, replies = policy
    replies.append({"leading_content": True})
    frames = decoded_response(client.post(route, json=payload(route, True, max_tokens=8)), True)
    assert len(frames) == 2
    assert (
        "".join(
            frame["choices"][0].get("delta", {}).get("content", frame["choices"][0].get("text", "")) for frame in frames
        )
        == "AOK"
    )


@pytest.mark.parametrize("stream", [False, True])
def test_concurrent_requests_keep_independent_budgets(policy, stream):
    client, requests, _ = policy

    def request(index):
        body = payload(ROUTES[index % 2], stream, max_completion_tokens=index + 1)
        body["user"] = f"concurrent-{index}"
        response = client.post(ROUTES[index % 2], json=body)
        assert response.status_code == 200
        assert all("error" not in frame for frame in decoded_response(response, stream))

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(request, range(16)))
    decoded = {body["user"]: body["max_tokens"] for role, body in requests if role == "decode"}
    assert decoded == {f"concurrent-{index}": index + 1 for index in range(16)}
    assert len(requests) == 32


@pytest.mark.parametrize("route", ROUTES)
def test_cancelled_stream_releases_scheduler_request(policy, route):
    client, _, replies = policy
    pause = threading.Event()
    replies.append({"pause": pause})
    try:
        with client.stream("POST", route, json=payload(route, True, max_tokens=8)) as response:
            assert response.status_code == 200
            lines = response.iter_lines()
            assert next(lines).startswith("data: ")
            assert client.get("/healthcheck").json()["request_num"] == 1
        for _ in range(100):
            if client.get("/healthcheck").json()["request_num"] == 0:
                break
            time.sleep(0.02)
        else:
            pytest.fail("Cancelled request left a scheduler reservation")
    finally:
        pause.set()
    assert client.post(route, json=payload(route, max_tokens=4)).status_code == 200
