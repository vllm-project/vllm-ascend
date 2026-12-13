"""System-level tests for load_balance_proxy_server_example.

Tests the proxy's HTTP behavior (status codes + response bodies) using mock
backends and real subprocesses. Does NOT import or call internal proxy functions,
so it survives refactoring of the proxy internals.
"""

import base64
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

# --------------------------------------------------------------------------- #
# Paths and constants
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[3]
PROXY_SCRIPT = REPO_ROOT / "examples" / "disaggregated_prefill_v1" / "load_balance_proxy_server_example.py"


def _worker_port(port: int) -> int:
    """Offset fixed ports per xdist worker so parallel workers never share ports.

    pytest-xdist sets PYTEST_XDIST_WORKER (e.g. "gw3") in worker processes;
    without it (serial runs) the base ports are used unchanged.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER", "")
    if worker.startswith("gw"):
        try:
            return port + int(worker[2:]) * 100
        except ValueError:
            pass
    return port


# The 100-port step exceeds the largest gap between any two of the fixed
# ports below, so no two logical ports of different workers can collide.
MOCK_PREFILL_PORT = _worker_port(19001)
MOCK_DECODE_PORT = _worker_port(19002)
PROXY_PORT = _worker_port(19080)
MODEL = "test-model"
ALTERNATE_MODEL = "another-test-model"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _b64(b: bytes) -> dict:
    return {"__b64__": base64.b64encode(b).decode()}


def _encode_items(items: list[dict]) -> list[dict]:
    """Encode bytes fields for JSON transport."""
    out = []
    for it in items:
        it2 = dict(it)
        if isinstance(it2.get("body"), (bytes, bytearray)):
            it2["body"] = _b64(it2["body"])
        if "chunks" in it2:
            it2["chunks"] = [_b64(c) if isinstance(c, (bytes, bytearray)) else c for c in it2["chunks"]]
        out.append(it2)
    return out


def _sse(content: str = "hi", stop_reason: str | None = None) -> bytes:
    obj = {
        "id": "x",
        "choices": [
            {"index": 0, "delta": {"content": content}, "finish_reason": None, "stop_reason": stop_reason},
        ],
    }
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


DONE = b"data: [DONE]\n\n"


def _set_script(port: int, items: list[dict]) -> None:
    httpx.post(
        f"http://127.0.0.1:{port}/__set_script__",
        json={"items": _encode_items(items)},
        timeout=5,
    )


def _wait_health(url: str, timeout: int = 30) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def _kill_port(port: int) -> None:
    """Kill any process listening on *port* (uses netstat; lsof may not exist)."""
    try:
        out = subprocess.check_output(["netstat", "-tlnp"], stderr=subprocess.DEVNULL, text=True)
        for line in out.splitlines():
            if f":{port} " in line and "LISTEN" in line:
                pid = line.split()[-1].split("/")[0]
                with contextlib.suppress(Exception):
                    os.kill(int(pid), signal.SIGKILL)
    except Exception:
        pass


def _post(
    proxy_url: str,
    payload: dict,
    stream: bool = False,
    timeout: float = 30,
) -> tuple[int, bytes]:
    with httpx.Client(timeout=timeout) as c:
        if stream:
            with c.stream(
                "POST",
                f"{proxy_url}/v1/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
            ) as r:
                return r.status_code, b"".join(r.iter_bytes())
        r = c.post(
            f"{proxy_url}/v1/chat/completions",
            json=payload,
            headers={"Content-Type": "application/json"},
        )
        return r.status_code, r.content


def _chat_req(max_tokens: int = 20, stream: bool = False) -> dict:
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }


# --------------------------------------------------------------------------- #
# Mock backend ASGI app (self-contained, started as subprocess)
# --------------------------------------------------------------------------- #
def _create_mock_backend_app():
    """Create a FastAPI app that serves as a mock prefill/decode backend.

    Responses are controlled via a script queue set through POST /__set_script__.
    Each script item specifies kind (json/stream/abort), status, body, chunks,
    and optional mid-stream error.
    """
    import asyncio
    from dataclasses import dataclass, field

    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse

    app = FastAPI()

    @dataclass
    class ScriptItem:
        kind: str = "json"
        status: int = 200
        body: Any = None
        chunks: list = field(default_factory=list)
        chunk_delay: float = 0.0
        mid_stream_error: str = ""
        error_after: int = 0

    class ScriptQueue:
        def __init__(self):
            self._items: list[ScriptItem] = []
            self._default = ScriptItem(kind="json", status=200, body={"kv_transfer_params": {"do_remote_decode": True}})

        def set(self, items: list):
            self._items = list(items)

        def pop(self) -> ScriptItem:
            if self._items:
                return self._items.pop(0)
            return self._default

    queue = ScriptQueue()
    received_requests = []

    def _dec_val(v):
        if isinstance(v, dict) and set(v.keys()) == {"__b64__"}:
            return base64.b64decode(v["__b64__"])
        if isinstance(v, list):
            return [_dec_val(x) for x in v]
        if isinstance(v, dict):
            return {k: _dec_val(x) for k, x in v.items()}
        return v

    @app.post("/__set_script__")
    async def set_script(req: Request):
        data = await req.json()
        items = [_dec_val(it) for it in data.get("items", [])]
        queue.set([ScriptItem(**it) if isinstance(it, dict) else it for it in items])
        received_requests.clear()
        return {"ok": True}

    @app.get("/__requests__")
    async def requests():
        return received_requests

    async def _gen_stream(item: ScriptItem):
        emitted = 0
        for ck in item.chunks:
            if item.mid_stream_error and emitted >= item.error_after:
                raise ConnectionError(item.mid_stream_error)
            yield ck
            emitted += 1
            if item.chunk_delay:
                await asyncio.sleep(item.chunk_delay)
        if item.mid_stream_error and emitted >= item.error_after:
            raise ConnectionError(item.mid_stream_error)

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def handle(req: Request):
        received_requests.append({"body": await req.json()})
        item = queue.pop()
        if item.kind == "json":
            if isinstance(item.body, dict):
                return JSONResponse(status_code=item.status, content=item.body)
            return Response(content=item.body or b"", status_code=item.status)
        if item.kind == "stream":
            return StreamingResponse(_gen_stream(item), status_code=item.status, media_type="text/event-stream")
        if item.kind == "abort":
            return Response(content=b"", status_code=item.status)
        return JSONResponse(status_code=500, content={"error": "bad script"})

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "test-model"}]}

    return app


if __name__ == "__main__" and "--mock-backend" in sys.argv:
    port = int(sys.argv[sys.argv.index("--mock-backend") + 1])
    import uvicorn

    uvicorn.run(_create_mock_backend_app(), host="127.0.0.1", port=port, log_level="warning")


# --------------------------------------------------------------------------- #
# Pytest fixture: start mock backends + proxy
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def proxy_server(request):
    """Start mock backends + proxy as subprocesses, yield proxy URL, teardown."""
    test_file = str(Path(__file__).resolve())
    procs = []

    # Kill any leftover processes on test ports
    for port in (MOCK_PREFILL_PORT, MOCK_DECODE_PORT, PROXY_PORT):
        _kill_port(port)
    time.sleep(1)

    try:
        # Start mock backends (each in its own process group for clean teardown)
        procs.append(
            subprocess.Popen(
                [sys.executable, test_file, "--mock-backend", str(MOCK_PREFILL_PORT)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        )
        procs.append(
            subprocess.Popen(
                [sys.executable, test_file, "--mock-backend", str(MOCK_DECODE_PORT)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        )
        assert _wait_health(f"http://127.0.0.1:{MOCK_PREFILL_PORT}/health"), "mock prefill failed to start"
        assert _wait_health(f"http://127.0.0.1:{MOCK_DECODE_PORT}/health"), "mock decode failed to start"

        # Start proxy
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    str(PROXY_SCRIPT),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(PROXY_PORT),
                    "--prefiller-hosts",
                    "127.0.0.1",
                    "--prefiller-ports",
                    str(MOCK_PREFILL_PORT),
                    "--decoder-hosts",
                    "127.0.0.1",
                    "--decoder-ports",
                    str(MOCK_DECODE_PORT),
                    *(["--enable-image-grid-forwarding"] if getattr(request, "param", False) else []),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        )
        assert _wait_health(f"http://127.0.0.1:{PROXY_PORT}/healthcheck"), "proxy failed to start"

        yield f"http://127.0.0.1:{PROXY_PORT}"
    finally:
        # Teardown — must run even when a startup assertion fails, otherwise
        # the subprocesses leak and cause port conflicts in later tests.
        for p in procs:
            with contextlib.suppress(Exception):
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            with contextlib.suppress(Exception):
                p.kill()
        time.sleep(1)


# --------------------------------------------------------------------------- #
# Tests — HTTP behavior only (no internal function calls)
# --------------------------------------------------------------------------- #
def _image_request() -> dict:
    return {
        **_chat_req(),
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare these images"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,first"}},
                ],
            },
            {"role": "assistant", "content": "Please provide the second image."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,second"}},
                ],
            },
        ],
    }


def _grid_prefill(grids):
    return {
        "kind": "json",
        "body": {
            "kv_transfer_params": {
                "do_remote_prefill": True,
                "pd_image_grids": grids,
            }
        },
    }


def _received(port):
    return httpx.get(f"http://127.0.0.1:{port}/__requests__", timeout=5).json()


@pytest.mark.parametrize("proxy_server", [True], indirect=True)
def test_image_grids_preserve_order_and_raw_prefill(proxy_server):
    grids = [{"hash": "first", "grid": [1, 16, 20]}, {"hash": "second", "grid": [1, 24, 32]}]
    _set_script(MOCK_PREFILL_PORT, [_grid_prefill(grids)])
    _set_script(MOCK_DECODE_PORT, [{"kind": "stream", "chunks": [_sse("answer"), DONE]}])
    original = _image_request()
    status, body = _post(proxy_server, original)
    assert status == 200 and b"answer" in body
    prefill = _received(MOCK_PREFILL_PORT)[0]
    assert prefill["body"]["messages"] == original["messages"]
    assert prefill["body"]["kv_transfer_params"]["return_image_grids"] is True
    decode = _received(MOCK_DECODE_PORT)[0]["body"]
    assert decode["kv_transfer_params"] == {"do_remote_prefill": True}
    assert decode["messages"][0]["content"][0] == original["messages"][0]["content"][0]
    assert decode["messages"][1] == original["messages"][1]
    assert decode["messages"][0]["content"][1] == {
        "type": "image_embeds",
        "uuid": "pd-grid-v1:first",
        "image_embeds": {"image_grid_thw": [1, 16, 20]},
    }
    assert decode["messages"][2]["content"][0]["image_embeds"]["image_grid_thw"] == [1, 24, 32]


@pytest.mark.parametrize(
    "grids",
    [
        None,
        [],
        {"unexpected": "mapping"},
        [{"hash": "only-one", "grid": [1, 16, 20]}],
        [{"hash": "bad", "grid": [True, 16, 20]}] * 2,
        [{"hash": "bad", "grid": [0, 16, 20]}] * 2,
        [{"hash": "bad", "grid": [1, 16]}] * 2,
    ],
)
@pytest.mark.parametrize("proxy_server", [True], indirect=True)
def test_invalid_image_grids_use_original_request(proxy_server, grids):
    _set_script(MOCK_PREFILL_PORT, [_grid_prefill(grids)])
    _set_script(MOCK_DECODE_PORT, [{"kind": "stream", "chunks": [_sse("answer"), DONE]}])
    original = _image_request()
    assert _post(proxy_server, original)[0] == 200
    assert _received(MOCK_DECODE_PORT)[0]["body"]["messages"] == original["messages"]


@pytest.mark.parametrize("proxy_server", [True], indirect=True)
def test_grid_rejection_reprefills_original_images(proxy_server):
    grids = [{"hash": "first", "grid": [1, 16, 20]}, {"hash": "second", "grid": [1, 24, 32]}]
    _set_script(MOCK_PREFILL_PORT, [_grid_prefill(grids), _grid_prefill(grids)])
    _set_script(
        MOCK_DECODE_PORT,
        [
            {"kind": "json", "status": 400, "body": {"error": "unsupported image metadata"}},
            {"kind": "stream", "chunks": [_sse("recovered"), DONE]},
        ],
    )
    original = _image_request()
    status, body = _post(proxy_server, original)
    assert status == 200 and b"recovered" in body
    prefills = _received(MOCK_PREFILL_PORT)
    decodes = _received(MOCK_DECODE_PORT)
    assert len(prefills) == len(decodes) == 2
    assert all(p["body"]["messages"] == original["messages"] for p in prefills)
    assert decodes[0]["body"]["messages"][0]["content"][1]["type"] == "image_embeds"
    assert decodes[1]["body"]["messages"] == original["messages"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model", [MODEL, ALTERNATE_MODEL])
def test_image_grid_forwarding_disabled_by_default(proxy_server, stream, model):
    # Even unsolicited metadata must not enable request rewriting.
    grids = [{"hash": "first", "grid": [1, 16, 20]}, {"hash": "second", "grid": [1, 24, 32]}]
    _set_script(MOCK_PREFILL_PORT, [_grid_prefill(grids)])
    _set_script(MOCK_DECODE_PORT, [{"kind": "stream", "chunks": [_sse("answer"), DONE]}])
    original = {**_image_request(), "stream": stream, "model": model}
    # Client-supplied KV parameters cannot bypass the proxy startup option.
    original["kv_transfer_params"] = {"return_image_grids": True}
    status, body = _post(proxy_server, original, stream=stream)
    assert status == 200 and b"answer" in body
    prefills = _received(MOCK_PREFILL_PORT)
    decodes = _received(MOCK_DECODE_PORT)
    assert len(prefills) == len(decodes) == 1
    assert prefills[0]["body"]["kv_transfer_params"] == {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    assert prefills[0]["body"]["messages"] == original["messages"]
    assert decodes[0]["body"]["messages"] == original["messages"]
    assert decodes[0]["body"]["kv_transfer_params"] == {"do_remote_prefill": True}


@pytest.mark.parametrize("stream", [False, True])
def test_disabled_image_grids_do_not_trigger_reprefill_on_rejection(proxy_server, stream):
    grids = [{"hash": "first", "grid": [1, 16, 20]}, {"hash": "second", "grid": [1, 24, 32]}]
    _set_script(MOCK_PREFILL_PORT, [_grid_prefill(grids)])
    _set_script(MOCK_DECODE_PORT, [{"kind": "json", "status": 400, "body": {"error": "bad image"}}])
    original = {**_image_request(), "stream": stream}
    status, body = _post(proxy_server, original, stream=stream)
    assert status == 400 and b"bad image" in body
    assert len(_received(MOCK_PREFILL_PORT)) == 1
    decodes = _received(MOCK_DECODE_PORT)
    assert len(decodes) == 1
    assert decodes[0]["body"]["messages"] == original["messages"]


@pytest.mark.parametrize("proxy_server", [True], indirect=True)
def test_enabled_image_grids_accept_other_served_names(proxy_server):
    grids = [{"hash": "first", "grid": [1, 16, 20]}, {"hash": "second", "grid": [1, 24, 32]}]
    _set_script(MOCK_PREFILL_PORT, [_grid_prefill(grids)])
    _set_script(MOCK_DECODE_PORT, [{"kind": "stream", "chunks": [_sse("answer"), DONE]}])
    original = {**_image_request(), "model": ALTERNATE_MODEL}
    assert _post(proxy_server, original)[0] == 200
    prefill = _received(MOCK_PREFILL_PORT)[0]["body"]
    decode = _received(MOCK_DECODE_PORT)[0]["body"]
    assert prefill["kv_transfer_params"]["return_image_grids"] is True
    assert prefill["messages"] == original["messages"]
    assert prefill["model"] == decode["model"] == ALTERNATE_MODEL
    assert decode["messages"][0]["content"][1] == {
        "type": "image_embeds",
        "uuid": "pd-grid-v1:first",
        "image_embeds": {"image_grid_thw": [1, 16, 20]},
    }
    assert decode["messages"][2]["content"][0]["image_embeds"]["image_grid_thw"] == [1, 24, 32]


@pytest.mark.parametrize("proxy_server", [False, True], indirect=True)
def test_image_recompute_preserves_original_images(proxy_server):
    grids = [{"hash": "first", "grid": [1, 16, 20]}, {"hash": "second", "grid": [1, 24, 32]}]
    _set_script(MOCK_PREFILL_PORT, [_grid_prefill(grids), _grid_prefill(grids)])
    _set_script(
        MOCK_DECODE_PORT,
        [
            {"kind": "stream", "chunks": [_sse("", stop_reason="recomputed")]},
            {"kind": "stream", "chunks": [_sse("recovered"), DONE]},
        ],
    )
    original = {**_image_request(), "stream": True}
    status, body = _post(proxy_server, original, stream=True)
    assert status == 200 and b"recovered" in body
    prefills = _received(MOCK_PREFILL_PORT)
    decodes = _received(MOCK_DECODE_PORT)
    assert len(prefills) == len(decodes) == 2
    assert all(p["body"]["messages"] == original["messages"] for p in prefills)
    assert decodes[1]["body"]["messages"] == original["messages"]


def test_normal_nonstream(proxy_server):
    """Normal non-streaming request returns 200 + content."""
    _set_script(MOCK_DECODE_PORT, [{"kind": "stream", "status": 200, "chunks": [_sse("hello"), DONE]}])
    st, body = _post(proxy_server, _chat_req(stream=False))
    assert st == 200
    assert b"hello" in body


def test_normal_stream(proxy_server):
    """Normal streaming request returns 200 + SSE + [DONE]."""
    _set_script(MOCK_DECODE_PORT, [{"kind": "stream", "status": 200, "chunks": [_sse("hello"), DONE]}])
    st, body = _post(proxy_server, _chat_req(stream=True), stream=True)
    assert st == 200
    assert b"data: " in body
    assert b"[DONE]" in body


def test_overlimit_nonstream(proxy_server):
    """Decode 4xx (over-limit) returns real 400 + error body."""
    _set_script(
        MOCK_DECODE_PORT,
        [
            {
                "kind": "json",
                "status": 400,
                "body": {"error": {"message": "max_tokens too long", "type": "BadRequestError"}},
            },
        ],
    )
    st, body = _post(proxy_server, _chat_req(max_tokens=99999, stream=False))
    assert st == 400
    assert b"max_tokens" in body


def test_overlimit_stream(proxy_server):
    """Decode 4xx in streaming mode returns real 400 + error body."""
    _set_script(
        MOCK_DECODE_PORT,
        [
            {
                "kind": "json",
                "status": 400,
                "body": {"error": {"message": "max_tokens too long", "type": "BadRequestError"}},
            },
        ],
    )
    st, body = _post(proxy_server, _chat_req(max_tokens=99999, stream=True), stream=True)
    assert st == 400
    assert b"max_tokens" in body


def test_decode_5xx(proxy_server):
    """Decode 5xx (retry exhausted) returns real 500."""
    _set_script(MOCK_DECODE_PORT, [{"kind": "json", "status": 500, "body": {"e": 1}}] * 3)
    st, body = _post(proxy_server, _chat_req(stream=False))
    assert st == 500


def test_decode_connection_failure(proxy_server):
    """Decode connection failure returns 502."""
    dead_port = _worker_port(19081)
    _kill_port(dead_port)
    time.sleep(0.5)
    dead_proc = subprocess.Popen(
        [
            sys.executable,
            str(PROXY_SCRIPT),
            "--host",
            "127.0.0.1",
            "--port",
            str(dead_port),
            "--prefiller-hosts",
            "127.0.0.1",
            "--prefiller-ports",
            str(MOCK_PREFILL_PORT),
            "--decoder-hosts",
            "127.0.0.1",
            "--decoder-ports",
            str(_worker_port(19999)),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        # The health wait must also be inside `try` so a failed startup
        # assertion still reaches the cleanup below.
        assert _wait_health(f"http://127.0.0.1:{dead_port}/healthcheck", timeout=15)
        with httpx.Client(timeout=15) as c:
            r = c.post(
                f"http://127.0.0.1:{dead_port}/v1/chat/completions",
                json=_chat_req(stream=False),
                headers={"Content-Type": "application/json"},
            )
            assert r.status_code == 502
            assert b"decode_backend_unavailable" in r.content or b"proxy_error" in r.content
    finally:
        with contextlib.suppress(Exception):
            os.killpg(os.getpgid(dead_proc.pid), signal.SIGTERM)
        with contextlib.suppress(Exception):
            dead_proc.kill()
        _kill_port(dead_port)


def test_completions_prompt_endpoint(proxy_server):
    """/v1/completions (prompt) endpoint works."""
    _set_script(MOCK_DECODE_PORT, [{"kind": "stream", "status": 200, "chunks": [_sse("hello"), DONE]}])
    with httpx.Client(timeout=30) as c:
        r = c.post(
            f"{proxy_server}/v1/completions",
            json={"model": MODEL, "prompt": "hello", "max_tokens": 5, "stream": False},
            headers={"Content-Type": "application/json"},
        )
        assert r.status_code == 200


def test_v1_models(proxy_server):
    """/v1/models returns 200."""
    with httpx.Client(timeout=10) as c:
        r = c.get(f"{proxy_server}/v1/models")
        assert r.status_code == 200


def test_healthcheck(proxy_server):
    """/healthcheck returns 200."""
    with httpx.Client(timeout=10) as c:
        r = c.get(f"{proxy_server}/healthcheck")
        assert r.status_code == 200


def test_recompute(proxy_server):
    """Recompute (stop_reason=recomputed) retries and returns normal content."""
    _set_script(
        MOCK_DECODE_PORT,
        [
            {
                "kind": "stream",
                "status": 200,
                "chunks": [_sse("gen", stop_reason="recomputed")],
            },
            {"kind": "stream", "status": 200, "chunks": [_sse("done"), DONE]},
        ],
    )
    st, body = _post(proxy_server, _chat_req(stream=True), stream=True)
    assert st == 200
    assert b"done" in body
    assert b"recomputed" not in body


def test_mid_stream_error(proxy_server):
    """Mid-stream error: proxy does not crash, partial content forwarded."""
    _set_script(
        MOCK_DECODE_PORT,
        [
            {
                "kind": "stream",
                "status": 200,
                "chunks": [_sse("par")],
                "mid_stream_error": "aborted",
                "error_after": 1,
            },
        ],
    )
    st, body = _post(proxy_server, _chat_req(stream=True), stream=True, timeout=15)
    # Proxy should not crash; partial content may be forwarded
    assert st == 200 or b"par" in body


def test_concurrent_requests(proxy_server):
    """Multiple concurrent requests are handled without errors."""
    _set_script(
        MOCK_DECODE_PORT,
        [
            {"kind": "stream", "status": 200, "chunks": [_sse("r1"), DONE]},
            {"kind": "stream", "status": 200, "chunks": [_sse("r2"), DONE]},
            {"kind": "stream", "status": 200, "chunks": [_sse("r3"), DONE]},
        ],
    )
    import concurrent.futures

    def send():
        return _post(proxy_server, _chat_req(stream=False))

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(lambda _: send(), range(3)))
    for st, body in results:
        assert st == 200


def test_instances_add_remove(proxy_server):
    """Add and remove a decode instance via /instances/add and /instances/remove."""
    test_file = str(Path(__file__).resolve())
    temp_port = _worker_port(19003)
    _kill_port(temp_port)
    temp_proc = subprocess.Popen(
        [sys.executable, test_file, "--mock-backend", str(temp_port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    assert _wait_health(f"http://127.0.0.1:{temp_port}/health", timeout=15)
    try:
        # Add instance (goes into "waiting" state, activated by NodeListener)
        r = httpx.post(
            f"{proxy_server}/instances/add",
            json={"type": "decode", "instances": [f"127.0.0.1:{temp_port}"]},
            headers={"Content-Type": "application/json"},
            timeout=10,
        )
        assert r.status_code == 200
        assert f"{temp_port}".encode() in r.content
        # Remove instance (isolates then removes)
        r = httpx.post(
            f"{proxy_server}/instances/remove",
            json={"type": "decode", "instances": f"127.0.0.1:{temp_port}"},
            headers={"Content-Type": "application/json"},
            timeout=10,
        )
        assert r.status_code == 200
    finally:
        with contextlib.suppress(Exception):
            os.killpg(os.getpgid(temp_proc.pid), signal.SIGTERM)
        with contextlib.suppress(Exception):
            temp_proc.kill()
        _kill_port(temp_port)


def test_usage_cached_tokens(proxy_server):
    """Proxy reports prefiller cached_tokens in the decode response usage field."""
    usage_chunk = (
        b'data: {"id":"x","choices":[],"usage":{"prompt_tokens":10,'
        b'"completion_tokens":2,"prompt_tokens_details":{}}}\n\n'
    )
    _set_script(
        MOCK_DECODE_PORT,
        [{"kind": "stream", "status": 200, "chunks": [_sse("hi"), usage_chunk, DONE]}],
    )
    st, body = _post(proxy_server, _chat_req(stream=True), stream=True)
    assert st == 200
    # The proxy should have added cached_tokens to the usage chunk
    assert b"cached_tokens" in body


def test_stream_frame_split_across_chunks(proxy_server):
    """A SSE frame split across two network chunks is still parsed.

    The decode backend's JSON can be split across TCP segments. Parsing each
    network chunk on its own drops the frame, so the proxy misses the
    stop_reason it needs to drive its retry logic.
    """
    frame = _sse("split-token")
    cut = len(frame) // 2
    _set_script(
        MOCK_DECODE_PORT,
        [{"kind": "stream", "status": 200, "chunks": [frame[:cut], frame[cut:], DONE]}],
    )
    st, body = _post(proxy_server, _chat_req(stream=True), stream=True)
    assert st == 200
    assert b"split-token" in body


def test_stream_frames_coalesced_in_one_chunk(proxy_server):
    """Two SSE frames delivered in one network chunk are both parsed.

    The network can coalesce a frame and the [DONE] sentinel into a single
    read. Parsing the whole chunk at once fails, so the proxy loses the frame
    it needs to drive its retry logic.
    """
    frame = _sse("coalesced", stop_reason="recomputed")
    _set_script(
        MOCK_DECODE_PORT,
        [
            {"kind": "stream", "status": 200, "chunks": [frame + DONE]},
            {"kind": "stream", "status": 200, "chunks": [_sse("done"), DONE]},
        ],
    )
    st, body = _post(proxy_server, _chat_req(stream=True), stream=True)
    assert st == 200
    # The recompute signal survived the coalesced read, so the proxy retried.
    assert b"done" in body
    assert b"recomputed" not in body


def test_nonstream_frames_coalesced_in_one_chunk(proxy_server):
    """A non-streaming reply coalesced with [DONE] still returns the content."""
    _set_script(
        MOCK_DECODE_PORT,
        [{"kind": "stream", "status": 200, "chunks": [_sse("coalesced-json") + DONE]}],
    )
    st, body = _post(proxy_server, _chat_req(stream=False))
    assert st == 200
    assert b"coalesced-json" in body


def test_stream_byte_at_a_time(proxy_server):
    """A SSE frame delivered one byte per chunk is reassembled correctly."""
    frame = _sse("dripped")
    _set_script(
        MOCK_DECODE_PORT,
        [{"kind": "stream", "status": 200, "chunks": [bytes([b]) for b in frame] + [DONE]}],
    )
    st, body = _post(proxy_server, _chat_req(stream=True), stream=True)
    assert st == 200
    assert b"dripped" in body


def test_recompute_detected_when_frame_split_across_chunks(proxy_server):
    """A split frame still triggers the recompute retry.

    The recompute signal travels in the frame's stop_reason. When the frame is
    split across network chunks, a per-chunk parse misses it, so the proxy
    never retries and the client receives the aborted generation.
    """
    frame = _sse("gen", stop_reason="recomputed")
    cut = len(frame) // 2
    _set_script(
        MOCK_DECODE_PORT,
        [
            {
                "kind": "stream",
                "status": 200,
                "chunks": [frame[:cut], frame[cut:]],
            },
            {"kind": "stream", "status": 200, "chunks": [_sse("done"), DONE]},
        ],
    )
    st, body = _post(proxy_server, _chat_req(stream=True), stream=True)
    assert st == 200
    # The retry happened, so the retried content is what the client sees.
    assert b"done" in body
    assert b"recomputed" not in body
