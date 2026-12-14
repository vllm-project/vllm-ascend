"""System-level tests for load_balance_proxy_layerwise_server_example.

The layerwise proxy shares the non-streaming buffering logic with the main
proxy but is a separate script with its own startup wiring, so it gets its own
test module. The mock backend and the HTTP helpers are reused from
``test_load_balance_proxy_server``; this module only owns the layerwise
process and its ports.
"""

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pytest

from examples.disaggregated_prefill_v1.load_balance_proxy_layerwise_server_example import iter_response_frames
from tests.ut.examples.disaggregated_prefill_v1.test_load_balance_proxy_server import (
    DONE,
    MODEL,
    _chat_req,
    _completion_body,
    _kill_port,
    _post,
    _set_script,
    _sse,
    _wait_health,
    _worker_port,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
PROXY_SCRIPT = REPO_ROOT / "examples" / "disaggregated_prefill_v1" / "load_balance_proxy_layerwise_server_example.py"
MOCK_BACKEND_SCRIPT = Path(__file__).resolve().parent / "test_load_balance_proxy_server.py"

# Distinct base ports from the main proxy module so both modules can run in
# parallel xdist workers without colliding.
MOCK_PREFILL_PORT = _worker_port(19101)
MOCK_DECODE_PORT = _worker_port(19102)
PROXY_PORT = _worker_port(19181)
MAX_RETRIES = 3


def _tail(path: Path, lines: int = 40) -> str:
    """Return the last lines of a subprocess log, for startup assertions."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"<log unavailable: {exc}>"
    return "\n".join(text[-lines:]) or "<empty log>"


@pytest.fixture(scope="module")
def layerwise_proxy_server():
    """Start mock backends + the layerwise proxy, yield proxy URL, teardown."""
    for port in (MOCK_PREFILL_PORT, MOCK_DECODE_PORT, PROXY_PORT):
        _kill_port(port)
    time.sleep(1)

    proxy_log = Path(tempfile.gettempdir()) / f"layerwise_proxy_{PROXY_PORT}.log"
    procs = []
    try:
        for port in (MOCK_PREFILL_PORT, MOCK_DECODE_PORT):
            procs.append(
                subprocess.Popen(
                    [sys.executable, str(MOCK_BACKEND_SCRIPT), "--mock-backend", str(port)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            )
        assert _wait_health(f"http://127.0.0.1:{MOCK_PREFILL_PORT}/health", timeout=60), "mock prefill failed to start"
        assert _wait_health(f"http://127.0.0.1:{MOCK_DECODE_PORT}/health", timeout=60), "mock decode failed to start"

        proxy_log.write_bytes(b"")
        with proxy_log.open("wb") as proxy_out:
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(PROXY_SCRIPT),
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(PROXY_PORT),
                        "--max-retries",
                        str(MAX_RETRIES),
                        "--prefiller-hosts",
                        "127.0.0.1",
                        "--prefiller-ports",
                        str(MOCK_PREFILL_PORT),
                        "--decoder-hosts",
                        "127.0.0.1",
                        "--decoder-ports",
                        str(MOCK_DECODE_PORT),
                    ],
                    stdout=proxy_out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        # The script imports vllm / vllm_ascend at module level, which is slow on
        # a cold CI runner, so give it far more than the default timeout.
        assert _wait_health(f"http://127.0.0.1:{PROXY_PORT}/healthcheck", timeout=180), (
            f"layerwise proxy failed to start; log {proxy_log}:\n{_tail(proxy_log)}"
        )

        yield f"http://127.0.0.1:{PROXY_PORT}"
    finally:
        for p in procs:
            with contextlib.suppress(Exception):
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            with contextlib.suppress(Exception):
                p.kill()
        time.sleep(1)


@pytest.mark.parametrize(
    ("chunks", "expected_status"),
    [
        pytest.param([b'{"choices":'], 502, id="partial-json"),
        pytest.param([b""], 502, id="empty-body"),
        pytest.param([b" \n\t"], 502, id="whitespace-body"),
        pytest.param([DONE], 502, id="done-only"),
        pytest.param(
            [b"data: " + json.dumps(_completion_body("hi")).encode() + b"\n\n" + DONE],
            200,
            id="document-plus-done",
        ),
    ],
)
def test_nonstream_truncated_body_returns_error(
    layerwise_proxy_server: str,
    chunks: list[bytes],
    expected_status: int,
) -> None:
    """Non-streaming decode that ends without a document returns 502, not 200.

    Same matrix as the main proxy: a decoder that closes a 200 response without
    a parseable body (partial JSON, empty, whitespace-only, or a lone ``[DONE]``
    sentinel) must surface an upstream error, while a valid document followed by
    ``[DONE]`` still succeeds.
    """
    _set_script(
        MOCK_DECODE_PORT,
        [{"kind": "stream", "status": 200, "chunks": chunks}],
    )
    with httpx.Client(timeout=30) as c:
        r = c.post(
            f"{layerwise_proxy_server}/v1/chat/completions",
            json=_chat_req(stream=False),
            headers={"Content-Type": "application/json"},
        )
    assert r.status_code == expected_status
    body = r.json()
    if expected_status == 502:
        assert body["error"]["type"] == "upstream_error"
        assert body["error"]["code"] == "decode_backend_incomplete"
    else:
        assert body["choices"][0]["message"]["content"] == "hi"


@pytest.mark.parametrize("stalled", [False, True])
def test_done_drains_http_response_with_deadline(stalled: bool) -> None:
    async def run():
        reached_eof = False

        async def source():
            nonlocal reached_eof
            yield DONE
            if stalled:
                await asyncio.Event().wait()
            reached_eof = True

        assert [frame.raw async for frame in iter_response_frames(source())] == [DONE]
        assert reached_eof == (not stalled)

    asyncio.run(asyncio.wait_for(run(), timeout=2))


@pytest.mark.parametrize(
    ("first", "retry"),
    [
        pytest.param(b'data: {"id":', True, id="partial"),
        pytest.param(b'data: {"usage":{}}\n\n', False, id="usage"),
        pytest.param(_sse("first"), False, id="mid-stream"),
        pytest.param(b": ping\n\n" + DONE, False, id="done-without-choices"),
        pytest.param(_sse("first") + DONE, False, id="after-done"),
    ],
)
def test_stream_retry_only_before_first_event(layerwise_proxy_server: str, first: bytes, retry: bool) -> None:
    _set_script(
        MOCK_DECODE_PORT,
        [
            {"kind": "stream", "chunks": [first], "mid_stream_error": "lost connection", "error_after": 1},
            {"kind": "stream", "chunks": [_sse("retry") + DONE]},
        ],
    )
    status, body = _post(layerwise_proxy_server, _chat_req(stream=True), stream=True)
    assert status == 200
    assert body == (_sse("retry") + DONE if retry else first)


@pytest.mark.parametrize(
    ("request_data", "stream"),
    [
        pytest.param({"prompt": ["a", "b"]}, False, id="batch"),
        pytest.param({"prompt": [1, 2]}, True, id="token-ids"),
        pytest.param({"prompt_embeds": "one"}, True, id="embedding"),
        pytest.param({"prompt": [[1], [2]]}, True, id="token-batch"),
    ],
)
def test_unresumable_recompute_preserves_choices(layerwise_proxy_server: str, request_data: dict, stream: bool) -> None:
    document = {"choices": [{"index": 0, "text": "abc", "stop_reason": "recomputed"}]}
    if not stream:
        document["choices"].append({"index": 1, "text": "xyz", "stop_reason": None})
    event = b"data: " + json.dumps(document).encode() + b"\n\n" + DONE
    _set_script(MOCK_DECODE_PORT, [{"kind": "stream", "chunks": [event]}])
    response = httpx.post(f"{layerwise_proxy_server}/v1/completions", json={**request_data, "stream": stream})
    assert response.status_code == 200
    if stream:
        assert response.content == event
    else:
        assert response.json() == document


def test_recompute_limit_resets_after_progress(layerwise_proxy_server: str) -> None:
    empty = _completion_body("", stop_reason="recomputed")
    progress = _completion_body("gen", stop_reason="recomputed")
    attempts = [empty] * MAX_RETRIES + [progress] + [empty] * MAX_RETRIES + [{**empty, "id": "limit"}]
    _set_script(MOCK_DECODE_PORT, [{"kind": "json", "body": attempt} for attempt in attempts])
    status, body = _post(layerwise_proxy_server, _chat_req())
    assert status == 200
    assert json.loads(body) == {**progress, "id": "limit"}


def test_nonstream_recompute_in_unterminated_tail_retries(layerwise_proxy_server: str) -> None:
    """A recompute signal in the unterminated trailing frame still retries.

    A backend may close right after its last frame without sending the
    terminating blank line, so that frame is only decoded by ``flush()`` at EOF.
    When it carries ``stop_reason="recomputed"`` the layerwise proxy must retry
    instead of returning the partial answer.
    """
    tail = json.dumps(_completion_body("gen", stop_reason="recomputed")).encode("utf-8")
    _set_script(
        MOCK_DECODE_PORT,
        [
            {"kind": "stream", "status": 200, "chunks": [tail]},
            {"kind": "json", "status": 200, "body": _completion_body("ok")},
        ],
    )
    with httpx.Client(timeout=30) as c:
        r = c.post(
            f"{layerwise_proxy_server}/v1/chat/completions",
            json=_chat_req(stream=False),
            headers={"Content-Type": "application/json"},
        )
    assert r.status_code == 200
    body = r.json()
    # The retry ran and its content is appended to the aborted attempt.
    assert body["choices"][0]["message"]["content"] == "genok"


def test_nonstream_unterminated_usage_frame_merges(layerwise_proxy_server: str) -> None:
    """An unterminated usage frame at EOF is merged into the final document.

    A backend may emit a separate usage frame after the completion frame and
    close without the terminating blank line, so that frame is only decoded by
    ``flush()``. Its token counts must supersede the ones embedded in the
    completion frame; previously the flush branch was skipped once a document
    had been received and the stale counts (completion_tokens=1) were returned.
    """
    document = b"data: " + json.dumps(_completion_body("hi")).encode("utf-8") + b"\n\n"
    usage = b"data: " + json.dumps({"usage": {"prompt_tokens": 5, "completion_tokens": 9}}).encode("utf-8")
    _set_script(
        MOCK_DECODE_PORT,
        [{"kind": "stream", "status": 200, "chunks": [document, usage]}],
    )
    with httpx.Client(timeout=30) as c:
        r = c.post(
            f"{layerwise_proxy_server}/v1/chat/completions",
            json=_chat_req(stream=False),
            headers={"Content-Type": "application/json"},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "hi"
    assert body["usage"]["completion_tokens"] == 9


def test_nonstream_unterminated_usage_after_metadata_frame(layerwise_proxy_server: str) -> None:
    """A choices-less metadata frame followed by an unterminated usage frame.

    The metadata frame populates ``final_document`` before EOF, so the flush
    merge branch takes the "merge into existing document" path. Previously
    ``trailing_usage`` was only assigned when the trailing frame carried
    choices, and the merge branch read it unconditionally — the resulting
    UnboundLocalError was swallowed and the client got an empty 200.
    """
    metadata = b"data: " + json.dumps({"id": "x", "model": MODEL, "created": 1}).encode("utf-8") + b"\n\n"
    document = b"data: " + json.dumps(_completion_body("hi")).encode("utf-8") + b"\n\n"
    usage = b"data: " + json.dumps({"usage": {"prompt_tokens": 5, "completion_tokens": 9}}).encode("utf-8")
    _set_script(
        MOCK_DECODE_PORT,
        [{"kind": "stream", "status": 200, "chunks": [metadata, document, usage]}],
    )
    with httpx.Client(timeout=30) as c:
        r = c.post(
            f"{layerwise_proxy_server}/v1/chat/completions",
            json=_chat_req(stream=False),
            headers={"Content-Type": "application/json"},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "hi"
    assert body["usage"]["completion_tokens"] == 9


def test_nonstream_choices_less_body_returns_502(layerwise_proxy_server: str) -> None:
    """A body of only choices-less frames is still an incomplete response.

    Metadata and usage frames (both without ``choices``) populate
    ``final_document`` but no completion frame ever arrives, so
    ``received_document`` stays False. The non-streaming path must surface
    the upstream failure (502) instead of a 200 with a choices-less body.
    """
    metadata = b"data: " + json.dumps({"id": "x", "model": MODEL, "created": 1}).encode("utf-8") + b"\n\n"
    usage = b"data: " + json.dumps({"usage": {"prompt_tokens": 5, "completion_tokens": 9}}).encode("utf-8") + b"\n\n"
    _set_script(
        MOCK_DECODE_PORT,
        [{"kind": "stream", "status": 200, "chunks": [metadata, usage]}],
    )
    with httpx.Client(timeout=30) as c:
        r = c.post(
            f"{layerwise_proxy_server}/v1/chat/completions",
            json=_chat_req(stream=False),
            headers={"Content-Type": "application/json"},
        )
    assert r.status_code == 502
    body = r.json()
    assert body["error"]["type"] == "upstream_error"
    assert body["error"]["code"] == "decode_backend_incomplete"


def test_nonstream_upstream_error_is_surfaced(layerwise_proxy_server: str) -> None:
    """A decoder error on a non-streaming request must not become an empty 200.

    The layerwise proxy has no pre-opened stream, so the first decoder error
    happens inside ``generate_stream()``. Swallowing it answered HTTP 200 with
    ``Content-Length: 0``; the non-streaming path now re-raises it.
    """
    _set_script(
        MOCK_DECODE_PORT,
        [{"kind": "json", "status": 503, "body": {"error": {"message": "decode unavailable"}}}] * 5,
    )
    with httpx.Client(timeout=30) as c:
        r = c.post(
            f"{layerwise_proxy_server}/v1/chat/completions",
            json=_chat_req(stream=False),
            headers={"Content-Type": "application/json"},
        )
    assert r.status_code == 500
