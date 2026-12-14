# SPDX-License-Identifier: Apache-2.0
"""Shared protocol cases and in-process HTTP helpers for the proxy tests."""

import asyncio
import json
from functools import wraps

import httpx

INVALID_JSON_BODIES = (b"", b"{", b"\xff", b"null", b"[]", b'"text"', b"1")
BAD_HANDOFF_REPLIES = ({"id": "chatcmpl-other"}, {"error": {"code": 500}})
MEDIA_PARTS = (
    {"type": "image_pil", "image_pil": None, "uuid": "cached"},
    {"image_pil": None, "uuid": "cached"},
    {"type": "audio_embeds", "audio_embeds": "AA=="},
    {"type": "video_embeds", "video_embeds": {"video_embeds": "AA=="}},
)


def user_request(content="hello", **options):
    return {"messages": [{"role": "user", "content": content}], **options}


def assert_empty_decode_error(response):
    assert response.status_code == 502
    assert response.headers.get("x-should-retry") == "false"
    assert response.json()["detail"] == {"stage": "decode", "error": "empty_response"}


def run_async(test):
    @wraps(test)
    def run(*args, **kwargs):
        return asyncio.run(test(*args, **kwargs))

    return run


def backend_client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://backend")


def proxy_client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")


def asgi_scope(path="/v1/completions", *, spec_version="2.3"):
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1234),
        "server": ("proxy", 1),
    }


def asgi_receive(payload=None, disconnect=None, disconnected=None):
    """Optionally deliver a request before waiting for the disconnect signal."""
    body = None if payload is None else json.dumps(payload, separators=(",", ":")).encode()
    if disconnect is None:
        disconnect = asyncio.Event()

    async def receive():
        nonlocal body
        if body is not None:
            message = {"type": "http.request", "body": body, "more_body": False}
            body = None
            return message
        await disconnect.wait()
        if disconnected is not None:
            disconnected.set()
        return {"type": "http.disconnect"}

    return receive


async def run_asgi(app, payload=None, *, scope=None, disconnect=None, disconnected=None, send=None):
    """Drive an app or response and capture messages, including sends interrupted by cancellation."""
    sent: list[dict] = []

    async def record(message):
        sent.append(message)
        if send is not None:
            await send(message)

    receive = asgi_receive(payload, disconnect, disconnected)
    await asyncio.wait_for(app(scope or asgi_scope(), receive, record), 2)
    return sent


class InterruptedStream(httpx.AsyncByteStream):
    def __init__(self, error, *chunks):
        self.error = error
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        raise self.error


class WaitingStream(httpx.AsyncByteStream):
    def __init__(self, first):
        self.first = first
        self.closed = asyncio.Event()

    async def __aiter__(self):
        yield self.first
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed.set()
