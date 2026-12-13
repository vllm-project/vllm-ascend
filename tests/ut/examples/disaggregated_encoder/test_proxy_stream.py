# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from contextlib import asynccontextmanager

import aiohttp
import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from starlette.requests import ClientDisconnect

from examples.disaggregated_encoder import disagg_epd_proxy as proxy

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def decoder(monkeypatch, handler):
    backend = web.Application()
    backend.router.add_post("/v1/chat/completions", handler)
    async with TestServer(backend) as server, aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=1)) as session:
        monkeypatch.setattr(proxy, "decode_session", session)
        monkeypatch.setattr(proxy.app.state, "d_urls", [str(server.make_url("")).rstrip("/")], raising=False)
        monkeypatch.setattr(proxy.app.state, "p_urls", [], raising=False)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client:
            yield client


@pytest.mark.parametrize("text", ["中", "🚀"])
async def test_forwards_utf8_across_chunk_boundary(monkeypatch, text):
    # The first byte of a multi-byte code point falls at the end of the first 1024-byte chunk.
    payload = b'data: "' + b"a" * 1016 + text.encode() + b'"\n\ndata: [DONE]\n\n'

    async def serve(request):
        assert request.headers["x-request-id"] == "stream-id"
        return web.Response(body=payload, content_type="text/event-stream")

    async with decoder(monkeypatch, serve) as client:
        result = await client.post("/v1/chat/completions", json={"stream": True}, headers={"x-request-id": "stream-id"})
        assert result.status_code == 200
        assert result.content == payload


async def test_decode_rejection_before_stream_headers(monkeypatch):
    attempts = 0

    async def serve(request):
        nonlocal attempts
        attempts += 1
        return web.Response(status=400, text="prompt too long")

    async with decoder(monkeypatch, serve) as client:
        result = await client.post("/v1/chat/completions", json={"stream": True})
        assert result.status_code == 400
        assert result.content == b"prompt too long"
        assert result.headers["content-type"].startswith("text/plain")
        assert "retry-after" not in result.headers
        assert attempts == 1


async def test_decode_rate_limit_preserves_error_and_retry_after(monkeypatch):
    attempts = 0
    payload = b'{"error":{"code":"rate_limit_exceeded","message":"Too many requests"}}'

    async def serve(request):
        nonlocal attempts
        attempts += 1
        return web.Response(status=429, body=payload, content_type="application/json", headers={"Retry-After": "10"})

    async with decoder(monkeypatch, serve) as client:
        result = await client.post("/v1/chat/completions", json={"stream": True})
        assert result.status_code == 429
        assert result.content == payload
        assert result.json()["error"]["code"] == "rate_limit_exceeded"
        assert result.headers["content-type"] == "application/json"
        assert result.headers["retry-after"] == "10"
        assert attempts == 1


async def test_retry_before_decode_response_and_empty_body(monkeypatch):
    attempts = 0

    async def serve(request):
        nonlocal attempts
        attempts += 1
        return web.Response(status=503 if attempts == 1 else 200)

    async with decoder(monkeypatch, serve) as client:
        result = await client.post("/v1/chat/completions", json={"stream": True})
        assert result.status_code == 200
        assert result.content == b""
        assert attempts == 2


async def test_disconnect_releases_live_decoder_connection(monkeypatch):
    finish = asyncio.Event()

    async def serve(request):
        if request.headers["x-request-id"] == "live":
            response = web.StreamResponse()
            await response.prepare(request)
            await finish.wait()
            return response
        return web.Response(body=b"done")

    async def disconnected(_):
        raise OSError("client disconnected")

    async with decoder(monkeypatch, serve) as client:
        try:
            stream = await proxy.forward_stream({"stream": True}, "live", None, proxy.app.state.d_urls[0])
            with pytest.raises(ClientDisconnect):
                await stream({"type": "http", "asgi": {"spec_version": "2.4"}}, None, disconnected)
            # Only one upstream connection is allowed. The next request must start
            # even though the previous backend handler has not returned.
            result = await asyncio.wait_for(client.post("/v1/chat/completions", json={"stream": True}), timeout=5)
            assert result.content == b"done"
        finally:
            finish.set()
