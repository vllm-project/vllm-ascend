# SPDX-License-Identifier: Apache-2.0
"""Exercise PD retry boundaries with real HTTPX request/response handling.

Only the two production coroutines are loaded, avoiding vLLM/FastAPI startup.
MockTransport simulates backend acceptance and counts POST side effects.
"""

import ast
import asyncio
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

PROXY_PATH = (
    Path(__file__).resolve().parents[3]
    / "examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py"
)
ENDPOINT = "http://pd-backend.test/v1/chat/completions"
REQUEST_ID = "chatcmpl-offload-retry-regression"
PAYLOAD = {
    "model": "glm",
    "messages": [{"role": "user", "content": "check"}],
    "max_tokens": 1024,
    "max_completion_tokens": 1024,
    "stream": True,
    "stream_options": {"include_usage": True},
}


def _functions(proxy_state):
    tree = ast.parse(PROXY_PATH.read_text(encoding="utf-8"))
    names = {"send_request_to_service", "stream_service_response_with_retry"}
    body = [node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name in names]
    assert {node.name for node in body} == names
    namespace = {
        "httpx": httpx,
        "asyncio": asyncio,
        "os": os,
        "logger": logging.getLogger("layerwise-proxy-retry-test"),
        "proxy_state": proxy_state,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(PROXY_PATH), "exec"), namespace)
    return namespace


class _Stream(httpx.AsyncByteStream):
    def __init__(self, error=None, chunks=()):
        self.error = error
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.error is not None:
            raise self.error

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ConnectTimeout])
def test_prefill_connect_failure_retries_then_publishes_once(error_type):
    async def run():
        future = asyncio.get_running_loop().create_future()
        acquired = []
        functions = _functions(
            SimpleNamespace(req_id_future={REQUEST_ID: future}, acquire_aborted_prefiller_requests=acquired.append)
        )
        attempts = []
        accepted = []

        async def backend(request):
            attempts.append(request)
            if len(attempts) == 1:
                raise error_type("not connected", request=request)
            accepted.append(json.loads(request.content))
            return httpx.Response(200, json={"kv_transfer_params": {"generation": "one"}})

        original = json.loads(json.dumps(PAYLOAD))
        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            await functions["send_request_to_service"](client, 0, ENDPOINT, original, REQUEST_ID, base_delay=0)
        assert len(attempts) == 2
        assert len(accepted) == 1
        assert future.result() == {"generation": "one"}
        assert acquired == [0]
        assert original == PAYLOAD
        assert accepted[0]["max_tokens"] == accepted[0]["max_completion_tokens"] == 1
        assert accepted[0]["stream"] is False
        assert "stream_options" not in accepted[0]
        assert all(request.headers["X-Request-Id"] == REQUEST_ID for request in attempts)

    asyncio.run(run())


@pytest.mark.parametrize(
    "error_type",
    [httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError],
)
def test_prefill_transport_error_after_acceptance_never_reposts(error_type):
    async def run():
        future = asyncio.get_running_loop().create_future()
        functions = _functions(
            SimpleNamespace(req_id_future={REQUEST_ID: future}, acquire_aborted_prefiller_requests=lambda _: None)
        )
        accepted = []

        async def backend(request):
            accepted.append(request)
            raise error_type("backend may have accepted the request", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            with pytest.raises(error_type):
                await functions["send_request_to_service"](client, 0, ENDPOINT, PAYLOAD, REQUEST_ID, base_delay=0)
        assert len(accepted) == 1
        assert not future.done()

    asyncio.run(run())


@pytest.mark.parametrize("status", [429, 500, 503])
def test_prefill_http_failure_never_duplicates_admission(status):
    async def run():
        functions = _functions(SimpleNamespace(req_id_future={}, acquire_aborted_prefiller_requests=lambda _: None))
        accepted = []

        async def backend(request):
            accepted.append(request)
            return httpx.Response(status, json={"error": "PD load failed"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await functions["send_request_to_service"](client, 0, ENDPOINT, PAYLOAD, REQUEST_ID, base_delay=0)
        assert len(accepted) == 1

    asyncio.run(run())


def test_prefill_exhausts_only_connection_retry_budget():
    async def run():
        functions = _functions(SimpleNamespace(req_id_future={}, acquire_aborted_prefiller_requests=lambda _: None))
        attempts = []

        async def backend(request):
            attempts.append(request)
            raise httpx.ConnectError("not connected", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            with pytest.raises(httpx.ConnectError):
                await functions["send_request_to_service"](
                    client, 0, ENDPOINT, PAYLOAD, REQUEST_ID, max_retries=3, base_delay=0
                )
        assert len(attempts) == 3

    asyncio.run(run())


@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ConnectTimeout])
def test_decode_connect_failure_retries_before_response(error_type):
    async def run():
        functions = _functions(None)
        attempts = []

        async def backend(request):
            attempts.append(request)
            if len(attempts) == 1:
                raise error_type("not connected", request=request)
            return httpx.Response(200, stream=_Stream(chunks=[b"data: first\n\n", b"data: [DONE]\n\n"]))

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            chunks = [
                chunk
                async for chunk in functions["stream_service_response_with_retry"](
                    client, ENDPOINT, PAYLOAD, REQUEST_ID, base_delay=0
                )
            ]
        assert len(attempts) == 2
        assert chunks == [b"data: first\n\n", b"data: [DONE]\n\n"]

    asyncio.run(run())


@pytest.mark.parametrize("chunks", [[], [b"data: first\n\n"]])
@pytest.mark.parametrize(
    "error_type",
    [
        httpx.ReadError,
        httpx.ReadTimeout,
        httpx.RemoteProtocolError,
        httpx.ConnectError,
        httpx.ConnectTimeout,
        ValueError,
    ],
)
def test_decode_error_never_reposts_even_before_first_text(chunks, error_type):
    async def run():
        functions = _functions(None)
        accepted = []
        stream = _Stream(error=error_type("failure after backend admission"), chunks=chunks)

        async def backend(request):
            accepted.append(request)
            return httpx.Response(200, stream=stream)

        seen = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            with pytest.raises(error_type):
                async for chunk in functions["stream_service_response_with_retry"](
                    client, ENDPOINT, PAYLOAD, REQUEST_ID, base_delay=0
                ):
                    seen.append(chunk)
        assert len(accepted) == 1
        assert seen == chunks
        assert stream.closed

    asyncio.run(run())


@pytest.mark.parametrize("status", [429, 500, 503])
def test_decode_http_failure_is_not_retried(status):
    async def run():
        functions = _functions(None)
        accepted = []

        async def backend(request):
            accepted.append(request)
            return httpx.Response(status, json={"error": "failed"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            with pytest.raises(httpx.HTTPStatusError):
                async for _ in functions["stream_service_response_with_retry"](
                    client, ENDPOINT, PAYLOAD, REQUEST_ID, base_delay=0
                ):
                    pass
        assert len(accepted) == 1

    asyncio.run(run())


def test_decode_cancellation_closes_response_without_reposting():
    async def run():
        functions = _functions(None)
        accepted = []
        stream = _Stream(error=asyncio.CancelledError())

        async def backend(request):
            accepted.append(request)
            return httpx.Response(200, stream=stream)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            with pytest.raises(asyncio.CancelledError):
                async for _ in functions["stream_service_response_with_retry"](
                    client, ENDPOINT, PAYLOAD, REQUEST_ID, base_delay=0
                ):
                    pass
        assert len(accepted) == 1
        assert stream.closed

    asyncio.run(run())
