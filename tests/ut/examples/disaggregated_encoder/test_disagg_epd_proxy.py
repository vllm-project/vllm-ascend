# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Exercise the pull EPD proxy without a device or model server."""

import asyncio
import json
from types import SimpleNamespace

import aiohttp
import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import State

from examples.disaggregated_encoder import disagg_epd_proxy as proxy

ENCODE_URL = "http://encode-a:19534"
DECODE_URL = "http://decode:19535"
PREFILL_URL = "http://prefill:19536"


class FakeResponse:
    """Async context manager mimicking aiohttp.ClientResponse."""

    def __init__(self, status=200, body=None, *, enter_exc=None, read_exc=None, chunks=()):
        self.status = status
        self.request_info = SimpleNamespace(headers={"Content-Length": "123"})
        self._body = body
        self._enter_exc = enter_exc
        self._read_exc = read_exc
        self.released = False
        self.content = self
        self._chunks = list(chunks)

    async def iter_chunked(self, chunk_size):
        for chunk in self._chunks:
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk

    async def __aenter__(self):
        if self._enter_exc is not None:
            raise self._enter_exc
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.released = True
        return False

    async def read(self):
        if self._read_exc is not None:
            raise self._read_exc
        return self._body


def _chat_response(request_id, n=1):
    choices = [{"index": i, "message": {"content": ""}, "finish_reason": "stop"} for i in range(n)]
    return json.dumps({"id": f"chatcmpl-{request_id}", "choices": choices}).encode()


def _event(content="", reason="stop", *, request_id="req-1"):
    choice = {"index": 0, "delta": {"content": content}, "finish_reason": reason}
    data = {"id": f"chatcmpl-{request_id}", "choices": [choice]}
    return b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n"


class FakeSession:
    """Records outbound calls and returns scripted FakeResponse objects."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def _next(self, method, url, kwargs, **fields):
        self.calls.append({"method": method, "url": url, "kwargs": kwargs, **fields})
        assert self.responses, f"unexpected {method} to {url}"
        return self.responses.pop(0)

    def post(self, url, json=None, headers=None, **kwargs):
        response = self._next("post", url, kwargs, json=json, headers=headers)
        if response._body is None:
            response._body = _chat_response((headers or {}).get("x-request-id", "id"), (json or {}).get("n") or 1)
        return response

    def get(self, url, **kwargs):
        return self._next("get", url, kwargs)


def user_request(content="hello", **kwargs):
    return {"messages": [{"role": "user", "content": content}], **kwargs}


def _image_request(num_images=1):
    content = [{"type": "image_url", "image_url": {"url": f"file:///shared/{i}.png"}} for i in range(num_images)]
    return user_request(content, model="m")


def _parse_args(*flags, encode=ENCODE_URL, prefill="disable"):
    urls = ["--encode-servers-urls", encode, "--prefill-servers-urls", prefill, "--decode-servers-urls", DECODE_URL]
    return proxy.build_arg_parser().parse_args([*urls, *flags])


@pytest.fixture(params=[False, True])
def stream(request):
    return request.param


@pytest.fixture(autouse=True)
def _isolated_app_state(monkeypatch):
    monkeypatch.setattr(proxy.app, "state", State())
    proxy.configure_app_state(_parse_args())
    for stage in ("encode", "prefill", "decode"):
        monkeypatch.setattr(proxy, f"{stage}_session", None)


def _session(stage, *responses):
    """Script one stage for this test. The autouse fixture restores each session."""
    session = FakeSession(responses)
    setattr(proxy, f"{stage}_session", session)
    return session


def _chat(payload, request_id=None):
    headers = {"x-request-id": request_id} if request_id else {}
    return TestClient(proxy.app).post("/v1/chat/completions", json=payload, headers=headers)


def _pull_handoff(**changes):
    return {
        "remote_block_ids": [[1, 2]],
        "remote_engine_id": "prefill",
        "remote_request_id": "chatcmpl-req-1-abcd1234",
        "remote_host": "127.0.0.1",
        "remote_port": 12000,
        "do_remote_prefill": True,
        "do_remote_decode": False,
        **changes,
    }


def _prefill(handoff, **changes):
    proxy.app.state.p_urls = [PREFILL_URL]
    reply = {**json.loads(_chat_response("req-1")), "kv_transfer_params": handoff, **changes}
    return _session("prefill", FakeResponse(body=json.dumps(reply).encode()))


def test_three_stage_request(stream):
    proxy.configure_app_state(_parse_args("--encode-timeout-seconds", "4", prefill=PREFILL_URL))
    encode = _session("encode", FakeResponse())
    handoff = _pull_handoff()
    prefill = _prefill(handoff)
    decode = _session("decode", FakeResponse(chunks=[_event("ok"), b"data: [DONE]\n\n"]))
    payload = {**_image_request(), "max_completion_tokens": 12, "stream": stream, "stop": ["word"]}
    response = _chat(payload, "req-1")
    assert response.status_code == 200, response.text
    assert all(s.calls[0]["headers"]["x-request-id"] == "req-1" for s in (encode, prefill, decode))
    assert encode.calls[0]["kwargs"]["timeout"].total == 4
    assert "timeout" not in decode.calls[0]["kwargs"]
    primer = prefill.calls[0]["json"]
    assert primer["max_completion_tokens"] == primer["min_tokens"] == 1
    assert primer["ignore_eos"] and "stop" not in primer and primer["kv_transfer_params"]["do_remote_decode"]
    assert decode.calls[0]["json"] == {**payload, "kv_transfer_params": handoff}
    metrics = TestClient(proxy.app).get("/metrics").text
    for stage in ("encode", "prefill", "decode"):
        assert f'epd_requests_total{{stage="{stage}",status="ok"}} 1' in metrics
        assert f'epd_stage_seconds_count{{stage="{stage}"}} 1' in metrics
    if stream:
        assert response.content == _event("ok") + b"data: [DONE]\n\n"
        assert proxy.app.state.stats.stage_body_bytes["decode", "response"] == len(response.content)


def test_fanout_retries_only_failed_child():
    proxy.app.state.encoder_dispatch_mode = proxy.EncoderDispatchMode.FANOUT
    encode = _session("encode", FakeResponse(read_exc=TimeoutError()), FakeResponse(), FakeResponse())
    decode = _session("decode", FakeResponse())
    request = {**_image_request(2), "mm_processor_kwargs": {"max_pixels": 256}, "media_io_kwargs": {"image": {}}}
    assert _chat(request, "req-1").status_code == 200
    first, second, retry = encode.calls
    assert first == retry
    for i, child in enumerate([first, second]):
        assert child["headers"]["x-request-id"].startswith(f"req-1:{i}:")
        assert child["json"]["messages"][0]["content"] == [request["messages"][0]["content"][i]]
        for key in ("mm_processor_kwargs", "media_io_kwargs"):
            assert child["json"][key] == request[key]
    assert len(decode.calls) == 1 and decode.calls[0]["json"] == request
    metrics = TestClient(proxy.app).get("/metrics").text
    assert 'epd_retries_total{stage="encode"} 1' in metrics
    assert 'epd_requests_total{stage="encode",status="timeout"} 1' in metrics
    assert 'epd_requests_total{stage="encode",status="ok"} 2' in metrics


@pytest.mark.parametrize(
    "fault",
    [
        {"remote_request_id": "chatcmpl-req-1-other"},
        {"remote_request_id": "chatcmpl-req-2-1234abcd"},
        {"remote_block_ids": [[]]},
        {"do_remote_prefill": False},
        {"do_virtual": True},
        {"remote_port": 0},
    ],
)
def test_invalid_allocation_stops_before_decode(fault):
    prefill = _prefill(_pull_handoff(**fault))
    decode = _session("decode")
    response = _chat(user_request(), "req-1")
    assert response.status_code == 502 and response.headers["x-should-retry"] == "false"
    assert len(prefill.calls) == 1 and not decode.calls


@pytest.mark.parametrize("stage", ["encode", "prefill", "decode"])
def test_mismatched_reply_never_replayed(stage):
    sessions = [_session("encode", FakeResponse()), _prefill(_pull_handoff()), _session("decode", FakeResponse())]
    index = ["encode", "prefill", "decode"].index(stage)
    response = sessions[index].responses[0]
    response._body = _chat_response("other")
    reply = _chat(_image_request(), "req-1")
    assert reply.status_code == 502
    assert [len(s.calls) for s in sessions] == [int(i <= index) for i in range(3)]
    assert response.released


@pytest.mark.parametrize(
    "options",
    [
        {"n": 2},
        {"use_beam_search": True},
        {"kv_transfer_params": {"do_virtual": True}},
        {"messages": [{"role": "user", "content": [{"image_url": "https://example.org/a"}]}]},
    ],
)
def test_unsafe_handoff_rejected_before_encode(options):
    proxy.app.state.p_urls = [PREFILL_URL]
    encode = _session("encode")
    assert _chat({**_image_request(), **options}).status_code == 400
    assert not encode.calls


@pytest.mark.parametrize("stage", ["prefill", "decode", "combined"])
@pytest.mark.parametrize(
    "failure, status",
    [
        (lambda: FakeResponse(enter_exc=aiohttp.ConnectionTimeoutError()), 200),
        (lambda: FakeResponse(enter_exc=aiohttp.ServerDisconnectedError()), 502),
        (lambda: FakeResponse(read_exc=TimeoutError(), chunks=[TimeoutError()]), 504),
        (lambda: FakeResponse(307), 502),
        (lambda: FakeResponse(503), 503),
    ],
)
def test_cache_consumer_retries_only_before_dispatch(stream, stage, failure, status):
    encode = _session("encode", FakeResponse())
    prefill = _prefill(_pull_handoff()) if stage != "combined" else _session("prefill")
    decode = _session("decode", FakeResponse(chunks=[_event("ok")]))
    target = prefill if stage == "prefill" else decode
    target.responses.insert(0, failure())
    response = _chat({**_image_request(), "stream": stream}, "req-1")
    assert response.status_code == status
    assert len(encode.calls) == 1 and len(target.calls) == (2 if status == 200 else 1)
    assert target.calls[0]["kwargs"]["allow_redirects"] is False
    if status >= 500:
        assert response.headers["x-should-retry"] == "false"
        if stage == "prefill":
            assert not decode.calls


def test_explicit_rejection_allows_sdk_backoff(stream):
    error = {
        "type": "Service Unavailable",
        "code": 503,
        "message": (
            "The engine is currently busy and cannot accept new requests. "
            "Please try again later or on a different instance."
        ),
    }
    _prefill(_pull_handoff())
    decode = _session("decode", FakeResponse(503, json.dumps({"error": error}).encode()))
    response = _chat(user_request(stream=stream), "req-1")
    assert response.status_code == 503 and "x-should-retry" not in response.headers
    assert len(decode.calls) == 1


@pytest.mark.parametrize(
    "failure,status,attempts",
    [
        (lambda: FakeResponse(503), 503, 3),
        (lambda: FakeResponse(422, read_exc=TimeoutError()), 422, 1),
        (lambda: FakeResponse(enter_exc=TimeoutError()), 504, 3),
    ],
)
def test_text_only_returns_stage_error_before_first_event(stream, failure, status, attempts):
    decode = _session("decode", *(failure() for _ in range(attempts)))
    response = _chat(user_request(stream=stream))
    assert response.status_code == status and response.json()["detail"]["stage"] == "decode"
    assert len(decode.calls) == attempts


@pytest.mark.parametrize(
    "chunks, status",
    [
        ([_event(request_id="other")], 502),
        ([b'data: {"id":', aiohttp.ServerDisconnectedError()], 502),
        ([_event("ok", None), b'data: {"id":', TimeoutError()], 504),
        ([_event("ok", None), b"data: [DONE]\n\n"], 502),
        ([_event("ok", None), _event(request_id="other")], 502),
    ],
)
def test_interrupted_stream_discards_partial_events(chunks, status):
    reply = FakeResponse(chunks=chunks)
    decode = _session("decode", reply)
    response = _chat(user_request(stream=True), "req-1")
    assert len(decode.calls) == 1 and reply.released
    if chunks[0] == _event("ok", None):
        assert response.status_code == 200 and response.content.startswith(chunks[0])
        error = response.content[len(chunks[0]) :].removeprefix(b"data: ")
        assert json.loads(error)["error"]["code"] == status
    else:
        assert response.status_code == status and response.headers["x-should-retry"] == "false"


def test_split_stream_with_usage_and_late_disconnect():
    data = _event("蓝") + b'data: {"id":"chatcmpl-req-1","choices":[],"usage":{"total_tokens":1}}\n\ndata: [DONE]\n\n'
    split = data.index("蓝".encode()) + 1
    chunks = [data[:split], data[split:-2], data[-2:], aiohttp.ServerDisconnectedError()]
    _session("decode", FakeResponse(chunks=chunks))
    response = _chat(user_request(stream=True, stream_options={"include_usage": True}), "req-1")
    assert response.content == data
    assert proxy.app.state.stats.stage_requests == {("decode", "connection"): 1}


def test_health_probe_timeout_and_recovery():
    encode = _session("encode", FakeResponse(enter_exc=TimeoutError()), FakeResponse())
    _session("decode", FakeResponse(), FakeResponse())
    client = TestClient(proxy.app)
    failed = client.get("/health")
    assert failed.status_code == 503 and failed.json()["encode_cluster"] == "unhealthy"
    assert encode.calls[0]["kwargs"]["timeout"].total == 3
    recovered = client.get("/health")
    assert recovered.status_code == 200 and recovered.json()["prefill_cluster"] == "empty"


class DelayedResponse(FakeResponse):
    def __init__(self):
        super().__init__()
        self.started, self.resume = asyncio.Event(), asyncio.Event()

    async def read(self):
        self.started.set()
        await self.resume.wait()
        return await super().read()


def test_duplicate_id_released_after_response(stream):
    async def exercise():
        pending = DelayedResponse()
        encode = _session("encode", pending, FakeResponse())
        decode = _session("decode", FakeResponse(chunks=[_event()]), FakeResponse(chunks=[_event()]))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client:

            async def send():
                return await client.post(
                    "/v1/chat/completions", json={**_image_request(), "request_id": "req-1", "stream": stream}
                )

            first = asyncio.create_task(send())
            await asyncio.wait_for(pending.started.wait(), 2)
            assert (await send()).status_code == 409
            pending.resume.set()
            assert (await first).status_code == 200
            assert (await send()).status_code == 200
            assert len(encode.calls) == len(decode.calls) == 2

    asyncio.run(exercise())


def test_disconnect_cancels_pending_handoff(stream):
    async def exercise():
        pending = DelayedResponse()
        _session("encode", pending)
        decode = _session("decode")
        body = json.dumps({**_image_request(), "stream": stream}).encode()

        async def receive():
            nonlocal body
            if body:
                body, data = b"", body
                return {"type": "http.request", "body": data}
            await pending.started.wait()
            pending.resume.set()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "query_string": b"", "headers": []}
        await asyncio.wait_for(proxy.app(scope, receive, send), 2)
        assert pending.released and not decode.calls
        assert proxy.app.state.stats.stage_requests == {("encode", "cancelled"): 1}

    asyncio.run(exercise())
