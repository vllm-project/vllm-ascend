# SPDX-License-Identifier: Apache-2.0

import asyncio
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import HTTPException

from examples.epd_disaggregated import epd_load_balance_proxy_layerwise_server_example as proxy


def make_request(payload):
    return SimpleNamespace(json=AsyncMock(return_value=payload), body=AsyncMock(return_value=b"{}"))


def test_zero_attempts_rejected(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["proxy", "--max-retries", "0"])
    with pytest.raises(SystemExit) as error:
        proxy.parse_args()
    assert error.value.code == 2


@pytest.mark.parametrize("url", ["http://example.org/image.jpg", "https://example.org/image.png"])
def test_remote_image_is_routed_without_local_open(monkeypatch, url):
    monkeypatch.setattr(proxy, "get_hw_from_local", Mock(side_effect=AssertionError("not a local file")))
    message = {"content": [{"type": "image_url", "image_url": {"url": url}}]}
    assert proxy.calculate_messages_size({"messages": [message]}, b"")["mul_token"] > 0


@pytest.mark.parametrize(
    "image",
    [
        {"type": "image_url", "image_url": {"url": "https://example.org/image.jpg"}},
        {"image_url": "https://example.org/image.jpg"},
    ],
)
def test_image_followed_by_plain_text_counts_both_modalities(image):
    messages = [{"content": "hello"}, {"content": [image, "Describe this.", {"type": "text", "text": "Now."}]}]
    assert proxy.calculate_messages_size({"messages": messages}, b"") == {
        "text_char_count": len("helloDescribe this.Now."),
        "mul_token": 1,
    }


@pytest.mark.parametrize("url", ["", "data:image/png;base64,invalid", "data:image/png"])
def test_invalid_image_returns_client_error(url):
    message = {"content": [{"type": "image_url", "image_url": {"url": url}}]}
    with pytest.raises(HTTPException) as error:
        proxy.calculate_messages_size({"messages": [message]}, b"")
    assert error.value.status_code == 400


@pytest.mark.parametrize("option", ["--prefill-timeout-seconds", "--upstream-timeout-seconds"])
@pytest.mark.parametrize("timeout", ["0", "-1", "nan", "inf"])
def test_invalid_timeout_rejected(monkeypatch, option, timeout):
    monkeypatch.setattr(sys, "argv", ["proxy", option, timeout])
    with pytest.raises(SystemExit) as error:
        proxy.parse_args()
    assert error.value.code == 2


@pytest.fixture
def state(monkeypatch):
    def configure(combined=False):
        peer = [("localhost", 1)]
        state = proxy.ProxyState(peer, peer, peer, peer if combined else [])
        monkeypatch.setattr(proxy, "proxy_state", state)
        return state

    monkeypatch.setattr(httpx, "AsyncClient", Mock())
    monkeypatch.setattr(
        proxy, "global_args", SimpleNamespace(host="localhost", port=2, max_retries=1, retry_delay=0), raising=False
    )
    return configure


@pytest.mark.parametrize("combined", [False, True])
def test_client_disconnect_releases_routing_state(monkeypatch, state, combined):
    async def check():
        routing = state(combined)

        async def stream(*args, **kwargs):
            yield b"first"
            yield b"next"

        monkeypatch.setattr(proxy, "stream_service_response_with_retry", stream)
        response = await proxy._handle_completions("/completions", make_request({"prompt": "hello", "stream": True}))
        assert response.media_type == "text/event-stream"
        body = response.body_iterator
        assert await anext(body) == b"first"
        peer = (routing.pds if combined else routing.decoders)[0]
        assert peer.active_tokens == 5
        assert len(routing.req_data_dict) == (0 if combined else 1)
        await body.aclose()
        assert peer.active_tokens == peer.active_kv_cache == 0
        assert routing.req_data_dict == {}

    asyncio.run(check())


@pytest.mark.parametrize("request_id", [None, "", [], {}])
def test_invalid_callback_request_id_rejected(state, request_id):
    routing = state()
    with pytest.raises(HTTPException) as error:
        asyncio.run(proxy.metaserver(make_request({"request_id": request_id})))
    assert error.value.status_code == 400
    assert not routing.prefill_tasks
    assert_routing_released(routing)


def test_failed_prefill_releases_scores_and_keeps_original_body(monkeypatch, state):
    async def check():
        routing = state()
        original: dict = {"messages": []}
        routing.req_data_dict["chatcmpl-valid"] = proxy.PendingPrefill(original, 10, "/chat/completions")
        dispatch = AsyncMock(side_effect=httpx.ReadError("prefill reply lost"))
        monkeypatch.setattr(proxy, "send_request_to_service", dispatch)
        for _ in range(2):
            with pytest.raises(HTTPException) as failed:
                await proxy.metaserver(make_request({"request_id": "chatcmpl-valid"}))
            assert failed.value.status_code == 502
        dispatch.assert_awaited_once()
        assert routing.prefillers[0].active_tokens == routing.prefillers[0].active_kv_cache == 0
        assert "kv_transfer_params" not in original
        with pytest.raises(HTTPException) as error:
            await proxy.metaserver(make_request({"request_id": "expired"}))
        assert error.value.status_code == 404

    asyncio.run(check())


def test_duplicate_callbacks_share_dispatch_after_waiter_cancellation(monkeypatch, state):
    async def check():
        routing = state()
        request_id = "chatcmpl-active"
        routing.req_data_dict[request_id] = proxy.PendingPrefill({"messages": []}, 5, "/chat/completions")
        params = {"request_id": request_id, "remote_block_ids": [21]}
        started, release = asyncio.Event(), asyncio.Event()

        async def send(*args, **kwargs):
            started.set()
            await release.wait()

        dispatch = AsyncMock(side_effect=send)
        monkeypatch.setattr(proxy, "send_request_to_service", dispatch)
        first = asyncio.create_task(proxy.metaserver(make_request(params)))
        await asyncio.wait_for(started.wait(), 2)
        duplicate = asyncio.create_task(proxy.metaserver(make_request(dict(params))))
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        with pytest.raises(HTTPException) as error:
            await proxy.metaserver(make_request({**params, "remote_block_ids": [22]}))
        assert error.value.status_code == 409
        release.set()
        await duplicate
        await proxy.metaserver(make_request(params))
        dispatch.assert_awaited_once()
        assert routing.prefillers[0].active_tokens == routing.prefillers[0].active_kv_cache == 0

    asyncio.run(check())


def test_decode_disconnect_preserves_accepted_prefill(monkeypatch, state):
    async def check():
        routing = state()
        started, release = asyncio.Event(), asyncio.Event()

        async def stream(*args, **kwargs):
            yield b"first"

        async def send(*args, **kwargs):
            started.set()
            await release.wait()

        monkeypatch.setattr(proxy, "stream_service_response_with_retry", stream)
        monkeypatch.setattr(proxy, "send_request_to_service", send)
        response = await proxy._handle_completions("/completions", make_request({"prompt": "hello", "stream": True}))
        body = response.body_iterator
        assert await anext(body) == b"first"
        request_id = next(iter(routing.req_data_dict))
        callback = asyncio.create_task(proxy.metaserver(make_request({"request_id": request_id})))
        await asyncio.wait_for(started.wait(), 2)
        await body.aclose()
        assert not callback.done()
        release.set()
        await asyncio.wait_for(callback, 2)
        assert not routing.prefill_tasks
        assert routing.req_data_dict == {}
        assert routing.prefillers[0].active_tokens == routing.prefillers[0].active_kv_cache == 0
        with pytest.raises(HTTPException) as error:
            await proxy.metaserver(make_request({"request_id": request_id}))
        assert error.value.status_code == 404

    asyncio.run(check())


@pytest.mark.parametrize("stage", ["encode", "prefill", "decode"])
@pytest.mark.parametrize("first_error", [httpx.ConnectError, httpx.PoolTimeout, httpx.ReadTimeout, httpx.WriteError])
def test_layerwise_handoff_retries_only_before_dispatch(monkeypatch, stage, first_error):
    async def check():
        handler = Mock(side_effect=[first_error("first attempt"), httpx.Response(200, content=b"ok")])
        monkeypatch.setattr(proxy, "proxy_state", SimpleNamespace(req_id_future={}))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://stage") as client:

            async def forward():
                if stage == "encode":
                    await proxy.send_request_to_encode_service(client, 0, "/completions", {}, "req", base_delay=0)
                elif stage == "prefill":
                    await proxy.send_request_to_service(client, 0, "/completions", {}, "req", base_delay=0)
                else:
                    payload = {"kv_transfer_params": {"do_remote_prefill": True}}
                    stream = proxy.stream_service_response_with_retry(
                        client, "/completions", payload, "req", base_delay=0, consumes_cache=True
                    )
                    assert [chunk async for chunk in stream] == [b"ok"]

            if first_error in (httpx.ConnectError, httpx.PoolTimeout):
                await forward()
                assert handler.call_count == 2
            else:
                with pytest.raises(first_error):
                    await forward()
                assert handler.call_count == 1

    asyncio.run(check())


def test_failed_encode_releases_scores(monkeypatch, state):
    async def check():
        routing = state()
        monkeypatch.setattr(proxy, "calculate_messages_size", lambda *_, **__: {"mul_token": 32, "text_char_count": 0})
        monkeypatch.setattr(
            proxy, "send_request_to_encode_service", AsyncMock(side_effect=httpx.ReadError("encoder offline"))
        )
        with pytest.raises(HTTPException) as error:
            await proxy._handle_completions("/chat/completions", make_request({"messages": []}))
        assert error.value.status_code == 502
        assert routing.encoders[0].active_tokens == 0
        assert routing.req_data_dict == {}

    asyncio.run(check())


def test_interrupted_stream_is_not_replayed():
    async def check():
        class Interrupted(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"first"
                raise httpx.ReadError("disconnected")

        handler = Mock(return_value=httpx.Response(200, stream=Interrupted()))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://decode") as client:
            stream = proxy.stream_service_response_with_retry(client, "/completions", {}, "req", base_delay=0)
            assert await anext(stream) == b"first"
            with pytest.raises(httpx.ReadError):
                await anext(stream)
        assert handler.call_count == 1

    asyncio.run(check())


@pytest.fixture
def http_routing(monkeypatch):
    @asynccontextmanager
    async def configure(handler, *, combined=False, prefill_timeout=1, encoder=False, attempts=1):
        routing = proxy.ProxyState(
            [] if combined else [("prefill", 1)],
            [] if combined else [("decode", 1)],
            encoder_instances=[("encoder", 1)] if encoder else [],
            pd_instances=[("pd", 1)] if combined else [],
        )
        peers = routing.encoders + routing.prefillers + routing.decoders + routing.pds
        for peer in peers:
            await peer.client.aclose()
            peer.client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url=peer.url)
        monkeypatch.setattr(proxy, "proxy_state", routing)
        monkeypatch.setattr(
            proxy,
            "global_args",
            SimpleNamespace(
                host="proxy", port=1, max_retries=attempts, retry_delay=0, prefill_timeout_seconds=prefill_timeout
            ),
            raising=False,
        )
        try:
            yield routing
        finally:
            await asyncio.gather(*(peer.client.aclose() for peer in peers))

    return configure


def assert_routing_released(routing):
    assert routing.req_data_dict == {}
    for peer in routing.encoders + routing.prefillers + routing.decoders + routing.pds:
        assert peer.active_tokens == peer.active_kv_cache == 0


@pytest.mark.parametrize("api", ["chat/completions", "completions", "metaserver"])
@pytest.mark.parametrize("body", [b"", b"{", b"\xff", b"null", b"[]", b'"text"', b"1"])
def test_invalid_body_returns_400_before_dispatch(http_routing, api, body):
    async def check():
        handler = Mock(side_effect=AssertionError("unexpected dispatch"))
        async with (
            http_routing(handler) as routing,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            response = await client.post(f"/v1/{api}", content=body, headers={"content-type": "application/json"})
            assert response.status_code == 400
            handler.assert_not_called()
            assert_routing_released(routing)

    asyncio.run(check())


@pytest.mark.parametrize(
    "messages",
    [
        None,
        [None],
        [{"content": 1}],
        [{"content": [None]}],
        [{"content": [{"type": []}]}],
        [{"content": [{"type": "text", "text": None}]}],
        [{"content": [{"type": "image_url", "image_url": None}]}],
    ],
)
def test_invalid_messages_rejected_before_dispatch(http_routing, messages):
    async def check():
        handler = Mock(side_effect=AssertionError("unexpected dispatch"))
        async with (
            http_routing(handler) as routing,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            response = await client.post("/v1/chat/completions", json={"messages": messages, "stream": True})
            assert response.status_code == 400
            handler.assert_not_called()
            assert_routing_released(routing)

    asyncio.run(check())


@pytest.mark.parametrize("stream", [False, True])
def test_simple_image_pd_response_loss_is_not_replayed(http_routing, stream):
    async def check():
        calls = []

        def handler(request):
            calls.append(request.url.host)
            if request.url.host == "pd":
                raise httpx.ReadError("lost PD response", request=request)
            return httpx.Response(200, json={})

        async with (
            http_routing(handler, combined=True, encoder=True, attempts=3) as routing,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            content = [{"image_url": "https://example.org/image.jpg"}, "describe"]
            payload = {"messages": [{"role": "user", "content": content}], "stream": stream}
            response = await client.post("/v1/chat/completions", json=payload)
            assert response.status_code == 502
            assert calls == ["encoder", "pd"]
            assert_routing_released(routing)

    asyncio.run(check())


@pytest.mark.parametrize("stage", ["encode", "decode"])
def test_unresponsive_upstream_times_out_without_replay(monkeypatch, stage):
    async def check():
        calls = []

        async def stall(reader, writer):
            try:
                calls.append(await reader.readuntil(b"\r\n\r\n"))
                await reader.read()
            finally:
                writer.close()

        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        async with await asyncio.start_server(stall, "127.0.0.1", 0) as server:
            backend = [server.sockets[0].getsockname()]
            args = SimpleNamespace(
                encoder_instances=backend if stage == "encode" else [],
                prefiller_instances=[],
                decoder_instances=backend,
                pd_instances=[],
                host="proxy",
                port=1,
                max_retries=3,
                retry_delay=0,
                upstream_timeout_seconds=0.2,
            )
            monkeypatch.setattr(proxy, "global_args", args, raising=False)
            monkeypatch.setattr(proxy, "proxy_state", None)
            content = [{"type": "image_url", "image_url": {"url": "https://example.org/test.png"}}]
            async with (
                proxy.lifespan(proxy.app),
                httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
            ):
                response = await asyncio.wait_for(
                    client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": content}]}),
                    timeout=5,
                )
                assert response.status_code == 504
                assert stage in response.json()["detail"]
                assert len(calls) == 1
                assert_routing_released(proxy.proxy_state)

    asyncio.run(check())


@pytest.mark.parametrize(
    ("api", "payload"),
    [
        ("chat/completions", {"messages": [{"role": "user", "content": "hello"}], "n": 2}),
        ("completions", {"prompt": "hello", "n": 2}),
        ("chat/completions", {"messages": [], "use_beam_search": True}),
        ("completions", {"prompt": ["a", "b"]}),
        ("completions", {"prompt": [[1], [2]]}),
        ("completions", {"prompt_embeds": ["a", "b"]}),
        ("completions", {"prompt": "a", "prompt_embeds": "b"}),
    ],
)
def test_multiple_handoffs_rejected_before_dispatch(http_routing, api, payload):
    async def check():
        handler = Mock(side_effect=AssertionError("unexpected dispatch"))
        async with (
            http_routing(handler) as routing,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            response = await client.post(f"/v1/{api}", json=payload)
            assert response.status_code == 400
            handler.assert_not_called()
            assert_routing_released(routing)

    asyncio.run(check())


@pytest.mark.parametrize(
    ("combined", "payload"),
    [(False, {"prompt": [1, 2]}), (False, {"prompt": [[1, 2]]}), (True, {"prompt": ["a", "b"], "n": 2})],
)
def test_single_token_prompt_and_combined_batches_are_forwarded(http_routing, combined, payload):
    async def check():
        async with (
            http_routing(lambda request: httpx.Response(200, json={"choices": []}), combined=combined) as routing,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            response = await client.post("/v1/completions", json=payload)
            assert response.status_code == 200
            assert_routing_released(routing)

    asyncio.run(check())


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", [400, 503, "connection", "timeout"])
def test_asgi_preserves_backend_error_before_headers(http_routing, combined, stream, failure):
    async def check():
        def handler(request):
            if failure == "connection":
                raise httpx.ConnectError("unreachable", request=request)
            if failure == "timeout":
                raise httpx.ReadTimeout("no headers", request=request)
            return httpx.Response(failure, json={"error": "backend rejected request"})

        async with (
            http_routing(handler, combined=combined) as routing,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            response = await client.post("/v1/completions", json={"prompt": "hello", "stream": stream})
            expected = 502 if failure == "connection" else 504 if failure == "timeout" else failure
            assert response.status_code == expected
            assert response.headers["content-type"] == "application/json"
            assert "detail" in response.json()
            assert_routing_released(routing)

    asyncio.run(check())


@pytest.mark.parametrize("stream", [False, True])
def test_asgi_success_preserves_body_and_releases_routing(http_routing, stream):
    async def check():
        content = b"data: first\n\ndata: [DONE]\n\n" if stream else b'{"choices":[]}'
        async with (
            http_routing(lambda request: httpx.Response(200, content=content), combined=True) as routing,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            response = await client.post("/v1/completions", json={"prompt": "hello", "stream": stream})
            assert response.status_code == 200
            assert response.content == content
            assert_routing_released(routing)

    asyncio.run(check())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", [400, 503, "timeout"])
def test_asgi_prefill_failure_interrupts_waiting_decode(http_routing, stream, failure):
    async def check():
        callbacks = []
        decode_cancelled = asyncio.Event()
        prefill_cancelled = asyncio.Event()

        async def handler(request):
            if request.url.host == "prefill":
                if failure == "timeout":
                    try:
                        await asyncio.Event().wait()
                    finally:
                        prefill_cancelled.set()
                return httpx.Response(failure, json={"error": "prefill rejected request"})
            request_id = "cmpl-" + request.headers["x-request-id"] + "-0"
            callbacks.append(asyncio.create_task(client.post("/v1/metaserver", json={"request_id": request_id})))
            try:
                await asyncio.Event().wait()
            finally:
                decode_cancelled.set()

        async with (
            http_routing(handler, prefill_timeout=0.05) as routing,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            response = await asyncio.wait_for(
                client.post("/v1/completions", json={"prompt": "hello", "stream": stream}), 2
            )
            expected = 504 if failure == "timeout" else failure
            assert response.status_code == expected
            assert "prefill" in response.json()["detail"]
            assert (await callbacks[0]).status_code == expected
            assert decode_cancelled.is_set()
            if failure == "timeout":
                assert prefill_cancelled.is_set()
            assert_routing_released(routing)

    asyncio.run(check())


def asgi_scope():
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/completions",
        "raw_path": b"/v1/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1234),
        "server": ("proxy", 1),
    }


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("phase", ["before_headers", "body"])
def test_asgi_disconnect_closes_upstream_and_releases_routing(http_routing, combined, phase):
    async def check():
        disconnect = asyncio.Event()
        closed = asyncio.Event()
        body_read = False
        sent = []

        class WaitingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"data: first\n\n"
                await asyncio.Event().wait()

            async def aclose(self):
                closed.set()

        async def handler(request):
            if phase == "before_headers":
                disconnect.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()
            return httpx.Response(200, stream=WaitingStream())

        async def receive():
            nonlocal body_read
            if not body_read:
                body_read = True
                return {"type": "http.request", "body": b'{"prompt":"hello","stream":true}', "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body":
                disconnect.set()
                # Disconnect while the response iterator is suspended at yield.
                await asyncio.Event().wait()

        async with http_routing(handler, combined=combined, prefill_timeout=0.05) as routing:
            await asyncio.wait_for(proxy.app(asgi_scope(), receive, send), 2)
            assert closed.is_set()
            assert_routing_released(routing)
            assert bool(sent) == (phase == "body")

    asyncio.run(check())


def test_asgi_prefill_failure_after_first_chunk_terminates_stream(http_routing):
    async def check():
        callbacks = []
        release_prefill = asyncio.Event()
        closed = asyncio.Event()
        sent = []
        body_read = False

        class WaitingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"data: first\n\n"
                await asyncio.Event().wait()

            async def aclose(self):
                closed.set()

        async def handler(request):
            if request.url.host == "prefill":
                await release_prefill.wait()
                return httpx.Response(503)
            request_id = "cmpl-" + request.headers["x-request-id"] + "-0"
            callbacks.append(asyncio.create_task(client.post("/v1/metaserver", json={"request_id": request_id})))
            return httpx.Response(200, stream=WaitingStream())

        async def receive():
            nonlocal body_read
            if not body_read:
                body_read = True
                return {"type": "http.request", "body": b'{"prompt":"hello","stream":true}', "more_body": False}
            await asyncio.Event().wait()

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body":
                release_prefill.set()

        async with (
            http_routing(handler) as routing,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            # FastAPI cannot change a committed HTTP status: it aborts the stream.
            with pytest.raises(RuntimeError, match="response already started"):
                await asyncio.wait_for(proxy.app(asgi_scope(), receive, send), 2)
            assert [message["status"] for message in sent if message["type"] == "http.response.start"] == [200]
            assert not any(message.get("more_body") is False for message in sent)
            assert (await callbacks[0]).status_code == 503
            assert closed.is_set()
            assert_routing_released(routing)

    asyncio.run(check())


@pytest.mark.parametrize("disconnect_before_callback", [False, True])
def test_asgi_disconnect_drains_prefill_before_releasing_decode(http_routing, disconnect_before_callback):
    async def check():
        disconnect, client_closed = asyncio.Event(), asyncio.Event()
        decode_closed = asyncio.Event()
        callbacks = []
        body_read = False

        async def handler(request):
            if request.url.host == "prefill":
                disconnect.set()
                await client_closed.wait()
                await asyncio.sleep(0.02)
                return httpx.Response(200, json={})
            if disconnect_before_callback:
                disconnect.set()
                await client_closed.wait()
                await asyncio.sleep(0.02)
            request_id = "cmpl-" + request.headers["x-request-id"] + "-0"
            callbacks.append(asyncio.create_task(client.post("/v1/metaserver", json={"request_id": request_id})))
            try:
                await asyncio.Event().wait()
            finally:
                decode_closed.set()

        async def receive():
            nonlocal body_read
            if not body_read:
                body_read = True
                return {"type": "http.request", "body": b'{"prompt":"hello","stream":true}', "more_body": False}
            await disconnect.wait()
            client_closed.set()
            return {"type": "http.disconnect"}

        async def send(message):
            pytest.fail("The client disconnected before response headers")

        async with (
            http_routing(handler) as routing,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
        ):
            await asyncio.wait_for(proxy.app(asgi_scope(), receive, send), 2)
            assert len(callbacks) == 1
            assert (await callbacks[0]).status_code == 200
            assert decode_closed.is_set()
            assert not routing.prefill_tasks
            assert_routing_released(routing)

    asyncio.run(check())
