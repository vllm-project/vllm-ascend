# SPDX-License-Identifier: Apache-2.0

import asyncio
import sys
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


def test_decode_disconnect_cancels_outstanding_prefill(monkeypatch, state):
    async def check():
        routing = state()
        started = asyncio.Event()

        async def stream(*args, **kwargs):
            yield b"first"

        async def send(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(proxy, "stream_service_response_with_retry", stream)
        monkeypatch.setattr(proxy, "send_request_to_service", send)
        response = await proxy._handle_completions("/completions", make_request({"prompt": "hello", "stream": True}))
        body = response.body_iterator
        assert await anext(body) == b"first"
        request_id = next(iter(routing.req_data_dict))
        callback = asyncio.create_task(proxy.metaserver(make_request({"request_id": request_id})))
        await asyncio.wait_for(started.wait(), 2)
        await body.aclose()
        with pytest.raises(asyncio.CancelledError):
            await callback
        assert routing.req_data_dict == {}
        assert routing.prefillers[0].active_tokens == routing.prefillers[0].active_kv_cache == 0
        with pytest.raises(HTTPException) as error:
            await proxy.metaserver(make_request({"request_id": request_id}))
        assert error.value.status_code == 404

    asyncio.run(check())


@pytest.mark.parametrize("stage", ["prefill", "decode"])
@pytest.mark.parametrize("first_error", [httpx.ConnectError, httpx.PoolTimeout, httpx.ReadTimeout, httpx.WriteError])
def test_layerwise_handoff_retries_only_before_dispatch(monkeypatch, stage, first_error):
    async def check():
        handler = Mock(side_effect=[first_error("first attempt"), httpx.Response(200, content=b"ok")])
        monkeypatch.setattr(proxy, "proxy_state", SimpleNamespace(req_id_future={}))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://stage") as client:

            async def forward():
                if stage == "prefill":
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
        monkeypatch.setattr(proxy, "calculate_messages_size", lambda *_: {"mul_token": 32, "text_char_count": 0})
        monkeypatch.setattr(
            proxy, "send_request_to_encode_service", AsyncMock(side_effect=httpx.ReadError("encoder offline"))
        )
        with pytest.raises(httpx.ReadError):
            await proxy._handle_completions("/chat/completions", make_request({"messages": []}))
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
