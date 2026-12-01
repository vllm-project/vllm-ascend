# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import HTTPException

from examples.epd_disaggregated import epd_load_balance_proxy_layerwise_server_example as proxy


def make_request(payload):
    return SimpleNamespace(json=AsyncMock(return_value=payload), body=AsyncMock(return_value=b"{}"))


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

        async def stream(*args):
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
        routing.req_data_dict["chatcmpl-valid"] = (original, 10, "/chat/completions")
        monkeypatch.setattr(proxy, "send_request_to_service", AsyncMock(side_effect=httpx.ReadError("prefill offline")))
        with pytest.raises(httpx.ReadError):
            await proxy.metaserver(make_request({"request_id": "chatcmpl-valid"}))
        assert routing.prefillers[0].active_tokens == routing.prefillers[0].active_kv_cache == 0
        assert "kv_transfer_params" not in original
        with pytest.raises(HTTPException) as error:
            await proxy.metaserver(make_request({"request_id": "expired"}))
        assert error.value.status_code == 404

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
