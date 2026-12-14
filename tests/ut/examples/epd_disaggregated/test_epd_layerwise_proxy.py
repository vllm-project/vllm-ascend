# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import sys
from contextlib import asynccontextmanager, nullcontext
from functools import partial
from itertools import product
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from fastapi import HTTPException

from examples.epd_disaggregated import epd_load_balance_proxy_layerwise_server_example as proxy
from tests.ut.examples.layerwise_utils import (
    BAD_HANDOFF_REPLIES,
    INVALID_JSON_BODIES,
    MEDIA_PARTS,
    InterruptedStream,
    WaitingStream,
    asgi_scope,
    assert_empty_decode_error,
    backend_client,
    proxy_client,
    run_asgi,
    run_async,
    user_request,
)

_INLINE_IMAGE = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


_ADMISSION_ERRORS = ("QueueOverflowError", "MaxQueuedTokensError", "EngineFaultedError")


@pytest.fixture(params=[False, True])
def stream(request):
    return request.param


@pytest.fixture(params=[False, True])
def combined(request):
    return request.param


def _completion(request, **changes):
    key = request.headers["x-request-id"]
    chat = request.url.path.endswith("/chat/completions")
    response_id = f"chatcmpl-{key}" if chat else f"cmpl-{key}"
    payload = json.loads(request.content)
    stream = payload.get("stream")
    choice: dict = {("delta" if stream else "message"): {"content": ""}} if chat else {"text": ""}
    choices = [dict(choice, index=i, finish_reason="stop") for i in range(int(payload.get("n") or 1))]
    body = {"id": response_id, "choices": choices, **changes}
    if stream:
        return httpx.Response(200, content=b"data: " + json.dumps(body).encode() + b"\n\ndata: [DONE]\n\n")
    return httpx.Response(200, json=body)


def make_request(payload):
    return SimpleNamespace(json=AsyncMock(return_value=payload), body=AsyncMock(return_value=b"{}"))


async def _reject_callback(params, status):
    with pytest.raises(HTTPException) as error:
        await proxy.metaserver(make_request(params))
    assert error.value.status_code == status


def _callback_params(request):
    key = request.headers["x-request-id"]
    return _allocation(f"chatcmpl-{key}" if request.url.path.endswith("/chat/completions") else f"cmpl-{key}-0")


def _callback(client, request):
    return asyncio.create_task(client.post("/v1/metaserver", json=_callback_params(request)))


def _allocation(request_id, **changes):
    return {
        "request_id": request_id,
        "layerwise_transfer_id": "a" * 32,
        "do_remote_prefill": False,
        "do_remote_decode": True,
        "remote_host": "127.0.0.1",
        "remote_port": 12000,
        "remote_engine_id": "decode",
        "remote_block_ids": [[21]],
        "remote_block_size": [128],
        "remote_tp_size": 1,
        "remote_dcp_size": 1,
        "remote_pcp_size": 1,
        "remote_cached_tokens": 0,
        **changes,
    }


@pytest.mark.parametrize("url", ["http://example.org/image.jpg", "https://example.org/image.png"])
def test_combined_pd_routes_remote_image_without_local_open(monkeypatch, url):
    monkeypatch.setattr(proxy, "get_hw_from_local", Mock(side_effect=AssertionError("not a local file")))
    message = {"content": [{"type": "image_url", "image_url": {"url": url}}]}
    assert proxy.calculate_messages_size({"messages": [message]}, b"", combined_pd=True)["mul_token"] > 0


@pytest.mark.parametrize(
    "image", [{"type": "image_url", "image_url": {"url": _INLINE_IMAGE}}, {"image_url": _INLINE_IMAGE}]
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


@pytest.mark.parametrize(
    "option,value",
    [
        ("--max-retries", "0"),
        *product(["--prefill-timeout-seconds", "--upstream-timeout-seconds"], ["0", "-1", "nan", "inf"]),
    ],
)
def test_invalid_retry_and_timeout_args(monkeypatch, option, value):
    monkeypatch.setattr(sys, "argv", ["proxy", "--pd-hosts", "localhost", "--pd-ports", "1", option, value])
    with pytest.raises(SystemExit) as error:
        proxy.parse_args()
    assert error.value.code == 2


@pytest.mark.parametrize("roles", [(), ("prefiller",), ("decoder",), ("pd",), ("prefiller", "decoder")])
def test_proxy_requires_complete_decode_topology(monkeypatch, roles):
    argv = ["proxy"]
    for role in roles:
        argv.extend([f"--{role}-hosts", role, f"--{role}-ports", "1"])
    monkeypatch.setattr(sys, "argv", argv)
    if roles in [("pd",), ("prefiller", "decoder")]:
        args = proxy.parse_args()
        assert args.pd_instances or (args.prefiller_instances and args.decoder_instances)
    else:
        with pytest.raises(SystemExit) as error:
            proxy.parse_args()
        assert error.value.code == 2


@pytest.fixture
def state(monkeypatch):
    def configure(combined=False, replicas=1):
        peer = [("localhost", port + 1) for port in range(replicas)]
        state = proxy.ProxyState(peer, peer, peer, peer if combined else [])
        monkeypatch.setattr(proxy, "proxy_state", state)
        return state

    monkeypatch.setattr(httpx, "AsyncClient", Mock())
    monkeypatch.setattr(
        proxy, "global_args", SimpleNamespace(host="localhost", port=2, max_retries=1, retry_delay=0), raising=False
    )
    return configure


def test_least_loaded_server_breaks_ties_in_configuration_order(state):
    routing = state(combined=True, replicas=6)
    for select, release in (
        (routing.select_pd, routing.release_pd),
        (routing.select_decoder, routing.release_decoder),
        (routing.select_encoder, routing.release_encoder),
    ):
        # Overlap a second request on server 0, then finish server 1 out of order.
        assert [select(1) for _ in range(7)] == [0, 1, 2, 3, 4, 5, 0]
        release(1, 1)
        assert [select(5) for _ in range(3)] == [1, 2, 3]
        for idx in (0, 2, 3, 4, 5, 0):
            release(idx, 1)
        for idx in (1, 2, 3):
            release(idx, 5)
    assert_routing_released(routing)


def test_prefiller_load_accounts_for_outstanding_kv(state):
    routing = state(replicas=2)
    assert routing.select_prefiller(10) == 0
    assert routing.select_prefiller(2) == 1
    routing.release_prefiller(0, 10)
    # Server 0 retains 10 KV tokens (score 3). Server 1 moves from 2.6 to 3.9.
    assert routing.select_prefiller(1) == 1
    assert routing.select_prefiller(1) == 0
    routing.release_prefiller_kv(0, 10)
    for idx, score in [(0, 1), (1, 3)]:
        routing.release_prefiller(idx, score)
        routing.release_prefiller_kv(idx, score)
    assert_routing_released(routing)


@pytest.mark.parametrize("combined,accepted", [(True, False), (False, False), (False, True)])
@run_async
async def test_client_disconnect_releases_routing_and_drains_accepted_prefill(
    monkeypatch, state, blocked_prefill, combined, accepted
):
    routing = state(combined)
    dispatch, started, release = blocked_prefill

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
    if accepted:
        params = _allocation(next(iter(routing.req_data_dict)))
        callback = asyncio.create_task(proxy.metaserver(make_request(params)))
        await asyncio.wait_for(started.wait(), 2)
    await body.aclose()
    if accepted:
        assert not callback.done()
        release.set()
        await asyncio.wait_for(callback, 2)
        dispatch.assert_awaited_once()
        await _reject_callback(params, 404)
    assert_routing_released(routing)


@pytest.mark.parametrize("request_id", [None, "", [], {}])
def test_invalid_callback_request_id_rejected(state, request_id):
    routing = state()
    asyncio.run(_reject_callback(_allocation(request_id), 400))
    assert_routing_released(routing)


@run_async
async def test_failed_prefill_releases_scores_and_keeps_original_body(monkeypatch, state):
    routing = state()
    original: dict = {"messages": []}
    routing.req_data_dict["chatcmpl-valid"] = proxy.PendingPrefill(original, 10, "/chat/completions")
    dispatch = AsyncMock(side_effect=httpx.ReadError("prefill reply lost"))
    monkeypatch.setattr(proxy, "_post_one_token_request", dispatch)
    for _ in range(2):
        await _reject_callback(_allocation("chatcmpl-valid"), 502)
    dispatch.assert_awaited_once()
    assert routing.prefillers[0].active_tokens == routing.prefillers[0].active_kv_cache == 0
    assert "kv_transfer_params" not in original
    await _reject_callback({"request_id": "expired"}, 404)


@pytest.mark.parametrize(
    "bad_params",
    [
        {},
        _allocation("active", remote_block_ids=[]),
        _allocation("active", remote_block_ids=[[-1]]),
        _allocation("active", remote_block_size=[128, 128]),
        _allocation("active", remote_cached_tokens=-1),
        _allocation("active", remote_tp_size=0),
        _allocation("active", do_remote_decode=False),
        _allocation("active", do_virtual=True),
        _allocation("active", do_remote_decode=1),
        _allocation("active", remote_host="  "),
        _allocation("active", layerwise_transfer_id=""),
    ],
)
@run_async
async def test_malformed_callback_does_not_reserve_dispatch(state, monkeypatch, bad_params):
    routing = state()
    request_id = "chatcmpl-active"
    pending = proxy.PendingPrefill({"messages": []}, 5, "/chat/completions")
    routing.req_data_dict[request_id] = pending
    dispatch = AsyncMock()
    monkeypatch.setattr(proxy, "_post_one_token_request", dispatch)
    await _reject_callback({**bad_params, "request_id": request_id}, 400)
    assert pending.dispatch is None
    dispatch.assert_not_awaited()
    await proxy.metaserver(make_request(_allocation(request_id)))
    dispatch.assert_awaited_once()


@pytest.fixture
def blocked_prefill(monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()

    async def send(*args, **kwargs):
        started.set()
        await release.wait()

    dispatch = AsyncMock(side_effect=send)
    monkeypatch.setattr(proxy, "_post_one_token_request", dispatch)
    return dispatch, started, release


@run_async
async def test_duplicate_callbacks_share_dispatch_after_waiter_cancellation(state, blocked_prefill):
    routing = state()
    request_id = "chatcmpl-active"
    routing.req_data_dict[request_id] = proxy.PendingPrefill({"messages": []}, 5, "/chat/completions")
    params = _allocation(request_id)
    dispatch, started, release = blocked_prefill
    first = asyncio.create_task(proxy.metaserver(make_request(params)))
    await asyncio.wait_for(started.wait(), 2)
    duplicate = asyncio.create_task(proxy.metaserver(make_request(dict(params))))
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    await _reject_callback({**params, "remote_block_ids": [[22]]}, 409)
    release.set()
    await duplicate
    await proxy.metaserver(make_request(params))
    dispatch.assert_awaited_once()
    assert routing.prefillers[0].active_tokens == routing.prefillers[0].active_kv_cache == 0


@pytest.mark.parametrize("stage", ["encode", "prefill", "decode"])
@pytest.mark.parametrize("first_error", [httpx.ConnectError, httpx.PoolTimeout, httpx.ReadTimeout, httpx.WriteError])
@run_async
async def test_layerwise_handoff_retries_only_before_dispatch(stage, first_error):
    body = b'{"id":"cmpl-req","choices":[{"index":0,"text":"","finish_reason":"stop"}]}'
    handler = Mock(side_effect=[first_error("first attempt"), httpx.Response(200, content=body)])
    retry = first_error in (httpx.ConnectError, httpx.PoolTimeout)
    async with backend_client(handler) as client:
        with nullcontext() if retry else pytest.raises(first_error):
            if stage in ("encode", "prefill"):
                await proxy._post_one_token_request(
                    client, "/completions", {}, "req", max_retries=3, base_delay=0, prefill=stage == "prefill"
                )
            else:
                payload = {"kv_transfer_params": {"do_remote_prefill": True}}
                stream = proxy.stream_service_response_with_retry(
                    client, "/completions", payload, "req", base_delay=0, consumes_cache=True
                )
                assert [chunk async for chunk in stream] == [body]

    assert handler.call_count == (2 if retry else 1)


@run_async
async def test_failed_encode_releases_scores(monkeypatch, state):
    routing = state()
    monkeypatch.setattr(proxy, "calculate_messages_size", lambda *_, **__: {"mul_token": 32, "text_char_count": 0})
    monkeypatch.setattr(proxy, "_post_one_token_request", AsyncMock(side_effect=httpx.ReadError("encoder offline")))
    with pytest.raises(HTTPException) as error:
        await proxy._handle_completions("/chat/completions", make_request({"messages": []}))
    assert error.value.status_code == 502
    assert routing.encoders[0].active_tokens == 0
    assert routing.req_data_dict == {}


@run_async
async def test_interrupted_stream_is_not_replayed():
    broken = InterruptedStream(httpx.ReadError("disconnected"), b": first\n\n")
    handler = Mock(return_value=httpx.Response(200, stream=broken))
    async with backend_client(handler) as client:
        stream = proxy.stream_service_response_with_retry(client, "/completions", {"stream": True}, "req", base_delay=0)
        assert await anext(stream) == b": first\n\n"
        with pytest.raises(proxy.epd_protocol.InvalidStageResponse) as error:
            await anext(stream)
        assert isinstance(error.value.__cause__, httpx.ReadError)
    assert handler.call_count == 1


@pytest.fixture
def http_routing(monkeypatch):
    @asynccontextmanager
    async def configure(handler, *, combined=False, prefill_timeout=1, encoder=False, attempts=1):
        with monkeypatch.context() as patch:
            patch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler)))
            routing = proxy.ProxyState(
                [] if combined else [("prefill", 1)],
                [] if combined else [("decode", 1)],
                encoder_instances=[("encoder", 1)] if encoder else [],
                pd_instances=[("pd", 1)] if combined else [],
            )
        peers = routing.encoders + routing.prefillers + routing.decoders + routing.pds
        monkeypatch.setattr(proxy, "proxy_state", routing)
        args = SimpleNamespace(
            host="proxy", port=1, max_retries=attempts, retry_delay=0, prefill_timeout_seconds=prefill_timeout
        )
        monkeypatch.setattr(proxy, "global_args", args, raising=False)
        try:
            async with proxy_client(proxy.app) as client:
                yield client
                assert_routing_released(routing)
        finally:
            await asyncio.gather(*(peer.client.aclose() for peer in peers))

    return configure


@pytest.mark.parametrize("error", [*_ADMISSION_ERRORS, "other"])
@run_async
async def test_prefill_retries_only_rejected_admissions(http_routing, error):
    from vllm import exceptions
    from vllm.entrypoints.serve.exception_handling.error_response import create_error_response

    calls = []
    rejection = (
        {"error": {"type": "Service Unavailable", "message": "unavailable", "code": 503}}
        if error == "other"
        else create_error_response(getattr(exceptions, error)()).model_dump(mode="json")
    )

    def handler(request):
        calls.append(request)
        return httpx.Response(503, json=rejection) if len(calls) == 1 else _completion(request)

    async with http_routing(handler, attempts=3):
        routing = proxy.proxy_state
        key = "chatcmpl-active"
        routing.req_data_dict[key] = proxy.PendingPrefill({"messages": []}, 5, "/chat/completions")
        callbacks = [proxy.metaserver(make_request(_allocation(key))) for _ in range(2)]
        results = await asyncio.gather(*callbacks, return_exceptions=True)
        if error == "other":
            assert all(isinstance(result, HTTPException) and result.status_code == 503 for result in results)
            assert len(calls) == 1
        else:
            assert results == [None, None]
            assert len(calls) == 2
            assert calls[0].content == calls[1].content
            assert calls[0].headers["x-request-id"] == calls[1].headers["x-request-id"]
        assert routing.prefillers[0].active_tokens == routing.prefillers[0].active_kv_cache == 0
        routing.finish_decode(key)


@pytest.mark.parametrize(
    ("endpoint", "combined", "payload"),
    [("/start_profile", False, {"steps": 3}), ("/stop_profile", True, None)],
)
@run_async
async def test_profile_forwards_to_all_backends_concurrently(http_routing, monkeypatch, endpoint, combined, payload):
    peers = {"pd": "pds_0"} if combined else {"prefill": "prefill_0", "decode": "decoder_0"}
    calls = {}
    started = asyncio.Event()

    async def handler(request):
        host = request.url.host
        calls[host] = (request.url.path, json.loads(request.content), request.headers["authorization"])
        if len(calls) == len(peers) + 1:
            started.set()
        await started.wait()
        if host == "encoder":
            raise httpx.ConnectError("offline")
        return httpx.Response(202, text=host)

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    async with http_routing(handler, combined=combined, encoder=True) as client:
        response = await asyncio.wait_for(client.post(endpoint, json=payload), 2)
    assert calls == {host: (endpoint, payload or {}, "Bearer test-key") for host in ("encoder", *peers)}
    results = {key: {"status_code": 202, "body": host} for host, key in peers.items()}
    results["encoder_0"] = {"error": "offline"}
    assert response.status_code == 200
    assert response.json() == {"status": "done", "results": results}


def test_profile_internal_error_hides_details(state, monkeypatch):
    state()
    monkeypatch.setattr(proxy, "_forward_profile", AsyncMock(side_effect=RuntimeError("private details")))
    response = asyncio.run(proxy.start_profile(make_request({})))
    assert response.status_code == 500
    assert json.loads(response.body) == {"error": "internal error while forwarding profile request"}


def assert_routing_released(routing):
    assert not routing.prefill_tasks
    assert routing.req_data_dict == {}
    for peer in routing.encoders + routing.prefillers + routing.decoders + routing.pds:
        assert peer.active_tokens == peer.active_kv_cache == 0


async def assert_callback_expires(routing, count=1):
    routes = routing.req_data_dict.copy()
    assert len(routes) == count
    assert all(p.dispatch is None and p.callback_expiry is not None for p in routes.values())
    assert routing.decoders[0].active_tokens == 0
    while routing.req_data_dict:
        await asyncio.sleep(0.005)
    for request_id in routes:
        await _reject_callback(_allocation(request_id), 404)


async def assert_rejected_before_dispatch(http_routing, api, **request):
    handler = Mock(side_effect=AssertionError("unexpected dispatch"))
    async with http_routing(handler) as client:
        response = await client.post(f"/v1/{api}", **request)
        assert response.status_code == 400
        handler.assert_not_called()


@pytest.mark.parametrize("api", ["chat/completions", "completions", "metaserver"])
@pytest.mark.parametrize("body", INVALID_JSON_BODIES)
@run_async
async def test_invalid_body_returns_400_before_dispatch(http_routing, api, body):
    await assert_rejected_before_dispatch(http_routing, api, content=body, headers={"content-type": "application/json"})


@pytest.mark.parametrize(
    "messages",
    [
        None,
        [None],
        [{"content": 1}],
        *(
            [{"content": [part]}]
            for part in (
                None,
                {"type": list[str]()},
                {"type": "text", "text": None},
                {"type": "image_url", "image_url": None},
                {"type": "image_url", "image_url": None, "uuid": "missing-on-p"},
                {"type": "image_pil", "image_pil": None, "uuid": "missing-on-p"},
                {"image_pil": None, "uuid": "missing-on-p"},
                {"image_embeds": None, "uuid": "missing-on-p"},
                {"audio_url": None, "uuid": "missing-on-p"},
                {"type": "video_url", "video_url": None, "uuid": "missing-on-p"},
                {"video_url": {"url": None}, "uuid": "missing-on-p"},
                {"input_audio": {"data": "", "format": "wav"}, "uuid": "missing-on-p"},
                {"audio_embeds": None, "uuid": "missing-on-p"},
                {"video_embeds": None, "uuid": "missing-on-p"},
                {"type": "video_embeds", "video_embeds": None, "audio_embeds": "AA==", "uuid": "v"},
                {"type": "image_url", "image_url": {"url": "https://example.org/current.jpg"}},
                {"image_url": "https://example.org/current.jpg", "uuid": "latest"},
                {"type": "video_url", "video_url": {"url": "http://example.org/live"}},
                {"audio_url": "https://example.org/audio"},
                {"image_pil": "invalid", "uuid": "invalid-pil"},
            )
        ),
    ],
)
@run_async
async def test_invalid_messages_rejected_before_dispatch(http_routing, messages):
    await assert_rejected_before_dispatch(http_routing, "chat/completions", json={"messages": messages, "stream": True})


@pytest.mark.parametrize(
    "part,status",
    [
        *((part, 502) for part in MEDIA_PARTS),
        ({"image_url": "https://example.org/image.jpg"}, 502),
        ({"type": "input_image", "image_url": "https://example.org/image.jpg"}, 502),
        ({"type": "image_url", "uuid": "cached", "image_url": None}, 502),
        ({"type": "image_embeds", "uuid": "cached", "image_embeds": None}, 502),
        ({"type": "image_embeds", "image_embeds": "AA=="}, 502),
        ({"type": "video_url", "video_url": None, "uuid": "cached"}, 502),
        ({"input_audio": {"data": "", "format": "wav"}, "uuid": "cached"}, 502),
        ({"type": "video_embeds", "video_embeds": "AA==", "audio_embeds": None, "uuid": "av"}, 502),
        ({"type": "text", "uuid": "id", "image_url": {"url": "https://example.org/image.jpg"}}, 502),
        ({"type": "image_url", "image_url": {"url": "https://example.org/image.jpg"}}, 500),
    ],
)
@run_async
async def test_media_pd_failure_after_encode_is_not_replayed(http_routing, stream, part, status):
    calls = []

    def handler(request):
        calls.append(request.url.host)
        if request.url.host == "pd":
            if status == 500:
                return httpx.Response(500, json={"error": "generation failed"})
            raise httpx.ReadError("lost PD response", request=request)
        return _completion(request)

    async with http_routing(handler, combined=True, encoder=True, attempts=3) as client:
        payload = user_request([part, "describe"], stream=stream)
        response = await client.post("/v1/chat/completions", json=payload)
        assert response.status_code == status
        if status == 500:
            assert response.headers["x-should-retry"] == "false"
        assert calls == ["encoder", "pd"]


@pytest.mark.parametrize("stage", ["encode", "decode"])
@run_async
async def test_unresponsive_upstream_times_out_without_replay(monkeypatch, stage):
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
            prefill_timeout_seconds=0.05,
        )
        monkeypatch.setattr(proxy, "global_args", args, raising=False)
        monkeypatch.setattr(proxy, "proxy_state", None)
        content = [{"type": "image_url", "image_url": {"url": _INLINE_IMAGE}}]
        async with proxy.lifespan(proxy.app), proxy_client(proxy.app) as client:
            response = await asyncio.wait_for(
                client.post("/v1/chat/completions", json=user_request(content)),
                timeout=5,
            )
            assert response.status_code == 504
            assert stage in response.json()["detail"]
            assert len(calls) == 1
            if stage == "decode":
                await asyncio.wait_for(assert_callback_expires(proxy.proxy_state), 2)
            assert_routing_released(proxy.proxy_state)


@pytest.mark.parametrize(
    ("api", "payload"),
    [
        ("chat/completions", user_request(n=2)),
        ("completions", {"prompt": "hello", "n": 2}),
        ("chat/completions", {"messages": [], "use_beam_search": True}),
        ("completions", {"prompt": "hello", "kv_transfer_params": {"do_virtual": True}}),
        ("completions", {"prompt": ["a", "b"]}),
        ("completions", {"prompt": ["101", "202"]}),
        ("completions", {"prompt": [[1], [2]]}),
        ("completions", {"prompt_embeds": ["a", "b"]}),
        ("completions", {"prompt": "a", "prompt_embeds": "b"}),
        ("completions", {"prompt": "", "prompt_embeds": "b"}),
    ],
)
@run_async
async def test_unsupported_handoffs_rejected_before_dispatch(http_routing, api, payload):
    await assert_rejected_before_dispatch(http_routing, api, json=payload)


@pytest.mark.parametrize(
    ("combined", "payload", "expected_prompt"),
    [
        (False, {"prompt": [1, 2]}, [1, 2]),
        (False, {"prompt": [[1, 2]]}, [[1, 2]]),
        (False, {"prompt": ["101", 202]}, [101, 202]),
        (False, {"prompt": "hi", "n": "1", "use_beam_search": "false"}, "hi"),
        (True, {"prompt": ["a", "b"], "n": 2}, ["a", "b"]),
    ],
)
@run_async
async def test_single_token_prompt_and_combined_batches_are_forwarded(http_routing, combined, payload, expected_prompt):
    choices = [{"index": i, "text": "x", "finish_reason": "stop"} for i in range(4 if combined else 1)]
    upstream = httpx.Response(200, json={"id": "cmpl-req", "choices": choices})
    response, forwarded = await _decode_once(http_routing, upstream, payload, combined=combined)
    assert response.status_code == 200
    assert forwarded["prompt"] == expected_prompt


@pytest.mark.parametrize("failure", [400, 503, "connection", "timeout"])
@run_async
async def test_asgi_preserves_backend_error_before_headers(http_routing, combined, stream, failure):
    def handler(request):
        if failure == "connection":
            raise httpx.ConnectError("unreachable", request=request)
        if failure == "timeout":
            raise httpx.ReadTimeout("no headers", request=request)
        return httpx.Response(failure, json={"error": "backend rejected request"})

    async with http_routing(handler, combined=combined, prefill_timeout=0.05) as client:
        response = await client.post("/v1/completions", json={"prompt": "hello", "stream": stream})
        expected = 502 if failure == "connection" else 504 if failure == "timeout" else failure
        assert response.status_code == expected
        assert response.headers["content-type"] == "application/json"
        assert "detail" in response.json()
        if failure in ("timeout", 503) and not combined:
            assert response.headers.get("x-should-retry") == "false"
            await asyncio.wait_for(assert_callback_expires(proxy.proxy_state), 2)
        elif failure == "connection":
            assert "x-should-retry" not in response.headers


@pytest.mark.parametrize("error", _ADMISSION_ERRORS)
@run_async
async def test_decode_rejection_releases_callback_immediately(http_routing, stream, error):
    from vllm import exceptions
    from vllm.entrypoints.serve.exception_handling.error_response import create_error_response

    rejection = create_error_response(getattr(exceptions, error)()).model_dump(mode="json")
    handler = Mock(return_value=httpx.Response(503, json=rejection))
    async with http_routing(handler, attempts=3, prefill_timeout=30) as client:
        response = await client.post("/v1/completions", json={"prompt": "hello", "stream": stream})
        assert response.status_code == 503
        assert "x-should-retry" not in response.headers
        handler.assert_called_once()
        assert not proxy.proxy_state.req_data_dict


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ReadError,
        httpx.ReadTimeout,
        httpx.WriteError,
        httpx.WriteTimeout,
        httpx.RemoteProtocolError,
        503,
        504,
        200,
        "partial",
    ],
)
@run_async
async def test_decode_transport_error_allows_one_delayed_callback(http_routing, stream, failure):
    calls, params = [], {}
    started, release = asyncio.Event(), asyncio.Event()

    async def handler(request):
        calls.append(request.url.host)
        if request.url.host == "decode":
            # D has allocated blocks, but its callback is still queued.
            params.update(_callback_params(request))
            if failure == "partial":
                return httpx.Response(200, content=b"data: {" if stream else b"{")
            if isinstance(failure, int):
                return httpx.Response(failure, content=b": ping\n\n" if stream and failure == 200 else b"")
            raise failure("decode connection interrupted", request=request)
        assert json.loads(request.content)["kv_transfer_params"] == params
        started.set()
        await release.wait()
        return _completion(request)

    async with http_routing(handler, attempts=3, prefill_timeout=30) as client:
        routing = proxy.proxy_state
        payload = user_request("hi", stream=stream)
        response = await asyncio.wait_for(client.post("/v1/chat/completions", json=payload), 2)
        if failure == 200 and stream:
            assert response.status_code == 200 and b'"error"' in response.content and b"[DONE]" not in response.content
        else:
            expected = 504 if failure in (504, httpx.ReadTimeout, httpx.WriteTimeout) else 502
            assert response.status_code == (503 if failure == 503 else expected)
            assert response.headers.get("x-should-retry") == "false"
        assert calls == ["decode"] and routing.decoders[0].active_tokens == 0
        expiry = routing.req_data_dict[params["request_id"]].callback_expiry
        invalid = await client.post("/v1/metaserver", json={**params, "remote_block_ids": []})
        assert invalid.status_code == 400 and not expiry.cancelled()
        first = asyncio.create_task(client.post("/v1/metaserver", json=params))
        await asyncio.wait_for(started.wait(), 2)
        assert expiry.cancelled()
        conflict = await client.post("/v1/metaserver", json={**params, "remote_block_ids": [[22]]})
        assert conflict.status_code == 409
        duplicate = asyncio.create_task(client.post("/v1/metaserver", json=params))
        await asyncio.sleep(0)
        release.set()
        assert [r.status_code for r in await asyncio.gather(first, duplicate)] == [200, 200]
        assert (await client.post("/v1/metaserver", json=params)).status_code == 404
        assert calls == ["decode", "prefill"]


@pytest.mark.parametrize(
    "stream,tail",
    [
        (False, b'"cmpl-'),
        (True, None),
        (True, b"data: {\n\n"),
        (True, b'data: {"error":{}}\n\n'),
        (True, b"data: [DONE]\n\n"),
    ],
)
@run_async
async def test_disconnect_while_decode_read_fails_keeps_queued_callback(http_routing, stream, tail):
    disconnect, disconnected = asyncio.Event(), asyncio.Event()
    params, calls = {}, []

    class Interrupted(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": keep-alive\n\n" if stream else b'{"id":'
            disconnect.set()
            await disconnected.wait()
            if tail is None:
                raise httpx.ReadError("decode connection interrupted")
            yield tail

    async def handler(request):
        calls.append(request.url.host)
        if request.url.host == "decode":
            params.update(_callback_params(request))
            return httpx.Response(200, stream=Interrupted())
        return _completion(request)

    async with http_routing(handler, attempts=3):
        await run_asgi(proxy.app, {"prompt": "hi", "stream": stream}, disconnect=disconnect, disconnected=disconnected)
        await proxy.metaserver(make_request(params))
        assert calls == ["decode", "prefill"]


@run_async
async def test_shutdown_cancels_pending_callback_expiry(monkeypatch):
    args = SimpleNamespace(
        prefiller_instances=[], decoder_instances=[], encoder_instances=[], pd_instances=[], upstream_timeout_seconds=1
    )
    monkeypatch.setattr(proxy, "global_args", args, raising=False)
    monkeypatch.setattr(proxy, "proxy_state", None)
    async with proxy.lifespan(proxy.app):
        routing = proxy.proxy_state
        pending = proxy.PendingPrefill({"prompt": "hi"}, 2, "/completions", decode_interrupted=True)
        routing.req_data_dict["cmpl-hi-0"] = pending
        routing.finish_decode("cmpl-hi-0")
        assert not pending.callback_expiry.cancelled()
    assert pending.callback_expiry.cancelled()
    assert_routing_released(routing)


@pytest.mark.parametrize("stage", ["encoder", "prefill"])
@pytest.mark.parametrize(
    ("status", "read_error", "expected"),
    [
        (400, httpx.RemoteProtocolError, 400),
        (503, httpx.ReadTimeout, 503),
        (200, httpx.ConnectError, 502),
        (200, httpx.RemoteProtocolError, 502),
        (200, httpx.ReadTimeout, 504),
    ],
)
@run_async
async def test_interrupted_handoff_body_preserves_backend_error(
    http_routing, stream, stage, status, read_error, expected
):
    calls = []
    callbacks = []
    upstream = httpx.Response(status, stream=InterruptedStream(read_error("interrupted response body"), b"{"))

    async def handler(request):
        calls.append(request.url.host)
        if request.url.host == stage:
            return upstream
        if request.url.host == "encoder":
            return _completion(request)
        callbacks.append(_callback(client, request))
        await asyncio.Event().wait()

    async with http_routing(handler, encoder=True, attempts=3) as client:
        image = {"type": "image_url", "image_url": {"url": _INLINE_IMAGE}}
        payload = user_request([image], stream=stream)
        response = await asyncio.wait_for(client.post("/v1/chat/completions", json=payload), 2)
        assert response.status_code == expected
        if status == 200:
            assert response.headers.get("x-should-retry") == "false"
        assert upstream.is_closed
        if stage == "encoder":
            assert calls == ["encoder"]
        else:
            assert calls == ["encoder", "decode", "prefill"]
            assert (await callbacks[0]).status_code == expected


async def _decode_once(http_routing, upstream, payload, *, combined=True, attempts=1):
    handler = Mock(return_value=upstream)
    async with http_routing(handler, combined=combined, attempts=attempts, prefill_timeout=0.05) as client:
        with patch.object(proxy, "uuid", SimpleNamespace(uuid4=lambda: "req")):
            response = await client.post("/v1/completions", json=payload)
        if not combined and upstream.status_code == 200 and not upstream.content:
            await asyncio.wait_for(assert_callback_expires(proxy.proxy_state), 2)
        handler.assert_called_once()
        return response, json.loads(handler.call_args.args[0].content)


@run_async
async def test_concurrent_requests_reject_swapped_decode_replies(http_routing, combined, stream):
    requests = []
    ready = asyncio.Event()

    async def handler(request):
        if request.url.host == "encoder":
            return httpx.Response(204)
        requests.append(request)
        if len(requests) == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), 2)
        return _completion(requests[1 - requests.index(request)])

    async with http_routing(handler, combined=combined, encoder=True, prefill_timeout=0.05) as client:
        payload = user_request([{"image_url": _INLINE_IMAGE}], stream=stream)
        replies = await asyncio.gather(*(client.post("/v1/chat/completions", json=payload) for _ in range(2)))
        assert len({req.headers["x-request-id"] for req in requests}) == 2
        assert all(reply.status_code == 502 and b"chatcmpl-" not in reply.content for reply in replies)
        if not combined:
            await asyncio.wait_for(assert_callback_expires(proxy.proxy_state, count=2), 2)


@pytest.mark.parametrize("stage,include_usage", [("encoder", False), ("prefill", False), ("prefill", True)])
@pytest.mark.parametrize("fault", BAD_HANDOFF_REPLIES)
@run_async
async def test_invalid_handoff_cannot_commit_decode(http_routing, stage, include_usage, fault):
    started = asyncio.Event()
    calls, callbacks = [], []

    async def handler(request):
        calls.append(request.url.host)
        if request.url.host == stage:
            started.set()
            await asyncio.sleep(0.01)  # D can finish before P returns its invalid reply.
            return _completion(request, **fault)
        if request.url.host == "decode":
            callbacks.append(_callback(client, request))
            await started.wait()
            if include_usage:
                # Stop arrives before usage and P fails between those two events.
                stop = _completion(request).content.removesuffix(b"data: [DONE]\n\n")
                return httpx.Response(200, stream=WaitingStream(stop))
        return _completion(request)

    async with http_routing(handler, encoder=True) as client:
        payload = user_request(
            [{"image_url": _INLINE_IMAGE}], stream=True, stream_options={"include_usage": include_usage}
        )
        response = await asyncio.wait_for(client.post("/v1/chat/completions", json=payload), 2)
        assert response.status_code == 502
        if stage == "encoder":
            assert calls == ["encoder"]
        else:
            assert calls == ["encoder", "decode", "prefill"]
            assert (await callbacks[0]).status_code == 502


@run_async
async def test_asgi_empty_decode_response_is_not_success_or_replayed(http_routing, combined, stream):
    payload = {"prompt": "hello", "stream": stream}
    response, _ = await _decode_once(http_routing, httpx.Response(200), payload, combined=combined, attempts=3)
    assert_empty_decode_error(response)


@pytest.mark.parametrize("ending", [b"", b"\r\r", b"\n\n"])
@run_async
async def test_cached_decode_terminal_event_releases_callback(http_routing, ending):
    event = b'data: {"id":"cmpl-req","choices":[{"index":0,"text":"ok","finish_reason":"stop"}]}'
    upstream = httpx.Response(200, content=b": ping\r\r" + event + ending)
    response, _ = await _decode_once(http_routing, upstream, {"prompt": "hello", "stream": True}, combined=False)
    assert response.status_code == 200
    assert response.content == b": ping\r\r" + event + (ending or b"\n\n")


@pytest.mark.parametrize(("raw_stream", "stream"), [(False, False), (True, True), ("false", False), ("true", True)])
@run_async
async def test_asgi_success_preserves_body_and_releases_routing(http_routing, raw_stream, stream):
    body = b'{"id":"cmpl-req","choices":[{"index":0,"text":"","finish_reason":"stop"}]}'
    content = b"data: " + body + b"\n\ndata: [DONE]\n\n" if stream else body
    payload = {"prompt": "hello", "stream": raw_stream}
    expected = {"prompt": "hello", "stream": stream}
    if raw_stream == "true":
        # A final choice is sufficient at EOF when usage was not requested.
        content = b"data: " + body + b"\n\n"
        payload.update(n="1", stream_options={"include_usage": "false", "custom": "1"})
        expected.update(n=1, stream_options={"include_usage": False, "custom": "1"})
    response, forwarded = await _decode_once(http_routing, httpx.Response(200, content=content), payload)
    assert response.status_code == 200
    assert response.content == content
    assert response.headers["content-type"].startswith("text/event-stream" if stream else "application/json")
    assert forwarded == expected


@pytest.mark.parametrize("failure", [400, 500, 503, "timeout"])
@run_async
async def test_asgi_prefill_failure_interrupts_waiting_decode(http_routing, stream, failure):
    callbacks = []
    prefill_requests = []
    decode_cancelled = asyncio.Event()
    prefill_cancelled = asyncio.Event()

    async def handler(request):
        if request.url.host == "prefill":
            prefill_requests.append(request)
            if failure == "timeout":
                try:
                    await asyncio.Event().wait()
                finally:
                    prefill_cancelled.set()
            return httpx.Response(failure, json={"error": "prefill rejected request"})
        assert json.loads(request.content)["kv_transfer_params"]["allow_recompute"] is False
        callbacks.append(_callback(client, request))
        try:
            await asyncio.Event().wait()
        finally:
            decode_cancelled.set()

    async with http_routing(handler, prefill_timeout=0.05, attempts=3) as client:
        response = await asyncio.wait_for(client.post("/v1/completions", json={"prompt": "hello", "stream": stream}), 2)
        expected = 504 if failure == "timeout" else failure
        assert response.status_code == expected
        if expected >= 500:
            # D allocated KV before calling P. An SDK retry would allocate it again.
            assert response.headers.get("x-should-retry") == "false"
        assert "prefill" in response.json()["detail"]
        assert (await callbacks[0]).status_code == expected
        assert len(prefill_requests) == len(callbacks) == 1
        assert json.loads(prefill_requests[0].content)["min_tokens"] == 1
        assert decode_cancelled.is_set()
        if failure == "timeout":
            assert prefill_cancelled.is_set()


@pytest.mark.parametrize("options", [{"n": 2, "temperature": 1.0}, {"use_beam_search": True, "n": 2}])
@run_async
async def test_combined_pd_samples_only_at_the_final_stage(http_routing, options):
    calls = {}
    image = {"type": "image_url", "image_url": {"url": "https://example.org/image.jpg"}}
    payload = user_request([image], min_tokens=5, **options)

    def handler(request):
        calls[request.url.host] = json.loads(request.content)
        return _completion(request)

    async with http_routing(handler, combined=True, encoder=True) as client:
        response = await client.post("/v1/chat/completions", json=payload)
        assert response.status_code == 200
        assert calls["encoder"]["n"] == 1
        assert calls["encoder"]["min_tokens"] == 0
        assert not calls["encoder"].get("use_beam_search")
        assert calls["pd"] == payload


@run_async
async def test_asgi_disconnect_wins_race_with_encoder_result(http_routing, combined, stream):
    started, disconnected = asyncio.Event(), asyncio.Event()
    calls: list[str] = []

    async def handler(request):
        calls.append(request.url.host)
        started.set()
        await disconnected.wait()
        return _completion(request)

    async with http_routing(handler, combined=combined, encoder=True):
        sent = await run_asgi(
            proxy.app,
            user_request([{"image_url": _INLINE_IMAGE}], stream=stream),
            scope=asgi_scope("/v1/chat/completions"),
            disconnect=started,
            disconnected=disconnected,
        )
        assert calls == ["encoder"]
        assert [m["status"] for m in sent if m["type"] == "http.response.start"] == [499]


async def _unexpected_send(message):
    pytest.fail("Client already disconnected")


@pytest.mark.parametrize("phase", ["before_iteration", "before_post", "backoff", "connect_failure"])
@run_async
async def test_disconnect_prevents_new_decode_attempts(http_routing, combined, stream, phase):
    connecting, disconnected = asyncio.Event(), asyncio.Event()
    calls = []

    async def handler(request):
        calls.append(request.url.host)
        connecting.set()
        if phase == "connect_failure":
            # The pending connect can fail after the disconnect listener has returned.
            await disconnected.wait()
        raise httpx.ConnectError("connection refused", request=request)

    async def receive():
        if phase == "before_iteration":
            return {"type": "http.disconnect"}
        if phase == "before_post":
            # Queue the first independent read, then disconnect before it runs.
            await asyncio.sleep(0)
        else:
            await connecting.wait()
        disconnected.set()
        return {"type": "http.disconnect"}

    async with http_routing(handler, combined=combined, attempts=3):
        proxy.global_args.retry_delay = 0.05 if phase == "backoff" else 0
        response = await proxy._handle_completions("/completions", make_request({"prompt": "hi", "stream": stream}))
        await asyncio.wait_for(response(asgi_scope(), receive, _unexpected_send), 2)
        assert calls == ([] if phase.startswith("before_") else ["pd" if combined else "decode"])


@pytest.mark.parametrize("phase", ["before_headers", "body"])
@run_async
async def test_asgi_disconnect_closes_upstream_and_releases_routing(http_routing, combined, phase):
    disconnect = asyncio.Event()
    upstream = WaitingStream(b": keep-alive\n\n")

    async def handler(request):
        if phase == "before_headers":
            disconnect.set()
            try:
                await asyncio.Event().wait()
            finally:
                upstream.closed.set()
        return httpx.Response(200, stream=upstream)

    async def send(message):
        if message["type"] == "http.response.body":
            disconnect.set()
            # Disconnect while the response iterator is suspended at yield.
            await asyncio.Event().wait()

    async with http_routing(handler, combined=combined, prefill_timeout=0.05):
        sent = await run_asgi(proxy.app, {"prompt": "hello", "stream": True}, disconnect=disconnect, send=send)
        assert upstream.closed.is_set()
        assert bool(sent) == (phase == "body")


@pytest.mark.parametrize("disconnect_after", [1, 2, 3])
@run_async
async def test_disconnect_stops_at_first_decode_data_without_callback(http_routing, disconnect_after):
    reads = []
    disconnect, disconnected = asyncio.Event(), asyncio.Event()
    pieces = [
        b": keep-alive\r\n",
        b"\r\nda",
        b'ta: {"id":"cmpl-req","choices":[{"index":0,"text":"hi"}]}\n\n',
        b"extra",
    ]

    class CachedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for piece in pieces:
                reads.append(piece)
                if len(reads) == disconnect_after:
                    disconnect.set()
                    await disconnected.wait()
                yield piece

    async def handler(request):
        assert request.url.host != "prefill"
        return httpx.Response(200, stream=CachedStream())

    async with http_routing(handler):
        payload = {"prompt": "hi", "stream": True, "prompt_logprobs": 0}
        with patch.object(proxy, "uuid", SimpleNamespace(uuid4=lambda: "req")):
            await run_asgi(proxy.app, payload, disconnect=disconnect, disconnected=disconnected)
        assert reads == pieces[:3]


@pytest.mark.parametrize(("disconnect_after", "complete_comments"), [(0, 0), (1, 1), (2, 1), (3, 2)])
@run_async
async def test_disconnect_during_keep_alives_keeps_callback_routable(http_routing, disconnect_after, complete_comments):
    disconnect, disconnected, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    comments = [b": keep-alive\n\n", b": kee", b"p-alive\n\n: keep", b"-alive\n\n"]
    sent, callbacks, prefill = [], [], []

    class KeepAliveStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for index, chunk in enumerate(comments):
                if index == disconnect_after:
                    disconnect.set()
                    await disconnected.wait()
                yield chunk
            # D's callback slot becomes available after several idle comments.
            callbacks.append(asyncio.create_task(client.post("/v1/metaserver", json=allocation)))
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    async def handler(request):
        if request.url.host == "prefill":
            prefill.append(request)
            return _completion(request)
        allocation.update(_callback_params(request))
        return httpx.Response(200, stream=KeepAliveStream())

    async def send(message):
        if message["type"] == "http.response.body":
            sent.append(message["body"])
            if len(sent) == disconnect_after:
                disconnect.set()
                await asyncio.Event().wait()

    allocation = {}
    async with http_routing(handler) as client:
        response = await proxy._handle_completions("/completions", make_request({"prompt": "hi", "stream": True}))
        await run_asgi(response, disconnect=disconnect, disconnected=disconnected, send=send)
        assert b"".join(sent) == b": keep-alive\n\n" * complete_comments
        assert len(callbacks) == len(prefill) == 1
        assert (await callbacks[0]).status_code == 200
        assert closed.is_set()


def _assert_sse_error(sent, first, code, stage):
    start, data, last = sent
    assert start["type"] == "http.response.start" and start["status"] == 200
    assert data["type"] == last["type"] == "http.response.body"
    assert data["body"] == first and data["more_body"]
    assert last["body"].startswith(b"data: ") and last["more_body"] is False
    error = json.loads(last["body"].removeprefix(b"data: "))["error"]
    assert error["code"] == code and stage in error["message"]


@run_async
async def test_asgi_prefill_failure_after_first_chunk_sends_one_error(http_routing):
    callbacks = []
    release_prefill = asyncio.Event()
    upstream = WaitingStream(b": keep-alive\n\n")

    async def handler(request):
        if request.url.host == "prefill":
            await release_prefill.wait()
            return httpx.Response(503)
        callbacks.append(_callback(client, request))
        return httpx.Response(200, stream=upstream)

    async def send(message):
        if message["type"] == "http.response.body":
            release_prefill.set()

    async with http_routing(handler) as client:
        sent = await run_asgi(proxy.app, {"prompt": "hello", "stream": True}, send=send)
        _assert_sse_error(sent, upstream.first, 503, "prefill")
        assert len(callbacks) == 1
        assert (await callbacks[0]).status_code == 503
        assert upstream.closed.is_set()


@run_async
async def test_asgi_interrupted_decode_only_sends_error_event_for_sse(http_routing, stream, combined):
    first = b": keep-alive\r\n\r\n" if stream else b'{"choices":['

    chunks = [first + b'data: {"choices":', '[{"text":"乙'.encode()[:-1]] if stream else [first]
    upstream = InterruptedStream(httpx.ReadTimeout("decode stalled"), *chunks)
    handler = Mock(return_value=httpx.Response(200, stream=upstream))
    async with http_routing(handler, combined=combined, attempts=3, prefill_timeout=0.05):
        sent = await run_asgi(proxy.app, {"prompt": "hello", "stream": stream})
        if stream:
            _assert_sse_error(sent, first, 504, "decode")
        else:
            assert sent[0]["status"] == 504
            assert "decode" in json.loads(sent[1]["body"])["detail"]
            assert len(sent) == 2
        assert handler.call_count == 1
        if not combined:
            await asyncio.wait_for(assert_callback_expires(proxy.proxy_state), 2)


@pytest.mark.parametrize("partial", [b"", b": keep-ali", b'data: {"choices":['])
@run_async
async def test_asgi_partial_first_event_preserves_http_timeout(http_routing, partial):
    upstream = InterruptedStream(httpx.ReadTimeout("decode stalled"), partial)
    response, _ = await _decode_once(
        http_routing, httpx.Response(200, stream=upstream), {"prompt": "hello", "stream": True}, attempts=3
    )
    assert response.status_code == 504
    assert response.headers.get("x-should-retry") == "false"
    assert "decode" in response.json()["detail"]


@pytest.mark.parametrize("disconnect_before_callback", [False, True])
@run_async
async def test_asgi_disconnect_drains_prefill_before_releasing_decode(http_routing, disconnect_before_callback):
    disconnect, client_closed = asyncio.Event(), asyncio.Event()
    decode_closed = asyncio.Event()
    callbacks = []

    async def handler(request):
        if request.url.host == "prefill" or disconnect_before_callback:
            disconnect.set()
            await client_closed.wait()
            await asyncio.sleep(0.02)
        if request.url.host == "prefill":
            return _completion(request)
        callbacks.append(_callback(client, request))
        try:
            await asyncio.Event().wait()
        finally:
            decode_closed.set()

    async with http_routing(handler) as client:
        await run_asgi(
            proxy.app,
            {"prompt": "hello", "stream": True},
            disconnect=disconnect,
            disconnected=client_closed,
            send=_unexpected_send,
        )
        assert len(callbacks) == 1
        assert (await callbacks[0]).status_code == 200
        assert decode_closed.is_set()


@pytest.mark.parametrize(
    "first", [b"", b'data: {"id":"cmpl-req","choices":[{"index":0,"text":"","finish_reason":"stop"}]}\r\n\r\n']
)
@pytest.mark.parametrize(
    "tail",
    [
        b'data: {"choices":[',
        b'data: {"id":"cmpl-req","choices":[],"usage":{"total_tokens":1}}',
        b"data: [DONE]",
        b" \n",
    ],
)
@run_async
async def test_clean_eof_only_forwards_complete_sse_events(http_routing, first, tail):
    upstream = httpx.Response(200, content=first + tail)
    response, _ = await _decode_once(http_routing, upstream, {"prompt": "hello", "stream": True})
    assert response.status_code == (200 if first else 502)
    if tail.endswith(b"["):
        assert b"Incomplete decode event" in response.content
        if first:
            assert response.content.startswith(first)
            error = json.loads(response.content[len(first) :].removeprefix(b"data: "))["error"]
            assert error["code"] == 502
    elif first:
        assert response.content == first + (tail + b"\n\n" if tail.strip() else b"")


@pytest.mark.parametrize("detached", [False, True])
@run_async
async def test_shutdown_allows_late_metaserver_callback(monkeypatch, state, detached):
    routing = state()
    server = proxy.LayerwiseServer(proxy.uvicorn.Config(proxy.app, timeout_graceful_shutdown=3))
    listener = Mock(wait_closed=AsyncMock())
    server.servers = [listener]
    server.lifespan = SimpleNamespace(shutdown=AsyncMock())
    dispatch = AsyncMock()
    monkeypatch.setattr(proxy, "_post_one_token_request", dispatch)
    request_id = "cmpl-active-0"
    pending = proxy.PendingPrefill({"prompt": "hi"}, 2, "/completions")
    if detached:
        # The response failed after D accepted the request, before its callback.
        pending.decode_interrupted = True
        routing.req_data_dict[request_id] = pending
        routing.finish_decode(request_id)
    else:
        # A live request still in E has not registered its D route yet.
        active = asyncio.create_task(pending.handoff_complete.wait())
        server.server_state.tasks.add(active)
        active.add_done_callback(server.server_state.tasks.discard)

    shutdown = asyncio.create_task(server.shutdown())
    await asyncio.sleep(0)
    listener.close.assert_not_called()
    with pytest.raises(HTTPException) as unhealthy:
        await proxy.healthcheck()
    assert unhealthy.value.status_code == 503
    with pytest.raises(HTTPException) as rejected:
        await proxy._handle_completions("/completions", make_request({"prompt": "new"}))
    assert rejected.value.status_code == 503

    if not detached:
        routing.req_data_dict[request_id] = pending
    await proxy.metaserver(make_request(_allocation(request_id)))
    if not detached:
        routing.finish_decode(request_id)
    await asyncio.wait_for(shutdown, 2)
    dispatch.assert_awaited_once()
    listener.close.assert_called_once()
    server.lifespan.shutdown.assert_awaited_once()
    assert 0 < server.config.timeout_graceful_shutdown < 3
    assert_routing_released(routing)


@run_async
async def test_shutdown_bounds_unfinished_handoffs(state):
    routing = state()
    routing.req_data_dict["lost"] = proxy.PendingPrefill({}, 1, "/completions")
    server = proxy.LayerwiseServer(proxy.uvicorn.Config(proxy.app, timeout_graceful_shutdown=0.01))
    server.servers = []
    server.lifespan = SimpleNamespace(shutdown=AsyncMock())
    await asyncio.wait_for(server.shutdown(), 1)
    assert server.config.timeout_graceful_shutdown == 0
    server.lifespan.shutdown.assert_awaited_once()


@pytest.mark.parametrize("ending", [b"", b"\n\n"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"n": 2},
        {"stream_options": {"include_usage": True}},
        {"stream_options": {"include_usage": "true"}},
        {"prompt": ["a", "b"]},
        {"prompt": [[1], [2]]},
        {"prompt": None, "prompt_embeds": ["a", "b"]},
        {"prompt_embeds": "a"},
    ],
)
@run_async
async def test_clean_eof_detects_missing_results(http_routing, options, ending):
    first = b'data: {"id":"cmpl-req","choices":[{"index":0,"text":"The","finish_reason":null}]}\n\n'
    last = {"index": 0, "text": " last", "finish_reason": "stop" if options else None}
    body = first + b"data: " + json.dumps({"id": "cmpl-req", "choices": [last]}).encode() + ending
    payload = {"prompt": "x", "stream": True, **options}
    response, _ = await _decode_once(http_routing, httpx.Response(200, content=body), payload)
    assert response.status_code == 200 and response.content.startswith(first)
    event = response.content.rstrip().split(b"\n\n")[-1]
    error = json.loads(event.removeprefix(b"data: "))["error"]
    assert error["code"] == 502 and error["message"] == "Incomplete decode response"


@pytest.mark.parametrize("prompt", [[1, 2], [[1, 2]], ["a"]])
def test_single_prompt_can_finish_without_done(prompt):
    events = proxy.epd_protocol.SSEBuffer({"prompt": prompt}, "cmpl-req")
    event = b'data: {"id":"cmpl-req","choices":[{"index":0,"text":"","finish_reason":"length"}]}\n\n'
    assert list(events.feed(event)) == [event]
    assert events.finish() is None


@pytest.mark.parametrize(
    "indices,usage,valid",
    [
        ([3, 1, 0, 2], 1, True),
        ([3, 1, 0, 2], 0, False),
        ([3, 1, 0, 2], 2, False),
        ([3, 1, 0, 0], 1, False),
        ([3, 1, 0, 4], 1, False),
        ([3, 1, 0], 1, False),
    ],
)
@run_async
async def test_batched_stream_needs_each_finish_and_final_usage(http_routing, indices, usage, valid):
    payload = {
        "prompt": ["a", "b"],
        "n": 2,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }

    def event(choices):
        data = {"id": "cmpl-req", "choices": choices, "usage": {"total_tokens": 1}}
        return b"data: " + json.dumps(data).encode() + b"\n\n"

    choices = [{"index": i, "text": "", "finish_reason": "length"} for i in indices]
    body = event(choices[:2]) + event(choices[2:]) + event([]) * usage + b"data: [DONE]\n\n"
    response, _ = await _decode_once(http_routing, httpx.Response(200, content=body), payload)
    if valid:
        assert response.status_code == 200 and response.content == body
    else:
        assert response.status_code == 502 and b"[DONE]" not in response.content
