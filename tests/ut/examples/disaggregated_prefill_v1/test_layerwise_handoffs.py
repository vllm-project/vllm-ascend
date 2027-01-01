# SPDX-License-Identifier: Apache-2.0
"""Regression tests for layerwise dispatch, retries and allocation ownership."""

import asyncio
import json
from contextlib import asynccontextmanager, nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from examples.disaggregated_prefill_v1 import load_balance_proxy_layerwise_server_example as proxy
from tests.ut.examples.layerwise_utils import (
    InterruptedStream,
    WaitingStream,
    asgi_receive,
    asgi_scope,
    backend_client,
    proxy_client,
    run_async,
)


def _request(body: dict):
    return SimpleNamespace(json=AsyncMock(return_value=body), body=AsyncMock(return_value=json.dumps(body).encode()))


def _allocation(request_id, serial=0):
    return {
        "request_id": request_id,
        "layerwise_transfer_id": f"{serial:032x}",
        "do_remote_prefill": False,
        "do_remote_decode": True,
        "remote_host": "localhost",
        "remote_port": 12000,
        "remote_engine_id": "D",
        "remote_block_ids": [[1, 2]],
        "remote_block_size": [128],
        "remote_tp_size": 1,
        "remote_dcp_size": 1,
        "remote_pcp_size": 1,
        "remote_cached_tokens": 0,
    }


DONE = b"data: [DONE]\n\n"


def _reply(request_id, choices, *, stream=True, chat=False, **extra):
    prefix = "chatcmpl" if chat else "cmpl"
    raw = json.dumps({"id": f"{prefix}-{request_id}", "choices": choices, **extra}).encode()
    return b"data: " + raw + b"\n\n" if stream else raw


def _prefill_response(request):
    choice = {"index": 0, "text": "", "finish_reason": "length"}
    return httpx.Response(200, content=_reply(request.headers["x-request-id"], [choice], stream=False))


def _frame(content: str, stop_reason: str | None = None, *, terminal=False, request_id="test") -> bytes:
    choice = {"index": 0, "text": content, "finish_reason": None, "stop_reason": stop_reason}
    if terminal:
        choice["finish_reason"] = "stop" if stop_reason else "length"
        return _reply(request_id, [choice], system_fingerprint="fp")
    return _reply(request_id, [choice])


@pytest.fixture
def routing(monkeypatch):
    @asynccontextmanager
    async def configure(*, prefill=True, decode=True, delay=0, handler=None, stream=None):
        if stream is not None:
            monkeypatch.setattr(proxy, "stream_service_response_with_retry", stream)
        with monkeypatch.context() as patch:
            if handler is not None:
                patch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler)))
            state = proxy.ProxyState([("prefill", 1)] if prefill else [], [("decode", 2)] if decode else [])
        monkeypatch.setattr(proxy, "proxy_state", state)
        args = SimpleNamespace(max_retries=3, retry_delay=delay, host="proxy", port=3)
        monkeypatch.setattr(proxy, "global_args", args, raising=False)
        try:
            yield state
            assert not state.req_data_dict and not state.req_to_prefiller and not state._batch_expiry
            assert not state.metaserver_dispatch_tasks and not state.metaserver_ready_events
            assert all(load == [0, 0] for load in state.scheduler.worker_loads[state.worker_token].values())
        finally:
            for backend in state.prefillers + state.decoders:
                await backend.client.aclose()

    return configure


async def _post(data):
    endpoint = "/v1/chat/completions" if "messages" in data else "/v1/completions"
    async with proxy_client(proxy.app) as client:
        return await client.post(endpoint, json=data)


@pytest.fixture
def dispatch():
    async def send(handler, stage, data, request_id="parent"):
        async with backend_client(handler) as client:
            if stage == "prefill":
                await proxy.send_request_to_service(client, 0, "/completions", data, request_id, base_delay=0)
            else:
                chunks = proxy.stream_service_response_with_retry(
                    client, "/completions", data, request_id, base_delay=0
                )
                async for chunk in chunks:
                    yield chunk

    return send


@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n"])
@run_async
async def test_decoder_reset_after_done_cannot_append_an_error(ending):
    closed = asyncio.Event()

    async def decode():
        try:
            yield _frame("[DONE]") + b"data: [DO"
            yield b"NE]" + ending
            raise httpx.ReadError("HTTP terminator lost")
        finally:
            closed.set()

    frames = [frame.raw async for frame in proxy.iter_response_frames(decode())]
    assert frames == [_frame("[DONE]"), b"data: [DONE]" + ending]
    assert closed.is_set()


@pytest.mark.parametrize("stage", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("failure", "retry"),
    [
        (httpx.ConnectError, True),
        (httpx.ConnectTimeout, True),
        (httpx.PoolTimeout, True),
        (httpx.WriteError, False),
        (httpx.ReadTimeout, False),
        (httpx.RemoteProtocolError, False),
        (httpx.HTTPStatusError, False),
        (RuntimeError, False),
    ],
)
@run_async
async def test_only_retry_before_dispatch(dispatch, stage, failure, retry):
    calls = []

    def handle(request):
        calls.append(request.headers["x-request-id"])
        if len(calls) == 1:
            if failure is httpx.HTTPStatusError:
                return httpx.Response(503)
            raise failure("transport failed")
        if stage == "prefill":
            assert json.loads(request.content) == {"stream": False, "max_tokens": 1, "min_tokens": 1}
            return _prefill_response(request)
        return httpx.Response(200, content=b"ok")

    with nullcontext() if retry else pytest.raises(failure):
        assert [chunk async for chunk in dispatch(handle, stage, {})] == ([b"ok"] if stage == "decode" else [])
    assert calls == ["parent"] * (2 if retry else 1)


@pytest.mark.parametrize("stage", ["prefill", "decode"])
@pytest.mark.parametrize("failure", [httpx.ReadError, httpx.ConnectError])
@run_async
async def test_broken_response_does_not_repeat_first_chunk(dispatch, stage, failure):
    stream = InterruptedStream(failure("disconnected"), b"first")
    handle = Mock(return_value=httpx.Response(200, stream=stream))
    chunks = dispatch(handle, stage, {})
    if stage == "prefill":
        with pytest.raises(failure):
            await anext(chunks)
    else:
        assert await anext(chunks) == b"first"
        with pytest.raises(proxy.HTTPException) as exc:
            await anext(chunks)
        assert exc.value.status_code == 502 and isinstance(exc.value.__cause__, failure)
    handle.assert_called_once()


@pytest.mark.parametrize(
    "failure, code", [(httpx.ReadError, 502), (httpx.ReadTimeout, 504), (httpx.HTTPStatusError, 503)]
)
@run_async
async def test_decode_stream_reports_failure_after_first_frame(routing, failure, code):
    calls = []

    async def decode(*args, request_id, **kwargs):
        calls.append(request_id)
        if len(calls) == 1:
            yield _frame("partial", request_id=request_id)
            if failure is httpx.HTTPStatusError:
                yield _frame("", "recomputed", terminal=True, request_id=request_id)
                return
        if failure is httpx.HTTPStatusError:
            httpx.Response(
                503, request=httpx.Request("POST", "http://decode"), extensions={"reason_phrase": b"private diagnostic"}
            ).raise_for_status()
        raise failure("transport failed")

    async with routing(prefill=False, stream=decode) as state:
        response = await _post({"prompt": "hello", "stream": True})
        if code == 503:
            # Only the recompute attempt might still receive a callback.
            assert set(state._batch_expiry) == {calls[-1]}
            state._forget_batch(calls[-1])
    assert response.status_code == 200
    first, error, end = response.content.split(b"\n\n")
    assert first + b"\n\n" == _frame("partial", request_id=calls[0]) and end == b""
    assert json.loads(error.removeprefix(b"data: "))["error"]["code"] == code
    assert b"private diagnostic" not in error
    assert len(calls) == (2 if code == 503 else 1)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("during_backoff, delay", [(False, 0), (True, 0), (True, 5)])
@run_async
async def test_disconnect_skips_undispatched_decode(routing, during_backoff, delay, stream):
    calls = []
    failed = asyncio.Event()

    if not during_backoff:
        failed.set()
    receive = asgi_receive({"prompt": "hello", "stream": stream}, failed)

    def decode(request):
        calls.append(request)
        failed.set()
        raise httpx.ConnectError("unavailable")

    async with routing(prefill=False, delay=delay, handler=decode):
        await asyncio.wait_for(proxy.app(asgi_scope(), receive, AsyncMock()), 2)
        assert len(calls) == int(during_backoff)


@run_async
async def test_nonstream_disconnect_releases_routed_decoder(routing, prefill_dispatch):
    disconnect = asyncio.Event()
    closed = asyncio.Event()

    async def decode(*args, request_id, **kwargs):
        await proxy.metaserver(_request(_allocation(f"cmpl-{request_id}-0")))
        disconnect.set()
        try:
            await asyncio.Event().wait()
            yield b"unexpected"
        finally:
            closed.set()

    async with routing(stream=decode):
        receive = asgi_receive({"prompt": "hello"}, disconnect)
        await asyncio.wait_for(proxy.app(asgi_scope(), receive, AsyncMock()), 2)
        assert closed.is_set()
        prefill_dispatch.assert_awaited_once()


def _invalid_replies():
    wrong = {"index": 0, "text": "wrong", "finish_reason": "stop"}
    duplicate = [{"index": 0, "text": "wrong"}, {"index": 0, "text": "ok", "finish_reason": "stop"}]
    recompute = {**wrong, "stop_reason": "recomputed"}
    error = {"message": "generation failed", "type": "InternalServerError", "param": None, "code": 500}
    failed = b"data: " + json.dumps({"error": error}).encode() + b"\n\n" + DONE
    return [
        pytest.param("json", _reply("other", [wrong], stream=False), None, id="wrong_json"),
        pytest.param("json", _reply("test", duplicate, stream=False), None, id="duplicate_json"),
        pytest.param("first", _reply("other", [wrong]), None, id="wrong_id"),
        pytest.param(
            "first", _reply("test", [{**recompute, "finish_reason": None}]) + DONE, None, id="unfinished_recompute"
        ),
        pytest.param(
            "first", _reply("test", [{**recompute, "finish_reason": "length"}]) + DONE, None, id="length_recompute"
        ),
        pytest.param("first", b"dat", None, id="partial_prefix"),
        pytest.param("first", DONE, None, id="early_done"),
        pytest.param("first", failed, error, id="error_first"),
        pytest.param("late", b"", None, id="missing_end"),
        pytest.param("late", b"data: {broken}\n\n" + _reply("test", [wrong]) + DONE, None, id="bad_event"),
        pytest.param("late", _reply("test", [{**wrong, "index": 1}]) + DONE, None, id="other_child"),
        pytest.param("late", failed, error, id="error_late"),
        pytest.param("usage", DONE, None, id="lost_usage"),
    ]


@pytest.mark.parametrize("stage, tail, error", _invalid_replies())
@run_async
async def test_decode_response_matches_attempt_and_completes(routing, stage, tail, error):
    started = stage in ("late", "usage")
    needs_usage = stage == "usage"

    async def decode(*args, **kwargs):
        if started:
            yield _frame("start", terminal=needs_usage)
        if tail:
            yield tail

    decoder = Mock(side_effect=decode)
    async with routing(prefill=False, stream=decoder) as state:
        state.next_req_id = AsyncMock(return_value="test")
        body = {"prompt": "hello", "stream": stage != "json"}
        if needs_usage:
            body["stream_options"] = {"include_usage": True}
        response = await _post(body)
        decoder.assert_called_once()
        request_id = decoder.call_args.kwargs["request_id"]
        assert request_id == "test"
        if started:
            assert response.status_code == 200
            first, last, empty = response.content.split(b"\n\n")
            assert b"start" in first and not empty
            info = json.loads(last.removeprefix(b"data: "))["error"]
        else:
            assert request_id in state._batch_expiry
            state._forget_batch(request_id)
            assert response.status_code == (500 if error else 502)
            assert response.headers["x-should-retry"] == "false"
            info = response.json()["error"]
        assert b"wrong" not in response.content and b"[DONE]" not in response.content
        if error:
            assert info == error
        else:
            assert info["code"] == 502


@pytest.fixture
def prefill_dispatch(monkeypatch):
    send = AsyncMock()
    monkeypatch.setattr(proxy, "send_request_to_service", send)
    return send


@asynccontextmanager
async def _batch(routing, prompt="hello", handler=None):
    data = {"prompt": prompt}
    ids = proxy.get_api_request_ids("/completions", "parent", data)
    async with routing(decode=False, handler=handler) as state, proxy_client(proxy.app) as client:
        state.register_request_batch("parent", ids, data, len(json.dumps(data)), "/completions")
        try:
            yield ids, client
        finally:
            await state.cleanup_request_batch("parent")


@run_async
async def test_invalid_allocation_does_not_claim_callback(routing, prefill_dispatch):
    async with _batch(routing) as (ids, client):
        params = _allocation(ids[0])
        for invalid in (
            {k: v for k, v in params.items() if k != "remote_cached_tokens"},
            {**params, "layerwise_transfer_id": "invalid"},
            {**params, "do_remote_decode": False},
            {**params, "remote_block_ids": [[]]},
            {**params, "remote_block_size": [128, 64]},
            {**params, "do_virtual": True},
        ):
            assert (await client.post("/v1/metaserver", json=invalid)).status_code == 400
        prefill_dispatch.assert_not_awaited()
        assert (await client.post("/v1/metaserver", json=params)).status_code == 200
        prefill_dispatch.assert_awaited_once()


@pytest.mark.parametrize(
    "body",
    [
        b'{"choices":',
        b'{"id":"cmpl-other","choices":[{"index":0,"text":"","finish_reason":"length"}]}',
        b'{"id":"cmpl-parent","choices":[{"index":0,"text":"","finish_reason":"abort"}]}',
        b'{"id":"cmpl-parent","choices":[]}',
    ],
)
@run_async
async def test_invalid_prefill_success_fails_duplicate_callbacks_without_replay(routing, body):
    handle = Mock(return_value=httpx.Response(200, content=body))
    async with _batch(routing, handler=handle) as (ids, client):
        for _ in range(2):
            assert (await client.post("/v1/metaserver", json=_allocation(ids[0]))).status_code == 502
        handle.assert_called_once()


@pytest.mark.parametrize("prompt", [[1, 2], ["first", "second"], ["", "second"]])
@pytest.mark.parametrize("fail", [False, True])
@run_async
async def test_callback_preserves_transfer_ids_and_dispatches_once(routing, prefill_dispatch, prompt, fail):
    if fail:
        prefill_dispatch.side_effect = httpx.ReadError("lost response")
    async with _batch(routing, prompt) as (ids, client):
        params = {key: _allocation(key, i) for i, key in enumerate(ids)}
        for _ in range(2):
            callbacks = [client.post("/v1/metaserver", json=item) for item in reversed(params.values())]
            results = await asyncio.wait_for(asyncio.gather(*callbacks), timeout=2)
            assert [r.status_code for r in results] == [502 if fail else 200] * len(ids)
            expected_body = {"detail": "Prefill dispatch failed"} if fail else {"status": "ok"}
            assert [r.json() for r in results] == [expected_body] * len(ids)
        sent = [call.args[3] for call in prefill_dispatch.await_args_list]
        assert len(sent) == len(ids)
        by_child = {data["kv_transfer_params"]["request_id"]: data for data in sent}
        for index, request_id in enumerate(ids):
            expected = prompt[index] if len(ids) > 1 else prompt
            assert by_child[request_id]["prompt"] == ([""] if expected == "" else expected)
            assert by_child[request_id]["kv_transfer_params"] == params[request_id]
        assert (await client.post("/v1/metaserver", json=_allocation(ids[0], 99))).status_code == 409
        assert prefill_dispatch.await_count == len(ids)


@run_async
async def test_layerwise_batch_can_progress_with_one_callback_slot(routing, prefill_dispatch):
    prompts = [[index, 5] for index in range(33)]
    async with _batch(routing, prompts) as (ids, client):
        # One prompt is fully cached on D and never calls back.
        for index, request_id in enumerate(ids[:-1]):
            callback = client.post("/v1/metaserver", json=_allocation(request_id, index))
            assert (await asyncio.wait_for(callback, timeout=2)).status_code == 200
            assert prefill_dispatch.await_args.args[3]["prompt"] == prompts[index]
        assert prefill_dispatch.await_count == 32


@pytest.mark.parametrize("options", [{}, {"max_tokens": None}])
@run_async
async def test_explicit_recompute_uses_new_allocation_and_keeps_client_id(routing, prefill_dispatch, options):
    ids = []

    async def decode(*args, request_id, **kwargs):
        assert not kwargs["disconnected"].is_set()
        ids.append(request_id)
        params = _allocation(f"cmpl-{request_id}-0", len(ids))
        await proxy.metaserver(_request(params))
        first = len(ids) == 1
        yield (
            _frame("a" if first else "b", "recomputed" if first else None, terminal=True, request_id=request_id) + DONE
        )

    async with routing(stream=decode):
        request = _request({"prompt": "hello", "stream": True, **options})
        response = await proxy._handle_completions("/completions", request)
        body = b"".join([chunk async for chunk in response.body_iterator])
        assert len(set(ids)) == 2
        assert [call.args[3]["prompt"] for call in prefill_dispatch.await_args_list] == ["hello", "helloa"]
        assert prefill_dispatch.await_args_list[1].args[3]["max_tokens"] == 15
        assert [call.args[4] for call in prefill_dispatch.await_args_list] == ids
        assert body == _frame("a", request_id=ids[0]) + _frame("b", terminal=True, request_id=ids[0]) + DONE


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt": "a", "n": 2},
        {"messages": [], "n": 2},
        {"prompt": [1, 2], "use_beam_search": True},
        {"prompt": []},
        {"prompt": [[1, 2], []]},
        {"prompt": [[], [1, 2]]},
        {"prompt": [101, "text"]},
        {"prompt": [[1, 2.5], [3]]},
        {"prompt": "x", "min_tokens": "invalid"},
        {"prompt": "x", "stream_interval": 0},
        {"prompt_embeds": ["a", "b"]},
        {"prompt": "p", "prompt_embeds": "a"},
        {"prompt": "", "prompt_embeds": "a"},
        {"messages": []},
        [],
    ],
)
def test_reject_unroutable_children_before_allocating(monkeypatch, payload):
    monkeypatch.setattr(proxy, "proxy_state", None)
    api = "/chat/completions" if "messages" in payload else "/completions"
    with pytest.raises(proxy.HTTPException) as exc:
        asyncio.run(proxy._handle_completions(api, _request(payload)))
    assert exc.value.status_code == 400


@pytest.mark.parametrize(
    ("raw", "expected", "count"),
    [
        ([101, 202.0], [101, 202], 1),
        (["101", 202], [101, 202], 1),
        (["101", "202"], ["101", "202"], 2),
        ([["101", "202"], [303.0]], [[101, 202], [303]], 2),
    ],
)
def test_prompt_normalization_precedes_child_routing(raw, expected, count):
    payload = asyncio.run(proxy._read_completion_request("/completions", _request({"prompt": raw})))
    assert json.dumps(payload["prompt"]) == json.dumps(expected)
    assert proxy.get_api_request_ids("/completions", "id", payload) == [f"cmpl-id-{i}" for i in range(count)]


def test_normalize_only_supplied_routing_fields():
    raw = {"prompt": "test", "n": "1", "stream": "false", "min_tokens": "0", "custom": {"text": "1"}}
    payload = asyncio.run(proxy._read_completion_request("/completions", _request(raw)))
    assert payload == {**raw, "n": 1, "stream": False, "min_tokens": 0}


@pytest.mark.parametrize("chat", [False, True])
def test_logprobs_false_has_endpoint_specific_recompute_semantics(chat):
    api = "/chat/completions" if chat else "/completions"
    messages = [{"role": "user", "content": "ask"}] if chat else None
    raw: dict[str, object] = {"messages": messages} if chat else {"prompt": "ask"}
    raw.update(logprobs=False, return_weight_versions="false", return_token_offsets="false")
    data = asyncio.run(proxy._read_completion_request(api, _request(raw)))
    if chat:
        assert data["logprobs"] is False
        proxy._continue_text_request(data, messages, None, "partial")
        assert data["messages"][-1]["content"] == "partial"
    else:
        assert type(data["logprobs"]) is int and data["logprobs"] == 0
        with pytest.raises(proxy.HTTPException) as error:
            proxy._continue_text_request(data, None, "ask", "partial")
        assert error.value.status_code == 502 and "per-token" in error.value.detail


@run_async
async def test_aborted_batch_expires_pending_routes(monkeypatch):
    state = proxy.ProxyState([], [])
    monkeypatch.setattr(proxy, "_HANDOFF_DRAIN_SECONDS", 0.01)
    event = state.register_request_batch("batch", ["a", "b"], {"prompt": ["x", "y"]}, 2, "/completions")
    await state.cleanup_request_batch("batch", allow_late_callbacks=True)
    assert set(state.req_data_dict) == {"a", "b"}
    await asyncio.wait_for(event.wait(), 2)
    assert not state._batch_expiry and not state.req_data_dict and not state.metaserver_ready_events


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "failure, expected",
    [
        ("reset", 502),
        ("empty", 502),
        ("truncated", 502),
        ("lost_body", 502),
        ("timeout", 504),
        ("busy", 503),
        (307, 502),
        (503, 503),
        (504, 504),
    ],
)
@run_async
async def test_late_single_callback_after_decode_failure(routing, prefill_dispatch, stream, failure, expected):
    calls = []

    def decode(request):
        calls.append(request.headers["x-request-id"])
        if failure == "busy":
            return _admission_error("queue_size")
        if failure == "reset":
            raise httpx.ReadError("connection lost after allocation")
        if failure == "truncated":
            return httpx.Response(200, content=b"data: {" if stream else b"{")
        if failure in ("lost_body", "timeout"):
            error = httpx.ReadTimeout if failure == "timeout" else httpx.ReadError
            return httpx.Response(200, stream=InterruptedStream(error("body lost")))
        return httpx.Response(200 if failure == "empty" else failure)

    async with routing(handler=decode) as state, proxy_client(proxy.app) as client:
        response = await client.post("/v1/completions", json={"prompt": "allocated", "stream": stream})
        assert response.status_code == expected and len(calls) == 1
        assert response.json()
        if failure == "busy":
            assert "x-should-retry" not in response.headers
        else:
            assert response.headers["x-should-retry"] == "false"
        assert state.scheduler.decoders["decode:2"].active_tokens == 0
        if failure in ("busy", 307):
            assert not state.req_data_dict and not state._batch_expiry
            return
        params = _allocation(f"cmpl-{calls[0]}-0")
        assert (await client.post("/v1/metaserver", json=params)).status_code == 200
        assert (await client.post("/v1/metaserver", json=params)).status_code == 404
        prefill_dispatch.assert_awaited_once()


@pytest.mark.parametrize("failure", ["sse", "http", "connect", "disconnect"])
@run_async
async def test_failed_sibling_does_not_orphan_queued_decode_allocation(routing, prefill_dispatch, failure):
    ids = []

    async def decode(*args, request_id, **kwargs):
        ids.append(request_id)
        if failure == "connect":
            raise httpx.ConnectError("no connection")
        if failure == "http":
            httpx.Response(400, request=httpx.Request("POST", "http://decode")).raise_for_status()
        yield b'data: {"error":{"message":"invalid sibling","type":"BadRequestError","code":400}}\n\n' + DONE

    async with routing(stream=decode) as state:
        body = {"prompt": ["allocated", "invalid"], "stream": failure in ("sse", "disconnect")}
        if failure == "disconnect":
            reply = await proxy._handle_completions("/completions", _request(body))
            error_sent = asyncio.Event()

            receive = asgi_receive(disconnect=error_sent)

            async def send(message):
                if b"invalid sibling" in message.get("body", b""):
                    error_sent.set()
                    await asyncio.Event().wait()

            await asyncio.wait_for(reply(asgi_scope(), receive, send), 2)
            assert error_sent.is_set()
        else:
            response = await _post(body)
            assert response.status_code == {"sse": 400, "http": 400, "connect": 502}[failure]
        assert len(ids) == 1 and state.scheduler.decoders["decode:2"].active_tokens == 0
        if failure == "connect":
            assert "x-should-retry" not in response.headers
            assert not state.req_data_dict and not state._batch_expiry
            return
        parent = ids[0]
        event = state.metaserver_ready_events[parent]
        expiry = state._batch_expiry[parent]
        params = _allocation(f"cmpl-{parent}-0")
        for _ in range(2):
            assert await proxy.metaserver(_request(params)) == {"status": "ok"}
        assert prefill_dispatch.await_count == 1
        assert prefill_dispatch.await_args.args[3]["prompt"] == "allocated"
        if failure == "http":
            await proxy.metaserver(_request(_allocation(f"cmpl-{parent}-1", 1)))
        else:
            # Simulate expiry when the invalid sibling never reached D.
            assert not event.is_set()
            state._forget_batch(parent)
        assert event.is_set() and expiry.cancelled()
        with pytest.raises(proxy.HTTPException) as missing:
            await proxy.metaserver(_request(params))
        assert missing.value.status_code == 404


@run_async
async def test_late_dispatch_cannot_recreate_released_route(routing, prefill_dispatch):
    async with routing(decode=False) as state:
        state.register_request_batch("parent", ["a", "b"], {"prompt": ["x", "y"]}, 2, "/completions")
        # Cleanup can run after create_task but before the accepted P task starts.
        dispatch = asyncio.create_task(
            proxy.dispatch_prefill_batch({"prompt": "x"}, 1, "/completions", "a", ("a",), {"a": {}})
        )
        await state.cleanup_request_batch("parent")
        await dispatch
        prefill_dispatch.assert_awaited_once()


@pytest.mark.parametrize("mode", ["before_callback", "partial_batch", "cached", "stalled"])
@run_async
async def test_disconnect_keeps_late_callback_routable(monkeypatch, routing, prefill_dispatch, mode):
    monkeypatch.setattr(proxy, "_HANDOFF_DRAIN_SECONDS", 0.25)
    disconnect, disconnected, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    callbacks = []
    extra_reads = []
    batch = mode == "partial_batch"

    receive = asgi_receive(disconnect=disconnect, disconnected=disconnected)

    async def send(event):
        if batch and event["type"] == "http.response.body":
            disconnect.set()

    async def decode(*args, request_id, **kwargs):
        try:
            if batch:
                # A sibling hit in D can answer before the next callback.
                yield _frame("cached", request_id=request_id)
            else:
                disconnect.set()
            await disconnected.wait()
            await asyncio.sleep(0.01)
            if mode == "stalled":
                await asyncio.Event().wait()
            if mode != "cached":
                params = _allocation(f"cmpl-{request_id}-{int(batch)}")
                callbacks.append(asyncio.create_task(proxy.metaserver(_request(params))))
                await asyncio.shield(callbacks[-1])
            if mode == "cached":
                yield b": keep-alive\n\n"
                yield _frame("first", request_id=request_id)
                extra_reads.append(True)
            yield _frame("response", request_id=request_id) + DONE
        finally:
            closed.set()

    async with routing(stream=decode):
        request = _request({"prompt": ["cached", "late"] if batch else "one", "stream": True})
        response = await proxy._handle_completions("/completions", request)
        await asyncio.wait_for(response(asgi_scope(), receive, send), 2)
        assert closed.is_set()
        assert not extra_reads
        count = int(mode in ("before_callback", "partial_batch"))
        assert await asyncio.gather(*callbacks) == [{"status": "ok"}] * count
        assert prefill_dispatch.await_count == count


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "mode, options, expected",
    [
        ("invalid", {}, 400),
        ("tokens", {"prompt": [1, 2]}, 503),
        ("batch", {"prompt": ["a", "b"]}, 503),
        ("echo", {"echo": True}, 502),
        ("exhausted", {"max_tokens": 1}, 503),
        ("hidden", {}, 502),
        ("truncate_left", {"truncate_prompt_tokens": 1, "truncation_side": "left"}, 502),
        ("truncate_right", {"truncate_prompt_tokens": 1, "truncation_side": "right"}, 502),
        ("repetition", {"repetition_detection": {"max_pattern_size": 1, "min_count": 2}}, 502),
        ("frequency", {"frequency_penalty": 0.25}, 503),
        ("presence", {"presence_penalty": -0.5}, 503),
        ("bad_words", {"bad_words": ["part two"]}, 502),
        ("weight_versions", {"return_weight_versions": True}, 502),
        ("token_offsets", {"return_token_offsets": True}, 502),
        ("stop", {"stop": "t!"}, 503),
        ("stop_list", {"stop": ["t!"]}, 503),
        ("grammar", {"structured_outputs": {"regex": "part[0-9]+"}}, 502),
        ("json", {"response_format": {"type": "json_object"}}, 502),
        ("literal", {"prompt": ["a", "b"]}, 200),
        ("preempted", {"prompt": ["a", "b"]}, 503),
        ("chat", {"include_reasoning": False}, 502),
        ("chat", {"return_prompt_text": True}, 502),
        ("chat", {"return_weight_versions": True}, 502),
    ],
)
@run_async
async def test_user_stop_and_unsafe_recompute_responses(routing, stream, mode, options, expected):
    chat = mode == "chat"
    user_stop = mode in ("literal", "preempted")
    data = {"stream": stream, "max_tokens": 4 if chat or user_stop else 2, **options}
    if chat:
        data["messages"] = [{"role": "user", "content": "hi"}]
    else:
        data.setdefault("prompt", "a")
        data.setdefault("echo", False)
        if user_stop:
            data["stop"] = ["recomputed"] if stream else "recomputed"

    async def decode(*args, request_id, **kwargs):
        if mode == "invalid":
            httpx.Response(400, request=httpx.Request("POST", "http://decode")).raise_for_status()
        choices = []
        if user_stop or mode == "batch":
            choices.append({"text": "done", "index": 0, "finish_reason": "length"})
        finish = "abort" if mode == "preempted" else "stop"
        choice = {"index": len(choices), "stop_reason": "recomputed", "finish_reason": finish}
        if chat:
            choice["delta" if stream else "message"] = {"content": "x"}
        else:
            choice["text"] = "" if mode == "hidden" else "part"
            if mode == "hidden" and stream:
                choice["token_ids"] = [42]
        extra = {"usage": {"completion_tokens": 3 if chat or user_stop else 1}}
        if stream and (chat or user_stop):
            yield _reply(request_id, [*choices, choice], chat=chat) + DONE
        else:
            yield _reply(request_id, [*choices, choice], stream=stream, chat=chat, **extra)

    decoder = Mock(side_effect=decode)
    async with routing(prefill=not (chat or user_stop), stream=decoder):
        response = await _post(data)
    decoder.assert_called_once()
    if stream and expected == 503:
        assert response.status_code == 200
        assert response.content.endswith(DONE)
        assert "recompute_unsupported" in json.loads(response.content.splitlines()[0][6:])["error"]["code"]
        return
    assert response.status_code == expected
    if expected == 200:
        assert b'"stop_reason": "recomputed"' in response.content
    else:
        assert response.json()
        if expected in (502, 503):
            assert response.headers["x-should-retry"] == "false"


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize(
    "stream, options, client_max",
    [
        *((stream, {}, limit) for limit in (4, None, 8, "4") for stream in (False, True)),
        (True, {"return_token_ids": True}, 4),
        (True, {"logprobs": True, "return_tokens_as_token_ids": True}, 4),
        (False, {"return_token_ids": True}, 4),
        (False, {"logprobs": True}, 4),
        (True, {"thinking_token_budget": -1, "frequency_penalty": "0.0"}, 4),
        (False, {"thinking_token_budget": -1, "presence_penalty": "0"}, 4),
    ],
)
@run_async
async def test_recompute_keeps_conversation_and_token_budget(
    routing, prefill_dispatch, chat, stream, options, client_max
):
    messages = [{"role": "system", "content": "original"}, {"role": "user", "content": "question"}]
    limit = "max_completion_tokens" if chat and client_max is not None else "max_tokens"
    body: dict[str, object] = {"messages": messages} if chat else {"prompt": "question"}
    return_ids = options.get("return_token_ids", False)
    minimum = 4 if chat else 2
    body.update(min_tokens=minimum, stream=stream, **options)
    if client_max is not None:
        body[limit] = client_max
    if not chat and "logprobs" in body:
        body["logprobs"] = 0
    if stream:
        body.update(stream_interval=2, stream_options={"include_usage": True, "continuous_usage_stats": return_ids})
    if isinstance(client_max, str):
        body["min_tokens"] = str(minimum)
        if stream:
            body["stream_interval"] = "2"
        client_max = int(client_max)
    calls = []

    async def decode(client, api, data, request_id, **kwargs):
        calls.append(data)
        first = len(calls) == 1
        params = _allocation(proxy.get_api_request_id(api, request_id), len(calls))
        await proxy.metaserver(_request(params))
        usage: dict[str, object] = {"prompt_tokens": 5 if first else 8, "completion_tokens": 3 if first else 1}
        usage["prompt_tokens_details"] = {"cached_tokens": 4 if first else 7}
        reason = {"finish_reason": "stop" if first else "length", "stop_reason": "recomputed" if first else None}

        def frame(choices, **extra):
            if first and client_max != 4 and choices and choices[0].get("stop_reason"):
                extra["kv_transfer_params"] = {
                    "recompute_max_tokens": 4,
                    "recompute_prompt_token_ids": [0, 1, 2, 3, 4, 11, 12, 13],
                }
            if "usage" in extra:
                extra["metrics"] = {"time_to_first_token_ms": 10}
            indexed = [{"index": 0, **choice} for choice in choices]
            return _reply(request_id, indexed, chat=chat, stream=stream, created=100 if first else 101, **extra)

        def content(text):
            if not chat and stream and "logprobs" in body:
                tokens = [f"token_id:{11 + ord(c) - ord('a')}" for c in text]
                start = 22 if text == "c" else 0
                offsets = [start + 11 * idx for idx in range(len(tokens))]
                return {"text": text, "logprobs": {"tokens": tokens, "text_offset": offsets}}
            if not chat:
                return {"text": text}
            if stream:
                return {"delta": {"content": text}}
            return {"message": {"role": "bot" if first else "assistant", "content": text}}

        prompt_ids = list(range(5)) + ([] if first else [11, 12, 13])
        if not stream:
            choice = {**content("abc" if first else "d"), **reason}
            extra: dict[str, object] = {}
            if data.get("return_token_ids"):
                (extra if chat else choice)["prompt_token_ids"] = prompt_ids
                choice["token_ids"] = [11, 12, 13] if first else [14]
            yield frame([choice], usage=usage, **extra)
            return
        if chat:
            role = [{"delta": {"role": "assistant", "content": ""}}]
            extra = {"usage": {**usage, "completion_tokens": 0}} if return_ids else {}
            yield frame(role, prompt_token_ids=prompt_ids, **extra)
        if first:
            yield frame([{**content(""), "token_ids": []}])
            yield frame([{**content("ab"), "token_ids": [11, 12], "prompt_token_ids": prompt_ids}])
        # vLLM flushes buffered tokens alongside the terminal recompute marker.
        final = {**content("c" if first else "d"), "token_ids": [13 if first else 14], **reason}
        if not chat and not first:
            final["prompt_token_ids"] = prompt_ids
        yield frame([final])
        yield frame([], usage=usage)
        yield DONE

    async with routing(stream=decode):
        response = await _post(body)
    if not stream and (return_ids or "logprobs" in options):
        assert response.status_code == 502
        assert len(calls) == prefill_dispatch.await_count == 1
        return
    assert response.status_code == 200
    assert all(data["kv_transfer_params"]["allow_recompute"] is True for data in calls)
    assert [data.get("return_token_ids", False) for data in calls] == [stream, stream or client_max != 4]
    assert "recompute_max_tokens" not in response.text and "recompute_prompt_token_ids" not in response.text
    if not return_ids:
        assert "token_ids" not in response.text
    prefill = [call.args[3] for call in prefill_dispatch.await_args_list]
    assert all(data.get("return_token_ids", False) is return_ids for data in prefill)
    for initial, retry in (calls, prefill):
        assert [initial.get(limit), retry.get(limit)] == [client_max, 1]
        assert initial["min_tokens"] == minimum
        assert retry["min_tokens"] == max(0, minimum - 3)
        if chat:
            assert initial["messages"] == messages
            assert "continue_final_message" not in initial
            assert retry["messages"] == [*messages, {"role": "assistant", "content": "abc"}]
            assert retry["continue_final_message"] and not retry["add_generation_prompt"]
        else:
            assert [initial["prompt"], retry["prompt"]] == ["question", "questionabc"]
    if stream:
        frames = [json.loads(line[6:]) for line in response.content.splitlines() if line and line != DONE.strip()]
        choices = [choice for frame in frames for choice in frame["choices"]]
        assert sum("role" in choice.get("delta", {}) for choice in choices) == int(chat)
        if return_ids:
            assert [token for item in choices for token in item.get("token_ids", [])] == [11, 12, 13, 14]
        assert "recomputed" not in response.text
        if not chat and "logprobs" in body:
            assert [i for item in choices for i in item["logprobs"]["text_offset"]] == [0, 11, 22, 33]
        assert response.content.endswith(DONE)
    else:
        frames = [response.json()]
        choices = frames[0]["choices"]
        if chat:
            assert choices[0]["message"]["role"] == "bot"
    content_key = "delta" if stream else "message"
    assert "".join(item[content_key]["content"] if chat else item["text"] for item in choices) == "abcd"
    assert {frame["created"] for frame in frames} == {100}
    assert "metrics" not in frames[-1]
    expected: dict[str, object] = {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}
    if not stream or (chat and return_ids):
        expected["prompt_tokens_details"] = {"cached_tokens": 4}
    assert frames[-1]["usage"] == expected


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("prefix", [[120, 65, 66], [120, 65, 66, 241], None])
@run_async
async def test_recompute_requires_exact_token_prefix(routing, stream, prefix):
    calls = []

    async def decode(client, api, data, request_id, **kwargs):
        calls.append(data)
        if len(calls) == 1:
            # 240 starts a four-byte character. The detokenizer can emit
            # "AB" without revealing the last token of the same delta.
            choice: dict[str, object] = {"index": 0, "text": "AB", "finish_reason": "stop", "stop_reason": "recomputed"}
            if stream:
                choice["token_ids"] = [65, 66, 240]
            extra = {
                "usage": {"completion_tokens": 3, "prompt_tokens": 1},
                "kv_transfer_params": {"recompute_max_tokens": 6, "recompute_prompt_token_ids": [120, 65, 66, 240]},
            }
        else:
            assert data["return_token_ids"] and data["max_tokens"] == 3
            choice = {"index": 0, "text": "wrong", "prompt_token_ids": prefix, "finish_reason": "length"}
            extra = {}
        yield _reply(request_id, [choice], stream=stream, **extra)

    async with routing(prefill=False, stream=decode):
        response = await _post({"prompt": "x", "stream": stream, "max_tokens": 6})
    assert len(calls) == 2
    assert response.status_code == (200 if stream else 502)
    assert "Decoder continuation changed token IDs" in response.text
    assert "wrong" not in response.text and "token_ids" not in response.text


def _admission_error(case):
    message = "The engine is currently busy and cannot accept new requests."
    if case == "queue_tokens":
        message = "The engine has reached its prefill token backlog limit."
    elif case == "engine_faulted":
        message = "The engine has faulted and cannot accept new requests."
    message += " Please try again later or on a different instance."
    if case == "unknown_message":
        message += " Additional upstream error."
    kind = "ServiceUnavailableError" if case == "generation_error" else "Service Unavailable"
    return httpx.Response(503, json={"error": {"type": kind, "code": 503, "message": message}})


@pytest.mark.parametrize(
    "case, expected_calls",
    [
        ("queue_size", 2),
        ("queue_tokens", 2),
        ("engine_faulted", 2),
        ("exhausted", 3),
        ("unknown_message", 1),
        ("generation_error", 1),
        ("missing_body", 1),
        ("stalled_body", 1),
        ("layerwise", 2),
        ("batch", 1),
        ("decode", 1),
    ],
)
def test_retry_only_explicit_single_prefill_admission_rejection(dispatch, case, expected_calls):
    async def check():
        params = {"do_remote_decode": True, "remote_engine_id": "D", "remote_host": "localhost", "remote_port": 1}
        if case == "layerwise":
            params = _allocation("cmpl-req-0")
        elif case == "batch":
            params[proxy.BATCH_KV_TRANSFER_PARAMS] = {"cmpl-req-0": {}, "cmpl-req-1": {}}
        elif case == "decode":
            params = {"do_remote_decode": False, "do_remote_prefill": True}
        data = {"prompt": ["a", "b"] if case == "batch" else "a", "kv_transfer_params": params}
        calls = []

        def handle(request):
            calls.append(request)
            if len(calls) > 1 and case != "exhausted":
                return _prefill_response(request)
            if case == "missing_body":
                return httpx.Response(503, content=b'{"error":')
            if case == "stalled_body":
                return httpx.Response(503, stream=WaitingStream(b'{"error":'))
            return _admission_error(case)

        stage = "decode" if case == "decode" else "prefill"
        with nullcontext() if expected_calls == 2 else pytest.raises(httpx.HTTPStatusError):
            async for _ in dispatch(handle, stage, data, "req"):
                pytest.fail("Rejected decode produced output")
        assert [request.headers["x-request-id"] for request in calls] == ["req"] * expected_calls
        assert all(request.content == calls[0].content for request in calls)

    asyncio.run(asyncio.wait_for(check(), 3))


@pytest.mark.parametrize("layerwise", [False, True])
@run_async
async def test_transient_admission_rejection_completes_duplicate_callbacks_once(routing, layerwise):
    calls = []

    def handle(request):
        calls.append(request.content)
        return _admission_error("queue_size") if len(calls) == 1 else _prefill_response(request)

    async with _batch(routing, handler=handle) as (ids, client):
        key = ids[0]
        params = (
            _allocation(key) if layerwise else {"request_id": key, "do_remote_decode": True, "remote_engine_id": "D"}
        )
        results = await asyncio.gather(*(client.post("/v1/metaserver", json=params) for _ in range(2)))
        assert [r.json() for r in results] == [{"status": "ok"}] * 2
        assert len(calls) == 2 and calls[0] == calls[1]
        assert json.loads(calls[1])["kv_transfer_params"] == params
