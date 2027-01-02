# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contract and process-startup tests for the Decoder Append-Prefill proxy."""

import argparse
import asyncio
import base64
import contextlib
import copy
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from examples.disaggregated_prefill_v1 import decoder_append_prefill_proxy_server as proxy
from examples.disaggregated_prefill_v1 import load_balance_proxy_server_example as base_proxy

REPO_ROOT = Path(__file__).resolve().parents[4]
PROXY_MODULE = "examples.disaggregated_prefill_v1.decoder_append_prefill_proxy_server"
PROXY_SCRIPT = REPO_ROOT / "examples/disaggregated_prefill_v1/decoder_append_prefill_proxy_server.py"


class FakeRequest:
    def __init__(self, headers=None, payload=None):
        self.headers = httpx.Headers(headers or {})
        self.payload = payload or {"model": "test", "prompt": "complete prompt", "max_tokens": 4}

    async def json(self):
        return dict(self.payload)

    async def body(self):
        return json.dumps(self.payload).encode()


def make_scheduler():
    return proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 8100)],
        decoder_instances=[("127.0.0.1", 8200), ("127.0.0.1", 8201)],
    )


def bind_and_finish_first_turn(scheduler, session_id="session-1"):
    reservation = scheduler.reserve_session(session_id, 60.0)
    assert reservation["status"] == "cold"
    decoder = scheduler.pick_decoder(10.0)
    scheduler.bind_session_decoder(session_id, decoder["key"])
    scheduler.finish_session(session_id, True)
    scheduler.release_decoder(decoder["key"], 10.0)
    return decoder["key"]


@pytest.mark.parametrize("invalidate", ["cache_reset", "decoder_removal"])
def test_affinity_invalidation_keeps_in_flight_session_reserved(invalidate):
    scheduler = make_scheduler()
    decoder_key = bind_and_finish_first_turn(scheduler)
    bind_and_finish_first_turn(scheduler, "idle")
    assert scheduler.reserve_session("session-1", 60.0)["status"] == "warm"

    if invalidate == "cache_reset":
        scheduler.invalidate_all_sessions()
        assert "idle" not in scheduler.session_affinities
    else:
        decoder = scheduler.decoders[decoder_key]
        scheduler.remove_instances(proxy.ServerRole.DECODE, [(decoder.host, decoder.port)])

    assert scheduler.reserve_session("session-1", 60.0) == {"status": "busy"}
    replacement = scheduler.pick_decoder(10.0)
    scheduler.bind_session_decoder("session-1", replacement["key"])
    scheduler.finish_session("session-1", True)
    scheduler.release_decoder(replacement["key"], 10.0)
    assert scheduler.reserve_session("session-1", 60.0)["status"] == "cold"


def test_session_ttl_reclaims_idle_metadata_without_releasing_busy_sessions(monkeypatch):
    now = 100.0
    monkeypatch.setattr(proxy.time, "monotonic", lambda: now)
    scheduler = make_scheduler()
    for session_id in ("completed-1", "completed-2"):
        bind_and_finish_first_turn(scheduler, session_id)
    assert scheduler.reserve_session("still-running", 60.0)["status"] == "cold"

    now = 130.0
    bind_and_finish_first_turn(scheduler, "expires-before-next-sweep")
    now = 161.0
    assert scheduler.reserve_session("new-session", 60.0)["status"] == "cold"
    assert set(scheduler.session_affinities) == {"still-running", "new-session", "expires-before-next-sweep"}
    assert scheduler.reserve_session("still-running", 60.0) == {"status": "busy"}

    # A session accessed between sweeps still expires at its own TTL.
    now = 191.0
    assert scheduler.reserve_session("expires-before-next-sweep", 60.0)["status"] == "cold"
    assert scheduler.session_affinities["expires-before-next-sweep"].decoder_dp_rank is None


def assert_no_active_requests(scheduler):
    assert scheduler.request_num == 0
    assert scheduler.healthcheck()["in_flight_sessions"] == 0
    assert all(server.active_tokens == 0 for server in scheduler.decoders.values())
    assert all(server.active_kv_cache == 0 for server in scheduler.prefillers.values())


def make_dp4_scheduler():
    return proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 8100)],
        decoder_instances=[("127.0.0.1", 8200)],
        decoder_data_parallel_size=4,
        decoder_engine_epoch="decoder-test-epoch",
    )


@pytest.mark.asyncio
async def test_disabled_cleans_proxy_fields_and_stale_metadata(monkeypatch):
    scheduler = make_scheduler()
    bind_and_finish_first_turn(scheduler)
    args = argparse.Namespace(
        enable_decoder_append_prefill=False, enable_prefill_affinity=False, session_affinity_ttl=60.0
    )
    monkeypatch.setattr(proxy, "global_args", args)
    monkeypatch.setattr(proxy, "runtime", proxy.WorkerRuntime(scheduler))
    request = FakeRequest({proxy.SESSION_ID_HEADER: "session-1", "X-vLLM-Request-Mode": "decoder-local"})
    body = {"kv_transfer_params": {"stale": True}, "prompt": "hello"}
    route = await proxy.plan_request_route(request, body)
    assert route.mode is proxy.RouteMode.PD
    assert route.pinned_decoder_key is None
    assert route.reason == "feature_disabled"
    assert body == {"prompt": "hello"}
    assert scheduler.healthcheck()["in_flight_sessions"] == 0


@contextlib.asynccontextmanager
async def mock_backends(monkeypatch, scheduler, *, prefill_affinity=False, backend=None):
    seen = []

    def default_backend(request):
        assert request.method == "POST"
        assert request.url.path in {"/v1/completions", "/v1/chat/completions"}
        body = json.loads(request.content)
        seen.append((request.url.port, dict(request.headers), body))
        result: dict[str, Any] = {
            "id": "backend-response",
            "choices": [{"text": " done", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1024, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 512}},
        }
        if any(request.url.port == server.port for server in scheduler.prefillers.values()):
            result["kv_transfer_params"] = {"remote_engine_id": "fresh-engine", "remote_block_ids": [1, 2]}
            result["usage"]["prompt_tokens_details"]["cached_tokens"] = 128
        if body.get("stream"):
            return httpx.Response(200, stream=Frames([result]))
        return httpx.Response(200, json=result)

    runtime = proxy.WorkerRuntime(scheduler)
    transport = httpx.MockTransport(default_backend if backend is None else backend)
    for role, instances in [
        (proxy.ServerRole.PREFILL, scheduler.prefillers),
        (proxy.ServerRole.DECODE, scheduler.decoders),
    ]:
        for key, server in instances.items():
            runtime._clients[role][key] = httpx.AsyncClient(
                base_url=proxy.build_base_url(server.host, server.port),
                transport=transport,
            )
    monkeypatch.setattr(proxy, "runtime", runtime)
    monkeypatch.setattr(
        proxy,
        "global_args",
        argparse.Namespace(
            enable_decoder_append_prefill=True,
            enable_prefill_affinity=prefill_affinity,
            session_affinity_ttl=60.0,
            max_retries=1,
            retry_delay=0.0,
        ),
    )
    try:
        yield runtime, seen
    finally:
        await runtime.close()


async def consume_proxy_response(request):
    response = await proxy.handle_completions_impl("/completions", request)
    chunks = [chunk async for chunk in response.body_iterator]
    return response, json.loads(b"".join(chunks))


def make_affinity_scheduler():
    return proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 8100), ("127.0.0.1", 8101)],
        decoder_instances=[("127.0.0.1", 8200)],
        decoder_data_parallel_size=4,
    )


@pytest.mark.asyncio
async def test_fallback_respects_prefill_affinity(monkeypatch):
    scheduler = make_affinity_scheduler()
    session = "session-1"
    payload = {"prompt": "complete history", "user": "overridden-user"}
    key = base_proxy.conversation_affinity_key({**payload, "user": session})
    pinned = scheduler.reserve_prefill_kv(1000, key)
    bind_and_finish_first_turn(scheduler)
    seen = []

    def backend(request):
        body = json.loads(request.content)
        seen.append(request.url.port)
        assert body["user"] == session
        if request.url.port == pinned["port"]:
            return httpx.Response(
                200, json={"kv_transfer_params": {"remote_engine_id": "fresh", "remote_block_ids": [1]}}
            )
        miss = body.get("vllm_xargs", {}).get("require_decoder_cache_hit") == 1
        return httpx.Response(
            200, json={"choices": [{"text": "" if miss else "answer", "stop_reason": -1 if miss else None}]}
        )

    async with mock_backends(monkeypatch, scheduler, prefill_affinity=True, backend=backend):
        _, result = await consume_proxy_response(FakeRequest({"X-Session-ID": session}, payload))
        assert result["proxy_metrics"]["admission_fallback"]
        assert seen == [8200, pinned["port"], 8200]
        assert scheduler.prefillers[pinned["key"]].active_kv_cache == pytest.approx(1000)


@pytest.mark.asyncio
async def test_cold_and_warm_local_send_only_trusted_decoder_rank(monkeypatch):
    scheduler = make_dp4_scheduler()
    async with mock_backends(monkeypatch, scheduler) as (_, seen):
        session_headers = {"X-Session-ID": "experiment-session", "X-data-parallel-rank": "99"}
        payload = {
            "prompt": "prefix and append",
            "request_id": "body-trace",
            "kv_transfer_params": {"remote_engine_id": "expired-client-engine"},
        }
        cold, cold_body = await consume_proxy_response(FakeRequest(session_headers, payload))
        assert cold.headers["X-Proxy-Route"] == "pd"
        assert cold.headers["X-Decoder-DP-Rank"] == "0"
        assert cold.headers["X-Decoder-Engine-Epoch"] == "decoder-test-epoch"
        assert cold_body["usage"]["prompt_tokens_details"]["cached_tokens"] == 128
        warm_local, local_body = await consume_proxy_response(
            FakeRequest(
                {**session_headers, "X-Request-Id": "header-trace"},
                payload,
            )
        )
        assert warm_local.headers["X-Proxy-Route"] == "decoder_local"
        assert warm_local.headers["X-Decoder-DP-Rank"] == "0"
        assert local_body["usage"]["prompt_tokens_details"]["cached_tokens"] == 512
        assert local_body["proxy_metrics"]["final_route"] == "decoder_local"
        assert local_body["proxy_metrics"]["recovered"] is False
        assert local_body["proxy_metrics"]["cached_tokens_source"] == "decoder"
        assert [port for port, _, _ in seen] == [8100, 8200, 8200]
        assert [headers["x-request-id"] for _, headers, _ in seen] == ["body-trace", "body-trace", "header-trace"]
        for port, headers, body in seen:
            if port == 8100:
                assert "x-data-parallel-rank" not in headers
                assert body["kv_transfer_params"]["remote_engine_id"] is None
            else:
                assert headers["x-data-parallel-rank"] == "0"
                if body is not seen[-1][2]:
                    assert body["kv_transfer_params"]["remote_engine_id"] == "fresh-engine"
        assert "kv_transfer_params" not in seen[-1][2]
        assert seen[-1][2]["vllm_xargs"]["require_decoder_cache_hit"] == 1
        assert all("require_decoder_cache_hit" not in body.get("vllm_xargs", {}) for _, _, body in seen[:-1])
        assert scheduler.healthcheck()["request_num"] == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,expected_route",
    [
        ({"prompt": ["first prompt", "second prompt"]}, "pd"),
        ({"prompt": [[7, 9], [11, 13]]}, "pd"),
        ({"prompt": "single prompt", "n": 2, "stream": True}, "pd"),
        ({"messages": [{"role": "user", "content": "hello"}], "n": 2, "stream": True}, "pd"),
        ({"prompt": "single prompt"}, "decoder_local"),
        ({"prompt": [7, 9, 11, 13]}, "decoder_local"),
    ],
)
async def test_warm_session_routes_only_single_generation_to_decoder(monkeypatch, payload, expected_route):
    scheduler = make_dp4_scheduler()
    headers = {"X-Session-ID": "session-1"}
    async with mock_backends(monkeypatch, scheduler) as (_, seen):
        first, _ = await consume_proxy_response(FakeRequest(headers))
        seen.clear()
        api = "/chat/completions" if "messages" in payload else "/completions"
        response = await proxy.handle_completions_impl(api, FakeRequest(headers, payload))
        chunks = [chunk async for chunk in response.body_iterator]
        result = json.loads(chunks[0][6:] if payload.get("stream") else chunks[0])
        assert response.status_code == 200
        assert response.headers["X-Proxy-Route"] == expected_route
        assert result["proxy_metrics"]["initial_route"] == expected_route
        assert [port for port, _, _ in seen] == ([8100, 8200] if expected_route == "pd" else [8200])
        assert all(seen[-1][2][field] == value for field, value in payload.items())
        assert bool(seen[-1][2].get("vllm_xargs", {}).get("require_decoder_cache_hit")) == (
            expected_route == "decoder_local"
        )
        assert scheduler.session_affinities["session-1"].turn_count == (1 if expected_route == "pd" else 2)
        followup, _ = await consume_proxy_response(FakeRequest(headers))
        assert followup.headers["X-Proxy-Route"] == "decoder_local"
        assert followup.headers["X-Decoder-DP-Rank"] == first.headers["X-Decoder-DP-Rank"]


@pytest.mark.asyncio
async def test_new_requests_rotate_ranks_and_revisits_reuse_their_rank(monkeypatch):
    scheduler = make_dp4_scheduler()
    async with mock_backends(monkeypatch, scheduler) as (_, seen):
        responses = [await consume_proxy_response(FakeRequest({"X-Session-ID": f"s-{i}"})) for i in range(4)]
        assert [response.headers["X-Decoder-DP-Rank"] for response, _ in responses] == ["0", "1", "2", "3"]
        response, _ = await consume_proxy_response(FakeRequest({"X-data-parallel-rank": "3"}))
        assert response.headers["X-Decoder-DP-Rank"] == "0"
        assert [h["x-data-parallel-rank"] for port, h, _ in seen if port == 8200] == ["0", "1", "2", "3", "0"]
        for index in range(4):
            revisit, _ = await consume_proxy_response(FakeRequest({"X-Session-ID": f"s-{index}"}))
            assert revisit.headers["X-Proxy-Route"] == "decoder_local"
            assert revisit.headers["X-Decoder-DP-Rank"] == seen[-1][1]["x-data-parallel-rank"] == str(index)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_prompt,second_prompt,next_route",
    [
        ("one", "two", "decoder_local"),
        ("one", ["two", "three"], "decoder_local"),
        (["one", "two"], "three", "pd"),
    ],
)
async def test_same_session_is_busy_while_first_response_unconsumed(
    monkeypatch, first_prompt, second_prompt, next_route
):
    scheduler = make_dp4_scheduler()
    async with mock_backends(monkeypatch, scheduler):
        headers = {"X-Session-ID": "one-at-a-time"}
        first = await proxy.handle_completions_impl("/completions", FakeRequest(headers, {"prompt": first_prompt}))
        second = await proxy.handle_completions_impl("/completions", FakeRequest(headers, {"prompt": second_prompt}))
        assert second.status_code == 409
        assert json.loads(second.body)["error"]["code"] == "session_busy"
        _ = [chunk async for chunk in first.body_iterator]
        followup, _ = await consume_proxy_response(FakeRequest(headers))
        assert followup.headers["X-Proxy-Route"] == next_route
        assert scheduler.healthcheck()["in_flight_sessions"] == 0


@pytest.mark.asyncio
async def test_decoder_local_stream_preserves_empty_choice_usage_chunk(monkeypatch):
    scheduler = make_dp4_scheduler()
    async with mock_backends(monkeypatch, scheduler):
        await consume_proxy_response(FakeRequest({"X-Session-ID": "stream-session"}))

        async def decode_stream(*args, **kwargs):
            assert kwargs["decoder_dp_rank"] == 0
            yield {"choices": [{"text": "hello"}]}
            yield {"choices": [], "usage": {"prompt_tokens_details": {"cached_tokens": 512}}}
            yield proxy.SSE_DONE

        monkeypatch.setattr(proxy, "stream_service_response", decode_stream)
        response = await proxy.handle_completions_impl(
            "/completions",
            FakeRequest(
                {"X-Session-ID": "stream-session"},
                {"prompt": "prefix and append", "stream": True, "stream_options": {"include_usage": True}},
            ),
        )
        chunks = [chunk async for chunk in response.body_iterator]
        assert len(chunks) == 3
        usage = json.loads(chunks[1][len(b"data: ") :])
        assert usage["usage"]["prompt_tokens_details"]["cached_tokens"] == 512
        assert scheduler.session_affinities["stream-session"].turn_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "signal,code", [("recomputed", "decoder_offload_failed"), (-2, "decoder_cache_lost_after_output")]
)
async def test_terminal_decoder_signal_never_replays(monkeypatch, stream, signal, code):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    ports = []

    def backend(request):
        ports.append(request.url.port)
        terminal = {"choices": [{"text": "", "stop_reason": signal}]}
        if stream:
            return httpx.Response(200, stream=Frames([terminal]))
        return httpx.Response(200, json=terminal)

    async with mock_backends(monkeypatch, scheduler, backend=backend):
        response = await proxy.handle_completions_impl(
            "/completions", FakeRequest({"X-Session-ID": "session-1"}, {"prompt": "followup", "stream": stream})
        )
        chunks = [chunk async for chunk in response.body_iterator]
        result = json.loads(chunks[-1][6:] if stream else b"".join(chunks))
        assert response.status_code == (200 if stream else 502)
        assert result["error"]["code"] == code
        assert ports == [8200]
        assert scheduler.healthcheck()["in_flight_sessions"] == scheduler.request_num == 0
        assert scheduler.session_affinities["session-1"].turn_count == 1


class Frames(httpx.AsyncByteStream):
    def __init__(self, payloads):
        self.payloads = payloads
        self.closed = False

    async def __aiter__(self):
        wire = b"".join(b"data: " + json.dumps(payload).encode() + b"\n\n" for payload in self.payloads)
        wire += b"data: [DONE]\n\n"
        for offset in range(0, len(wire), 7):
            yield wire[offset : offset + 7]

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("local_result", ["miss", "hit", "empty_hit"])
@pytest.mark.parametrize("echo", [False, True], ids=["no-echo", "echo"])
async def test_local_chat_admission_keeps_only_the_accepted_stream_metadata(monkeypatch, local_result, echo):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    seen = []

    def backend(request):
        body = json.loads(request.content)
        seen.append(request.url.port)
        if request.url.port == 8100:
            return httpx.Response(
                200, json={"kv_transfer_params": {"remote_engine_id": "fresh", "remote_block_ids": [1]}}
            )
        local = body.get("vllm_xargs", {}).get("require_decoder_cache_hit") == 1
        miss = local and local_result == "miss"
        response_id = "local-attempt" if local else "fallback-success"
        frames = [
            {
                "id": response_id,
                "prompt_token_ids": [7, 9] if body["return_token_ids"] else None,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 0, "total_tokens": 2},
            }
        ]
        if echo:
            assert body["echo"] is True
            assert "stream_options" not in body
            frames.append({"id": response_id, "choices": [{"index": 0, "delta": {"content": "prefix "}}]})
        if not miss and local_result != "empty_hit":
            frames.append(
                {
                    "id": response_id,
                    "choices": [{"index": 0, "delta": {"content": "answer"}, "token_ids": None if echo else [25]}],
                }
            )
        frames.append(
            {
                "id": response_id,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                        "stop_reason": -1 if miss else None,
                    }
                ],
            }
        )
        return httpx.Response(200, stream=Frames(frames))

    async with mock_backends(monkeypatch, scheduler, backend=backend):
        messages = [{"role": "user", "content": "followup"}]
        payload = {"messages": messages, "stream": True, "return_token_ids": not echo, "echo": echo}
        if echo:
            messages.append({"role": "assistant", "content": "prefix "})
            payload.update(continue_final_message=True, add_generation_prompt=False)
        response = await proxy.handle_completions_impl(
            "/chat/completions",
            FakeRequest({"X-Session-ID": "session-1"}, payload),
        )
        chunks = [chunk async for chunk in response.body_iterator]
        frames = [json.loads(chunk[6:]) for chunk in chunks if chunk != b"data: [DONE]\n\n"]
        expected_id = "fallback-success" if local_result == "miss" else "local-attempt"
        assert {frame["id"] for frame in frames} == {expected_id}
        assert sum(choice["delta"].get("role") == "assistant" for frame in frames for choice in frame["choices"]) == 1
        expected_text = ("prefix " if echo else "") + ("" if local_result == "empty_hit" else "answer")
        output_text = "".join(choice["delta"].get("content", "") for frame in frames for choice in frame["choices"])
        assert output_text == expected_text
        assert frames[0]["prompt_token_ids"] == (None if echo else [7, 9])
        assert frames[0]["usage"]["prompt_tokens"] == 2
        assert sum(chunk == b"data: [DONE]\n\n" for chunk in chunks) == 1
        assert seen == ([8200, 8100, 8200] if local_result == "miss" else [8200])
        assert_no_active_requests(scheduler)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream,echo,chat,token_budget",
    [
        pytest.param(False, None, False, {}, id="json-completion-default"),
        pytest.param(True, None, True, {"max_tokens": None}, id="sse-chat-null"),
        pytest.param(False, None, True, {"max_tokens": 32, "max_completion_tokens": 64}, id="json-chat-both-limits"),
        pytest.param(True, False, True, {"max_completion_tokens": 64}, id="sse-chat-echo-false"),
        pytest.param(True, True, False, {"max_tokens": 64}, id="sse-completion-echo"),
        pytest.param(False, True, True, {"max_tokens": 64}, id="json-chat-echo"),
    ],
)
async def test_admission_miss_runs_d_p_d_with_original_request(monkeypatch, stream, echo, chat, token_budget):
    """A local miss must retry P/D with the original conversation and token limits."""
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    seen = []
    streams: list[Frames] = []
    payload = {"cache_salt": "same-history", "stream": stream, "vllm_xargs": {"other_option": 3}, **token_budget}
    if echo is not None:
        payload["echo"] = echo
    if chat:
        payload["messages"] = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "previous"},
            {"role": "user", "content": "followup"},
        ]
        if echo:
            payload["messages"].append({"role": "assistant", "content": "prefix "})
            payload.update(continue_final_message=True, add_generation_prompt=False)
    else:
        payload["prompt"] = [7, 9, 11, 13]
    original = copy.deepcopy(payload)

    def backend(request):
        body = json.loads(request.content)
        seen.append((request.url.port, dict(request.headers), body))
        miss = len(seen) == 1
        if request.url.port == 8100:
            assert all(s.closed for s in streams), "D stream must close before P starts"
            return httpx.Response(
                200,
                json={
                    "choices": [{"text": "ignored P token"}],
                    "kv_transfer_params": {"remote_engine_id": "fresh", "remote_block_ids": [1]},
                    "usage": {"prompt_tokens_details": {"cached_tokens": 128}},
                },
            )
        content = "" if miss else ("prefix " if echo else "") + "answer"
        result: dict[str, Any] = {
            "choices": [
                {
                    ("delta" if stream else "message") if chat else "text": {"content": content} if chat else content,
                    "token_ids": [] if miss else [25],
                    "finish_reason": "stop",
                    "stop_reason": -1 if miss else None,
                }
            ],
            "usage": {"completion_tokens": 0 if miss else 1},
        }
        if stream:
            events = [result]
            if echo:
                if miss:
                    events.insert(0, {"choices": [{"text": "prefix ", "prompt_token_ids": [7, 9, 11, 13]}]})
                else:
                    result["choices"][0]["prompt_token_ids"] = [7, 9, 11, 13]
            frames = Frames(events)
            streams.append(frames)
            return httpx.Response(200, stream=frames)
        return httpx.Response(200, json=result)

    async with mock_backends(monkeypatch, scheduler, backend=backend):
        response = await proxy.handle_completions_impl(
            "/chat/completions" if chat else "/completions",
            FakeRequest({"X-Session-ID": "session-1", "X-Request-Id": "fallback-trace"}, payload),
        )
        chunks = [chunk async for chunk in response.body_iterator]
        result = json.loads(chunks[0][6:] if stream else chunks[0])
        assert [port for port, _, _ in seen] == [8200, 8100, 8200]
        output_choice = result["choices"][0]
        output_text = output_choice["delta" if stream else "message"]["content"] if chat else output_choice["text"]
        assert output_text == ("prefix answer" if echo else "answer")
        for port, headers, body in seen:
            assert headers["x-request-id"] == "fallback-trace"
            assert body.get("prompt") == original.get("prompt")
            assert body.get("messages") == original.get("messages")
            assert body["cache_salt"] == original["cache_salt"]
            assert body["vllm_xargs"]["other_option"] == 3
            assert ("echo" in body) == ("echo" in original)
            if "echo" in original:
                assert body["echo"] is original["echo"]
            if port == 8200:
                assert headers["x-data-parallel-rank"] == "0"
                assert {
                    name: body[name] for name in ("max_tokens", "max_completion_tokens") if name in body
                } == token_budget
        assert seen[0][2]["vllm_xargs"]["require_decoder_cache_hit"] == 1
        assert all("require_decoder_cache_hit" not in row[2]["vllm_xargs"] for row in seen[1:])
        metrics = result["proxy_metrics"]
        assert metrics["initial_route"] == "decoder_local"
        assert metrics["final_route"] == "pd"
        assert metrics["admission_fallback"] is True
        assert metrics["fallback_reason"] == "decoder_cache_miss"
        assert metrics["recovery_count"] == 1
        assert metrics["decoder_engine_epoch"] == "decoder-test-epoch"
        assert metrics["cached_tokens_source"] == "prefiller"
        assert scheduler.request_num == 0
        assert all(s.active_tokens == 0 for s in scheduler.decoders.values())
        assert all(s.active_kv_cache == 0 for s in scheduler.prefillers.values())
        assert scheduler.session_affinities["session-1"].turn_count == 2
        assert all(s.closed for s in streams)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["decoder_cache_miss", "-1"])
async def test_pd_preserves_user_stop_string(monkeypatch, stop):
    async with mock_backends(monkeypatch, make_scheduler()):
        choice = {"text": "done", "finish_reason": "stop", "stop_reason": stop}

        async def decode(client, endpoint, req_data, **kwargs):
            assert req_data["stop"] == [stop]
            yield json.dumps({"choices": [choice]}).encode()

        monkeypatch.setattr(proxy, "stream_service_response", decode)
        response, result = await consume_proxy_response(FakeRequest(payload={"prompt": "hello", "stop": [stop]}))
        assert response.status_code == 200
        assert result["proxy_metrics"]["final_route"] == "pd"
        assert result["choices"] == [choice]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream,warm,signal", [(False, False, -1), (True, True, -1), (False, False, "recomputed")])
async def test_pd_retries_only_on_legacy_recompute(monkeypatch, stream, warm, signal):
    scheduler = make_dp4_scheduler()
    if warm:
        bind_and_finish_first_turn(scheduler)
    ports = []

    def backend(request):
        ports.append(request.url.port)
        if request.url.port == 8100:
            return httpx.Response(
                200, json={"kv_transfer_params": {"remote_engine_id": "fresh", "remote_block_ids": [1]}}
            )
        retry_succeeded = signal == "recomputed" and ports.count(8200) == 2
        choice = {"text": "answer" if retry_succeeded else "", "stop_reason": None if retry_succeeded else signal}
        result = {"choices": [choice]}
        return httpx.Response(200, stream=Frames([result])) if stream else httpx.Response(200, json=result)

    async with mock_backends(monkeypatch, scheduler, backend=backend):
        response = await proxy.handle_completions_impl(
            "/completions", FakeRequest({"X-Session-ID": "session-1"}, {"prompt": "follow-up", "stream": stream})
        )
        chunks = [chunk async for chunk in response.body_iterator]
        result = json.loads(chunks[-1][6:] if stream else b"".join(chunks))
        if signal == "recomputed":
            assert result["choices"][0]["text"] == "answer"
            assert result["proxy_metrics"]["recovery_count"] == 1
            assert ports == [8100, 8200, 8100, 8200]
        else:
            assert result["error"]["code"] == "invalid_decoder_cache_miss"
            assert ports == ([8200, 8100, 8200] if warm else [8100, 8200])
        assert_no_active_requests(scheduler)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prior",
    [
        pytest.param({"text": "partial"}, id="text"),
        pytest.param({"token_ids": [42]}, id="token-ids"),
        pytest.param({"delta": {"reasoning": "thinking"}}, id="reasoning"),
        pytest.param({"delta": {"tool_calls": [{"id": "call1"}]}}, id="tool-calls"),
    ],
)
async def test_cache_loss_after_output_never_replays(monkeypatch, prior):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    async with mock_backends(monkeypatch, scheduler) as (_, seen):
        closed = []

        async def decode_stream(*args, **kwargs):
            try:
                yield {"choices": [prior]}
                yield {"choices": [{"text": "", "stop_reason": -2}]}
            finally:
                closed.append(True)

        monkeypatch.setattr(proxy, "stream_service_response", decode_stream)
        response = await proxy.handle_completions_impl(
            "/completions",
            FakeRequest(
                {"X-Session-ID": "session-1"},
                {"prompt": [1, 2], "stream": True},
            ),
        )
        chunks = [c async for c in response.body_iterator]
        assert len(chunks) == 2
        assert json.loads(chunks[0][6:])["choices"] == [prior]
        assert json.loads(chunks[1][6:])["error"]["code"] == "decoder_cache_lost_after_output"
        assert not seen  # No P call after the injected D stream.
        assert closed == [True]
        assert scheduler.request_num == 0
        assert scheduler.session_affinities["session-1"].turn_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream,failure",
    [
        (False, "no_prefiller"),
        (False, "http_503"),
        (False, "missing_transfer"),
        (True, "missing_transfer"),
        (False, "decode_503"),
        (True, "decode_503"),
    ],
)
async def test_admission_fallback_failure_returns_error_and_releases_once(monkeypatch, stream, failure):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    seen = []

    def backend(request):
        seen.append(request.url.port)
        if request.url.port == 8100:
            if failure == "http_503":
                return httpx.Response(503, json={"error": "injected P unavailable"})
            return httpx.Response(
                200,
                json=(
                    {}
                    if failure == "missing_transfer"
                    else {"kv_transfer_params": {"remote_engine_id": "fresh", "remote_block_ids": [1]}}
                ),
            )
        if failure == "decode_503" and len(seen) == 3:
            return httpx.Response(503, json={"error": "injected fallback D unavailable"})
        miss = {"choices": [{"text": "", "token_ids": [], "finish_reason": "stop", "stop_reason": -1}]}
        return httpx.Response(200, stream=Frames([miss])) if stream else httpx.Response(200, json=miss)

    async with mock_backends(monkeypatch, scheduler, backend=backend):
        if failure == "no_prefiller":
            scheduler.remove_instances(proxy.ServerRole.PREFILL, [("127.0.0.1", 8100)])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client:
            response = await client.post(
                "/v1/completions",
                headers={"X-Session-ID": "session-1"},
                json={"prompt": [7, 9, 11], "max_tokens": 16, "stream": stream},
            )
        raw = response.text
        assert response.status_code == (200 if stream else 502)
        events = (
            [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
            if stream
            else [json.loads(raw)]
        )
        if failure == "decode_503":
            assert events[0]["error"]["type"] == "proxy_stream_error"
        else:
            assert events[0]["error"]["code"] == (
                "missing_prefiller_kv_transfer"
                if failure == "missing_transfer"
                else "decoder_cache_miss_fallback_failed"
            )
        assert seen == (
            [8200] if failure == "no_prefiller" else [8200, 8100, 8200] if failure == "decode_503" else [8200, 8100]
        )
        assert_no_active_requests(scheduler)
        assert scheduler.session_affinities["session-1"].turn_count == 1


@pytest.mark.asyncio
async def test_unconsumed_nonstream_response_finalizes_once(monkeypatch):
    scheduler = make_dp4_scheduler()
    async with mock_backends(monkeypatch, scheduler) as (runtime, _):
        finished = []
        schedule = runtime.schedule

        async def record_finish(method, *args, **kwargs):
            if method in {"finish_request", "finish_session"}:
                finished.append(method)
            return await schedule(method, *args, **kwargs)

        monkeypatch.setattr(runtime, "schedule", record_finish)
        response = await proxy.handle_completions_impl("/completions", FakeRequest({"X-Session-ID": "undelivered"}))
        assert response.status_code == 200
        assert scheduler.request_num == 1
        assert scheduler.healthcheck()["in_flight_sessions"] == 1
        await response.finalize()
        await response.finalize()
        assert finished.count("finish_request") == 1
        assert finished.count("finish_session") == 1
        assert scheduler.request_num == 0
        assert not scheduler.session_affinities
        assert all(server.active_tokens == 0 for server in scheduler.decoders.values())
        assert all(server.active_kv_cache == 0 for server in scheduler.prefillers.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["prefill", "decoder_open", "fallback_prefill"])
async def test_disconnect_waits_for_assignment_cleanup(monkeypatch, stage):
    scheduler = make_dp4_scheduler()
    async with mock_backends(monkeypatch, scheduler) as (runtime, _):
        entered = asyncio.Event()
        disconnect = asyncio.Event()
        closed = []
        finished = []
        schedule = runtime.schedule

        async def record_finish(method, *args, **kwargs):
            if method in {"finish_request", "finish_session"}:
                finished.append(method)
            return await schedule(method, *args, **kwargs)

        monkeypatch.setattr(runtime, "schedule", record_finish)

        class Request(FakeRequest):
            async def receive(self):
                await disconnect.wait()
                return {"type": "http.disconnect"}

        async def prefill(*args, **kwargs):
            try:
                entered.set()
                await asyncio.Event().wait()
            finally:
                closed.append("prefill")

        async def decode(*args, **kwargs):
            try:
                entered.set()
                await asyncio.Event().wait()
                yield b"unreachable"
            finally:
                closed.append("decoder_open")

        if stage == "fallback_prefill":
            bind_and_finish_first_turn(scheduler, "cancel-while-assigning")

            async def miss(*args, **kwargs):
                yield b'{"choices":[{"text":"","stop_reason":-1}]}'

            monkeypatch.setattr(proxy, "stream_service_response", miss)
        if stage != "decoder_open":
            monkeypatch.setattr(proxy, "send_request_to_service", prefill)
        else:
            monkeypatch.setattr(proxy, "stream_service_response", decode)
        request = Request(
            {"X-Session-ID": "cancel-while-assigning"},
            {"prompt": [1, 2, 3], "stream": stage != "fallback_prefill", "max_tokens": 4},
        )
        wrapped = proxy.with_cancellation(lambda request: proxy.handle_completions_impl("/completions", request))
        task = asyncio.create_task(wrapped(request=request))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            assert scheduler.healthcheck()["request_num"] == 1
            disconnect.set()
            await asyncio.wait_for(task, 1)
            assert closed == ["decoder_open" if stage == "decoder_open" else "prefill"]
            assert finished.count("finish_request") == 1
            assert finished.count("finish_session") == 1
            assert scheduler.healthcheck()["request_num"] == 0
            assert scheduler.healthcheck()["in_flight_sessions"] == 0
            assert all(x.active_tokens == 0 for x in scheduler.decoders.values())
            assert all(x.active_kv_cache == 0 for x in scheduler.prefillers.values())
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_chunked_request_body_not_consumed_by_disconnect_listener(monkeypatch):
    scheduler = make_dp4_scheduler()
    async with mock_backends(monkeypatch, scheduler) as (_, seen):
        raw_payload = b'{"model":"test","prompt":"chunked-long-prompt","max_tokens":4,"stream":false}'
        fragments = [raw_payload[:14], raw_payload[14:33], raw_payload[33:56], raw_payload[56:]]

        async def chunked_stream():
            for fragment in fragments:
                await asyncio.sleep(0)
                yield fragment

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client:
            response = await asyncio.wait_for(
                client.post(
                    "/v1/completions",
                    headers={"Content-Type": "application/json", "X-Session-ID": "chunked-session"},
                    content=chunked_stream(),
                ),
                timeout=1.0,
            )
        assert response.status_code == 200
        assert seen
        assert all(body["prompt"] == "chunked-long-prompt" for _, _, body in seen)
        assert scheduler.request_num == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0


@pytest.mark.asyncio
async def test_disconnect_during_upload_aborts_before_handler():
    messages = iter(
        [
            {"type": "http.request", "body": b'{"prompt":', "more_body": True},
            {"type": "http.disconnect"},
        ]
    )

    async def receive():
        return next(messages)

    @proxy.with_cancellation
    async def handler(request):
        pytest.fail("An incomplete upload reached the handler")

    request = proxy.Request({"type": "http", "method": "POST", "headers": []}, receive)
    assert await asyncio.wait_for(handler(request=request), 1) is None


@pytest.mark.parametrize("chunk_size", [1, 65536])
def test_sse_frames_handle_fragmented_and_coalesced_events(chunk_size):
    payload = ': heartbeat\n\ndata: {"text":\r\ndata: "中文"}\r\n\r\ndata: [DONE]\n\n'.encode()
    parser = proxy.SSEFramer()
    frames = []
    for offset in range(0, len(payload), chunk_size):
        frames.extend(parser.feed(payload[offset : offset + chunk_size]))
    parser.finish()
    assert frames == [{"text": "中文"}, proxy.SSE_DONE]


@pytest.mark.parametrize(
    "payload", [b'data: {"x":1}', b'data: {"x":1}\n\n', b"data: notjson\n\n", b"data:[DONE]\n\ndata:{}\n\n"]
)
def test_sse_rejects_incomplete_or_invalid_streams(payload):
    parser = proxy.SSEFramer()
    with pytest.raises(ValueError):
        parser.feed(payload)
        parser.finish()


def test_sse_size_limit_applies_per_event_not_http_chunk():
    parser = proxy.SSEFramer(limit=32)
    frames = parser.feed(b'data: {"x":1}\n\n' * 100 + b"data: [DONE]\n\n")
    parser.finish()
    assert len(frames) == 101
    with pytest.raises(ValueError, match="size limit"):
        proxy.SSEFramer(limit=32).feed(b"data: " + b"x" * 33)


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [False, True], ids=["completion", "chat"])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize(
    "body,error_code",
    [
        pytest.param(b"", "decode_backend_incomplete", id="empty"),
        pytest.param(b'{"choices":[', "decode_backend_incomplete", id="truncated"),
        pytest.param(proxy.SSE_DONE, "decode_backend_incomplete", id="sse-done"),
        pytest.param(b'{"choices":[]}', "decode_backend_incomplete", id="no-choice"),
        pytest.param(b'{"choices":"oops"}', "decode_backend_incomplete", id="invalid-choices"),
        pytest.param(b'{"choices":[null]}', "decode_backend_incomplete", id="null-choice"),
        pytest.param(b'{"choices":[{}]}', "decode_backend_incomplete", id="empty-choice"),
        pytest.param(b'{"choices":[{"index":0}]}', "decode_backend_incomplete", id="missing-output"),
        pytest.param(b'{"error":{"code":"backend_failure"}}', "backend_failure", id="backend-error"),
        pytest.param(
            b'{"error":{"code":"backend_failure"},"choices":[{"stop_reason":-1}]}',
            "backend_failure",
            id="error-before-fallback",
        ),
    ],
)
async def test_failed_nonstream_decode_does_not_advance_session(monkeypatch, chat, warm, body, error_code):
    scheduler = make_dp4_scheduler()
    if warm:
        bind_and_finish_first_turn(scheduler)
    ports = []

    def backend(request):
        ports.append(request.url.port)
        if request.url.port == 8100:
            return httpx.Response(200, json={"kv_transfer_params": {"remote_block_ids": [1]}})
        return httpx.Response(200, content=body)

    async with (
        mock_backends(monkeypatch, scheduler, backend=backend),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client,
    ):
        path = "/v1/chat/completions" if chat else "/v1/completions"
        payload: dict[str, Any] = {"messages": [{"role": "user", "content": "hello"}]} if chat else {"prompt": "hello"}
        response = await client.post(path, headers={"X-Session-ID": "session-1"}, json=payload)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == error_code
    assert ports == ([8200] if warm else [8100, 8200])
    assert_no_active_requests(scheduler)
    if warm:
        assert scheduler.session_affinities["session-1"].turn_count == 1
    else:
        assert "session-1" not in scheduler.session_affinities


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", [False, True], ids=["empty-text", "tool-call"])
async def test_nonstream_accepts_empty_text_or_chat_tool_call(monkeypatch, chat):
    scheduler = make_dp4_scheduler()
    payload: dict[str, Any]
    choice: dict[str, Any]
    if chat:
        api = "/chat/completions"
        payload = {"messages": [{"role": "user", "content": "hello"}]}
        tool = {"id": "call1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        choice = {"message": {"role": "assistant", "content": None, "tool_calls": [tool]}}
    else:
        api = "/completions"
        payload = {"prompt": "hello"}
        choice = {"text": ""}

    async def decode(*args, **kwargs):
        yield json.dumps({"choices": [choice]}).encode()

    async with mock_backends(monkeypatch, scheduler):
        monkeypatch.setattr(proxy, "stream_service_response", decode)
        response = await proxy.handle_completions_impl(api, FakeRequest({"X-Session-ID": "session-1"}, payload))
        result = json.loads(b"".join([chunk async for chunk in response.body_iterator]))
    assert response.status_code == 200
    assert result["choices"] == [choice]
    assert scheduler.session_affinities["session-1"].turn_count == 1
    assert_no_active_requests(scheduler)


@pytest.mark.asyncio
async def test_backend_sse_error_keeps_first_turn_cold(monkeypatch):
    scheduler = make_scheduler()
    async with mock_backends(monkeypatch, scheduler):
        error = {"message": "backend generation failed", "type": "server_error"}

        async def failed_stream(*args, **kwargs):
            yield {"error": error}
            yield proxy.SSE_DONE

        monkeypatch.setattr(proxy, "stream_service_response", failed_stream)
        request = FakeRequest({"X-Session-ID": "session-1"}, {"prompt": "hello", "stream": True})
        response = await proxy.handle_completions_impl("/completions", request)
        event, done = [chunk async for chunk in response.body_iterator]
        assert json.loads(event[6:])["error"] == error
        assert done == proxy.SSE_DONE
        assert scheduler.reserve_session("session-1", 60)["status"] == "cold"


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", [b"", b'data: {"choices":', b"data: invalid-json\n\n"])
async def test_broken_stream_reports_failure_and_releases_session(monkeypatch, tail):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    closed = []
    calls = []

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"text":"hello"}]}\n\n'
            yield tail

        async def aclose(self):
            closed.append(True)

    def backend(request):
        calls.append(request)
        return httpx.Response(200, stream=BrokenStream())

    async with mock_backends(monkeypatch, scheduler, backend=backend):
        response = await proxy.handle_completions_impl(
            "/completions",
            FakeRequest(
                {"X-Session-ID": "session-1"},
                {"prompt": [1, 2, 3], "max_tokens": 4, "stream": True},
            ),
        )
        events = [json.loads(chunk[6:]) async for chunk in response.body_iterator]
        assert events[0]["choices"][0]["text"] == "hello"
        assert events[-1]["error"]["type"] == "proxy_stream_error"
        assert [request.url.port for request in calls] == [8200]
        assert closed == [True]
        assert scheduler.healthcheck()["request_num"] == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
        assert scheduler.session_affinities["session-1"].turn_count == 1
        assert all(server.active_tokens == 0 for server in scheduler.decoders.values())


def unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def running_proxy(tmp_path, launch_mode: str, workers: int):
    port = unused_port()
    cwd = REPO_ROOT
    script = PROXY_SCRIPT
    module = PROXY_MODULE
    if launch_mode.startswith("isolated-"):
        cwd = tmp_path / "standalone"
        cwd.mkdir()
        script = cwd / PROXY_SCRIPT.name
        shutil.copyfile(PROXY_SCRIPT, script)
        module = script.stem
        launch_mode = launch_mode.removeprefix("isolated-")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    command = [sys.executable]
    command.extend([str(script)] if launch_mode == "script" else ["-m", module])
    command.extend(
        [
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--prefiller-ports",
            "19001",
            "--decoder-ports",
            "19002",
            "--workers",
            str(workers),
            "--decoder-data-parallel-size",
            "4",
            "--decoder-engine-epoch",
            "startup-test",
            "--enable-decoder-append-prefill",
        ]
    )
    with (tmp_path / f"{launch_mode}-{workers}.log").open("w+") as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=log, start_new_session=True)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=1.0) as client:
                deadline = time.monotonic() + 20.0
                while time.monotonic() < deadline:
                    assert process.poll() is None, log.read()
                    try:
                        if client.get("/healthcheck").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.1)
                else:
                    log.seek(0)
                    pytest.fail(f"Proxy startup timed out:\n{log.read()}")
                yield client, port
        finally:
            # The new process group contains only this fixture's proxy and workers.
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)


@pytest.mark.parametrize("module", [proxy, base_proxy])
def test_manager_config_uses_private_directory_and_owner_only_file(monkeypatch, tmp_path, module):
    monkeypatch.setattr(module.tempfile, "gettempdir", lambda: str(tmp_path))
    authkey = b"test-manager-authkey"
    port = 18765
    try:
        module.write_manager_config(port, "127.0.0.1", 19765, authkey)
        path = module.manager_config_path(port)
        if os.name != "nt":
            assert path.parent.stat().st_mode & 0o777 == 0o700
            assert path.stat().st_mode & 0o777 == 0o600
        assert module.read_manager_config(port) == {
            "host": "127.0.0.1",
            "port": 19765,
            "authkey": base64.b64encode(authkey).decode("ascii"),
        }
    finally:
        module.cleanup_manager_config(port)


@pytest.mark.skipif(os.name == "nt", reason="symlink directory permissions are POSIX-specific")
@pytest.mark.parametrize("module", [proxy, base_proxy])
def test_manager_config_rejects_symlinked_runtime_directory(monkeypatch, tmp_path, module):
    monkeypatch.setattr(module.tempfile, "gettempdir", lambda: str(tmp_path))
    target = tmp_path / "attacker-dir"
    target.mkdir()
    (tmp_path / f"vllm_lb_proxy_manager_{os.getuid()}").symlink_to(target, target_is_directory=True)
    with pytest.raises(RuntimeError, match="unsafe manager config directory"):
        module.write_manager_config(18766, "127.0.0.1", 19766, b"secret")
    assert list(target.iterdir()) == []


@pytest.mark.parametrize("launch_mode", ["script", "isolated-module"])
def test_proxy_entrypoint_starts_with_its_own_scheduler(tmp_path, launch_mode):
    with running_proxy(tmp_path, launch_mode, workers=1) as (client, _):
        health = client.get("/healthcheck").json()
        assert health["decoder_data_parallel_size"] == 4
        assert health["decoder_engine_epoch"] == "startup-test"
        assert health["request_num"] == 0
        assert health["active_sessions"] == 0


@pytest.mark.parametrize("launch_mode", ["module", "isolated-script"])
def test_multiple_workers_share_session_owner_and_busy_guard(tmp_path, launch_mode):
    with running_proxy(tmp_path, launch_mode, workers=2) as (client, port):
        manager = proxy.connect_shared_scheduler(port)
        assert manager.reserve_session("shared-session", 60)["status"] == "cold"
        owner = manager.reserve_decoder("0.0.0.0:19002", 10, dp_rank=3)
        manager.bind_session_decoder("shared-session", owner["key"], owner["dp_rank"])
        manager.finish_session("shared-session", True)
        manager.release_decoder(owner["key"], 10)
        assert manager.reserve_session("shared-session", 60)["decoder_dp_rank"] == 3
        response = client.post(
            "/v1/completions", headers={"X-Session-ID": "shared-session"}, json={"prompt": "follow-up", "max_tokens": 1}
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "session_busy"
        manager.finish_session("shared-session", False)
        assert manager.healthcheck()["active_sessions"] == 1
        removed = client.post("/instances/remove", json={"type": "decode", "instances": ["127.0.0.1:19002"]})
        assert removed.status_code == 200
        assert manager.healthcheck()["decode_instances"] == manager.healthcheck()["active_sessions"] == 0


def test_foreign_role_preserves_prefill_priority_during_drain():
    scheduler = proxy.SharedProxyScheduler(
        [("127.0.0.1", 8100), ("127.0.0.1", 8101), ("127.0.0.1", 8102)], [("127.0.0.1", 8200)]
    )
    # Simulate the same str enum imported under a different module name.
    role = base_proxy.ServerRole.PREFILL
    assert role is not proxy.ServerRole.PREFILL
    busy = scheduler.begin_request(100.0)
    assert scheduler.remove_instances(role, [("127.0.0.1", 8102)])
    following = scheduler.begin_request(1.0)
    assert following["key"] != busy["key"]
    assert following["port"] == 8101


def test_foreign_role_preserves_prefill_affinity():
    scheduler = proxy.SharedProxyScheduler([("127.0.0.1", 8100), ("127.0.0.1", 8101)], [("127.0.0.1", 8200)])
    role = base_proxy.ServerRole.PREFILL
    first = scheduler._pick_server(role, 100.0, kv_cache=True, affinity_key="conversation")
    second = scheduler._pick_server(role, 1.0, kv_cache=True, affinity_key="conversation")
    assert second["key"] == first["key"]


def test_releasing_more_decoder_load_than_tracked_clamps_active_tokens():
    """A decoder load released twice must not leave a negative balance behind."""
    scheduler = make_scheduler()
    decoder = scheduler.pick_decoder(100.0)

    scheduler.release_decoder(decoder["key"], 100.0)
    scheduler.release_decoder(decoder["key"], 100.0)

    assert scheduler.decoders[decoder["key"]].active_tokens == 0.0


def test_releasing_more_decoder_load_than_tracked_is_logged(caplog):
    """The clamp hides an over-release from the balance, so the log has to report it."""
    scheduler = make_scheduler()
    decoder = scheduler.pick_decoder(100.0)

    with caplog.at_level(logging.WARNING, logger=proxy.logger.name):
        scheduler.release_decoder(decoder["key"], 100.0)
        assert not caplog.records
        scheduler.release_decoder(decoder["key"], 100.0)

    assert len(caplog.records) == 1
    assert "more load than it holds" in caplog.records[0].getMessage()
