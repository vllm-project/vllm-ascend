# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU contract and process-startup tests for the Decoder Append-Prefill proxy."""

import argparse
import asyncio
import contextlib
import copy
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any

import httpx
import pytest

from examples.disaggregated_prefill_v1 import decoder_append_prefill_proxy_server as proxy
from examples.disaggregated_prefill_v1 import load_balance_proxy_server_example as base_proxy

REPO_ROOT = Path(__file__).resolve().parents[3]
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


@pytest.mark.asyncio
async def test_entrypoints_keep_configuration_and_runtime_state_separate(monkeypatch):
    base_scheduler = base_proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 8300), ("127.0.0.1", 8301)],
        decoder_instances=[("127.0.0.1", 8400)],
    )
    append_scheduler = make_dp4_scheduler()
    base_args = argparse.Namespace(workers=1, enable_prefill_affinity=True)
    append_args = argparse.Namespace(
        workers=1, enable_decoder_append_prefill=True, enable_prefill_affinity=False, session_affinity_ttl=60.0
    )
    for module, args, scheduler in (
        (base_proxy, base_args, base_scheduler),
        (proxy, append_args, append_scheduler),
    ):
        monkeypatch.setattr(module, "global_args", args)
        monkeypatch.setattr(module, "shared_scheduler", scheduler)
        monkeypatch.setattr(module, "runtime", None)

    async with base_proxy.lifespan(base_proxy.app):
        base_runtime = base_proxy.get_runtime()
        async with proxy.lifespan(proxy.app):
            append_runtime = proxy.get_runtime()
            assert base_proxy.get_global_args() is base_args
            assert proxy.get_global_args() is append_args
            assert base_runtime is not append_runtime
            assert base_runtime.scheduler is base_scheduler
            assert append_runtime.scheduler is append_scheduler
            assert base_proxy.app is not proxy.app

            decoder_key = bind_and_finish_first_turn(append_scheduler)
            route = await proxy.plan_request_route(FakeRequest({"X-Session-ID": "session-1"}), {})
            assert route.pinned_decoder_key == decoder_key
            assert route.pinned_decoder_dp_rank == 0
            append_scheduler.finish_session("session-1", True)

            first = base_scheduler.begin_request(10.0, affinity_key="original-proxy-session")
            base_scheduler.finish_request(first["key"], 10.0, None, 0.0, release_prefill_kv=True)
            second = base_scheduler.begin_request(20.0, affinity_key="original-proxy-session")
            assert second["key"] == first["key"]
            assert base_scheduler.request_num == 1
            assert base_scheduler.prefillers[second["key"]].active_kv_cache == 20.0
            assert append_scheduler.request_num == 0
            base_scheduler.finish_request(second["key"], 20.0, None, 0.0, release_prefill_kv=True)
            base_clients = [client for clients in base_runtime._clients.values() for client in clients.values()]
            append_clients = [client for clients in append_runtime._clients.values() for client in clients.values()]

        assert proxy.runtime is None
        assert all(client.is_closed for client in append_clients)
        assert base_proxy.get_runtime() is base_runtime
        assert all(not client.is_closed for client in base_clients)

    assert base_proxy.runtime is None
    assert all(client.is_closed for client in base_clients)


def bind_and_finish_first_turn(scheduler, session_id="session-1"):
    reservation = scheduler.reserve_session(session_id, 60.0)
    assert reservation["status"] == "cold"
    decoder = scheduler.pick_decoder(10.0)
    scheduler.bind_session_decoder(session_id, decoder["key"])
    scheduler.finish_session(session_id, True)
    scheduler.release_decoder(decoder["key"], 10.0)
    return decoder["key"]


def test_session_affinity_lifecycle_and_busy_guard():
    scheduler = make_scheduler()

    cold = scheduler.reserve_session("session-1", 60.0)
    assert cold == {"status": "cold", "decoder_key": None, "turn_count": 0}
    assert scheduler.reserve_session("session-1", 60.0) == {"status": "busy"}

    decoder = scheduler.pick_decoder(10.0)
    scheduler.bind_session_decoder("session-1", decoder["key"])
    scheduler.finish_session("session-1", True)
    scheduler.release_decoder(decoder["key"], 10.0)

    warm = scheduler.reserve_session("session-1", 60.0)
    assert warm["status"] == "warm"
    assert warm["decoder_key"] == decoder["key"]
    assert warm["turn_count"] == 1
    scheduler.finish_session("session-1", False)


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


def test_decoder_local_request_has_symmetric_load_accounting():
    scheduler = make_scheduler()
    decoder_key = bind_and_finish_first_turn(scheduler)

    scheduler.begin_decoder_request(decoder_key, 25.0)
    assert scheduler.request_num == 1
    assert scheduler.decoders[decoder_key].active_tokens == 25.0

    scheduler.finish_request(None, 0.0, decoder_key, 25.0, release_prefill_kv=False)
    assert scheduler.request_num == 0
    assert scheduler.decoders[decoder_key].active_tokens == 0.0


def make_dp4_scheduler(epoch="decoder-test-epoch"):
    return proxy.SharedProxyScheduler(
        prefiller_instances=[("127.0.0.1", 8100)],
        decoder_instances=[("127.0.0.1", 8200)],
        decoder_data_parallel_size=4,
        decoder_engine_epoch=epoch,
    )


def test_dp_rank_round_robin_and_affinity_survives_other_sessions():
    scheduler = make_dp4_scheduler()
    for index in range(6):
        session = f"session-{index}"
        assert scheduler.reserve_session(session, 60)["status"] == "cold"
        decoder = scheduler.pick_decoder(10)
        assert decoder["dp_rank"] == index % 4
        scheduler.bind_session_decoder(session, decoder["key"], decoder["dp_rank"])
        scheduler.finish_session(session, True)
        scheduler.release_decoder(decoder["key"], 10)
    for index in range(6):
        reservation = scheduler.reserve_session(f"session-{index}", 60)
        assert reservation["decoder_dp_rank"] == index % 4
    assert scheduler.healthcheck()["affinity_kind"] == "proxy_hint_no_backend_lease"


def test_proxy_restart_does_not_retain_session_affinity():
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    assert scheduler.reserve_session("session-1", 60)["status"] == "warm"

    restarted = make_dp4_scheduler()
    assert restarted.healthcheck()["active_sessions"] == 0
    assert restarted.reserve_session("session-1", 60)["status"] == "cold"


def test_rank_validation_has_no_load_side_effect():
    scheduler = make_dp4_scheduler()
    key = next(iter(scheduler.decoders))
    for invalid in (-1, 4):
        with pytest.raises(ValueError, match="outside configured DP size"):
            scheduler.begin_decoder_request(key, 10, invalid)
    assert scheduler.request_num == 0
    assert scheduler.decoders[key].active_tokens == 0
    with pytest.raises(ValueError):
        proxy.SharedProxyScheduler([], [], decoder_data_parallel_size=0)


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


def install_mock_backends(monkeypatch, scheduler, enabled=True, prefill_affinity=False):
    seen = []

    def backend(request):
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
    transport = httpx.MockTransport(backend)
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
            enable_decoder_append_prefill=enabled,
            enable_prefill_affinity=prefill_affinity,
            session_affinity_ttl=60.0,
            max_retries=1,
            retry_delay=0.0,
        ),
    )
    return runtime, seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "enabled,stream,chat",
    [
        pytest.param(False, False, False, id="disabled-json-completion"),
        pytest.param(False, True, True, id="disabled-sse-chat"),
        pytest.param(True, False, False, id="cold-json-completion"),
    ],
)
async def test_pd_forwards_echo_unchanged(monkeypatch, enabled, stream, chat):
    scheduler = make_dp4_scheduler()
    runtime, seen = install_mock_backends(monkeypatch, scheduler, enabled=enabled)
    payload = {"echo": True, "stream": stream, "max_tokens": 64}
    if chat:
        payload["messages"] = [{"role": "assistant", "content": "Existing assistant prefix"}]
        payload["continue_final_message"] = True
        payload["add_generation_prompt"] = False
    else:
        payload["prompt"] = "complete prompt"
    try:
        response = await proxy.handle_completions_impl(
            "/chat/completions" if chat else "/completions",
            FakeRequest({"X-Session-ID": "session-1"}, payload),
        )
        assert response.status_code == 200
        chunks = [chunk async for chunk in response.body_iterator]
        assert chunks
        result = json.loads(chunks[0][6:] if stream else chunks[0])
        assert "error" not in result
        assert [port for port, _, _ in seen] == [8100, 8200]
        assert all(body["echo"] is True for _, _, body in seen)
        assert scheduler.request_num == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
        assert len(scheduler.session_affinities) == int(enabled)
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
@pytest.mark.parametrize(
    "payload",
    [
        {"model": "test", "messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": "hello"}]},
        {"model": "test", "prompt": "no conversation identity"},
    ],
)
async def test_prefill_affinity_without_session_uses_base_identity(monkeypatch, payload):
    runtime, _ = install_mock_backends(monkeypatch, make_affinity_scheduler(), prefill_affinity=True)
    try:
        route = await proxy.plan_request_route(FakeRequest(), payload)
        assert route.mode is proxy.RouteMode.PD
        assert route.session_id is None
        assert route.prefill_affinity_key == base_proxy.conversation_affinity_key(payload)
        assert "user" not in payload
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_prefill_affinity_survives_local_miss_and_prefiller_removal(monkeypatch):
    scheduler = make_affinity_scheduler()
    payload = {"model": "test", "prompt": "complete history", "user": "overridden-user"}
    headers = {"X-Session-ID": "session-1"}
    key = base_proxy.conversation_affinity_key({**payload, "user": "session-1"})
    baseline = base_proxy.SharedProxyScheduler([("127.0.0.1", 8100), ("127.0.0.1", 8101)], [("127.0.0.1", 8200)])
    expected = baseline.begin_request(1.0, key)
    # Affinity must still choose the same P even when another P is less busy.
    scheduler.reserve_prefill_kv(1000.0, key)
    runtime, seen = install_mock_backends(monkeypatch, scheduler, prefill_affinity=True)
    try:
        cold, _ = await consume_proxy_response(FakeRequest(headers, payload))
        assert [port for port, _, _ in seen] == [expected["port"], 8200]
        assert all(body["user"] == "session-1" for _, _, body in seen)
        assert cold.headers["X-Decoder-DP-Rank"] == "0"
        seen.clear()
        warm, _ = await consume_proxy_response(FakeRequest(headers, payload))
        assert warm.headers["X-Proxy-Route"] == "decoder_local"
        assert [port for port, _, _ in seen] == [8200]

        decoder_key = next(iter(scheduler.decoders))
        await runtime._clients[proxy.ServerRole.DECODE][decoder_key].aclose()

        def decoder(request):
            body = json.loads(request.content)
            seen.append((request.url.port, dict(request.headers), body))
            miss = body.get("vllm_xargs", {}).get("require_decoder_cache_hit") == 1
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"text": "" if miss else "done", "stop_reason": "decoder_cache_miss" if miss else None}
                    ],
                    "usage": {"completion_tokens": 0 if miss else 1},
                },
            )

        runtime._clients[proxy.ServerRole.DECODE][decoder_key] = httpx.AsyncClient(
            base_url="http://127.0.0.1:8200/v1", transport=httpx.MockTransport(decoder)
        )
        seen.clear()
        _, result = await consume_proxy_response(FakeRequest(headers, payload))
        assert result["proxy_metrics"]["admission_fallback"] is True
        assert [port for port, _, _ in seen] == [8200, expected["port"], 8200]
        assert all(h["x-data-parallel-rank"] == "0" for port, h, _ in seen if port == 8200)
        assert scheduler.prefillers[expected["key"]].active_kv_cache == pytest.approx(1000.0)

        scheduler.release_prefill_kv(expected["key"], 1000.0)
        scheduler.remove_instances(proxy.ServerRole.PREFILL, [(expected["host"], expected["port"])])
        seen.clear()
        _, result = await consume_proxy_response(FakeRequest(headers, payload))
        remaining_port = next(iter(scheduler.prefillers.values())).port
        assert [port for port, _, _ in seen] == [8200, remaining_port, 8200]
        assert remaining_port != expected["port"]
        assert result["proxy_metrics"]["admission_fallback"] is True
        assert all(h["x-data-parallel-rank"] == "0" for port, h, _ in seen if port == 8200)
        assert scheduler.request_num == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
        assert all(server.active_kv_cache == 0 for server in scheduler.prefillers.values())
        assert all(server.active_tokens == 0 for server in scheduler.decoders.values())
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_cold_and_warm_local_send_only_trusted_decoder_rank(monkeypatch):
    scheduler = make_dp4_scheduler()
    runtime, seen = install_mock_backends(monkeypatch, scheduler)
    session_headers = {"X-Session-ID": "experiment-session", "X-data-parallel-rank": "99"}
    payload = {
        "prompt": "prefix and append",
        "kv_transfer_params": {"remote_engine_id": "expired-client-engine"},
    }
    try:
        cold, cold_body = await consume_proxy_response(FakeRequest(session_headers, payload))
        assert cold.headers["X-Proxy-Route"] == "pd"
        assert cold.headers["X-Decoder-DP-Rank"] == "0"
        assert cold.headers["X-Decoder-Engine-Epoch"] == "decoder-test-epoch"
        assert cold_body["usage"]["prompt_tokens_details"]["cached_tokens"] == 128
        warm_local, local_body = await consume_proxy_response(
            FakeRequest(
                {**session_headers},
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
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt,expected_route,expected_ports",
    [
        (["first prompt", "second prompt"], "pd", [8100, 8200]),
        ([[7, 9], [11, 13]], "pd", [8100, 8200]),
        ("single prompt", "decoder_local", [8200]),
        ([7, 9, 11, 13], "decoder_local", [8200]),
    ],
)
async def test_warm_session_batches_bypass_local_admission(monkeypatch, prompt, expected_route, expected_ports):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    runtime, seen = install_mock_backends(monkeypatch, scheduler)
    try:
        response, result = await consume_proxy_response(
            FakeRequest({"X-Session-ID": "session-1"}, {"prompt": prompt, "max_tokens": 4})
        )
        assert response.status_code == 200
        assert response.headers["X-Proxy-Route"] == expected_route
        assert result["proxy_metrics"]["initial_route"] == expected_route
        assert [port for port, _, _ in seen] == expected_ports
        assert all(body["prompt"] == prompt for _, _, body in seen)
        assert bool(seen[-1][2].get("vllm_xargs", {}).get("require_decoder_cache_hit")) == (
            expected_route == "decoder_local"
        )
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_all_cold_and_no_session_decode_legs_receive_round_robin_rank(monkeypatch):
    scheduler = make_dp4_scheduler()
    runtime, seen = install_mock_backends(monkeypatch, scheduler)
    try:
        responses = [await consume_proxy_response(FakeRequest({"X-Session-ID": f"s-{i}"})) for i in range(4)]
        assert [response.headers["X-Decoder-DP-Rank"] for response, _ in responses] == ["0", "1", "2", "3"]
        response, _ = await consume_proxy_response(FakeRequest({"X-data-parallel-rank": "3"}))
        assert response.headers["X-Decoder-DP-Rank"] == "0"
        assert [h["x-data-parallel-rank"] for port, h, _ in seen if port == 8200] == ["0", "1", "2", "3", "0"]
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_same_session_is_busy_while_first_response_unconsumed(monkeypatch):
    scheduler = make_dp4_scheduler()
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
    try:
        request = FakeRequest({"X-Session-ID": "one-at-a-time"})
        first = await proxy.handle_completions_impl("/completions", request)
        second = await proxy.handle_completions_impl("/completions", request)
        assert second.status_code == 409
        assert json.loads(second.body)["error"]["code"] == "session_busy"
        _ = [chunk async for chunk in first.body_iterator]
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_decoder_local_stream_preserves_empty_choice_usage_chunk(monkeypatch):
    scheduler = make_dp4_scheduler()
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
    try:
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
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_pd_recovery_preserves_legacy_route_and_cache_source(monkeypatch):
    scheduler = make_affinity_scheduler()
    payload = {"model": "test", "prompt": "complete prompt", "user": "original-user"}
    affinity_key = base_proxy.conversation_affinity_key(payload)
    concurrent_prefill_load = 1024.0
    prefiller_key = scheduler.reserve_prefill_kv(concurrent_prefill_load, affinity_key)["key"]
    prefiller_port = scheduler.prefillers[prefiller_key].port
    runtime, seen = install_mock_backends(monkeypatch, scheduler, prefill_affinity=True)
    try:
        decoder_key = next(iter(scheduler.decoders))
        decoder_client = runtime._clients[proxy.ServerRole.DECODE][decoder_key]
        await decoder_client.aclose()
        decoder_calls = []

        def backend(request):
            decoder_calls.append(request)
            recomputed = len(decoder_calls) == 1
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"text": "" if recomputed else "done", "stop_reason": "recomputed" if recomputed else None}
                    ],
                    "usage": {
                        "completion_tokens": 0 if recomputed else 1,
                        "prompt_tokens_details": {"cached_tokens": 999},
                    },
                },
            )

        runtime._clients[proxy.ServerRole.DECODE][decoder_key] = httpx.AsyncClient(
            base_url="http://127.0.0.1:8200/v1",
            transport=httpx.MockTransport(backend),
        )
        response, body = await consume_proxy_response(FakeRequest(payload=payload))
        assert response.headers["X-Proxy-Route"] == "pd"
        assert body["proxy_metrics"]["initial_route"] == "pd"
        assert body["proxy_metrics"]["final_route"] == "pd"
        assert body["proxy_metrics"]["recovered"] is True
        assert body["proxy_metrics"]["recovery_count"] == 1
        assert body["proxy_metrics"]["cached_tokens_source"] == "prefiller"
        assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == 128
        assert [request.headers["x-data-parallel-rank"] for request in decoder_calls] == ["0", "0"]
        assert [port for port, _, _ in seen] == [prefiller_port, prefiller_port]
        assert all(body["user"] == "original-user" for _, _, body in seen)
        assert scheduler.healthcheck()["request_num"] == 0
        assert scheduler.prefillers[prefiller_key].active_kv_cache == pytest.approx(concurrent_prefill_load)
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("has_output", [False, True])
@pytest.mark.parametrize("chat", [False, True])
async def test_decoder_local_recompute_signal_fails_without_prefiller_retry(monkeypatch, stream, has_output, chat):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
    seen = []
    streams = []

    def backend(request):
        seen.append(request.url.port)
        content = "partial" if has_output else ""
        choice: dict[str, Any] = {"message": {"content": content}} if chat else {"text": content}
        result = {"choices": [{**choice, "stop_reason": "recomputed"}]}
        if not stream:
            return httpx.Response(200, json=result)
        frames: list[dict[str, Any]] = []
        if has_output:
            prior: dict[str, Any] = {"delta": {"content": content}} if chat else {"text": content}
            frames.append({"choices": [prior]})
        frames.append({"choices": [{"stop_reason": "recomputed"}]})
        response_stream = Frames(frames)
        streams.append(response_stream)
        return httpx.Response(200, stream=response_stream)

    for clients in runtime._clients.values():
        for key, client in list(clients.items()):
            await client.aclose()
            clients[key] = httpx.AsyncClient(base_url=client.base_url, transport=httpx.MockTransport(backend))
    payload = {"stream": stream, "max_tokens": 64}
    if chat:
        payload["messages"] = [{"role": "user", "content": "followup"}]
    else:
        payload["prompt"] = "followup"
    try:
        response = await proxy.handle_completions_impl(
            "/chat/completions" if chat else "/completions",
            FakeRequest({"X-Session-ID": "session-1"}, payload),
        )
        chunks = [chunk async for chunk in response.body_iterator]
        result = json.loads(chunks[-1][6:] if stream else b"".join(chunks))
        assert response.status_code == (200 if stream else 502)
        assert result["error"]["code"] == "decoder_offload_failed"
        assert result["proxy_metrics"]["initial_route"] == result["proxy_metrics"]["final_route"] == "decoder_local"
        assert result["proxy_metrics"]["recovery_count"] == 0
        assert seen == [8200]
        assert all(response_stream.closed for response_stream in streams)
        assert scheduler.request_num == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
        assert all(server.active_tokens == 0 for server in scheduler.decoders.values())
        assert all(server.active_kv_cache == 0 for server in scheduler.prefillers.values())
        assert scheduler.session_affinities["session-1"].turn_count == 1
    finally:
        await runtime.close()


class InterruptedStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'data: {"choices":[{"text":"hello"}]}\n\n'
        raise httpx.ReadError("injected interruption")


@pytest.mark.asyncio
async def test_partial_stream_failure_propagates_and_never_retries():
    requests = []

    def backend(request):
        requests.append(request)
        return httpx.Response(200, stream=InterruptedStream())

    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
        stream = proxy.stream_service_response(client, "http://decoder/completions", {"stream": True}, "r1", 2)
        assert await anext(stream) == {"choices": [{"text": "hello"}]}
        with pytest.raises(httpx.ReadError):
            await anext(stream)
    assert len(requests) == 1
    assert requests[0].headers["x-data-parallel-rank"] == "2"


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
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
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
                        "stop_reason": "decoder_cache_miss" if miss else None,
                    }
                ],
            }
        )
        return httpx.Response(200, stream=Frames(frames))

    for role, instances in [
        (proxy.ServerRole.PREFILL, scheduler.prefillers),
        (proxy.ServerRole.DECODE, scheduler.decoders),
    ]:
        for key, server in instances.items():
            await runtime._clients[role][key].aclose()
            runtime._clients[role][key] = httpx.AsyncClient(
                base_url=proxy.build_base_url(server.host, server.port), transport=httpx.MockTransport(backend)
            )
    try:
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
        assert scheduler.request_num == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
        assert all(server.active_tokens == 0 for server in scheduler.decoders.values())
        assert all(server.active_kv_cache == 0 for server in scheduler.prefillers.values())
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream,echo,chat,token_budget",
    [
        pytest.param(stream, None, chat, budget, id=f"{mode}-{request_shape}")
        for stream, mode in [(False, "json"), (True, "sse")]
        for chat, budget, request_shape in [
            (False, {}, "completion-default"),
            (False, {"max_tokens": 64}, "completion-explicit"),
            (True, {}, "chat-default"),
            (True, {"max_tokens": None}, "chat-null"),
            (True, {"max_tokens": 64}, "chat-max-tokens"),
            (True, {"max_completion_tokens": 64}, "chat-max-completion-tokens"),
            (True, {"max_tokens": 32, "max_completion_tokens": 64}, "chat-both-limits"),
        ]
    ]
    + [
        pytest.param(True, False, True, {"max_completion_tokens": 64}, id="sse-chat-echo-false"),
        pytest.param(True, True, False, {"max_tokens": 64}, id="sse-completion-echo"),
        pytest.param(False, True, True, {"max_tokens": 64}, id="json-chat-echo"),
    ],
)
async def test_admission_miss_runs_d_p_d_with_original_request(monkeypatch, stream, echo, chat, token_budget):
    """A local miss must retry P/D with the original conversation and token limits."""
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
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
                    "stop_reason": "decoder_cache_miss" if miss else None,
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

    for role, instances in [
        (proxy.ServerRole.PREFILL, scheduler.prefillers),
        (proxy.ServerRole.DECODE, scheduler.decoders),
    ]:
        for key, server in instances.items():
            await runtime._clients[role][key].aclose()
            runtime._clients[role][key] = httpx.AsyncClient(
                base_url=proxy.build_base_url(server.host, server.port), transport=httpx.MockTransport(backend)
            )
    try:
        response = await proxy.handle_completions_impl(
            "/chat/completions" if chat else "/completions",
            FakeRequest({"X-Session-ID": "session-1"}, payload),
        )
        chunks = [chunk async for chunk in response.body_iterator]
        result = json.loads(chunks[0][6:] if stream else chunks[0])
        assert [port for port, _, _ in seen] == [8200, 8100, 8200]
        output_choice = result["choices"][0]
        output_text = output_choice["delta" if stream else "message"]["content"] if chat else output_choice["text"]
        assert output_text == ("prefix answer" if echo else "answer")
        for port, headers, body in seen:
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
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream,warm",
    [pytest.param(False, False, id="cold-json"), pytest.param(True, True, id="warm-sse")],
)
async def test_pd_cache_miss_never_repeats_admission_fallback(monkeypatch, stream, warm):
    scheduler = make_dp4_scheduler()
    if warm:
        bind_and_finish_first_turn(scheduler)
    runtime, seen = install_mock_backends(monkeypatch, scheduler)

    def decoder(request):
        seen.append((request.url.port, dict(request.headers), json.loads(request.content)))
        miss = {"choices": [{"text": "", "stop_reason": "decoder_cache_miss"}]}
        return httpx.Response(200, stream=Frames([miss])) if stream else httpx.Response(200, json=miss)

    for key, server in scheduler.decoders.items():
        await runtime._clients[proxy.ServerRole.DECODE][key].aclose()
        runtime._clients[proxy.ServerRole.DECODE][key] = httpx.AsyncClient(
            base_url=proxy.build_base_url(server.host, server.port), transport=httpx.MockTransport(decoder)
        )
    try:
        response = await proxy.handle_completions_impl(
            "/completions", FakeRequest({"X-Session-ID": "session-1"}, {"prompt": [1, 2], "stream": stream})
        )
        chunks = [chunk async for chunk in response.body_iterator]
        result = json.loads(chunks[-1][6:] if stream else b"".join(chunks))
        assert result["error"]["code"] == "invalid_decoder_cache_miss"
        assert [port for port, _, _ in seen] == ([8200, 8100, 8200] if warm else [8100, 8200])
        assert scheduler.request_num == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
        assert all(server.active_tokens == 0 for server in scheduler.decoders.values())
        assert all(server.active_kv_cache == 0 for server in scheduler.prefillers.values())
    finally:
        await runtime.close()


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
    runtime, seen = install_mock_backends(monkeypatch, scheduler)
    closed = []

    async def decode_stream(*args, **kwargs):
        try:
            yield {"choices": [prior]}
            yield {"choices": [{"text": "", "stop_reason": "decoder_cache_lost_after_output"}]}
        finally:
            closed.append(True)

    monkeypatch.setattr(proxy, "stream_service_response", decode_stream)
    try:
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
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_nonstream_decoder_cache_loss_is_not_replayed(monkeypatch):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
    seen = []

    def backend(request):
        seen.append(request.url.port)
        result = {"choices": [{"text": "", "stop_reason": "decoder_cache_lost_after_output"}]}
        return httpx.Response(200, json=result)

    for role, instances in [
        (proxy.ServerRole.PREFILL, scheduler.prefillers),
        (proxy.ServerRole.DECODE, scheduler.decoders),
    ]:
        for key, server in instances.items():
            await runtime._clients[role][key].aclose()
            runtime._clients[role][key] = httpx.AsyncClient(
                base_url=proxy.build_base_url(server.host, server.port), transport=httpx.MockTransport(backend)
            )
    try:
        response = await proxy.handle_completions_impl("/completions", FakeRequest({"X-Session-ID": "session-1"}))
        chunks = [c async for c in response.body_iterator]
        assert response.status_code == 502
        assert json.loads(b"".join(chunks))["error"]["code"] == "decoder_cache_lost_after_output"
        assert seen == [8200]
        assert scheduler.request_num == 0
        assert all(s.active_tokens == 0 for s in scheduler.decoders.values())
        assert all(s.active_kv_cache == 0 for s in scheduler.prefillers.values())
        assert scheduler.session_affinities["session-1"].turn_count == 1
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream,failure",
    [
        pytest.param(False, "no_prefiller", id="json-no-prefiller"),
        pytest.param(False, "http_503", id="json-prefiller-503"),
        pytest.param(False, "missing_transfer", id="json-missing-transfer"),
        pytest.param(True, "missing_transfer", id="sse-missing-transfer"),
        pytest.param(False, "decode_503", id="json-decoder-503"),
        pytest.param(True, "decode_503", id="sse-decoder-503"),
    ],
)
async def test_admission_fallback_failure_returns_error_and_releases_once(monkeypatch, stream, failure):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
    proxy.global_args.max_retries = 1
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
        miss = {
            "choices": [{"text": "", "token_ids": [], "finish_reason": "stop", "stop_reason": "decoder_cache_miss"}]
        }
        return httpx.Response(200, stream=Frames([miss])) if stream else httpx.Response(200, json=miss)

    for role, instances in [
        (proxy.ServerRole.PREFILL, scheduler.prefillers),
        (proxy.ServerRole.DECODE, scheduler.decoders),
    ]:
        for key, server in instances.items():
            await runtime._clients[role][key].aclose()
            runtime._clients[role][key] = httpx.AsyncClient(
                base_url=proxy.build_base_url(server.host, server.port), transport=httpx.MockTransport(backend)
            )
    if failure == "no_prefiller":
        scheduler.remove_instances(proxy.ServerRole.PREFILL, [("127.0.0.1", 8100)])
    try:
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
        assert scheduler.request_num == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
        assert all(server.active_tokens == 0 for server in scheduler.decoders.values())
        assert all(server.active_kv_cache == 0 for server in scheduler.prefillers.values())
        assert scheduler.session_affinities["session-1"].turn_count == 1
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_disconnect_waits_for_nonstream_fallback_cleanup(monkeypatch):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
    entered = asyncio.Event()
    disconnect = asyncio.Event()
    closed = []
    finished = []
    schedule = runtime.schedule

    async def record_finish(method, *args, **kwargs):
        if method in {"finish_request", "finish_session"}:
            finished.append(method)
        return await schedule(method, *args, **kwargs)

    class Request(FakeRequest):
        async def receive(self):
            await disconnect.wait()
            return {"type": "http.disconnect"}

    async def decode(*args, **kwargs):
        yield b'{"choices":[{"text":"","stop_reason":"decoder_cache_miss"}]}'

    async def prefill(*args, **kwargs):
        try:
            entered.set()
            await asyncio.Event().wait()
        finally:
            closed.append("prefill")

    monkeypatch.setattr(runtime, "schedule", record_finish)
    monkeypatch.setattr(proxy, "stream_service_response", decode)
    monkeypatch.setattr(proxy, "send_request_to_service", prefill)
    request = Request({"X-Session-ID": "session-1"}, {"prompt": [7, 9], "stream": False})
    wrapped = proxy.with_cancellation(lambda request: proxy.handle_completions_impl("/completions", request))
    task = asyncio.create_task(wrapped(request=request))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert scheduler.request_num == 1
        assert scheduler.healthcheck()["in_flight_sessions"] == 1
        disconnect.set()
        await asyncio.wait_for(task, 1)
        assert closed == ["prefill"]
        assert finished.count("finish_request") == 1
        assert finished.count("finish_session") == 1
        assert scheduler.request_num == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
        assert all(server.active_tokens == 0 for server in scheduler.decoders.values())
        assert all(server.active_kv_cache == 0 for server in scheduler.prefillers.values())
        assert scheduler.session_affinities["session-1"].turn_count == 1
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await runtime.close()


@pytest.mark.asyncio
async def test_unconsumed_nonstream_response_finalizes_once(monkeypatch):
    scheduler = make_dp4_scheduler()
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
    finished = []
    schedule = runtime.schedule

    async def record_finish(method, *args, **kwargs):
        if method in {"finish_request", "finish_session"}:
            finished.append(method)
        return await schedule(method, *args, **kwargs)

    monkeypatch.setattr(runtime, "schedule", record_finish)
    try:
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
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["prefill", "decoder_open"])
async def test_disconnect_waits_for_assignment_cleanup(monkeypatch, stage):
    scheduler = make_dp4_scheduler()
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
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

    if stage == "prefill":
        monkeypatch.setattr(proxy, "send_request_to_service", prefill)
    else:
        monkeypatch.setattr(proxy, "stream_service_response", decode)
    request = Request(
        {"X-Session-ID": "cancel-while-assigning"}, {"prompt": [1, 2, 3], "stream": True, "max_tokens": 4}
    )
    wrapped = proxy.with_cancellation(lambda request: proxy.handle_completions_impl("/completions", request))
    task = asyncio.create_task(wrapped(request=request))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert scheduler.healthcheck()["request_num"] == 1
        disconnect.set()
        await asyncio.wait_for(task, 1)
        assert closed == [stage]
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
        await runtime.close()


@pytest.mark.asyncio
async def test_chunked_request_body_not_consumed_by_disconnect_listener(monkeypatch):
    scheduler = make_dp4_scheduler()
    runtime, seen = install_mock_backends(monkeypatch, scheduler)
    raw_payload = b'{"model":"test","prompt":"chunked-long-prompt","max_tokens":4,"stream":false}'
    fragments = [raw_payload[:14], raw_payload[14:33], raw_payload[33:56], raw_payload[56:]]

    async def chunked_stream():
        for fragment in fragments:
            await asyncio.sleep(0)
            yield fragment

    try:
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

        # Ensure disconnect monitoring still works after multi-chunk body caching.
        entered = asyncio.Event()
        disconnect = asyncio.Event()
        closed = []
        asgi_messages = [
            {"type": "http.request", "body": fragment, "more_body": idx < len(fragments) - 1}
            for idx, fragment in enumerate(fragments)
        ]
        msg_idx = 0

        async def receive():
            nonlocal msg_idx
            await asyncio.sleep(0)
            if msg_idx < len(asgi_messages):
                msg = asgi_messages[msg_idx]
                msg_idx += 1
                return msg
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def blocking_prefill(*args, **kwargs):
            try:
                entered.set()
                await asyncio.Event().wait()
            finally:
                closed.append("prefill")

        monkeypatch.setattr(proxy, "send_request_to_service", blocking_prefill)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/completions",
            "headers": [(b"content-type", b"application/json"), (b"x-session-id", b"chunked-cancel")],
        }
        request = proxy.Request(scope, receive)
        task = asyncio.create_task(proxy.handle_completions(request=request))
        try:
            await asyncio.wait_for(entered.wait(), 1.0)
            assert scheduler.request_num == 1
            disconnect.set()
            assert await asyncio.wait_for(task, 1.0) is None
            assert closed == ["prefill"]
            assert scheduler.request_num == 0
            assert scheduler.healthcheck()["in_flight_sessions"] == 0
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_disconnect_during_request_body_upload_aborts_before_handler(monkeypatch):
    scheduler = make_dp4_scheduler()
    runtime, seen = install_mock_backends(monkeypatch, scheduler)
    handler_called = False
    messages = iter(
        [
            {"type": "http.request", "body": b'{"model":"test","prompt":', "more_body": True},
            {"type": "http.disconnect"},
        ]
    )

    async def receive():
        await asyncio.sleep(0)
        return next(messages)

    @proxy.with_cancellation
    async def spy_handler(request: proxy.Request):
        nonlocal handler_called
        handler_called = True
        return await proxy.handle_completions_impl("/completions", request)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/completions",
        "headers": [(b"content-type", b"application/json"), (b"x-session-id", b"aborted-upload")],
    }
    try:
        result = await asyncio.wait_for(spy_handler(request=proxy.Request(scope, receive)), timeout=1.0)
        assert result is None
        assert not handler_called
        assert not seen
        assert scheduler.request_num == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
        assert "aborted-upload" not in scheduler.session_affinities
    finally:
        await runtime.close()


class FrameTests(unittest.TestCase):
    def test_every_byte_boundary_and_coalescing(self):
        payload = 'data:{"content":"中文"}\r\n\r\ndata: {"usage":{"cached_tokens":1920}}\n\ndata: [DONE]\n\n'.encode()
        for size in [1, 2, 7, 65536]:
            p = proxy.SSEFramer()
            frames = []
            for offset in range(0, len(payload), size):
                frames.extend(p.feed(payload[offset : offset + size]))
            p.finish()
            self.assertEqual(frames, [{"content": "中文"}, {"usage": {"cached_tokens": 1920}}, b"data: [DONE]\n\n"])

    def test_comments_and_multiline_json(self):
        p = proxy.SSEFramer()
        frames = p.feed(b': heartbeat\n\ndata: {"x":\ndata: 1}\n\ndata:[DONE]\n\n')
        p.finish()
        self.assertEqual(frames, [{"x": 1}, b"data: [DONE]\n\n"])

    def test_truncated_stream_rejected(self):
        for payload in [b'data: {"x":1}', b'data: {"x":1}\n\n', b"data: [DONE]\n"]:
            p = proxy.SSEFramer()
            p.feed(payload)
            with self.assertRaises(ValueError):
                p.finish()

    def test_malformed_or_after_done_rejected(self):
        for payload in [b"data: notjson\n\n", b"data:[DONE]\n\ndata:{}\n\n"]:
            with self.assertRaises(ValueError):
                proxy.SSEFramer().feed(payload)


def test_sse_size_limit_applies_per_event_not_http_chunk():
    parser = proxy.SSEFramer(limit=32)
    frames = parser.feed(b'data: {"x":1}\n\n' * 100 + b"data: [DONE]\n\n")
    parser.finish()
    assert len(frames) == 101
    with pytest.raises(ValueError, match="size limit"):
        proxy.SSEFramer(limit=32).feed(b"data: " + b"x" * 33)


@pytest.mark.asyncio
async def test_closing_framed_stream_closes_transport():
    transport = Frames([{"choices": [{"stop_reason": "decoder_cache_miss"}]}])
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=transport))
    ) as client:
        stream = proxy.stream_service_response(client, "http://decoder/completions", {"stream": True}, "r1", 0)
        frame = await anext(stream)
        assert frame["choices"][0]["stop_reason"] == "decoder_cache_miss"
        await stream.aclose()
        assert transport.closed


@pytest.mark.asyncio
async def test_incomplete_event_then_disconnect_never_retries():
    calls = []

    class InterruptedPartialEvent(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":'
            raise httpx.ReadError("injected interruption")

    def backend(request):
        calls.append(request)
        return httpx.Response(200, stream=InterruptedPartialEvent())

    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
        stream = proxy.stream_service_response(client, "http://decoder/completions", {"stream": True}, "r1", 0)
        with pytest.raises(httpx.ReadError):
            await anext(stream)
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", [b"", b'data: {"choices":', b"data: invalid-json\n\n"])
async def test_broken_stream_reports_failure_and_releases_session(monkeypatch, tail):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    runtime, _ = install_mock_backends(monkeypatch, scheduler)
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

    for key, server in scheduler.decoders.items():
        await runtime._clients[proxy.ServerRole.DECODE][key].aclose()
        runtime._clients[proxy.ServerRole.DECODE][key] = httpx.AsyncClient(
            base_url=proxy.build_base_url(server.host, server.port), transport=httpx.MockTransport(backend)
        )
    try:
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
        assert len(calls) == 1
        assert closed == [True]
        assert scheduler.healthcheck()["request_num"] == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
        assert scheduler.session_affinities["session-1"].turn_count == 1
        assert all(server.active_tokens == 0 for server in scheduler.decoders.values())
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_startup_and_dispatch_only_send_inference_requests(monkeypatch, enabled):
    scheduler = make_dp4_scheduler()
    bind_and_finish_first_turn(scheduler)
    runtime, seen = install_mock_backends(monkeypatch, scheduler, enabled=enabled)
    proxy.global_args.workers = 1
    monkeypatch.setattr(proxy, "_ensure_scheduler", lambda _: scheduler)
    monkeypatch.setattr(proxy, "WorkerRuntime", lambda _: runtime)
    clients = [client for role_clients in runtime._clients.values() for client in role_clients.values()]

    async with proxy.lifespan(proxy.app):
        assert not seen
        response, body = await consume_proxy_response(FakeRequest({"X-Session-ID": "session-1"}))
        expected_route = "decoder_local" if enabled else "pd"
        assert response.headers["X-Proxy-Route"] == expected_route
        assert body["proxy_metrics"]["final_route"] == expected_route
        assert [port for port, _, _ in seen] == ([8200] if enabled else [8100, 8200])
        assert seen[-1][2].get("vllm_xargs", {}).get("require_decoder_cache_hit") == (1 if enabled else None)
        assert scheduler.healthcheck()["request_num"] == 0
        assert scheduler.healthcheck()["in_flight_sessions"] == 0
    assert proxy.runtime is None
    assert all(not clients for clients in runtime._clients.values())
    assert all(client.is_closed for client in clients)


def test_proxy_cli_has_only_boolean_append_switch(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["proxy"])
    args = proxy.parse_args()
    assert args.enable_decoder_append_prefill is False
    assert args.enable_prefill_affinity is False
    monkeypatch.setattr(sys, "argv", ["proxy", "--enable-decoder-append-prefill", "--enable-prefill-affinity"])
    args = proxy.parse_args()
    assert args.enable_decoder_append_prefill is True
    assert args.enable_prefill_affinity is True
    monkeypatch.setattr(sys, "argv", ["proxy", "--decoder-append-routing-mode", "auto"])
    with pytest.raises(SystemExit):
        proxy.parse_args()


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


@pytest.mark.parametrize("launch_mode", ["script", "module", "isolated-script", "isolated-module"])
def test_proxy_entrypoint_starts_with_its_own_scheduler(tmp_path, launch_mode):
    with running_proxy(tmp_path, launch_mode, workers=1) as (client, _):
        health = client.get("/healthcheck").json()
        assert health["decoder_data_parallel_size"] == 4
        assert health["decoder_engine_epoch"] == "startup-test"
        assert health["request_num"] == 0
        assert health["active_sessions"] == 0


def manager_client(port: int, action: str, cwd: Path = REPO_ROOT) -> dict:
    # Fresh interpreters exercise Manager registration without sharing module globals.
    code = """
import importlib
import json
import sys
proxy = importlib.import_module(sys.argv[3])

scheduler = proxy.connect_shared_scheduler(int(sys.argv[1]))
action = sys.argv[2]
if action == "bind":
    assert scheduler.reserve_session("shared-session", 60)["status"] == "cold"
    owner = scheduler.reserve_decoder("0.0.0.0:19002", 10, dp_rank=3)
    scheduler.bind_session_decoder("shared-session", owner["key"], owner["dp_rank"])
    scheduler.finish_session("shared-session", True)
    scheduler.release_decoder(owner["key"], 10)
    result = owner
elif action == "reserve":
    result = scheduler.reserve_session("shared-session", 60)
elif action == "finish":
    scheduler.finish_session("shared-session", False)
    result = scheduler.healthcheck()
elif action == "health":
    result = scheduler.healthcheck()
print(json.dumps(result))
"""
    module = PROXY_MODULE if cwd == REPO_ROOT else PROXY_SCRIPT.stem
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    output = subprocess.check_output(
        [sys.executable, "-c", code, str(port), action, module], cwd=cwd, env=env, text=True, timeout=10
    )
    return json.loads(output)


@pytest.mark.parametrize("launch_mode", ["script", "module", "isolated-script", "isolated-module"])
def test_multiple_workers_share_session_owner_and_busy_guard(tmp_path, launch_mode):
    with running_proxy(tmp_path, launch_mode, workers=2) as (client, port):
        cwd = tmp_path / "standalone" if launch_mode.startswith("isolated-") else REPO_ROOT
        owner = manager_client(port, "bind", cwd)
        warm = manager_client(port, "reserve", cwd)
        assert warm["status"] == "warm"
        assert warm["decoder_key"] == owner["key"]
        assert warm["decoder_dp_rank"] == owner["dp_rank"] == 3

        # An HTTP worker must see the reservation made by the separate Manager client.
        response = client.post(
            "/v1/completions",
            headers={"X-Session-ID": "shared-session"},
            json={"model": "test", "prompt": "follow-up", "max_tokens": 1},
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "session_busy"
        health = manager_client(port, "finish", cwd)
        assert health["in_flight_sessions"] == 0
        assert health["request_num"] == 0
        assert health["active_sessions"] == 1

        # Role values sent by a worker must compare equal in the parent,
        # even when the parent defines its enum under __main__.
        removed = client.post("/instances/remove", json={"type": "decode", "instances": ["127.0.0.1:19002"]})
        assert removed.status_code == 200
        health = manager_client(port, "health", cwd)
        assert health["decode_instances"] == 0
        assert health["active_sessions"] == 0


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
