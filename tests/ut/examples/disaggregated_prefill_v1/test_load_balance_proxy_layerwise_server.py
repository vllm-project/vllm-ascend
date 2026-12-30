"""Tests for the layerwise PD load balance proxy's response reassembly.

The decode backend answers with SSE, but the network does not respect frame
boundaries: a frame can arrive split across two reads, and two frames can be
coalesced into a single read. The proxy must reassemble frames before parsing
them, otherwise it misses the frame's ``stop_reason`` and never runs its
recompute retry.
"""

import asyncio
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import urlsplit

import httpx
import psutil
import pytest
import regex as re
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import ClientDisconnect

EXAMPLES_DIR = Path(__file__).resolve().parents[4] / "examples" / "disaggregated_prefill_v1"
sys.path.insert(0, str(EXAMPLES_DIR))

from examples.disaggregated_prefill_v1 import (  # noqa: E402
    load_balance_proxy_layerwise_server_example as proxy,
)


def _frame(content: str, stop_reason: str | None = None) -> bytes:
    payload = {
        "id": "x",
        "choices": [
            {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
                "stop_reason": stop_reason,
            },
        ],
    }
    return b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"


DONE = b"data: [DONE]\n\n"


class _FakeResponse:
    """Minimal stand-in for the Starlette request object."""

    def __init__(self, body: dict) -> None:
        self._body = body

    async def json(self) -> dict:
        return self._body

    async def body(self) -> bytes:
        return json.dumps(self._body).encode("utf-8")


class _FakeProxyState:
    """Minimal stand-in for the proxy's scheduling state."""

    class _FakeDecoder:
        class client:  # noqa: N801 - mimics the httpx client attribute
            pass

        url = "http://decode"

    def __init__(self) -> None:
        self.decoders = [self._FakeDecoder()]
        self.req_to_prefiller: dict[str, str] = {}

    async def next_req_id(self) -> str:
        return "req-0"

    def register_request_batch(self, *args, **kwargs) -> None:
        pass

    def calculate_decode_scores(self, *args, **kwargs) -> float:
        return 0.0

    def select_decoder(self, *args, **kwargs) -> int:
        return 0

    def release_decoder(self, *args, **kwargs) -> None:
        pass

    async def cleanup_request_batch(self, *args, **kwargs) -> None:
        pass


async def _run_proxy(chunks_per_attempt: list[list[bytes]], stream: bool = True) -> list[bytes]:
    """Drive the layerwise proxy handler and return the forwarded chunks.

    ``chunks_per_attempt`` holds the chunks each decoder attempt emits; the
    second attempt is only reached when the proxy detects a recompute.
    """
    attempts = iter(chunks_per_attempt)

    async def fake_stream(*args, **kwargs):
        for chunk in next(attempts):
            yield chunk

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(proxy, "proxy_state", _FakeProxyState())
    monkeypatch.setattr(proxy, "stream_service_response_with_retry", fake_stream)
    monkeypatch.setattr(
        proxy,
        "global_args",
        proxy.argparse.Namespace(max_retries=0, retry_delay=0.0, host="127.0.0.1", port=8000),
        raising=False,
    )

    request = _FakeResponse(
        {
            "model": "test-model",
            "prompt": "hi",
            "max_tokens": 20,
            "stream": stream,
        }
    )

    try:
        response = await proxy._handle_completions("/completions", request)
        # Non-streaming replies are assembled into a single Response (with a
        # Content-Length) instead of a chunked StreamingResponse.
        if hasattr(response, "body_iterator"):
            return [chunk async for chunk in response.body_iterator]
        return [response.body]
    finally:
        monkeypatch.undo()


def test_frame_split_across_chunks_is_reassembled():
    """A frame split across two reads still drives the recompute retry.

    The recompute signal travels in the frame's stop_reason. When the frame is
    split across reads, a per-chunk parse misses it and the proxy never
    retries, so the aborted generation reaches the client.
    """
    frame = _frame("gen", stop_reason="recomputed")
    cut = len(frame) // 2

    chunks = asyncio.run(
        _run_proxy(
            [
                [frame[:cut], frame[cut:]],
                [_frame("retried"), DONE],
            ]
        )
    )

    body = b"".join(chunks)
    assert b"retried" in body
    assert body == _frame("retried") + DONE


def test_coalesced_frames_are_reassembled():
    """A frame coalesced with [DONE] into one read still drives the retry."""
    chunks = asyncio.run(
        _run_proxy(
            [
                [_frame("gen", stop_reason="recomputed") + DONE],
                [_frame("retried"), DONE],
            ]
        )
    )

    body = b"".join(chunks)
    assert b"retried" in body
    assert body == _frame("retried") + DONE


def test_plain_stream_is_forwarded_unchanged():
    """A frame that arrives in one read is forwarded as it is."""
    chunks = asyncio.run(_run_proxy([[_frame("plain-token"), DONE]]))

    body = b"".join(chunks)
    assert body == _frame("plain-token") + DONE


@pytest.mark.parametrize("split", [False, True])
def test_multiple_frames_forwarded_exactly_once(split):
    wire = _frame("one") + _frame("two") + DONE
    chunks = [bytes([b]) for b in wire] if split else [wire]
    assert b"".join(asyncio.run(_run_proxy([chunks]))) == wire


def test_retry_discards_old_attempt_tail():
    first = _frame("first")
    wire = first + _frame("", "recomputed") + _frame("discard") + DONE
    chunks = asyncio.run(_run_proxy([[wire], [_frame("retried") + DONE]]))
    assert b"".join(chunks) == first + _frame("retried") + DONE


def test_json_response_retry_at_eof():
    def reply(content, stop=None):
        return json.dumps(
            {"choices": [{"text": content, "stop_reason": stop}], "usage": {"completion_tokens": 1}}
        ).encode()

    raw = reply("first", "recomputed")
    chunks = asyncio.run(_run_proxy([[raw[:9], raw[9:]], [reply("second")]], stream=False))
    result = json.loads(b"".join(chunks))
    assert result["choices"][0]["text"] == "firstsecond"


def test_stream_recompute_offsets_use_logprob_token_strings():
    def frame(text, tokens, offsets, stop=None):
        return proxy.encode_response(
            {
                "choices": [
                    {
                        "text": text,
                        "stop_reason": stop,
                        "logprobs": {"tokens": tokens, "text_offset": offsets},
                    }
                ]
            },
            True,
        )

    chunks = asyncio.run(
        _run_proxy(
            [
                [
                    frame("a", ["token_id:10"], [0]),
                    frame("b", ["token_id:11"], [11]),
                    frame("", [], [], "recomputed"),
                    DONE,
                ],
                [frame("c", ["token_id:12"], [0]), frame("d", ["token_id:13"], [11]), DONE],
            ]
        )
    )
    assert chunks[-1] == DONE
    choices = [choice for chunk in chunks[:-1] for choice in json.loads(chunk[6:])["choices"]]
    assert "".join(choice["text"] for choice in choices) == "abcd"
    assert [offset for choice in choices for offset in choice["logprobs"]["text_offset"]] == [0, 11, 22, 33]


def test_embedded_parser_handles_split_utf8_and_malformed_frames():
    parser = proxy.SSEFrameParser()
    payload = {"choices": [], "text": "你好"}
    frame = b"data: " + json.dumps(payload, ensure_ascii=False).encode() + b"\n\n"
    stream = b"data: invalid\n\ndata: []\n\n" + frame + DONE + frame
    # Deliver UTF-8 characters across network reads; DONE drops trailing data.
    cut = frame.index("你".encode()) + len(b"data: invalid\n\ndata: []\n\n") + 1
    assert parser.feed(stream[:cut]) == []
    assert [frame.payload for frame in parser.feed(stream[cut:])] == [payload, None]


@pytest.mark.parametrize("prompt", [[], [0], list(range(131072)), [[1, 2], [3]], [1, {"unexpected": [2]}]])
def test_request_snapshot_isolation(prompt):
    state = proxy.ProxyState([], [])
    body = {"prompt": prompt, "options": {"stop": ["end"]}}
    ids = proxy.get_api_request_ids("/completions", "p", body)
    state.register_request_batch("p", ids, body, 100, "/completions")
    record = state.req_data_dict[ids[0]]
    assert all(state.req_data_dict[child] is record for child in ids)
    stored = record[0]
    assert stored == body
    assert stored["prompt"] is not prompt
    prompt.append(99)
    body["options"]["stop"].clear()
    assert stored["options"]["stop"] == ["end"]
    if isinstance(prompt[0], list):
        prompt[0].clear()
        assert stored["prompt"][0] == [1, 2]
    if len(prompt) > 1 and isinstance(prompt[1], dict):
        prompt[1]["unexpected"].clear()
        assert stored["prompt"][1]["unexpected"] == [2]


def test_request_snapshot_preserves_internal_aliases():
    state = proxy.ProxyState([], [])
    prompt = [1, 2, 3]
    body = {"prompt": prompt, "options": {"same_prompt": prompt}}
    state.register_request_batch("p", ["r"], body, 100, "/completions")
    stored = state.req_data_dict["r"][0]
    assert stored["prompt"] is stored["options"]["same_prompt"]
    assert stored["prompt"] is not prompt
    prompt.clear()
    assert stored["prompt"] == [1, 2, 3]


def test_backend_hostnames_are_not_collapsed_into_loopback_aliases():
    scheduler = proxy.LayerwiseScheduler([], [("localhost.example", 1), ("127.0.0.1.example", 1)])
    worker = scheduler.register_worker()
    first = scheduler.reserve(worker, "decode", 100)
    second = scheduler.reserve(worker, "decode", 100)
    assert first == "localhost.example:1"
    assert second == "127.0.0.1.example:1"
    assert proxy.server_key("localhost", 1) == proxy.server_key("127.0.0.1", 1)


def test_prefill_dispatch_shares_snapshot_prompt(monkeypatch):
    state = proxy.ProxyState([("localhost", 1)], [])
    monkeypatch.setattr(proxy, "proxy_state", state)
    monkeypatch.setattr(proxy, "global_args", proxy.argparse.Namespace(max_retries=1, retry_delay=0), raising=False)
    snapshot = {"prompt": [1, 2], "kv_transfer_params": {"original": True}}

    async def check(_client, _idx, _api, outgoing, *args, **kwargs):
        assert outgoing is not snapshot
        assert outgoing["prompt"] is snapshot["prompt"]
        assert outgoing["kv_transfer_params"] == {"request_id": "r"}

    monkeypatch.setattr(proxy, "send_request_to_service", check)
    asyncio.run(
        proxy.dispatch_prefill_batch(snapshot, 100, "/completions", "parent", ["r"], {"r": {"request_id": "r"}})
    )
    assert snapshot["kv_transfer_params"] == {"original": True}


def test_scheduler_keeps_kv_pressure_until_release():
    scheduler = proxy.LayerwiseScheduler([("p", 1), ("p", 2)], [("d", 1)])
    for _ in range(32):
        workers = [scheduler.register_worker() for _ in range(3)]
        first = scheduler.reserve(workers[0], "prefill", 100)
        second = scheduler.reserve(workers[1], "prefill", 1)
        assert first != second
        scheduler.release(workers[0], "prefill", first, 100)
        # P tokens are finished but its KV reservation still contributes load.
        assert scheduler.reserve(workers[2], "prefill", 1) == second
        for worker_token in workers:
            scheduler.release_worker(worker_token)
    assert scheduler.reserve(scheduler.register_worker(), "prefill", 1) == first


@pytest.mark.parametrize("delayed_role", ["prefill", "decode"])
def test_shared_load_and_dead_worker_cleanup(delayed_role):
    scheduler = proxy.LayerwiseScheduler([("p", 1), ("p", 2)], [("d", 1), ("d", 2)])
    workers = [scheduler.register_worker() for _ in range(2)]
    old_worker = workers[0]
    p0 = scheduler.reserve(old_worker, "prefill", 100)
    p1 = scheduler.reserve(workers[1], "prefill", 100)
    d0 = scheduler.reserve(old_worker, "decode", 100)
    d1 = scheduler.reserve(workers[1], "decode", 100)
    assert p0 != p1 and d0 != d1
    scheduler.release(old_worker, "prefill", p0, 100)
    started = threading.Event()

    def delayed_reserve():
        started.set()
        return scheduler.reserve(old_worker, delayed_role, 100)

    with ThreadPoolExecutor(max_workers=1) as pool:
        # Model a Manager RPC received before exit but waiting for the lock.
        with scheduler._lock:
            pending = pool.submit(delayed_reserve)
            assert started.wait(timeout=5)
            scheduler.release_worker(old_worker)
            assert scheduler.prefillers[p0].active_tokens == 0
            assert scheduler.prefillers[p0].active_kv_cache == 0
            assert scheduler.decoders[d0].active_tokens == 0
            assert scheduler.prefillers[p1].active_tokens == 100
            # The replacement occupies the same port slot with a new identity.
            workers[0] = scheduler.register_worker()
            assert workers[0] != old_worker
            assert scheduler.reserve(workers[0], "prefill", 100) == p0
            assert scheduler.reserve(workers[0], "decode", 100) == d0
        with pytest.raises(RuntimeError, match="no longer active"):
            pending.result(timeout=5)

    # Late release/cleanup from the old incarnation cannot debit its replacement.
    scheduler.release(old_worker, "prefill", p0, 100)
    scheduler.release(old_worker, "prefill", p0, 100, kv_cache=True)
    scheduler.release(old_worker, "decode", d0, 100)
    scheduler.release_worker(old_worker)
    assert old_worker not in scheduler.worker_loads
    assert scheduler.prefillers[p0].active_tokens == scheduler.prefillers[p0].active_kv_cache == 100
    assert scheduler.decoders[d0].active_tokens == 100
    scheduler.release(workers[1], "prefill", p1, 100)
    scheduler.release(workers[1], "prefill", p1, 100, kv_cache=True)
    scheduler.release(workers[1], "decode", d1, 100)
    for worker_token in workers:
        scheduler.release_worker(worker_token)
    assert all(server.active_tokens == server.active_kv_cache == 0 for server in scheduler.prefillers.values())
    assert all(server.active_tokens == 0 for server in scheduler.decoders.values())


def _reserve_from_process(scheduler, worker_token, result):
    result.put(scheduler.reserve(worker_token, "decode", 100))


def test_load_is_shared_across_processes():
    ctx = proxy.multiprocessing.get_context("spawn")
    with proxy.LayerwiseManager(ctx=ctx) as manager:
        scheduler = manager.Scheduler([("p", 1)], [("d", 1), ("d", 2)])
        result = ctx.Queue()
        chosen = []
        workers = [scheduler.register_worker() for _ in range(2)]
        try:
            for worker_token in workers:
                process = ctx.Process(target=_reserve_from_process, args=(scheduler, worker_token, result))
                process.start()
                try:
                    chosen.append(result.get(timeout=10))
                    process.join(timeout=10)
                    assert process.exitcode == 0
                finally:
                    proxy.stop_workers([process])
            assert chosen[0] != chosen[1]
            scheduler.release_worker(workers[0])
            replacement = scheduler.register_worker()
            with pytest.raises(RuntimeError, match="no longer active"):
                scheduler.reserve(workers[0], "decode", 100)
            assert scheduler.reserve(replacement, "decode", 100) == chosen[0]
        finally:
            result.close()
            result.join_thread()


def test_fractional_worker_cleanup_keeps_load_nonnegative():
    scheduler = proxy.LayerwiseScheduler([("p", 1)], [("d", 1)])
    workers = [scheduler.register_worker() for _ in range(2)]
    for worker, count in zip(workers, [3, 4]):
        for _ in range(count):
            scheduler.reserve(worker, "prefill", 0.1)
    for worker in workers:
        scheduler.release_worker(worker)
    server = next(iter(scheduler.prefillers.values()))
    assert server.active_tokens == server.active_kv_cache == 0


def test_cancelled_callback_does_not_duplicate_prefill(monkeypatch):
    async def run():
        state = proxy.ProxyState([("p", 1)], [("d", 1)])
        monkeypatch.setattr(proxy, "proxy_state", state)
        monkeypatch.setattr(proxy, "global_args", proxy.argparse.Namespace(max_retries=1, retry_delay=0), raising=False)
        state.register_request_batch("parent", ["child"], {"prompt": "hi"}, 10, "/completions")
        started, finish = asyncio.Event(), asyncio.Event()
        calls = []

        async def prefill(*args, **kwargs):
            calls.append(args)
            started.set()
            await finish.wait()

        monkeypatch.setattr(proxy, "send_request_to_service", prefill)
        first = asyncio.create_task(proxy.metaserver(_FakeResponse({"request_id": "child"})))
        await asyncio.wait_for(started.wait(), timeout=2)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(proxy.metaserver(_FakeResponse({"request_id": "child"})))
        finish.set()
        assert await asyncio.wait_for(second, timeout=2) == {"status": "ok"}
        assert len(calls) == 1
        server = next(iter(state.scheduler.prefillers.values()))
        assert server.active_tokens == server.active_kv_cache == 0
        await state.cleanup_request_batch("parent")
        assert not state.req_data_dict and not state.metaserver_dispatch_tasks
        for backend in state.prefillers + state.decoders:
            await backend.client.aclose()

    asyncio.run(run())


def test_failed_callback_does_not_redispatch_prefill(monkeypatch):
    async def run():
        state = proxy.ProxyState([("p", 1)], [("d", 1)])
        monkeypatch.setattr(proxy, "proxy_state", state)
        monkeypatch.setattr(proxy, "global_args", proxy.argparse.Namespace(max_retries=1, retry_delay=0), raising=False)
        state.register_request_batch("parent", ["child"], {"prompt": "hi"}, 10, "/completions")
        posts = []

        def prefill(request):
            posts.append(request.headers["x-request-id"])
            return httpx.Response(500, json={})

        await state.prefillers[0].client.aclose()
        state.prefillers[0].client = httpx.AsyncClient(
            base_url="http://p.invalid/v1", transport=httpx.MockTransport(prefill)
        )
        for _ in range(2):
            with pytest.raises(HTTPException) as exc_info:
                await proxy.metaserver(_FakeResponse({"request_id": "child"}))
            assert exc_info.value.status_code == 502
        assert posts == ["parent"]
        server = next(iter(state.scheduler.prefillers.values()))
        assert server.active_tokens == server.active_kv_cache == 0
        await state.cleanup_request_batch("parent")
        assert not state.req_data_dict and not state.metaserver_dispatch_tasks
        for backend in state.prefillers + state.decoders:
            await backend.client.aclose()

    asyncio.run(run())


def test_sequential_successful_callbacks_dispatch_prefill_once(monkeypatch):
    async def run():
        state = proxy.ProxyState([("p", 1)], [("d", 1)])
        monkeypatch.setattr(proxy, "proxy_state", state)
        monkeypatch.setattr(proxy, "global_args", proxy.argparse.Namespace(max_retries=1, retry_delay=0), raising=False)
        state.register_request_batch("parent", ["child"], {"prompt": "hi"}, 10, "/completions")
        posts = []

        def prefill(request):
            posts.append(request.headers["x-request-id"])
            return httpx.Response(200, json={})

        await state.prefillers[0].client.aclose()
        state.prefillers[0].client = httpx.AsyncClient(
            base_url="http://p.invalid/v1", transport=httpx.MockTransport(prefill)
        )
        for _ in range(2):
            assert await proxy.metaserver(_FakeResponse({"request_id": "child"})) == {"status": "ok"}
        assert posts == ["parent"]
        server = next(iter(state.scheduler.prefillers.values()))
        assert server.active_tokens == server.active_kv_cache == 0
        await state.cleanup_request_batch("parent")
        assert not state.req_data_dict and not state.metaserver_dispatch_tasks
        for backend in state.prefillers + state.decoders:
            await backend.client.aclose()

    asyncio.run(run())


def test_decoder_retry_uses_fresh_prefill_attempt(monkeypatch):
    async def run():
        state = proxy.ProxyState([("p", 1)], [("d", 1)])
        monkeypatch.setattr(proxy, "proxy_state", state)
        monkeypatch.setattr(
            proxy,
            "global_args",
            proxy.argparse.Namespace(host="127.0.0.1", port=9000, max_retries=2, retry_delay=0),
            raising=False,
        )
        prefill_posts = []

        def prefill(request):
            parent_id = request.headers["x-request-id"]
            body = json.loads(request.content)
            child_id = body["kv_transfer_params"]["request_id"]
            prefill_posts.append((parent_id, child_id))
            # Fail both P attempts for allocation A; let B succeed.
            return httpx.Response(500 if len(prefill_posts) <= 2 else 200, json={})

        await state.prefillers[0].client.aclose()
        state.prefillers[0].client = httpx.AsyncClient(
            base_url="http://p.invalid/v1", transport=httpx.MockTransport(prefill)
        )
        decoder_attempts = []

        async def decoder(request):
            parent_id = request.headers["x-request-id"]
            decoder_attempts.append(parent_id)
            child_id = f"cmpl-{parent_id}-0"
            if len(decoder_attempts) == 1:
                with pytest.raises(HTTPException) as exc_info:
                    await proxy.metaserver(_FakeResponse({"request_id": child_id}))
                assert exc_info.value.status_code == 502
                return httpx.Response(500, json={})
            assert await proxy.metaserver(_FakeResponse({"request_id": child_id})) == {"status": "ok"}
            return httpx.Response(
                200,
                json={
                    "id": "x",
                    "choices": [{"text": "ok", "finish_reason": "stop", "stop_reason": "stop"}],
                    "usage": {"completion_tokens": 1},
                },
            )

        await state.decoders[0].client.aclose()
        state.decoders[0].client = httpx.AsyncClient(
            base_url="http://d.invalid/v1", transport=httpx.MockTransport(decoder)
        )
        response = await proxy._handle_completions(
            "/completions", _FakeResponse({"model": "m", "prompt": "hi", "max_tokens": 2, "stream": False})
        )
        result = json.loads(response.body)
        assert result["choices"][0]["text"] == "ok"
        assert len(decoder_attempts) == 2
        first_id, second_id = decoder_attempts
        assert first_id != second_id
        assert prefill_posts == [
            (first_id, f"cmpl-{first_id}-0"),
            (first_id, f"cmpl-{first_id}-0"),
            (second_id, f"cmpl-{second_id}-0"),
        ]
        with pytest.raises(HTTPException) as exc_info:
            await proxy.metaserver(_FakeResponse({"request_id": f"cmpl-{first_id}-0"}))
        assert exc_info.value.status_code == 404
        assert not state.req_data_dict and not state.metaserver_dispatch_tasks
        for backend in state.prefillers + state.decoders:
            await backend.client.aclose()

    asyncio.run(run())


def test_default_proxy_ports_do_not_overlap_backends(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["proxy"])
    args = proxy.parse_args()
    assert args.port == 9000
    assert args.workers == 4
    proxy_ports = set(range(args.port, args.port + args.workers + 1))
    backend_ports = set(args.prefiller_ports + args.decoder_ports)
    assert proxy_ports.isdisjoint(backend_ports)


@pytest.mark.parametrize("port,workers", [(8000, 0), (65536, 2), (0, 2), (65532, 4), (65535, 2)])
def test_invalid_worker_ports(monkeypatch, port, workers):
    monkeypatch.setattr(sys, "argv", ["proxy", "--port", str(port), "--workers", str(workers)])
    with pytest.raises(SystemExit):
        proxy.parse_args()


def test_ipv6_metaserver_url():
    args = proxy.argparse.Namespace(host="::1", port=19000, metaserver_port=19004)
    assert proxy.metaserver_url(args) == "http://[::1]:19004/v1/metaserver"
    del args.metaserver_port
    assert proxy.metaserver_url(args) == "http://[::1]:19000/v1/metaserver"


def _available_ports(count=1):
    # Reserve a consecutive range while checking it; the test child will bind it.
    for _ in range(100):
        with contextlib.ExitStack() as stack:
            first = stack.enter_context(socket.socket())
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            try:
                for offset in range(1, count):
                    sock = stack.enter_context(socket.socket())
                    sock.bind(("127.0.0.1", port + offset))
            except (OSError, OverflowError):
                continue
            return port
    raise RuntimeError("No free test port range")


@pytest.mark.parametrize("offset", [0, 1, 4])
def test_worker_port_conflict_releases_reserved_sockets(monkeypatch, offset):
    port = _available_ports(5)
    monkeypatch.setattr(sys, "argv", ["proxy", "--host", "127.0.0.1", "--port", str(port), "--workers", "4"])
    args = proxy.parse_args()
    with socket.socket() as occupied:
        occupied.bind((args.host, port + offset))
        occupied.listen()
        with pytest.raises(SystemExit):
            proxy.run_workers(args)
    # A failed reservation must close every socket acquired before the conflict.
    with contextlib.ExitStack() as stack:
        for available_port in range(port, port + 5):
            stack.enter_context(socket.socket()).bind((args.host, available_port))


def _wait_http(port, process):
    deadline = time.monotonic() + 30
    with httpx.Client(timeout=1, trust_env=False) as client:
        while time.monotonic() < deadline:
            assert process.poll() is None
            try:
                if client.get(f"http://127.0.0.1:{port}/healthcheck").status_code == 200:
                    return
            except httpx.RequestError:
                pass
            time.sleep(0.1)
    raise AssertionError(f"Listener {port} did not start")


def _stop_process(process):
    if process.poll() is None:
        children = psutil.Process(process.pid).children(recursive=True)
        process.terminate()
        try:
            process.wait(timeout=20)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            for child in children:
                with contextlib.suppress(psutil.NoSuchProcess):
                    child.kill()
            psutil.wait_procs(children, timeout=5)


@pytest.fixture(scope="module", params=[1, 4], ids=["single-worker", "multi-worker"])
def running_proxy(request, tmp_path_factory):
    workers = request.param
    directory = tmp_path_factory.mktemp("layerwise")
    script = directory / "standalone_proxy.py"
    shutil.copyfile(EXAMPLES_DIR / "load_balance_proxy_layerwise_server_example.py", script)
    backend_port = _available_ports()
    port = _available_ports(workers + 1)
    backend_env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([str(EXAMPLES_DIR.parents[1]), os.environ.get("PYTHONPATH", "")])
    )
    # Keep the selected Uvicorn version, but exclude the checkout and sibling scripts.
    env = dict(os.environ, PYTHONPATH=str(Path(uvicorn.__file__).resolve().parents[1]))
    command = [
        sys.executable,
        str(script),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        str(workers),
        "--prefiller-hosts",
        "127.0.0.1",
        "--prefiller-ports",
        str(backend_port),
        "--decoder-hosts",
        "127.0.0.1",
        "--decoder-ports",
        str(backend_port),
        "--max-retries",
        "1",
    ]
    with (directory / "backend.log").open("w") as backend_log, (directory / "proxy.log").open("w") as proxy_log:
        backend = subprocess.Popen(
            [sys.executable, __file__, "--backend", str(backend_port)],
            env=backend_env,
            stdout=backend_log,
            stderr=backend_log,
        )
        process = None
        try:
            _wait_http(backend_port, backend)
            process = subprocess.Popen(command, cwd=directory, env=env, stdout=proxy_log, stderr=proxy_log)
            _wait_http(port, process)
            yield port, workers, process, command, env, directory
        finally:
            if process is not None:
                _stop_process(process)
            _stop_process(backend)


def _completion(port, *, batch=False, stream=False, model="normal"):
    body = {"model": model, "stream": stream, "max_tokens": 2}
    if batch:
        body["prompt"] = ["first", "second"]
        endpoint = "completions"
    else:
        body["messages"] = [{"role": "user", "content": "hello"}]
        endpoint = "chat/completions"
    with httpx.Client(timeout=15, trust_env=False) as client:
        response = client.post(f"http://127.0.0.1:{port}/v1/{endpoint}", json=body)
        response.raise_for_status()
        return response


@pytest.mark.parametrize("batch,stream", [(False, False), (True, False), (False, True)])
def test_callbacks_reach_request_owner(running_proxy, batch, stream):
    port, workers, *_ = running_proxy
    response = _completion(port, batch=batch, stream=stream, model="duplicate")
    payload = json.loads(response.text.split("data: ")[1].split("\n\n")[0]) if stream else response.json()
    callback_port = urlsplit(payload["metaserver"]).port
    assert callback_port == port if workers == 1 else port + 1 <= callback_port <= port + workers
    assert not urlsplit(payload["metaserver"]).query
    assert payload["callback_statuses"] == [200] * (4 if batch else 2)
    assert payload["prefill_calls"] == 1
    assert payload["uvicorn_version"] == uvicorn.__version__
    ids = payload["prefill_params"].get(proxy.BATCH_KV_TRANSFER_PARAMS, {})
    if batch:
        assert len(ids) == 2
        assert sorted(params["remote_block_ids"] for params in ids.values()) == [[[0]], [[1]]]


def test_metaserver_failure_and_unknown_request(running_proxy):
    port, workers, *_ = running_proxy
    response = _completion(port, model="fail-prefill").json()
    assert response["callback_statuses"] == [502]
    callback_port = port if workers == 1 else port + 1
    response = httpx.post(f"http://127.0.0.1:{callback_port}/v1/metaserver", json={"request_id": "missing"})
    assert response.status_code == 404


def test_shared_listener_and_worker_restart(running_proxy):
    port, workers, process, _, _, directory = running_proxy
    if workers == 1:
        pytest.skip("Worker replacement is a multi-process scenario")

    def listeners():
        # Windows reports inherited sockets under the parent PID, so identify
        # live Uvicorn children from their startup log instead of socket ownership.
        started = set(re.findall(r"Started server process \[(\d+)\]", (directory / "proxy.log").read_text()))
        return [child for child in psutil.Process(process.pid).children() if str(child.pid) in started]

    deadline = time.monotonic() + 30
    public_workers = listeners()
    while len(public_workers) < workers and time.monotonic() < deadline:
        time.sleep(0.1)
        public_workers = listeners()
    assert len(public_workers) == workers
    callback_ports = range(port + 1, port + workers + 1)
    for callback_port in callback_ports:
        _wait_http(callback_port, process)
    # Every callback port belongs to exactly one request worker, while the public
    # listener is shared. Callback responses must come from the advertised owner.
    with ThreadPoolExecutor(max_workers=16) as pool:
        responses = list(pool.map(lambda _: _completion(port).json(), range(40)))
    urls = [urlsplit(response["metaserver"]) for response in responses]
    assert all(port + 1 <= url.port <= port + workers and not url.query for url in urls)
    assert all(response["callback_statuses"] == [200] for response in responses)
    # Shared-socket scheduling need not send this finite batch to every worker.
    # Each dedicated listener serves the same app, so target it to verify every
    # worker's advertised callback address and complete D -> worker -> P flow.
    for callback_port in callback_ports:
        response = _completion(callback_port).json()
        assert urlsplit(response["metaserver"]).port == callback_port
        assert response["callback_statuses"] == [200]
    previous_pids = {child.pid for child in public_workers}
    public_workers[0].kill()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if any(child.pid not in previous_pids for child in listeners()):
            break
        time.sleep(0.1)
    else:
        pytest.fail("worker was not replaced")
    for callback_port in callback_ports:
        _wait_http(callback_port, process)
    with ThreadPoolExecutor(max_workers=16) as pool:
        recovered = list(pool.map(lambda _: _completion(port).json(), range(40)))
    assert all(response["callback_statuses"] == [200] for response in recovered)
    recovered_urls = [urlsplit(response["metaserver"]) for response in recovered]
    assert all(url.port in callback_ports and not url.query for url in recovered_urls)
    for callback_port in callback_ports:
        response = _completion(callback_port).json()
        assert urlsplit(response["metaserver"]).port == callback_port
        assert response["callback_statuses"] == [200]


def _serve_mock_backend(port):
    backend = FastAPI()
    calls: Counter[str] = Counter()
    params = {}

    @backend.get("/healthcheck")
    async def health():
        return {"status": "ok"}

    @backend.post("/v1/completions")
    @backend.post("/v1/chat/completions")
    async def complete(request: Request):
        body = await request.json()
        parent = request.headers["X-Request-Id"]
        kv = body["kv_transfer_params"]
        if kv.get("do_remote_decode"):
            calls[parent] += 1
            params[parent] = kv
            if body["model"] == "fail-prefill":
                return JSONResponse({"error": "prefill failed"}, status_code=503)
            await asyncio.sleep(0.05)
            return {"kv_transfer_params": {}}
        api = "/completions" if "prompt" in body else "/chat/completions"
        ids = proxy.get_api_request_ids(api, parent, body)
        async with httpx.AsyncClient(timeout=10, trust_env=False) as client:
            posts = []
            # The metaserver URL is caller-supplied; do not POST to it
            # wholesale. Callbacks in this mock always target the loopback
            # test server, so rebuild the URL from the trusted host and only
            # carry over port and path (CodeQL CWE-918).
            metaserver = urlsplit(kv["metaserver"])
            callback_url = f"http://127.0.0.1:{metaserver.port}{metaserver.path}"
            for index, request_id in enumerate(ids):
                metadata = {"request_id": request_id, "do_remote_decode": True, "remote_block_ids": [[index]]}
                for _ in range(2 if body["model"] == "duplicate" else 1):
                    posts.append(client.post(callback_url, json=metadata))
            callbacks = await asyncio.gather(*posts)
        result = {
            "uvicorn_version": uvicorn.__version__,
            "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
            "metaserver": kv["metaserver"],
            "callback_statuses": [response.status_code for response in callbacks],
            "prefill_calls": calls[parent],
            "prefill_params": params.get(parent),
        }
        if body.get("stream"):
            return StreamingResponse(
                iter([f"data: {json.dumps(result)}\n\ndata: [DONE]\n\n"]), media_type="text/event-stream"
            )
        return result

    uvicorn.run(backend, host="127.0.0.1", port=port)


def test_recompute_redispatches_updated_prompt(monkeypatch):
    state = proxy.ProxyState([("127.0.0.1", 1)], [("127.0.0.1", 2)])
    monkeypatch.setattr(proxy, "proxy_state", state)
    monkeypatch.setattr(
        proxy,
        "global_args",
        proxy.argparse.Namespace(host="127.0.0.1", port=9000, max_retries=1, retry_delay=0),
        raising=False,
    )
    prefill_prompts, decode_prompts = [], []

    async def prefill(client, idx, api, data, parent, **kwargs):
        prefill_prompts.append(data["prompt"])

    async def decode(client, api, data, request_id, **kwargs):
        decode_prompts.append(data["prompt"])
        await proxy.metaserver(_FakeResponse({"request_id": f"cmpl-{request_id}-0"}))
        first = len(decode_prompts) == 1
        content = "ab" if first else "c"
        for text, stop in ((content, None), ("", "recomputed" if first else "stop")):
            choice = dict(index=0, text=text, stop_reason=stop)
            yield b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"
        yield DONE

    monkeypatch.setattr(proxy, "send_request_to_service", prefill)
    monkeypatch.setattr(proxy, "stream_service_response_with_retry", decode)

    async def run():
        req = _FakeResponse(dict(model="model", prompt="hi", max_tokens=3, stream=True))
        response = await proxy._handle_completions("/completions", req)
        return b"".join([part async for part in response.body_iterator])

    result = asyncio.run(run())
    expected = ["hi", "hiab"]
    assert decode_prompts == expected
    assert prefill_prompts == expected
    assert result.endswith(DONE)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(("chat", "max_tokens"), [(True, 3), (False, None), (False, 3)])
def test_recompute_text_budget_and_chat_replay(monkeypatch, stream, chat, max_tokens):
    state = proxy.ProxyState([("127.0.0.1", 1)], [("127.0.0.1", 2)])
    monkeypatch.setattr(proxy, "proxy_state", state)
    monkeypatch.setattr(
        proxy,
        "global_args",
        proxy.argparse.Namespace(host="localhost", port=9000, max_retries=0, retry_delay=0),
        raising=False,
    )
    p_requests, d_requests = [], []
    first_message = "system" if stream else [{"type": "text", "text": "system"}]

    def prompt(data):
        return data["messages"][0]["content"] if chat else data["prompt"]

    async def prefill(client, idx, api, data, parent, **kwargs):
        p_requests.append((prompt(data), data["max_tokens"]))

    async def decode(client, api, data, request_id, **kwargs):
        d_requests.append((prompt(data), data["max_tokens"]))
        await proxy.metaserver(_FakeResponse({"request_id": proxy.get_api_request_id(api, request_id)}))
        first = len(d_requests) == 1

        def event(text, stop=None):
            choice = {"index": 0, "stop_reason": stop}
            if chat:
                choice["delta" if stream else "message"] = {"content": text}
            else:
                choice["text"] = text
            return {"choices": [choice], "usage": {"completion_tokens": 1}}

        if stream:
            yield proxy.encode_response(event("a" if first else "b"), True)
            yield proxy.encode_response(event("", "recomputed" if first else "stop"), True)
            yield DONE
        else:
            yield proxy.encode_response(event("a" if first else "b", "recomputed" if first else "stop"), False)

    monkeypatch.setattr(proxy, "send_request_to_service", prefill)
    monkeypatch.setattr(proxy, "stream_service_response_with_retry", decode)

    async def run():
        body = {"model": "m", "stream": stream, "max_tokens": max_tokens}
        if chat:
            body["messages"] = [
                {"role": "system", "content": first_message},
                {"role": "user", "content": "hi"},
            ]
            body["max_completion_tokens"] = 3
        else:
            body["prompt"] = "hi"
        response = await proxy._handle_completions("/chat/completions" if chat else "/completions", _FakeResponse(body))
        result = b"".join([part async for part in response.body_iterator]) if stream else response.body
        assert response.status_code == 200
        if chat:
            assert body["messages"][0]["role"] == "system"
            assert body["messages"][1]["content"] == "hi"
            assert body["max_completion_tokens"] == 3
        for backend in state.prefillers + state.decoders:
            await backend.client.aclose()
        return result

    result = asyncio.run(run())
    budget = 16 if max_tokens is None else max_tokens
    remaining = budget - 1 if stream else budget
    if chat:
        replayed = "systema" if stream else [{"type": "text", "text": "system"}, {"type": "text", "text": "a"}]
        assert p_requests == d_requests == [(first_message, max_tokens), (replayed, remaining)]
    else:
        assert p_requests == d_requests == [("hi", max_tokens), ("hia", remaining)]
    if stream:
        assert result.endswith(DONE)
        assert b'"error"' not in result
        if chat:
            events = [json.loads(frame[6:]) for frame in result.split(b"\n\n") if frame.startswith(b"data: {")]
            assert [event["choices"][0]["delta"]["content"] for event in events] == ["a", "b", ""]
    else:
        choice = json.loads(result)["choices"][0]
        assert (choice["message"]["content"] if chat else choice["text"]) == "ab"
    assert not state.req_data_dict
    assert not state.metaserver_dispatch_tasks
    assert not state.metaserver_expected_ids
    assert all(load == [0, 0] for load in state.scheduler.worker_loads[state.worker_token].values())


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("options", "error_code"),
    [
        ({"stop": "AB"}, "stop_recompute_unsupported"),
        ({"stop": ["AB"]}, "stop_recompute_unsupported"),
        ({"stop": []}, None),
        ({"stop": None}, None),
        ({"frequency_penalty": 1}, "recompute_unsupported"),
        ({"presence_penalty": -0.5}, "recompute_unsupported"),
        ({"frequency_penalty": 0, "presence_penalty": 0}, None),
        ({"prompt": [11, 12]}, "recompute_unsupported"),
        ({"prompt": [[11, 12]]}, "recompute_unsupported"),
        ({"n": 2}, "recompute_unsupported"),
        ({"prompt": ["hi", "bye"]}, "recompute_unsupported"),
    ],
)
def test_recompute_guards_before_replay(monkeypatch, stream, options, error_code):
    state = proxy.ProxyState([("127.0.0.1", 1)], [("127.0.0.1", 2)])
    monkeypatch.setattr(proxy, "proxy_state", state)
    monkeypatch.setattr(
        proxy,
        "global_args",
        proxy.argparse.Namespace(host="localhost", port=9000, max_retries=1, retry_delay=0),
        raising=False,
    )
    attempts: list[str] = []

    async def decode(client, api, data, request_id, **kwargs):
        attempts.append(request_id)
        first = len(attempts) == 1
        choice = {
            "index": 0,
            "text": "A" if first else "B",
            "stop_reason": "recomputed" if first else "stop",
            "finish_reason": "stop",
        }
        yield proxy.encode_response({"choices": [choice]}, stream)
        if stream:
            yield DONE

    monkeypatch.setattr(proxy, "stream_service_response_with_retry", decode)

    async def run():
        prompt = options.get("prompt", "hi")
        body = {"model": "m", "prompt": prompt, "max_tokens": 3, "stream": stream, **options}
        try:
            response = await proxy._handle_completions("/completions", _FakeResponse(body))
            result = b"".join([part async for part in response.body_iterator]) if stream else response.body
            assert response.status_code == (503 if error_code and not stream else 200)
            if error_code:
                assert body["prompt"] == prompt
            return result
        finally:
            for backend in state.prefillers + state.decoders:
                await backend.client.aclose()

    result = asyncio.run(run())
    if error_code:
        assert len(attempts) == 1
        payload = json.loads(result.split(b"\n\n")[0][6:]) if stream else json.loads(result)
        assert payload["error"]["code"] == error_code
        assert "choices" not in payload
    else:
        assert len(attempts) == 2
        assert b'"error"' not in result
    if stream:
        assert result.endswith(DONE)
    assert not state.req_data_dict
    assert not state.metaserver_dispatch_tasks
    assert all(load == [0, 0] for load in state.scheduler.worker_loads[state.worker_token].values())


@pytest.mark.parametrize("failure", ["response", "selection"])
def test_setup_failure_releases_decoder_and_request_state(monkeypatch, failure):
    state = proxy.ProxyState([("127.0.0.1", 1)], [("127.0.0.1", 2)])
    monkeypatch.setattr(proxy, "proxy_state", state)
    monkeypatch.setattr(proxy, "global_args", proxy.argparse.Namespace(host="127.0.0.1", port=9000), raising=False)
    release = Mock(wraps=state.release_decoder)
    monkeypatch.setattr(state, "release_decoder", release)

    def fail(*args, **kwargs):
        raise RuntimeError("injected setup failure")

    request = _FakeResponse({"messages": [{"content": "hi"}], "stream": True})
    if failure == "response":
        monkeypatch.setattr(proxy, "CompletionStreamingResponse", fail)
    elif failure == "selection":
        monkeypatch.setattr(state, "select_decoder", fail)

    async def run():
        with pytest.raises(RuntimeError, match="injected setup failure"):
            await proxy._handle_completions("/chat/completions", request)
        for backend in state.prefillers + state.decoders:
            await backend.client.aclose()

    asyncio.run(run())
    assert release.call_count == (0 if failure == "selection" else 1)
    assert all(load == [0, 0] for load in state.scheduler.worker_loads[state.worker_token].values())
    assert not state.req_data_dict
    assert not state.metaserver_expected_ids
    assert not state.metaserver_params
    assert not state.metaserver_ready_events
    assert not state.metaserver_dispatch_tasks


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_response_releases_decoder_exactly_once(monkeypatch, stream, failure):
    state = proxy.ProxyState([("127.0.0.1", 1)], [("127.0.0.1", 2)])
    monkeypatch.setattr(proxy, "proxy_state", state)
    monkeypatch.setattr(
        proxy,
        "global_args",
        proxy.argparse.Namespace(host="127.0.0.1", port=9000, max_retries=0, retry_delay=0),
        raising=False,
    )
    release = Mock(wraps=state.release_decoder)
    monkeypatch.setattr(state, "release_decoder", release)

    async def decode(*args, **kwargs):
        if failure:
            raise RuntimeError("injected backend failure")
        yield _frame("ok") + DONE

    monkeypatch.setattr(proxy, "stream_service_response_with_retry", decode)

    async def run():
        req = _FakeResponse({"messages": [{"content": "hi"}], "stream": stream})
        if failure and not stream:
            with pytest.raises(RuntimeError, match="injected backend failure"):
                await proxy._handle_completions("/chat/completions", req)
        else:
            response = await proxy._handle_completions("/chat/completions", req)
            if stream:
                assert release.call_count == 0
                result = b"".join([part async for part in response.body_iterator])
                assert result.endswith(DONE)
                assert (b'"error"' in result) == failure
                if failure:
                    payload = json.loads(result.split(b"\n\n", 1)[0][6:])
                    assert payload["error"]["code"] == "500"
        for backend in state.prefillers + state.decoders:
            await backend.client.aclose()

    asyncio.run(run())
    release.assert_called_once()
    assert all(load == [0, 0] for load in state.scheduler.worker_loads[state.worker_token].values())
    assert not state.req_data_dict


@pytest.mark.parametrize("message_type", ["http.response.start", "http.response.body"])
def test_stream_send_failure_releases_decoder_and_request_state(monkeypatch, message_type):
    state = proxy.ProxyState([("127.0.0.1", 1)], [("127.0.0.1", 2)])
    monkeypatch.setattr(proxy, "proxy_state", state)
    monkeypatch.setattr(
        proxy,
        "global_args",
        proxy.argparse.Namespace(host="localhost", port=9000, max_retries=1, retry_delay=0),
        raising=False,
    )
    release = Mock(wraps=state.release_decoder)
    monkeypatch.setattr(state, "release_decoder", release)
    decode_started = False

    async def decode(*args, **kwargs):
        nonlocal decode_started
        decode_started = True
        yield _frame("partial")
        yield DONE

    async def send(message):
        if message["type"] == message_type:
            raise OSError("client disconnected")

    async def receive():
        await asyncio.Future()

    monkeypatch.setattr(proxy, "stream_service_response_with_retry", decode)

    async def run():
        try:
            response = await proxy._handle_completions("/completions", _FakeResponse({"prompt": "hi", "stream": True}))
            with pytest.raises((OSError, ClientDisconnect)):
                await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
            assert decode_started == (message_type == "http.response.body")
            release.assert_called_once()
            assert not state.req_data_dict
            assert not state.metaserver_expected_ids
            assert all(load == [0, 0] for load in state.scheduler.worker_loads[state.worker_token].values())
        finally:
            for backend in state.prefillers + state.decoders:
                await backend.client.aclose()

    asyncio.run(run())


if __name__ == "__main__":
    _serve_mock_backend(int(sys.argv[2]))
