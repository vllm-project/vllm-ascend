"""Tests for the layerwise PD load balance proxy's response reassembly.

The decode backend answers with SSE, but the network does not respect frame
boundaries: a frame can arrive split across two reads, and two frames can be
coalesced into a single read. The proxy must reassemble frames before parsing
them, otherwise it misses the frame's ``stop_reason`` and never runs its
recompute retry.
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples" / "disaggregated_prefill_v1"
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
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 20,
            "stream": stream,
        }
    )

    try:
        response = await proxy._handle_completions("/v1/chat/completions", request)
        return [chunk async for chunk in response.body_iterator]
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
            {"choices": [{"message": {"content": content}, "stop_reason": stop}], "usage": {"completion_tokens": 1}}
        ).encode()

    raw = reply("first", "recomputed")
    chunks = asyncio.run(_run_proxy([[raw[:9], raw[9:]], [reply("second")]], stream=False))
    result = json.loads(b"".join(chunks))
    assert result["choices"][0]["message"]["content"] == "firstsecond"


@pytest.mark.parametrize("token_prompt", [False, True])
def test_recompute_redispatches_updated_prompt(monkeypatch, token_prompt):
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
        ids = [101, 102] if first else [103]
        for text, token_ids, stop in ((content, ids, None), ("", [], "recomputed" if first else "stop")):
            choice = dict(index=0, text=text, token_ids=token_ids, stop_reason=stop)
            yield b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"
        yield DONE

    monkeypatch.setattr(proxy, "send_request_to_service", prefill)
    monkeypatch.setattr(proxy, "stream_service_response_with_retry", decode)
    prompt = [11, 12] if token_prompt else "hi"

    async def run():
        req = _FakeResponse(dict(model="model", prompt=prompt, max_tokens=3, stream=True, return_token_ids=True))
        response = await proxy._handle_completions("/completions", req)
        return b"".join([part async for part in response.body_iterator])

    result = asyncio.run(run())
    expected = [prompt, [11, 12, 101, 102] if token_prompt else "hiab"]
    assert decode_prompts == expected
    assert prefill_prompts == expected
    assert result.endswith(DONE)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("return_ids", [True, False])
def test_flat_token_replay_preserves_usage_and_multiple_attempts(monkeypatch, stream, return_ids):
    state = proxy.ProxyState([("127.0.0.1", 1)], [("127.0.0.1", 2)])
    monkeypatch.setattr(proxy, "proxy_state", state)
    monkeypatch.setattr(
        proxy,
        "global_args",
        proxy.argparse.Namespace(host="localhost", port=9000, max_retries=1, retry_delay=0),
        raising=False,
    )
    p_requests, d_requests = [], []

    async def send(client, idx, api, data, parent, **kwargs):
        p_requests.append((parent, data["prompt"]))

    async def decode(client, api, data, request_id, **kwargs):
        step = len(d_requests)
        d_requests.append((request_id, data["prompt"], data["max_tokens"], data["min_tokens"]))
        assert data["return_token_ids"] == return_ids
        await proxy.metaserver(_FakeResponse({"request_id": f"cmpl-{request_id}-0"}))
        ids = [[13, 14], [], [15]][step]
        text = ["ab", "", "c"][step]

        def event(content, token_ids, stop=None):
            choice = {"text": content, "index": 0, "finish_reason": "stop" if stop else None, "stop_reason": stop}
            if return_ids:
                choice.update(token_ids=token_ids, prompt_token_ids=data["prompt"])
            payload = {"id": request_id, "choices": [choice]}
            if stop == "recomputed":
                payload["kv_transfer_params"] = {"recomputed_output_token_ids": ids}
            return payload

        usage = {
            "prompt_tokens": len(data["prompt"]),
            "completion_tokens": len(ids),
            "total_tokens": len(data["prompt"]) + len(ids),
        }
        stop = "recomputed" if step < 2 else "stop"
        if stream:
            if ids:
                yield proxy.encode_response(event(text, ids), True)
            yield proxy.encode_response(event("", [], stop), True)
            yield proxy.encode_response({"id": request_id, "choices": [], "usage": usage}, True)
            yield DONE
        else:
            yield json.dumps(dict(**event(text, ids, stop), usage=usage)).encode()

    monkeypatch.setattr(proxy, "send_request_to_service", send)
    monkeypatch.setattr(proxy, "stream_service_response_with_retry", decode)

    async def run():
        req = _FakeResponse(
            dict(model="m", prompt=[11, 12], max_tokens=3, min_tokens=3, stream=stream, return_token_ids=return_ids)
        )
        response = await proxy._handle_completions("/completions", req)
        return [chunk async for chunk in response.body_iterator]

    chunks = asyncio.run(run())
    assert len(set(r[0] for r in d_requests)) == 3
    assert [(r[1], r[2], r[3]) for r in d_requests] == [
        ([11, 12], 3, 3),
        ([11, 12, 13, 14], 1, 1),
        ([11, 12, 13, 14], 1, 1),
    ]
    assert p_requests == [(key, prompt) for key, prompt, *_ in d_requests]
    if stream:
        assert chunks[-1] == DONE
        payloads = [json.loads(x.removeprefix(b"data: ")) for x in chunks[:-1]]
    else:
        payloads = [json.loads(b"".join(chunks))]
    assert {p["id"] for p in payloads} == {d_requests[0][0]}
    choices = [c for p in payloads for c in p["choices"]]
    assert "".join(c["text"] for c in choices) == "abc"
    assert [t for c in choices for t in c.get("token_ids", [])] == ([13, 14, 15] if return_ids else [])
    assert payloads[-1]["usage"] == dict(prompt_tokens=2, completion_tokens=3, total_tokens=5)
    assert not state.req_data_dict
    assert not state.metaserver_dispatch_tasks
