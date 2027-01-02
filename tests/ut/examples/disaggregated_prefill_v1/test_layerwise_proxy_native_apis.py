"""Tests for Anthropic Messages, OpenAI Responses and Models in the layerwise proxy.

vLLM's own API handlers serve P and D here, with only the engine and the
renderer faked. Request IDs, request validation and the wire format of a
recomputed response therefore come from vLLM instead of from assumptions in
the test.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from vllm.entrypoints.anthropic.api_router import router as messages_router
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.openai.responses.api_router import router as responses_router
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.inputs import tokens_input
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.renderers.online_renderer import ResponsesRenderResult
from vllm.sampling_params import RequestOutputKind
from vllm.v1.core.sched.scheduler import Scheduler

from examples.disaggregated_prefill_v1 import (
    load_balance_proxy_layerwise_server_example as proxy,
)
from vllm_ascend.core.recompute_scheduler import RecomputeReqInfo, RecomputeScheduler

BODIES = {
    "/messages": {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]},
    "/responses": {"model": "m", "max_output_tokens": 8, "input": "hi", "request_id": "client-id"},
}


def _request(body: dict) -> SimpleNamespace:
    return SimpleNamespace(json=AsyncMock(return_value=body), body=AsyncMock(return_value=json.dumps(body).encode()))


def _recompute_output(request_id: str):
    """Return the output RecomputeScheduler emits for a request that goes back to P."""
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduled = SimpleNamespace(recomputed_reqs=[RecomputeReqInfo(request_id, 0)])
    with patch.object(Scheduler, "update_from_output", return_value={}):
        return scheduler.update_from_output(scheduled, MagicMock())[0].outputs[0]


class _Engine:
    """Fake engine that calls the metaserver on D as the layerwise connector does."""

    def __init__(self, recompute: bool) -> None:
        self.recompute = recompute
        self.requests: list[tuple] = []

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        transfer = sampling_params.extra_args["kv_transfer_params"]
        self.requests.append((request_id, sampling_params, transfer))
        if transfer["do_remote_prefill"]:
            await proxy.metaserver(
                _request({"request_id": request_id, "do_remote_prefill": False, "do_remote_decode": True})
            )
        text, token_ids = "OK", [7]
        if sampling_params.output_kind is not RequestOutputKind.FINAL_ONLY:
            yield self._output(request_id, text, token_ids, None)
            text, token_ids = "", []
        if self.recompute:
            stop = _recompute_output(request_id)
            yield self._output(
                request_id, text, token_ids, str(stop.finish_reason), stop.stop_reason, stop.kv_transfer_params
            )
        else:
            yield self._output(request_id, text, [*token_ids, 2], "stop")

    @staticmethod
    def _output(request_id, text, token_ids, finish_reason, stop_reason=None, kv_transfer_params=None):
        completion = CompletionOutput(
            index=0,
            text=text,
            token_ids=token_ids,
            cumulative_logprob=None,
            logprobs=None,
            finish_reason=finish_reason,
            stop_reason=stop_reason,
        )
        return RequestOutput(
            request_id=request_id,
            prompt=None,
            prompt_token_ids=[1, 2],
            prompt_logprobs=None,
            outputs=[completion],
            finished=finish_reason is not None,
            kv_transfer_params=kv_transfer_params,
        )


def _vllm_client(engine: _Engine) -> httpx.AsyncClient:
    """Serve vLLM's Messages and Responses routes on top of ``engine``."""
    engine_client = MagicMock(errored=False, generate=engine.generate, is_tracing_enabled=AsyncMock(return_value=False))
    engine_client.model_config = MagicMock(max_model_len=64, generation_config="auto", override_generation_config={})
    engine_client.model_config.get_diff_sampling_param.return_value = {}
    models = MagicMock(lora_requests={}, skip_model_name_validation=True)
    models.model_name.return_value = "m"
    prompt = tokens_input([1, 2])
    renderer = MagicMock(
        use_harmony=False,
        parser=None,
        render_chat=AsyncMock(return_value=([], [prompt])),
        render_responses=AsyncMock(return_value=ResponsesRenderResult(messages=[], engine_input=prompt)),
    )
    renderer.renderer.tokenizer = None
    renderer.validate_chat_template.return_value = None
    renderer.get_chat_response_role.return_value = "assistant"
    renderer.prepare_parser.return_value = (None, MagicMock(chat_template_kwargs={}))

    app = FastAPI()
    app.include_router(messages_router)
    app.include_router(responses_router)
    app.state.enable_server_load_tracking = False
    app.state.anthropic_serving_messages = AnthropicServingMessages(
        engine_client, models, "assistant", online_renderer=renderer, request_logger=None
    )
    app.state.openai_serving_responses = OpenAIServingResponses(engine_client, models, renderer, request_logger=None)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://vllm/v1")


def _run(monkeypatch, api: str, body: dict, recompute: bool = False, decode_transport=None):
    """Send one request through the proxy and return its body, status and engine requests.

    ``decode_transport`` replaces the vLLM server on D.
    """
    state = proxy.ProxyState([("127.0.0.1", 1)], [("127.0.0.1", 2)])
    args = SimpleNamespace(host="127.0.0.1", port=9000, max_retries=2, retry_delay=0)
    monkeypatch.setattr(proxy, "proxy_state", state)
    monkeypatch.setattr(proxy, "global_args", args, raising=False)
    prefill, decode = _Engine(recompute=False), _Engine(recompute)

    async def run():
        for server, engine in ((state.prefillers[0], prefill), (state.decoders[0], decode)):
            await server.client.aclose()
            server.client = _vllm_client(engine)
        if decode_transport is not None:
            await state.decoders[0].client.aclose()
            state.decoders[0].client = httpx.AsyncClient(transport=decode_transport, base_url="http://vllm/v1")
        response = await proxy._handle_completions(api, _request(body))
        if hasattr(response, "body_iterator"):
            return b"".join([chunk async for chunk in response.body_iterator]), response.status_code
        return response.body, response.status_code

    content, status = asyncio.run(asyncio.wait_for(run(), timeout=30))
    assert not state.req_data_dict
    assert all(load == [0, 0] for load in state.scheduler.worker_loads[state.worker_token].values())
    return content, status, prefill.requests, decode.requests


def _events(content: bytes) -> list[dict]:
    return [json.loads(frame.split(b"data: ", 1)[1]) for frame in content.split(b"\n\n") if frame]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("api", ["/messages", "/responses"])
def test_native_api_reaches_prefill_through_metaserver(monkeypatch, api, stream):
    content, status, prefills, decodes = _run(monkeypatch, api, {**BODIES[api], "stream": stream})

    assert status == 200
    assert len(prefills) == len(decodes) == 1
    (prefill_id, prefill_params, transfer), (decode_id, decode_params, _) = prefills[0], decodes[0]
    # P and D pair their KV transfer by engine request ID.
    assert prefill_id == decode_id == transfer["request_id"]
    assert (prefill_params.max_tokens, prefill_params.min_tokens, decode_params.max_tokens) == (1, 1, 8)
    if stream:
        assert b"event: " in content
        last = _events(content)[-1]
        assert last["type"] == ("message_stop" if api == "/messages" else "response.completed")
    else:
        document = json.loads(content)
        block = document["content"][0] if api == "/messages" else document["output"][0]["content"][0]
        assert block["text"] == "OK"


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("api", ["/messages", "/responses"])
def test_native_recompute_returns_protocol_error(monkeypatch, api, stream):
    content, status, *_ = _run(monkeypatch, api, {**BODIES[api], "stream": stream}, recompute=True)

    if not stream:
        assert (status, json.loads(content)["error"]["code"]) == (503, "recompute_unsupported")
        return
    # The stream ends with a protocol error instead of a normal final event.
    *forwarded, error = _events(content)
    assert not {"message_delta", "message_stop", "response.completed"} & {event["type"] for event in forwarded}
    assert error["type"] == "error"
    if api == "/messages":
        assert "recompute_unsupported" in error["error"]["message"]
    else:
        assert error["code"] == "recompute_unsupported"
        assert error["sequence_number"] == forwarded[-1]["sequence_number"] + 1


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("api", ["/messages", "/responses"])
@pytest.mark.parametrize("backend_status, status, attempts", [(400, 400, 1), (503, 503, 2), (None, 502, 2)])
def test_decode_failure_keeps_http_status(monkeypatch, api, stream, backend_status, status, attempts):
    error = {"error": {"message": "prompt is too long", "type": "invalid_request_error"}}
    calls = []

    def decode(request):
        calls.append(request)
        if backend_status is None:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(backend_status, json=error)

    body = {**BODIES[api], "stream": stream}
    content, returned, prefills, _ = _run(monkeypatch, api, body, decode_transport=httpx.MockTransport(decode))

    assert (returned, len(calls)) == (status, attempts)
    if backend_status is None:
        assert json.loads(content)["error"]["code"] == "decode_backend_unavailable"
    else:
        assert json.loads(content) == error
    assert not prefills


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("api", ["/messages", "/responses"])
@pytest.mark.parametrize("body", [b"", b": ping\n\n", b"data: [DONE]\n\n", b'data: {"type": "mess'])
def test_decode_eof_before_first_event_returns_502(monkeypatch, api, stream, body):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    content, status, *_ = _run(monkeypatch, api, {**BODIES[api], "stream": stream}, decode_transport=transport)

    assert (status, json.loads(content)["error"]["code"]) == (502, "decode_backend_incomplete")


def test_client_stop_sequence_is_not_a_recompute():
    event = {"type": "message_delta", "delta": {"stop_reason": "stop_sequence", "stop_sequence": "recomputed"}}
    assert proxy.is_native_recompute("/messages", event, {})
    assert not proxy.is_native_recompute("/messages", event, {"stop_sequences": ["recomputed"]})


@pytest.mark.parametrize("option", [{"background": True}, {"previous_response_id": "resp_old"}])
def test_responses_rejects_backend_local_state(monkeypatch, option):
    content, status, prefills, decodes = _run(monkeypatch, "/responses", {**BODIES["/responses"], **option})

    error = json.loads(content)["error"]
    assert (status, error["code"]) == (400, "unsupported_parameter")
    assert next(iter(option)) in error["message"]
    assert not prefills and not decodes


MODELS = {"object": "list", "data": [{"id": "m"}]}


@pytest.mark.parametrize(
    "status, body",
    [
        (500, json.dumps(MODELS).encode()),
        (200, b""),
        (200, b"<html>"),
        (200, b"\xff"),
        (200, b"[]"),
        (200, b'{"object": "list"}'),
        (200, b'{"object": "list", "data": []}'),
        (200, b'{"object": "list", "data": [{"object": "model"}]}'),
    ],
)
@pytest.mark.parametrize("decoder_healthy", [True, False])
def test_models_skips_backend_without_valid_list(monkeypatch, status, body, decoder_healthy):
    state = proxy.ProxyState([("127.0.0.1", 1)], [("127.0.0.1", 2)])
    monkeypatch.setattr(proxy, "proxy_state", state)
    bad = (status, body)
    replies = [bad, (200, json.dumps(MODELS).encode()) if decoder_healthy else bad]

    async def run():
        for server, (code, content) in zip(state.prefillers + state.decoders, replies):
            await server.client.aclose()
            transport = httpx.MockTransport(lambda request, c=code, b=content: httpx.Response(c, content=b))
            server.client = httpx.AsyncClient(transport=transport, base_url=server.url)
        return await proxy.handle_models()

    response = asyncio.run(run())
    if decoder_healthy:
        assert (response.status_code, json.loads(response.body)) == (200, MODELS)
    else:
        assert response.status_code == 503
        assert json.loads(response.body)["error"]["code"] == "models_unavailable"
