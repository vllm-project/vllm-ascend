# SPDX-License-Identifier: Apache-2.0
"""Wire formats used by the standalone layerwise EPD example proxy."""

import asyncio
import json
from collections.abc import Iterator
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, ValidationError
from starlette.types import Receive, Send

# Preserve vLLM's field precedence when a UUID is supplied or type is omitted.
_MEDIA_FIELDS = (
    "image_url",
    "image_pil",
    "image_embeds",
    "audio_embeds",
    "video_embeds",
    "audio_url",
    "input_audio",
    "video_url",
)
MEDIA_TYPES = frozenset(_MEDIA_FIELDS)
# SSE accepts LF, CRLF and CR line endings.
_SSE_ENDINGS = (b"\n\n", b"\n\r\n", b"\r\r")
_ADMISSION_REJECTIONS = tuple(
    message + " Please try again later or on a different instance."
    for message in (
        "The engine has faulted and cannot accept new requests.",
        "The engine is currently busy and cannot accept new requests.",
        "The engine has reached its prefill token backlog limit.",
    )
)


def is_admission_rejection(body: bytes) -> bool:
    """Match vLLM's explicit pre-dispatch 503s without importing vLLM in the pull proxy."""
    try:
        error = json.loads(body)["error"]
        return (
            error["type"] == "Service Unavailable"
            and error["code"] == 503
            and error["message"] in _ADMISSION_REJECTIONS
        )
    except (KeyError, TypeError, ValueError):
        return False


class InvalidStageResponse(HTTPException):
    """A possibly accepted POST lost its reply or returned an error. Do not replay it."""

    def __init__(self, detail: str | dict, *, status_code: int = 502) -> None:
        # The OpenAI SDK otherwise retries a 5xx before the first response bytes.
        super().__init__(status_code=status_code, detail=detail, headers={"x-should-retry": "false"})


class EmptyDecodeResponse(InvalidStageResponse):
    """D accepted the request but returned neither a completion nor a stream."""

    def __init__(self) -> None:
        super().__init__({"stage": "decode", "error": "empty_response"})


class _StreamOptions(BaseModel):
    model_config = ConfigDict(extra="allow")
    include_usage: bool | None = False


class _RoutingFields(BaseModel):
    n: int | None = 1
    use_beam_search: bool = False
    stream: bool | None = False
    stream_options: _StreamOptions | None = None


class _CompletionRoutingFields(_RoutingFields):
    n: int = 1
    # Match CompletionRequest's union order when distinguishing token IDs from a prompt batch.
    prompt: list[NonNegativeInt] | list[list[NonNegativeInt]] | str | list[str] | None = None


def normalize_routing_fields(request: dict, *, completion: bool = False) -> dict:
    """Match vLLM 0.34 coercion before choosing a handoff or interpreting the decode stream."""
    params = request.get("kv_transfer_params")
    if isinstance(params, dict) and params.get("do_virtual"):
        raise HTTPException(status_code=400, detail="EPD requires a real KV transfer")
    fields = _CompletionRoutingFields if completion else _RoutingFields
    try:
        normalized = fields.model_validate(request)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail="Invalid prompt or generation options") from exc
    # Leave model-specific arguments and omitted defaults to the backend.
    return {**request, **normalized.model_dump(exclude_unset=True)}


def prompt_count(request: dict) -> int:
    """vLLM concatenates embeddings and prompts. A flat token list is one prompt."""
    prompt = request.get("prompt")
    embeds = request.get("prompt_embeds")
    count = len(embeds) if isinstance(embeds, list) else int(embeds is not None)
    if isinstance(prompt, list) and prompt and not isinstance(prompt[0], int):
        return count + len(prompt)
    return max(1, count + int(prompt is not None))


def _choice_count(request: dict, expected_id: str) -> int:
    prompts = prompt_count(request) if expected_id.startswith("cmpl-") else 1
    return prompts * (request.get("n") or 1)


def _finished(choice: dict, stage: str = "decode") -> bool:
    reason = choice.get("finish_reason")
    if reason is None and stage == "decode":
        return False
    if not isinstance(reason, str) or not reason or reason in ("error", "abort"):
        raise InvalidStageResponse({"stage": stage, "error": "invalid_stage_response"})
    return True


def parse_stage_response(
    stage: str, body: bytes, expected_id: str, request: dict, *, pull_prefill: bool = False
) -> dict:
    """Bind a successful JSON response to this request before trusting its contents."""
    if stage == "decode" and not body:
        raise EmptyDecodeResponse()
    try:
        result = json.loads(body)
    except ValueError as exc:
        raise InvalidStageResponse({"stage": stage, "error": "invalid_json"}) from exc
    if not isinstance(result, dict):
        result = {}
    if pull_prefill:
        params = result.get("kv_transfer_params")
        if not isinstance(params, dict) or not params:
            raise InvalidStageResponse({"stage": stage, "error": "missing_kv_transfer_params"})
        validate_pull_allocation(params, expected_id)
    field, kind = ("text", str) if expected_id.startswith("cmpl-") else ("message", dict)
    choices = result.get("choices")
    if (
        result.get("id") != expected_id
        or result.get("error") is not None
        or not isinstance(choices, list)
        or not choices
        or not all(
            isinstance(c, dict) and isinstance(c.get(field), kind) and (stage == "decode" or _finished(c, stage))
            for c in choices
        )
    ):
        raise InvalidStageResponse({"stage": stage, "error": "invalid_stage_response"})
    if stage == "decode":
        count = _choice_count(request, expected_id)
        indices = [c.get("index") for c in choices]
        if (
            len(indices) != count
            or any(type(i) is not int for i in indices)
            or set(indices) != set(range(count))
            or not all(_finished(c) and (kind is str or c[field]) for c in choices)
        ):
            raise InvalidStageResponse("Incomplete decode choices")
    return result


class _ErrorInfo(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    message: str
    type: str
    param: str | None = None
    code: int = Field(ge=400, lt=600)


class _DecodeStreamError(InvalidStageResponse):
    def __init__(self, info: _ErrorInfo) -> None:
        super().__init__(info.model_dump(exclude_unset=True), status_code=info.code)


class SSEBuffer:
    """Validate whole SSE events before forwarding their original bytes."""

    def __init__(self, request: dict, expected_id: str) -> None:
        self._tail = bytearray()
        self._expected_id = expected_id
        self._count = _choice_count(request, expected_id)
        self._finished: set[int] = set()
        self._needs_usage = bool((request.get("stream_options") or {}).get("include_usage"))
        self._received_usage = False
        self.has_choices = False
        self._started = False
        self._done = False

    @property
    def choices_finished(self) -> bool:
        return len(self._finished) == self._count

    @property
    def complete(self) -> bool:
        return self.choices_finished and (not self._needs_usage or self._received_usage)

    def feed(self, chunk: bytes) -> Iterator[bytes]:
        self._started = True
        ready = self._complete_events(chunk)
        if not ready:
            return
        start = offset = 0
        for line in ready.splitlines(keepends=True):
            if line in (b"\n", b"\r", b"\r\n"):
                if start < offset:
                    try:
                        self._validate_event(ready[start:offset])
                    except _DecodeStreamError:
                        # vLLM may send the last generated token and its error in
                        # one read. Preserve that token just as for separate reads.
                        if start:
                            yield ready[:start]
                        raise
                start = offset + len(line)
            offset += len(line)
        yield ready

    def _complete_events(self, chunk: bytes) -> bytes:
        tail = self._tail
        if not tail and chunk.endswith(_SSE_ENDINGS):
            return chunk
        # Transport reads can split JSON or a UTF-8 code point. Forward all
        # complete events now and discard the partial event on a read error.
        previous = len(tail)
        tail.extend(chunk)
        end = 0
        for separator in _SSE_ENDINGS:
            # Only the new bytes and a possible split separator need scanning.
            pos = tail.rfind(separator, max(0, previous - len(separator) + 1))
            if pos >= 0:
                end = max(end, pos + len(separator))
        if end:
            ready = bytes(tail[:end])
            del tail[:end]
            return ready
        return b""

    def finish(self) -> bytes | None:
        if not self._started:
            raise EmptyDecodeResponse()
        tail = bytes(self._tail).strip()
        self._tail.clear()
        if tail:
            self._validate_event(tail)
        if not self.complete:
            raise InvalidStageResponse("Incomplete decode response")
        # The OpenAI SDK dispatches an event only at a blank line.
        return tail + b"\n\n" if tail else None

    def _validate_event(self, raw: bytes) -> None:
        lines = raw.splitlines()
        payload = b"\n".join(line[5:] for line in lines if line.startswith(b"data:")).strip()
        if not payload and all(line.startswith(b":") for line in lines):
            return  # Heartbeat.
        if self._done:
            raise InvalidStageResponse("Unexpected data after [DONE]")
        if payload == b"[DONE]":
            if not self.complete:
                raise InvalidStageResponse("Incomplete decode response")
            self._done = True
            return
        try:
            event = json.loads(payload.decode("utf-8"))
        except ValueError as exc:
            raise InvalidStageResponse("Incomplete decode event") from exc
        # vLLM emits an ErrorResponse without a completion ID on generation failure.
        if isinstance(event, dict) and len(event) == 1 and "error" in event:
            try:
                info = _ErrorInfo.model_validate(event["error"])
            except ValidationError as exc:
                raise InvalidStageResponse("Invalid decode event") from exc
            raise _DecodeStreamError(info)
        if not isinstance(event, dict) or event.get("id") != self._expected_id or event.get("error") is not None:
            raise InvalidStageResponse("Invalid decode event")
        choices = event.get("choices")
        if not isinstance(choices, list) or self._received_usage:
            raise InvalidStageResponse("Invalid decode choices")
        if not choices:
            # Continuous per-token usage cannot replace the final aggregate.
            usage = event.get("usage")
            if not self.choices_finished or not isinstance(usage, dict) or not usage:
                raise InvalidStageResponse("Incomplete decode response")
            self._received_usage = True
        field, kind = ("text", str) if self._expected_id.startswith("cmpl-") else ("delta", dict)
        for choice in choices:
            index = choice.get("index") if isinstance(choice, dict) else None
            if type(index) is not int or not 0 <= index < self._count or index in self._finished:
                raise InvalidStageResponse("Invalid decode choice index")
            if not isinstance(choice.get(field), kind):
                raise InvalidStageResponse(f"Invalid decode {field}")
            if _finished(choice):
                self._finished.add(index)
        if choices:
            self.has_choices = True


class DecodeStreamingResponse(StreamingResponse):
    """Wait for actual response bytes while the downstream status can still change."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stream_task: asyncio.Task | None = None
        self._disconnected = False

    async def listen_for_disconnect(self, receive: Receive) -> None:
        await super().listen_for_disconnect(receive)
        # Starlette's task group schedules cancellation for a later turn.
        # Cancel now so an E/P read ready on this turn cannot start P/D.
        self._disconnected = True
        if self._stream_task is not None:
            self._stream_task.cancel()

    async def stream_response(self, send: Send) -> None:
        if self._disconnected:
            return
        self._stream_task = asyncio.current_task()
        try:
            await self._send_chunks(send)
        finally:
            self._stream_task = None

    async def _next_chunk(self) -> bytes | None:
        async for chunk in self.body_iterator:
            if chunk:
                return chunk
        return None

    async def _send_chunks(self, send: Send) -> None:
        try:
            chunk = await self._next_chunk()
            if chunk is None:
                raise EmptyDecodeResponse()
        except HTTPException as exc:
            key = "error" if isinstance(exc, _DecodeStreamError) else "detail"
            error = JSONResponse({key: exc.detail}, status_code=exc.status_code, headers=exc.headers)
            await send({"type": "http.response.start", "status": error.status_code, "headers": error.raw_headers})
            await send({"type": "http.response.body", "body": error.body})
            return
        await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
        final = b""
        done_sent = False
        while chunk is not None:
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
            # Heartbeats can follow [DONE] in this or later reads.
            if not done_sent and b"[DONE]" in chunk:
                done_sent = any(
                    line.startswith(b"data:") and line[5:].strip() == b"[DONE]" for line in chunk.splitlines()
                )
            try:
                chunk = await self._next_chunk()
            except HTTPException as exc:
                if self.media_type != "text/event-stream":
                    raise
                # The final HTTP chunk can be lost after vLLM's terminal event.
                # Keep the transport outcome in metrics without sending a second ending.
                if done_sent:
                    break
                # HTTP status is committed. Only complete events have been sent.
                if isinstance(exc, _DecodeStreamError):
                    info = exc.detail
                else:
                    message = exc.detail if isinstance(exc.detail, str) else "The decode stream was interrupted"
                    info = {"message": message, "type": "server_error", "param": None, "code": exc.status_code}
                final = b"data: " + json.dumps({"error": info}).encode() + b"\n\n"
                break
        await send({"type": "http.response.body", "body": final, "more_body": False})


def one_token_request(request: dict, *, min_tokens: int = 0) -> dict:
    """Keep sampling fan-out on the final stage. Encoder-only cannot run beam search."""
    payload = {**request, "max_tokens": 1, "stream": False}
    payload.pop("stream_options", None)
    payload.pop("use_beam_search", None)
    if "n" in payload:
        payload["n"] = 1
    if "max_completion_tokens" in payload:
        payload["max_completion_tokens"] = 1
    if min_tokens or "min_tokens" in payload:
        payload["min_tokens"] = min_tokens
    return payload


def message_parts(payload: dict) -> Iterator[tuple[str, dict]]:
    """Classify parts for routing without rewriting the request sent to the model."""
    messages = payload.get("messages", [])
    if not isinstance(messages, list):
        raise HTTPException(status_code=400, detail="messages must be a list")
    for message in messages:
        if not isinstance(message, dict):
            raise HTTPException(status_code=400, detail="Each message must be an object")
        content = message.get("content")
        if content is None:
            continue
        if isinstance(content, str):
            content = [content]
        if not isinstance(content, list):
            raise HTTPException(status_code=400, detail="Invalid message content")
        for part in content:
            if isinstance(part, str):
                yield "text", {"text": part}
                continue
            if not isinstance(part, dict) or not isinstance(part.get("type", ""), str):
                raise HTTPException(status_code=400, detail="Invalid message content part")
            kind = part.get("type", "")
            if not kind or part.get("uuid") is not None:
                for key in _MEDIA_FIELDS:
                    # A video embedding can include its soundtrack in the same part.
                    if key in part and not (kind == "video_embeds" and key == "audio_embeds"):
                        kind = key
                        break
            if kind == "input_image":
                kind = "image_url"
            # JSON cannot carry a PIL object. vLLM accepts image_pil=null with
            # a UUID to reuse a previously processed image.
            if kind == "image_pil" and (part.get("image_pil") is not None or not part.get("uuid")):
                raise HTTPException(status_code=400, detail="Invalid image input")
            if kind == "text" and not isinstance(part.get("text", ""), str):
                raise HTTPException(status_code=400, detail="Invalid text input")
            yield kind, part


def media_data(kind: str, part: dict, *, combined_pd: bool) -> object:
    """Separate P and D must process the same media bytes."""
    data = part.get(kind)
    if kind.endswith("_url") and isinstance(data, dict):
        data = data.get("url")
    elif kind == "input_audio" and isinstance(data, dict):
        data = data.get("data")

    if not data:
        # A separately selected P may have a cold processor cache. Detect
        # missing media before D reserves blocks for a transfer that cannot run.
        if combined_pd and part.get("uuid") and kind in part:
            return None
        raise HTTPException(status_code=400, detail=f"Missing {kind} data for this deployment")
    if not combined_pd and kind.endswith("_url"):
        # Independent downloads can differ. D would then cache P's KV under
        # the identifier of the media D saw, even with a valid allocation ID.
        if not isinstance(data, str) or not data.startswith(("data:", "file://")):
            raise HTTPException(status_code=400, detail="Separate P and D require inline media or a shared file URL")
    return data


class _Allocation(BaseModel):
    """Required Mooncake wire fields. Forward the original dict including connector extensions."""

    model_config = ConfigDict(strict=True, str_min_length=1)
    remote_engine_id: str = Field(pattern=r"^\S+$")
    remote_host: str = Field(pattern=r"^\S+$")
    remote_port: int = Field(gt=0, le=65535)
    remote_block_ids: list[list[NonNegativeInt]]
    do_remote_prefill: bool
    do_remote_decode: bool
    # Virtual transfers complete without filling KV. Never accept one for serving.
    do_virtual: Literal[False] = False


class _PullAllocation(_Allocation):
    remote_request_id: str


class _LayerwiseAllocation(_Allocation):
    layerwise_transfer_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    remote_cached_tokens: NonNegativeInt
    remote_block_size: list[PositiveInt]
    remote_tp_size: PositiveInt
    remote_pcp_size: PositiveInt
    remote_dcp_size: PositiveInt


def validate_pull_allocation(params: dict, expected: str) -> None:
    """Only the matching prefill request may provide blocks for this decode."""
    try:
        allocation = _PullAllocation.model_validate(params)
    except ValidationError as exc:
        raise HTTPException(
            status_code=502, detail={"stage": "prefill", "error": "invalid_kv_transfer_params"}
        ) from exc
    actual = allocation.remote_request_id
    # EngineCore normally appends a hyphen and eight hex digits to the external ID.
    base, _, suffix = actual.rpartition("-")
    matches = actual == expected or (
        base == expected and len(suffix) == 8 and all(c in "0123456789abcdef" for c in suffix)
    )
    if (
        not matches
        or not allocation.do_remote_prefill
        or allocation.do_remote_decode
        or not any(allocation.remote_block_ids)
    ):
        raise HTTPException(status_code=502, detail={"stage": "prefill", "error": "invalid_kv_transfer_params"})


def validate_layerwise_allocation(params: dict) -> None:
    """Reject an incomplete callback before it can reserve the pending request."""
    try:
        allocation = _LayerwiseAllocation.model_validate(params)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail="Invalid decode KV allocation") from exc
    if allocation.do_remote_prefill or not allocation.do_remote_decode:
        raise HTTPException(status_code=400, detail="Invalid KV transfer direction")
    if not any(allocation.remote_block_ids) or len(allocation.remote_block_size) != len(allocation.remote_block_ids):
        raise HTTPException(status_code=400, detail="Invalid decode KV block groups")
