#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");

import json
import logging
from collections.abc import AsyncGenerator
from contextlib import suppress
from contextvars import ContextVar
from functools import wraps
from typing import Any

from vllm_ascend.trace import apply_trace_patches, trace_enabled
from vllm_ascend.trace.utils import log_action

logger = logging.getLogger(__name__)

_WRAPPED_ATTR = "__vllm_ascend_trace_wrapped__"
_TOKEN_ACTIONS = ("First decode output token", "Second decode output token", "Third decode output token")
_FINISH_ACTION = "Finish decode pickle and start response"
_DONE_FRAME = "data: [DONE]"
_DELTA_TEXT_FIELDS = ("content", "reasoning", "reasoning_content")
# The id of the chat request the current task is serving: create_chat_completion remembers it
# because render_chat_request, which tokenizes, has no access to the raw request.
_CURRENT_CHAT_TRACE_REQUEST: ContextVar[str | None] = ContextVar("vllm_ascend_trace_chat_request", default=None)


def _upstream_scheduler() -> type:
    """Return vLLM's own ``Scheduler`` class.

    ``patch_balance_schedule`` rebinds ``vllm.v1.core.sched.scheduler.Scheduler`` to
    ``BalanceScheduler`` before this module is imported, so the upstream class that every
    vllm-ascend scheduler derives from is only reachable as the base of that subclass.
    """
    import vllm.v1.core.sched.scheduler as scheduler_module

    scheduler_cls = scheduler_module.Scheduler
    return scheduler_cls if scheduler_cls.__module__ == scheduler_module.__name__ else scheduler_cls.__bases__[0]


def __getattr__(name: str) -> Any:
    """Let the namelist hook vLLM's own ``Scheduler`` as ``patch_trace:UpstreamScheduler``."""
    if name == "UpstreamScheduler":
        return _upstream_scheduler()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _patch_request_status() -> None:
    from vllm.v1.request import Request, RequestStatus

    if getattr(Request, "_vllm_ascend_trace_status_patched", False):
        return

    def status_get(self):
        if "_vllm_ascend_trace_status" in self.__dict__:
            return self.__dict__["_vllm_ascend_trace_status"]
        if "status" in self.__dict__:
            return self.__dict__["status"]
        return None

    def status_set(self, value):
        self.__dict__.pop("status", None)
        self.__dict__["_vllm_ascend_trace_status"] = value
        if value == RequestStatus.WAITING_FOR_REMOTE_KVS:
            with suppress(Exception):
                log_action("Add need pulling sequence", getattr(self, "request_id", "unknown"))

    Request.status = property(status_get, status_set)  # type: ignore[assignment]
    Request._vllm_ascend_trace_status_patched = True  # type: ignore[attr-defined]
    logger.info("Trace patched Request.status")


def _delta_has_generated_content(delta: Any) -> bool:
    if not isinstance(delta, dict):
        return False
    if any(delta.get(field) for field in _DELTA_TEXT_FIELDS):
        return True
    for tool_call in delta.get("tool_calls") or ():
        if not isinstance(tool_call, dict):
            continue
        function = tool_call.get("function")
        function = function if isinstance(function, dict) else {}
        if tool_call.get("id") or tool_call.get("type") or function.get("name") or function.get("arguments"):
            return True
    return False


def _has_generated_content(frame: str) -> bool:
    """Whether an SSE frame carries generated text, reasoning or tool-call arguments.

    vLLM 0.35.0 streams empty ``delta`` frames (role announcements, usage chunks) before the
    first generated token, so counting frames would misplace the first/second/third token.
    """
    for line in frame.splitlines():
        payload = line[len("data:") :].strip() if line.startswith("data:") else ""
        if not payload or payload == "[DONE]":
            continue
        try:
            data = json.loads(payload)
        except ValueError:
            continue
        choices = data.get("choices") if isinstance(data, dict) else None
        if isinstance(choices, list) and any(
            _delta_has_generated_content(choice.get("delta")) for choice in choices if isinstance(choice, dict)
        ):
            return True
    return False


def _patch_chat_stream_generator() -> None:
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    original = OpenAIServingChat.chat_completion_stream_generator
    if getattr(original, _WRAPPED_ATTR, False):
        return

    @wraps(original)
    async def trace_chat_completion_stream_generator(self, *args, **kwargs) -> AsyncGenerator[str, None]:
        request_id = kwargs.get("request_id")
        if request_id is None and len(args) > 2:
            request_id = args[2]
        if request_id is None:
            request_id = "unknown"

        token_count = 0
        async for item in original(self, *args, **kwargs):
            with suppress(Exception):
                if token_count < len(_TOKEN_ACTIONS) and _has_generated_content(item):
                    log_action(_TOKEN_ACTIONS[token_count], request_id)
                    token_count += 1
                if item.strip() == _DONE_FRAME:
                    log_action(_FINISH_ACTION, request_id)
            yield item

    setattr(trace_chat_completion_stream_generator, _WRAPPED_ATTR, True)
    OpenAIServingChat.chat_completion_stream_generator = trace_chat_completion_stream_generator
    logger.info("Trace patched OpenAIServingChat.chat_completion_stream_generator")


# Sentinel for "no raw_request argument at all": a direct call create_chat_completion(request,
# raw_request=None) must still fall back to request.request_id like vLLM's _base_request_id.
_UNSET: Any = object()


def chat_trace_request_id(request: Any, raw_request: Any = _UNSET) -> str | None:
    """Return the request id vLLM 0.35.0 uses for ``request``, without touching the request.

    ``create_chat_completion`` builds ``chatcmpl-<X-Request-Id header or request.request_id>``
    only after the request has been rendered (serving.py:334-336), so this hook remembers the
    id for the nested ``render_chat_request`` hook, which has no access to the raw request.
    ``None`` when neither source knows it yet: the id is then a random uuid that only the
    response carries, and the exit operation of ``create_chat_completion`` writes the
    arrival record from ``request_id_from_response``.
    """
    if raw_request is _UNSET:
        return _CURRENT_CHAT_TRACE_REQUEST.get()
    headers = None if raw_request is None else getattr(raw_request, "headers", None)
    try:
        base_id = headers.get("X-Request-Id") if headers is not None else None
    except Exception:
        base_id = None
    if base_id is None:
        with suppress(Exception):
            base_id = getattr(request, "request_id", None)
    request_id = f"chatcmpl-{base_id}" if base_id else None
    _CURRENT_CHAT_TRACE_REQUEST.set(request_id)
    return request_id


def reset_chat_trace_request() -> None:
    """Forget the id remembered by ``chat_trace_request_id``.

    ``create_chat_completion`` releases it when the call ends (the entry operation registers
    this as the per-call cleanup), so the context of a finished call is not kept around.
    """
    _CURRENT_CHAT_TRACE_REQUEST.set(None)


def request_id_from_response(raw_request: Any, result: Any) -> str | None:
    """Return the id vLLM published for a chat request once it has been created; never raises.

    vLLM stores it on the ASGI request state (``RequestResponseMetadata``, serving.py:338-340)
    and on the id of a non-streaming ``ChatCompletionResponse``.
    """
    try:
        metadata = getattr(getattr(raw_request, "state", None), "request_metadata", None)
        request_id = getattr(metadata, "request_id", None)
        if request_id is None:
            request_id = getattr(result, "id", None)
        return str(request_id) if request_id else None
    except Exception:
        return None


def apply_platform_trace_patches() -> None:
    """Install the platform-side trace patches; does nothing unless ``VLLM_ASCEND_TRACE=1``."""
    if not trace_enabled():
        return
    apply_trace_patches("platform")
    _patch_request_status()
    _patch_chat_stream_generator()


apply_platform_trace_patches()
