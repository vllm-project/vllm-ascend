#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Request-id helpers and the fail-open trace log sink.

One ``logging.FileHandler`` is reused per (process, output directory), so every thread of a
process appends to ``log_pid_<pid>.log`` through one handler instead of opening a handler per
thread that is never closed. Writing is fail-open: nothing in here blocks or raises into the
inference path. A forked child drops the inherited handlers (the file descriptors belong to the
parent) and opens its own file on its first write; ``close_trace_writers()`` flushes and closes
the handlers of this process.
"""

import logging
import multiprocessing
import os
import socket
import threading
import time
import uuid
from contextlib import suppress
from typing import Any

PREFILL = "prefill"
DECODE = "decode"

_HANDLERS: dict[str, tuple[int, logging.Logger]] = {}
_HANDLERS_LOCK = threading.Lock()
_LOGGER_FORMAT = "%(asctime)s - %(message)s"


def _reset_handlers_after_fork() -> None:
    """In a forked child rebind the registry and the lock: the inherited one may be held."""
    global _HANDLERS, _HANDLERS_LOCK
    _HANDLERS_LOCK = threading.Lock()
    _HANDLERS = {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_handlers_after_fork)


def close_trace_writers() -> None:
    """Flush and close every log handler of this process; the next write opens a new one."""
    with _HANDLERS_LOCK:
        handlers = list(_HANDLERS.values())
        _HANDLERS.clear()
        detached = []
        for _, logger in handlers:
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                detached.append(handler)
    for handler in detached:
        with suppress(Exception):
            handler.close()


def _logger_for(directory: str) -> logging.Logger | None:
    """Return this process's logger for ``directory``, creating its single file handler."""
    process_id = multiprocessing.current_process().pid
    with _HANDLERS_LOCK:
        entry = _HANDLERS.get(directory)
        if entry is not None and entry[0] == process_id:
            return entry[1]
        if entry is not None:
            _HANDLERS.pop(directory, None)
        logger = logging.getLogger(f"trace_safe_print_{process_id}_{hash(directory) & 0xFFFFFFF:x}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            with suppress(Exception):
                os.makedirs(directory, exist_ok=True)
            filepath = os.path.join(directory, f"log_pid_{process_id}.log")
            handler = logging.FileHandler(filepath, delay=True)
            handler.setFormatter(logging.Formatter(_LOGGER_FORMAT))
            logger.addHandler(handler)
        _HANDLERS[directory] = (process_id, logger)
        return logger


def safe_print(directory: str, message: str) -> None:
    """Append ``"<asctime> - <message>"`` to the process log file under ``directory``. Never raises."""
    with suppress(Exception):
        logger = _logger_for(directory)
        if logger is not None:
            logger.info(message)


def get_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("10.255.255.255", 1))
        local_ip = sock.getsockname()[0]
        sock.close()
        return local_ip
    except Exception as exc:  # pragma: no cover - depends on host networking.
        return f"Error getting local IP: {exc}"


ip_str = get_ip()
trace_output_directory = os.getenv("TRACE_OUTPUT_DIRECTORY", "/tmp/trace_output_directory")


def get_role() -> str:
    """Return ``ROLE`` (read at call time) normalised for the ``<role>_<ip>`` log field.

    Underscores are replaced by dashes so the role never contains the ``_`` that separates it
    from the IP; an unset or empty role is reported as ``unknown``.
    """
    role = (os.getenv("ROLE") or "").strip().replace("_", "-").strip("-")
    return role or "unknown"


def _request_id_from_attrs(obj: Any, default: str = "unknown") -> str:
    for attr in ("external_req_id", "raw_request_id", "request_id", "req_id"):
        value = getattr(obj, attr, None)
        if value is not None:
            return str(value)
    return default


def normalize_request_id(request_id: Any, default: str = "unknown") -> str:
    """Return the request ID used to aggregate trace records.

    IDs are returned unchanged: vLLM 0.35.0 does not append an internal suffix to request IDs,
    so a user id ending in eight hex digits must not be truncated. The offline parser decides
    per log set whether an ``-<8 hex>`` suffix is an engine-assigned one.
    """
    if isinstance(request_id, str):
        return request_id
    fallback = str(request_id) if default == "unknown" else default
    return _request_id_from_attrs(request_id, fallback)


def log_action(action: str, request_id: Any, role: str | None = None, timestamp: float | None = None) -> None:
    """Append one Action record; ``timestamp`` overrides the moment the record stands for.

    The fallback record of ``create_chat_completion`` is written when the API call returns,
    but it stands for the call's arrival: the namelist snippet passes the entry time here. The
    parser reads the ``Timestamp:`` field, so the record lands on the arrival moment.
    """
    with suppress(Exception):
        request_id = normalize_request_id(request_id)
        safe_print(
            trace_output_directory,
            f"<<<Action: {action}; Timestamp:{time.time() if timestamp is None else timestamp}; "
            f"RequestID:{request_id}; Role:{role or get_role()}_{ip_str}",
        )


def log_raw(message: str) -> None:
    with suppress(Exception):
        safe_print(trace_output_directory, message)


def _headers_get(raw_request: Any, key: str) -> str | None:
    headers = getattr(raw_request, "headers", None)
    if headers is None:
        return None
    try:
        return headers.get(key)
    except Exception:
        return None


def get_or_set_chat_request_id(request: Any, raw_request: Any | None = None) -> str:
    """Return the trace ID of ``request``; the request object itself is never modified.

    The ID mirrors the one vLLM 0.35.0 uses for the engine request,
    ``chatcmpl-<X-Request-Id header or request.request_id>``. A trace-local ID is generated when
    neither exists. The function name is kept for compatibility only: nothing is set any more.
    """
    try:
        base_id = _headers_get(raw_request, "X-Request-Id")
        if base_id is None:
            base_id = getattr(request, "request_id", None)
        if base_id is None:
            return f"chatcmpl-{uuid.uuid4().hex}"
        return f"chatcmpl-{base_id}"
    except Exception:
        return f"chatcmpl-{uuid.uuid4().hex}"


def request_id_from_obj(obj: Any, default: str = "unknown") -> str:
    return normalize_request_id(_request_id_from_attrs(obj, default))
