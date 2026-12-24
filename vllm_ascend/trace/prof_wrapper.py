#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");

import functools
import inspect
import logging
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# Namespace key of the optional per-call cleanup: an entry operation may store a callable here
# and the wrapper runs it in its ``finally`` block, also when the wrapped function raised
# (releasing a re-entry guard, forgetting a remembered request). This is deliberately not a
# namelist-level syntax: it is a couple of Python lines inside the entry operation.
CLEANUP_KEY = "__trace_cleanup__"


class _Operation:
    """One namelist operation, compiled once when the function is wrapped.

    An operation that fails is reported once with its traceback and then disabled for the rest
    of the process, so a broken namelist expression neither floods the log nor breaks the
    wrapped function. A string that does not compile is reported the same way at wrap time.
    """

    def __init__(self, source: str | None, label: str) -> None:
        self._label = label
        self._code = None
        if not source:
            return
        try:
            self._code = compile(source, f"<trace operation {label}>", "exec")
        except Exception:
            logger.exception("Trace operation %s does not compile and is disabled", label)

    def execute(self, param_dict: dict[str, Any]) -> None:
        if self._code is None:
            return
        try:
            exec(self._code, param_dict)
        except Exception:
            self._code = None
            logger.exception("Trace operation %s failed and is disabled for the rest of the process", self._label)


@functools.lru_cache(maxsize=256)
def _legacy_operation(func_name: str, operation_str: str) -> _Operation:
    return _Operation(operation_str, f"{func_name}:operation")


def execute_operation(operation_str: str | None, param_dict: dict[str, Any], func_name: str = "") -> None:
    """Compatibility helper: run ``operation_str`` in ``param_dict`` (compiled once, fail-open)."""
    if not operation_str:
        return
    _legacy_operation(func_name, operation_str).execute(param_dict)


def _run_cleanup(param_dict: dict[str, Any]) -> None:
    """Run the cleanup an entry operation registered; never raises into the wrapped call."""
    cleanup = param_dict.get(CLEANUP_KEY)
    if cleanup is not None:
        try:
            cleanup()
        except Exception:
            logger.exception("Trace cleanup %r failed", cleanup)


def _wrap(original_method: Callable[..., Any], params: dict[str, Any], timed: bool) -> Callable[..., Any]:
    entry_operation = _Operation(params.get("entry_operation"), f"{original_method.__name__}:entry")
    exit_operation = _Operation(params.get("exit_operation"), f"{original_method.__name__}:exit")

    if inspect.iscoroutinefunction(original_method):

        @functools.wraps(original_method)
        async def async_wrapper(self, *args, **kwargs):
            param_dict = {"self": self, "args": args, "kwargs": kwargs}
            entry_operation.execute(param_dict)
            start_time = time.time() if timed else None
            try:
                result = await original_method(self, *args, **kwargs)
                param_dict["result"] = result
                if timed:
                    param_dict["start_time"] = start_time
                    param_dict["end_time"] = time.time()
                exit_operation.execute(param_dict)
                return result
            finally:
                _run_cleanup(param_dict)

        return async_wrapper

    @functools.wraps(original_method)
    def wrapper(self, *args, **kwargs):
        param_dict = {"self": self, "args": args, "kwargs": kwargs}
        entry_operation.execute(param_dict)
        start_time = time.time() if timed else None
        try:
            result = original_method(self, *args, **kwargs)
            param_dict["result"] = result
            if timed:
                param_dict["start_time"] = start_time
                param_dict["end_time"] = time.time()
            exit_operation.execute(param_dict)
            return result
        finally:
            _run_cleanup(param_dict)

    return wrapper


def marker_prof_wrapper(original_method: Callable[..., Any], params: dict[str, Any]) -> Callable[..., Any]:
    """Wrap ``original_method`` so the namelist operations run before and after every call."""
    return _wrap(original_method, params, timed=False)


def timer_prof_wrapper(original_method: Callable[..., Any], params: dict[str, Any]) -> Callable[..., Any]:
    """Like ``marker_prof_wrapper``; the exit operation also sees ``start_time`` and ``end_time``."""
    return _wrap(original_method, params, timed=True)
