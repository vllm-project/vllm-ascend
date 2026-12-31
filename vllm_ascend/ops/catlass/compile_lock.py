# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Serialize writers of the same CATLASS 2.3 disk cache entry."""

import fcntl
import json
import os
import time
from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps
from importlib import import_module
from pathlib import Path
from threading import Lock
from typing import Any

import torch
from vllm.logger import logger

_INSTALL_LOCK = Lock()
# Match the CATLASS bitcode cache's wait budget for a stalled compiler.
_LOCK_TIMEOUT_S = 900
_LOCK_POLL_S = 0.1
_ELF_HEADER_SIZES = {b"\x7fELF\x01": 52, b"\x7fELF\x02": 64}


def _incomplete_entry(directory: Path) -> bool:
    try:
        entry = json.loads((directory / "manifest.json").read_bytes())
    except ValueError:
        return True
    # Leave unrecognized layouts to CATLASS. Only repair its known 2.3.0 artifacts.
    if not (
        isinstance(entry, dict)
        and entry.get("cache_key") == directory.name
        and entry.get("kernel_binary") == "kernel.o"
        and entry.get("lowered_mlir") == "lowered.mlir"
    ):
        return False
    try:
        with (directory / "kernel.o").open("rb") as obj:
            header = obj.read(max(_ELF_HEADER_SIZES.values()))
        size = _ELF_HEADER_SIZES.get(header[:5])
        return size is None or len(header) < size or (directory / "lowered.mlir").stat().st_size == 0
    except FileNotFoundError:
        return True


def _lock_entry(stack: ExitStack, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    # Lock the directory itself. It survives compiler cleanup and needs no writable
    # lock file on a prepopulated read-only cache. Closing the fd releases the lock.
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    stack.callback(os.close, fd)
    deadline = time.monotonic() + _LOCK_TIMEOUT_S
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for CATLASS compilation in {directory}") from None
            time.sleep(_LOCK_POLL_S)


def _install_compile_lock(execution: Any) -> None:
    # CATLASS derives the key after lowering, inside _compile_kernel. Keep the
    # lock through its cache lookup, compiler invocation and manifest write.
    compile_kernel = execution._compile_kernel
    cache_key = execution._cache_key
    repair_cache = getattr(import_module("catlass"), "__version__", None) == "2.3.0"
    scope: ContextVar[ExitStack | None] = ContextVar("catlass_compile", default=None)

    @wraps(cache_key)
    def locked_cache_key(**kwargs):
        key = cache_key(**kwargs)
        stack = scope.get()
        if stack is not None:
            root = kwargs["compile_option"].cache_dir or execution._default_cache_dir()
            directory = root / key
            _lock_entry(stack, directory)
            manifest = directory / "manifest.json"
            if repair_cache and manifest.exists() and _incomplete_entry(directory):
                logger.warning("Rebuilding incomplete CATLASS cache entry %s", directory)
                execution._drop_memory_cached_function(key)
                manifest.unlink()
        return key

    @wraps(compile_kernel)
    def locked_compile(*args, **kwargs):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("CATLASS kernel was not warmed before ACL Graph capture.")
        with ExitStack() as stack:
            token = scope.set(stack)
            try:
                return compile_kernel(*args, **kwargs)
            finally:
                scope.reset(token)

    execution._cache_key = locked_cache_key
    execution._compile_kernel = locked_compile
    execution._vllm_ascend_compile_lock = True


def ensure_catlass_compile_lock() -> None:
    """Install once per worker, including when JIT warmup is disabled."""
    execution = import_module("catlass.execution")
    with _INSTALL_LOCK:
        if not getattr(execution, "_vllm_ascend_compile_lock", False):
            _install_compile_lock(execution)
