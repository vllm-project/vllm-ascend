# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coordinate a CPU-only worker preload with the wake request."""

import ctypes
import fcntl
import gzip
import json
import tempfile
from collections import UserDict
from concurrent.futures import Future
from copy import copy
from pathlib import Path
from threading import Thread

from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from vllm_ascend.device_allocator import CHECKPOINT_WORKER_CLS

# Below this many keys encoding a side file costs more than a small spawn payload.
_DESCRIPTION_MIN_KEYS = 1 << 16


def _trim_host_heap() -> None:
    # Spawn and ModelSlim key mapping free large temporary buffers. Ask
    # glibc to return unused pages, without assuming a particular allocator.
    try:
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(ctypes.c_size_t(0))
    except OSError:
        # Returning free heap pages is optional for both sides of the gate.
        pass


def wait_for_wake(path: str) -> None:
    _trim_host_heap()
    # The engine owns the exclusive lock. EOF on shutdown or engine death
    # cancels every waiter, even if the worker finished importing late.
    with open(path, "rb") as gate:
        fcntl.flock(gate, fcntl.LOCK_SH)
        if gate.read(1) != b"1":
            raise SystemExit(0)


def _read_description(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


class _SpawnDescription(UserDict):
    """Only the private metadata file name travels down each spawn pipe."""

    def __init__(self, description: dict, path: Path):
        self.data = description
        self.path = path
        with gzip.open(path, "xt", compresslevel=1, encoding="utf-8") as f:
            json.dump(description, f, separators=(",", ":"), allow_nan=False)

    def __reduce__(self):
        return _read_description, (self.path,)


def _json_metadata(value) -> bool:
    # JSON turns tuples into lists and non-string keys into strings.
    if type(value) is dict:
        return all(type(k) is str and (type(v) is str or _json_metadata(v)) for k, v in value.items())
    if type(value) is list:
        return all(_json_metadata(v) for v in value)
    return value is None or type(value) in (str, float, int, bool)


def _prepare_description(config, directory: str) -> None:
    """Avoid pickling large expanded metadata dictionaries once per local rank."""
    quant = getattr(config, "quant_config", None)
    description = getattr(quant, "quant_description", None)
    if type(description) is not dict or len(description) < _DESCRIPTION_MIN_KEYS:
        return
    try:
        if not _json_metadata(description):
            return
        prepared = _SpawnDescription(description, Path(directory) / "quant.json.gz")
        private = copy(quant)
        if private is quant:
            return
        private.quant_description = prepared
    except (OSError, ValueError, TypeError, RecursionError, AttributeError):
        return
    config.quant_config = private


class PreloadedPool:
    """Run the CPU part of spawn without accessing the NPU before wake."""

    def __init__(self, config):
        self._directory = tempfile.TemporaryDirectory(prefix="vllm-wake-")
        self._gate = (Path(self._directory.name) / ".wake").open("xb")
        self._ready: Future[MultiprocExecutor] = Future()
        try:
            fcntl.flock(self._gate, fcntl.LOCK_EX)
            config = copy(config)
            config.parallel_config = copy(config.parallel_config)
            config.parallel_config.worker_cls = CHECKPOINT_WORKER_CLS
            config.load_config = copy(config.load_config)
            config.load_config.model_loader_extra_config = {
                **config.load_config.model_loader_extra_config,
                "wake_gate": self._gate.name,
            }
            Thread(target=self._start, args=(config,), daemon=True, name="checkpoint-preload").start()
        except BaseException:
            self._gate.close()
            self._directory.cleanup()
            raise

    def _start(self, config) -> None:
        try:
            original = getattr(config, "quant_config", None)
            if config.load_config.load_format in ("auto", "safetensors") and config.model_config.is_moe:
                _prepare_description(config, self._directory.name)
            try:
                pool = MultiprocExecutor(config)
            finally:
                # The executor keeps this config after the private directory is gone.
                if original is not None:
                    config.quant_config = original
            self._ready.set_result(pool)
        except BaseException as exc:
            self._ready.set_exception(exc)

    def wake(self) -> MultiprocExecutor:
        with self._gate:
            self._gate.write(b"1")
        try:
            # The children can initialize the NPU while the parent releases
            # the scratch space from parallel multiprocessing serialization.
            _trim_host_heap()
            return self._ready.result()
        finally:
            self._directory.cleanup()

    def cancel(self) -> None:
        self._gate.close()
        # Upstream reaps the whole unready group on EOF from a cancelled rank.
        self._ready.exception()
        self._directory.cleanup()
