# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coordinate a CPU-only worker preload with the wake request."""

import fcntl
import tempfile
from concurrent.futures import Future
from copy import copy
from pathlib import Path
from threading import Thread

from vllm.v1.executor.multiproc_executor import MultiprocExecutor

from vllm_ascend.device_allocator import CHECKPOINT_WORKER_CLS


def wait_for_wake(path: str) -> None:
    # The engine owns the exclusive lock. EOF on shutdown or engine death
    # cancels every waiter, even if the worker finished importing late.
    with open(path, "rb") as gate:
        fcntl.flock(gate, fcntl.LOCK_SH)
        if gate.read(1) != b"1":
            raise SystemExit(0)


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
            self._ready.set_result(MultiprocExecutor(config))
        except BaseException as exc:
            self._ready.set_exception(exc)

    def wake(self) -> MultiprocExecutor:
        with self._gate:
            self._gate.write(b"1")
        try:
            return self._ready.result()
        finally:
            self._directory.cleanup()

    def cancel(self) -> None:
        self._gate.close()
        # Upstream reaps the whole unready group on EOF from a cancelled rank.
        self._ready.exception()
        self._directory.cleanup()
