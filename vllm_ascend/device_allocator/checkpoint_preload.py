# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coordinate a CPU-only worker preload with the L1 wake request."""

import fcntl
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
    """Run the CPU part of spawn while the previous workers save their state."""

    def __init__(self, config, directory: str):
        self._gate = (Path(directory) / ".wake").open("xb")
        self._ready: Future[MultiprocExecutor] = Future()
        try:
            fcntl.flock(self._gate, fcntl.LOCK_EX)
            config.parallel_config = copy(config.parallel_config)
            config.parallel_config.worker_cls = CHECKPOINT_WORKER_CLS
            config.load_config.model_loader_extra_config = {"wake_gate": self._gate.name}
            Thread(target=self._start, args=(config,), daemon=True, name="checkpoint-preload").start()
        except BaseException:
            self._gate.close()
            raise

    def _start(self, config) -> None:
        try:
            self._ready.set_result(MultiprocExecutor(config))
        except BaseException as exc:
            self._ready.set_exception(exc)

    def wake(self) -> MultiprocExecutor:
        with self._gate:
            self._gate.write(b"1")
        return self._ready.result()

    def cancel(self) -> None:
        self._gate.close()
        # Upstream reaps the whole unready group on EOF from a cancelled rank.
        self._ready.exception()
