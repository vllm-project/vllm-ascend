# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Progress EC control work on the EngineCore owner thread while PP runs."""

from __future__ import annotations

import time
from functools import wraps
from typing import Any

POLL_INTERVAL_SECONDS = 0.001
MAX_PREFETCH_REQUESTS = 32


def get_wait_timeout() -> float:
    from vllm import envs

    return envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS


def load_encoder_caches(worker: Any, metadata: Any) -> Any:
    """Run through the existing serial Worker RPC loop, never a new thread.

    Do not execute a forward or mutate the runner's pending sampling state.
    Only receiving ranks attach tensors; PP1 returns without touching caches.
    """
    from vllm.distributed.ec_transfer import get_ec_transfer

    connector = get_ec_transfer()
    consumer = connector._worker
    if not consumer._is_receiving_rank:
        return None
    cache = worker.model_runner.ec_connector.encoder_cache
    consumer.start_load_caches(metadata, cache)
    return consumer.build_connector_worker_meta()


def consume_load_results(consumer: Any, outputs: list[Any]) -> None:
    """Retain the ordered fallback, including failures, if local ACKs are lost."""
    from vllm.v1.outputs import ECConnectorOutput

    received = [output for output in outputs if output is not None]
    if not received:
        raise RuntimeError("EC preload RPC returned no receiving-rank metadata")
    metadata = received[0]
    for output in received[1:]:
        metadata = metadata.aggregate(output)
    consumer.update_connector_output(ECConnectorOutput(ec_connector_worker_meta=metadata))


def progress_ec(engine: Any) -> None:
    """Advance control state once, including during the input-polling window."""
    consumer = engine.scheduler.get_ec_connector()._scheduler
    if getattr(engine.model_executor, "is_failed", False):
        raise RuntimeError("Executor failed during EC wait progress")
    pending = getattr(engine, "_ec_preload_future", None)
    if pending is not None and pending.done():
        consume_load_results(consumer, pending.result())
        engine._ec_preload_future = None
    consumer._drain_push_notifications()
    if consumer._preload_while_waiting and getattr(engine, "_ec_preload_future", None) is None:
        metadata = consumer.prepare_wait_loads(engine.scheduler.requests.values())
        if metadata is not None:
            engine._ec_preload_future = engine.model_executor.collective_rpc(
                load_encoder_caches, args=(metadata,), non_block=True
            )


def wait_with_ec_progress(engine: Any, future: Any, original: Any) -> Any:
    """Keep model results ordered while polling EC on the scheduler thread."""
    connector = engine.scheduler.get_ec_connector()
    consumer = getattr(connector, "_scheduler", None)
    if not getattr(consumer, "_progress_while_waiting", False):
        return original(engine, future)
    # FutureWrapper.result(timeout=...) is NOT implemented. Its poll() drains
    # preceding results in order and only reads queues whose responses are ready.
    if not callable(getattr(future, "poll", None)):
        raise RuntimeError("EC wait progress requires a polling MultiprocExecutor Future")
    deadline = time.monotonic() + get_wait_timeout()
    while True:
        progress_ec(engine)
        if future.poll():
            return future.result()
        if time.monotonic() >= deadline:
            raise TimeoutError("Model output timed out during EC wait progress")
        # Bounded sleeping yields the CPU; no busy spin and no scheduler state
        # is changed from a background thread. The normal loop still owns aborts.
        time.sleep(POLL_INTERVAL_SECONDS)


def install_ec_progress_wait() -> None:
    """Install in the engine child before construction; disabled nodes delegate."""
    from vllm.v1.engine.core import EngineCore, EngineCoreProc

    class ProgressFuture:
        """Preserve the original input/abort polling before its blocking result."""

        def __init__(self, engine: Any, future: Any) -> None:
            self.engine = engine
            self.future = future

        def __getattr__(self, name: str) -> Any:
            return getattr(self.future, name)

        def poll(self) -> bool:
            progress_ec(self.engine)
            return self.future.poll()

        def wait_briefly(self, pending: Any, deadline: float) -> None:
            # Preserve upstream input handling without letting its 1-second
            # spin interval hide an entire short prefill from EC progress.
            self.future.wait_briefly(pending, min(deadline, time.monotonic() + POLL_INTERVAL_SECONDS))

        def result(self) -> Any:
            return wait_with_ec_progress(self.engine, self.future, lambda engine, future: future.result())

    def wrap_wait(original: Any) -> Any:
        @wraps(original)
        def wait(engine: Any, future: Any) -> Any:
            connector = engine.scheduler.get_ec_connector()
            if not getattr(getattr(connector, "_scheduler", None), "_progress_while_waiting", False):
                return original(engine, future)
            return original(engine, ProgressFuture(engine, future))

        wait._ascend_ec_progress = True
        return wait

    # EngineCoreProc overrides the base method to handle input during a step.
    # Patch each explicit implementation, not an inherited method twice.
    for cls in (EngineCore, EngineCoreProc):
        original = cls.__dict__.get("_wait_for_output")
        if original is not None and not getattr(original, "_ascend_ec_progress", False):
            cls._wait_for_output = wrap_wait(original)
