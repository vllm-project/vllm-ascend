# SPDX-License-Identifier: Apache-2.0
"""Coordinate the start of shared SSD lookups after engine warmup.

This uses the engine-parent CPU group, never the worker's per-step group.
A failed activation is fatal to startup; the process group is not reused.
"""

import math
import threading
from datetime import timedelta
from time import monotonic

import torch
import torch.distributed as dist
from vllm.logger import init_logger

logger = init_logger(__name__)


class ProtocolEpoch:
    """Process-local epoch, activated by the ordered engine startup RPC.

    One worker owns one epoch shared by all Engram layers. Worker construction
    resets it before warmup; engine parents activate it only after every DP
    engine has finished warmup. Inference never performs filesystem I/O here.
    """

    _value = 0
    _lock = threading.Lock()

    @classmethod
    def reset(cls) -> None:
        """Start a fresh worker lifetime, before model loading/capture."""
        with cls._lock:
            cls._value = 0

    @classmethod
    def activate(cls, epoch: int = 1) -> int:
        if type(epoch) is not int or epoch < 1:
            raise ValueError("epoch must be an integer >= 1")
        with cls._lock:
            cls._value = max(cls._value, epoch)
            return cls._value

    @classmethod
    def current(cls) -> int:
        with cls._lock:
            return cls._value


def activate_workers(model_executor, *, dp_group, worker_count: int, timeout_s: float) -> None:
    """Rendezvous after warmup, activate local workers, agree global success."""
    if not math.isfinite(timeout_s) or timeout_s <= 0 or worker_count < 1:
        raise ValueError("activation requires a finite positive timeout and a positive worker count")
    deadline = monotonic() + timeout_s

    def remaining() -> float:
        seconds = deadline - monotonic()
        if seconds <= 0:
            raise TimeoutError("Engram SSD activation deadline exceeded")
        return seconds

    def wait(work) -> None:
        work.wait(timeout=timedelta(seconds=remaining()))

    # No worker may switch from startup-local behavior while a peer is still
    # profiling/capturing. Parents use a separate group and submit no forwards
    # between this rendezvous and successful activation agreement.
    if dp_group is not None:
        wait(dist.barrier(group=dp_group, async_op=True))
    local_error = None
    try:
        acknowledgements = model_executor.collective_rpc(
            "activate_engram_ssd_protocol", timeout=remaining(), args=(1,)
        )
        if (len(acknowledgements) != worker_count
                or any(type(epoch) is not int or epoch != 1 for epoch in acknowledgements)):
            raise RuntimeError(f"Invalid Engram SSD activation acknowledgements: {acknowledgements!r}")
    except Exception as exc:
        local_error = exc
        logger.exception("Engram SSD local worker activation failed")

    # Every surviving parent joins even if its local RPC failed. None may
    # announce READY while another engine has rejected a worker ack.
    success = torch.tensor([int(local_error is None)], dtype=torch.int32)
    if dp_group is not None:
        wait(dist.all_reduce(success, op=dist.ReduceOp.MIN, group=dp_group, async_op=True))
    if not success.item():
        raise RuntimeError("Engram SSD activation failed on one or more DP engines") from local_error
    logger.info("Engram SSD activation complete: epoch=1, local_workers=%d", worker_count)


def activate_engine_protocol(engine) -> None:
    """Activate after warmup when more than one DP or PCP peer participates."""
    from vllm_ascend.ascend_config import get_ascend_config

    config = get_ascend_config().engram_ssd
    if not config.enabled:
        return
    parallel = engine.vllm_config.parallel_config
    if parallel.data_parallel_size * parallel.prefill_context_parallel_size == 1:
        return
    dp_group = getattr(engine, "dp_group", None) if parallel.data_parallel_size > 1 else None
    if parallel.data_parallel_size > 1 and dp_group is None:
        raise RuntimeError("Engram SSD DP activation requires the engine-parent CPU group")
    activate_workers(
        engine.model_executor,
        dp_group=dp_group,
        worker_count=parallel.world_size,
        timeout_s=config.protocol_activation_timeout_s,
    )
