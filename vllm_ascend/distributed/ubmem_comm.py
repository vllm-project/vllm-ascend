# SPDX-License-Identifier: Apache-2.0
"""vLLM dispatch policy for the optional per-TP-group UbMem window."""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import timedelta
from typing import Protocol

import torch
import torch.distributed as dist

from vllm_ascend.ascend_config import get_decode_backend


class UbMemWindowContext(Protocol):
    def close(self, *, drained: bool = False) -> None: ...
    def can_all_reduce(self, tensor) -> bool: ...
    def can_all_gather(self, tensor, dim) -> bool: ...
    def all_reduce(self, tensor, *, out): ...
    def all_gather_dim(self, tensor, dim): ...


_STANDALONE = ContextVar("standalone_collective", default=False)
_TEARDOWN_TIMEOUT_SECS = 10


@contextmanager
def allow_standalone_collective():
    """Authorize the synchronous portion of one graph-external sampling call."""
    token = _STANDALONE.set(True)
    try:
        yield
    finally:
        _STANDALONE.reset(token)


def open_window(
    comm,
    name: str,
    device_group: dist.ProcessGroup | None,
    cpu_group: dist.ProcessGroup,
) -> UbMemWindowContext | None:
    """Register once on all participating TP8 ranks, before any graph capture."""
    if comm.quantized_ar is not None or comm.world_size != 8 or name.partition(":")[0] != "tp" or device_group is None:
        return None
    backend = get_decode_backend()
    if backend is None:
        return None
    return backend.open_window(device_group, cpu_group, comm.rank_in_group)


def is_decode_or_capture() -> bool:
    """Use host metadata only. Standalone collectives have no forward context."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if torch.compiler.is_compiling():
        return False
    if not is_forward_context_available() and not _STANDALONE.get():
        return False
    capturing = bool(torch.npu.is_current_stream_capturing())
    # UbMem is a single-stream ring window; never let an uncaptured auxiliary
    # stream (e.g. Engram's prepare stream) race with main-stream collectives.
    if not capturing:
        stream = torch.npu.current_stream()
        if stream != torch.npu.default_stream(stream.device):
            return False
    if not is_forward_context_available():
        return True

    metadata = get_forward_context().attn_metadata
    layers = metadata.values() if isinstance(metadata, dict) else (metadata,)
    for layer in layers:
        prefills = getattr(layer, "num_prefills", None)
        if prefills is None:
            prefills = getattr(getattr(layer, "swa", None), "num_prefills", None)
        if prefills is not None:
            # Reading a device count here would synchronize the sampling stream.
            return not isinstance(prefills, torch.Tensor) and prefills == 0
    return capturing


def close_ubmem_context(context: UbMemWindowContext, cpu_group: dist.ProcessGroup, *, failed: bool = False) -> None:
    """Drain remote writes on all ranks before disconnecting the borrowed groups."""
    # A failed rank cannot join a new collective. Leave live IPC mappings to
    # process teardown until peers have explicitly acknowledged their writes.
    if failed or not dist.is_initialized():
        return
    # Standalone launches and graph replay share the default stream. Fence
    # its work without blocking the host indefinitely on a dead peer.
    deadline = time.monotonic() + _TEARDOWN_TIMEOUT_SECS
    fence = torch.npu.Event()
    fence.record(torch.npu.default_stream())
    while not fence.query():
        if time.monotonic() >= deadline:
            raise TimeoutError("UbMem writers did not drain before shutdown")
        time.sleep(0.01)
    dist.monitored_barrier(group=cpu_group, timeout=timedelta(seconds=_TEARDOWN_TIMEOUT_SECS), wait_all_ranks=True)
    context.close(drained=True)
