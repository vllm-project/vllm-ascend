# SPDX-License-Identifier: Apache-2.0
"""vLLM dispatch policy for the optional per-TP-group UbMem window."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from dsv41_kernels.comm import UbMemWindowContext


def create_ubmem_context(
    enabled: bool,
    device_group: dist.ProcessGroup | None,
    cpu_group: dist.ProcessGroup,
    rank_in_group: int,
) -> UbMemWindowContext | None:
    """Register once on all participating TP ranks, before any graph capture."""
    if enabled is not True or device_group is None:
        return None
    from dsv41_kernels.comm import UbMemConfig, UbMemWindowContext

    return UbMemWindowContext.create(device_group, cpu_group, rank_in_group, UbMemConfig())


def is_decode_or_capture() -> bool:
    """Use host metadata only. Standalone collectives have no forward context."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if torch.compiler.is_compiling():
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


def close_ubmem_context(context: UbMemWindowContext, cpu_group: dist.ProcessGroup) -> None:
    """Drain remote writes on all ranks before disconnecting the borrowed groups."""
    torch.npu.synchronize()
    dist.barrier(group=cpu_group)
    context.close()
