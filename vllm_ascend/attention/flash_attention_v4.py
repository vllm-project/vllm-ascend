# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Adapter for flash-attention-npu v4 varlen paged attention.

The head_dim=512 large-head MTP layers cannot use the shared FIA TND path. They
run through flash-attention-npu v4 instead: varlen queries over a paged KV cache
in BBND layout, with ``seqused_k`` carrying the per-token context lengths.

FULL cudagraph steps use the same geometry as the stock PagedAttention capture:
one query per row, the row's ``seqused_k`` being its causal position in the
request. The v4 kernel binds the ``page_table``/``seqused_k`` device pointers at
capture time, so the capture-time buffers are pre-created once per geometry and
refreshed in place before every replay (``update_fa4_graph_buffers``). The
kernel's scheduler metadata is not cached: its split plan is derived from the
per-row ``seqused_k``, and a plan frozen at capture time would describe KV
lengths that no replay presents.

The adapter is intentionally thin and lazy so that the package never becomes a
hard dependency: importing this module must not import ``flash_attn_npu_4`` or
touch the device. Availability is answered with ``importlib.util.find_spec``.

TODO(fa4-api): the package name, the varlen entry point, the scheduler metadata
signature, the BBND view and 950 behaviour are pinned to placeholders until the
flash-attention-npu v4 owner confirms the interface.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass

import torch

# TODO(fa4-api): align with the published flash-attention-npu v4 package name.
_FA4_MODULE_NAME = "flash_attn_npu_4"
_FA4_MODULE = None
_FA4_AVAILABLE: bool | None = None

# One entry per captured geometry. Captured graphs freeze these tensors' device
# addresses, so an entry must stay alive as long as its graph can replay;
# ``clear_fa4_buffer_cache`` drops the whole cache before a new capture pass.
_FA4_BUFFER_CACHE: dict[tuple, Fa4GraphBuffers] = {}


@dataclass(frozen=True)
class Fa4GraphBuffers:
    """Capture-time tensors that must keep stable addresses inside a graph.

    ``cu_seqlens_q`` is derived from the capture batch and the maximum query
    length and never changes between replays. ``page_table`` and ``seqused_k``
    keep their addresses too -- the captured kernel only stores the pointers --
    so replay refreshes their contents in place. ``max_seqlen_k`` is a host
    scalar, so it is frozen into the launch and has to bound every replay.
    """

    cu_seqlens_q: torch.Tensor
    page_table: torch.Tensor
    seqused_k: torch.Tensor
    max_seqlen_k: int


def update_fa4_graph_buffers(
    buffers: Fa4GraphBuffers,
    page_table: torch.Tensor,
    seqused_k: torch.Tensor,
) -> None:
    """Refresh the captured paged-view buffers in place, before a replay.

    New tensors cannot be bound at replay time: the captured launch carries the
    capture-time device pointers. A step that presents fewer rows than the
    capture pads the tail by repeating the last live row, so every captured row
    keeps a real page; the tail only writes to the discarded end of the output.
    """
    rows = min(page_table.shape[0], buffers.page_table.shape[0])
    buffers.page_table[:rows].copy_(page_table[:rows])
    buffers.seqused_k[:rows].copy_(seqused_k[:rows])
    tail = buffers.page_table.shape[0] - rows
    if tail > 0 and rows > 0:
        # The kernel runs over every captured row. Repeating the last live row
        # keeps the tail on a real page instead of a zero-length batch entry;
        # those rows only write to the discarded tail of the output buffer.
        buffers.page_table[rows:].copy_(buffers.page_table[rows - 1 : rows].expand(tail, -1))
        buffers.seqused_k[rows:].copy_(buffers.seqused_k[rows - 1 : rows].expand(tail))


def fa4_available() -> bool:
    """Whether flash-attention-npu v4 can be imported, without importing it.

    Only inspects the import system, so it is safe to call on a CPU-only host
    and before any device is initialized. The result is cached because the
    metadata builder asks once per large-head layer and step.
    """
    global _FA4_AVAILABLE
    if _FA4_MODULE is not None or _FA4_MODULE_NAME in sys.modules:
        return True
    if _FA4_AVAILABLE is None:
        try:
            _FA4_AVAILABLE = importlib.util.find_spec(_FA4_MODULE_NAME) is not None
        except (ImportError, ValueError):
            _FA4_AVAILABLE = False
    return _FA4_AVAILABLE


def _load_fa4():
    global _FA4_MODULE
    if _FA4_MODULE is None:
        try:
            _FA4_MODULE = importlib.import_module(_FA4_MODULE_NAME)
        except ImportError as exc:
            raise RuntimeError(
                "The large-head non-FULL path needs flash-attention-npu v4 "
                f"({_FA4_MODULE_NAME}), but it is not importable. Install it, or set "
                "large_head_paged_verify_config.backend='pa' to keep the unverified "
                "eager PagedAttention fallback."
            ) from exc
    return _FA4_MODULE


def _fa4_buffer_key(
    *,
    device: torch.device,
    capture_size: int,
    max_qlen: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_table_width: int,
    dtype: torch.dtype,
    max_seqlen_k: int,
) -> tuple:
    return (
        device,
        capture_size,
        max_qlen,
        num_heads,
        num_kv_heads,
        head_dim,
        block_table_width,
        dtype,
        max_seqlen_k,
    )


def lookup_fa4_graph_buffers(
    *,
    device: torch.device,
    capture_size: int,
    max_qlen: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_table_width: int,
    dtype: torch.dtype,
    max_seqlen_k: int,
) -> Fa4GraphBuffers | None:
    """Return the pre-created buffers for one capture geometry, if any.

    Capture replay must not allocate new tensors or build host values, so this
    never creates an entry. ``get_fa4_graph_buffers`` is called by the metadata
    builder before ``torch.npu.graph()`` opens.
    """
    return _FA4_BUFFER_CACHE.get(
        _fa4_buffer_key(
            device=device,
            capture_size=capture_size,
            max_qlen=max_qlen,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            block_table_width=block_table_width,
            dtype=dtype,
            max_seqlen_k=max_seqlen_k,
        )
    )


def get_fa4_graph_buffers(
    *,
    device: torch.device,
    capture_size: int,
    max_qlen: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_table_width: int,
    dtype: torch.dtype,
    max_seqlen_k: int,
) -> Fa4GraphBuffers:
    """Return the capture-time buffers for one large-head capture geometry.

    The cache is keyed by every argument that can change the buffer contents or
    the captured kernel launch. Entries are never evicted while captured graphs
    can replay them, because a captured launch holds their device addresses and
    a later replay must refresh those exact buffers; ``clear_fa4_buffer_cache``
    drops the whole cache at the start of a capture pass. The FA4 call opts into
    device-side scheduler metadata generation
    (``disable_scheduler_metadata=False``), so the plan is derived inside the
    captured launch from the per-row ``seqused_k``/``cu_seqlens_q`` that the
    replay refreshes in place.
    """
    key = _fa4_buffer_key(
        device=device,
        capture_size=capture_size,
        max_qlen=max_qlen,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_table_width=block_table_width,
        dtype=dtype,
        max_seqlen_k=max_seqlen_k,
    )
    buffers = _FA4_BUFFER_CACHE.get(key)
    if buffers is not None:
        return buffers
    cu_seqlens_q = torch.arange(
        0,
        (capture_size + 1) * max_qlen,
        max_qlen,
        dtype=torch.int32,
        device=device,
    )
    page_table = torch.zeros((capture_size, block_table_width), dtype=torch.int32, device=device)
    seqused_k = torch.zeros((capture_size,), dtype=torch.int32, device=device)
    buffers = Fa4GraphBuffers(
        cu_seqlens_q=cu_seqlens_q,
        page_table=page_table,
        seqused_k=seqused_k,
        max_seqlen_k=max_seqlen_k,
    )
    _FA4_BUFFER_CACHE[key] = buffers
    return buffers


def clear_fa4_buffer_cache() -> None:
    """Drop all capture-time buffers. Call only when no graph can replay them.

    A captured FA4 launch keeps the buffers' device addresses, so dropping an
    entry while its graph is still replayable leaves the kernel reading memory
    that the next geometry reuses. ``capture_model`` calls this before a
    capture pass, which replaces the runner's graph set; a re-capture that kept
    the old graphs alive has to release them first.
    """
    _FA4_BUFFER_CACHE.clear()


def fa4_varlen_paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    out: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    causal: bool = True,
) -> torch.Tensor:
    """Varlen queries against a paged KV cache in BBND layout.

    ``key_cache``/``value_cache`` are ``[num_blocks, block_size, num_kv_heads,
    head_dim]``; ``seqused_k`` holds the per-row context lengths and
    ``cu_seqlens_q`` the cumulative query lengths. ``out`` is the static output
    buffer captured by the graph. Both max lengths are host scalars so the call
    stays valid inside a capture stream.

    ``disable_scheduler_metadata=False`` opts into the FA4 wrapper's device-side
    scheduler metadata generation (``get_scheduler_metadata`` on 910, in-kernel
    metadata build on 950). The default ``True`` computes the tiling plan on the
    host, which copies ``seqused_k``/``cu_seqlens_q`` to the CPU and is not
    allowed inside graph capture. With the device-side path, the captured
    metadata op re-runs on every replay against the ``seqused_k``/
    ``cu_seqlens_q`` buffers refreshed in place, so each replay observes the
    current lengths instead of a frozen capture-time plan.
    """
    fa4 = _load_fa4()
    # FA4 takes the paged KV cache as (num_pages, page_size, num_kv_heads,
    # head_dim) plus ``page_table``; it returns a freshly allocated output, so
    # copy it into the static buffer captured by the graph when one is given.
    result = fa4.flash_attn_varlen_func(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_table=block_table,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        causal=causal,
        num_splits=1,
        scheduler_metadata=None,
        disable_scheduler_metadata=False,
    )
    if out is None:
        return result
    # TODO(fa4-out): the public varlen API has no ``out=`` argument, so the
    # freshly allocated result is copied into the static graph buffer. That is
    # one device copy of (total_q, num_heads, head_dim) per large-head layer
    # per step. Dropping it needs an ``out`` kwarg upstream; the internal
    # ``_flash_attn_forward`` already accepts ``out_``.
    out.copy_(result)
    return out


__all__ = [
    "Fa4GraphBuffers",
    "clear_fa4_buffer_cache",
    "fa4_available",
    "fa4_varlen_paged_attention",
    "get_fa4_graph_buffers",
    "lookup_fa4_graph_buffers",
    "update_fa4_graph_buffers",
]
