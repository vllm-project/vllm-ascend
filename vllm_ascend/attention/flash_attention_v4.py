# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Adapter for flash-attention-npu v4 varlen paged attention.

The head_dim=512 large-head MTP layers cannot use the shared FIA TND path, and
do not use the stock PagedAttention layout outside FULL cudagraph mode. They run
through flash-attention-npu v4 instead: varlen queries over a paged KV cache in
BBND layout, with ``seqused_k`` carrying the per-request context lengths.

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
from collections import OrderedDict
from dataclasses import dataclass

import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX

# TODO(fa4-api): align with the published flash-attention-npu v4 package name.
_FA4_MODULE_NAME = "flash_attn_npu_4"
_FA4_MODULE = None
_FA4_AVAILABLE: bool | None = None

# Upper bound on the cached capture-time buffers. The key already encodes every
# shape that changes the buffer contents, so this only guards against unbounded
# growth when engines run many capture sizes back to back.
_FA4_BUFFER_CACHE_MAX = 64
_FA4_BUFFER_CACHE: OrderedDict[tuple, Fa4GraphBuffers] = OrderedDict()


@dataclass(frozen=True)
class Fa4GraphBuffers:
    """Capture-time tensors that must keep stable addresses inside a graph.

    ``cu_seqlens_q`` is derived from the capture batch and the maximum query
    length. It never changes between replays, so it lives outside metadata and
    is shared across layers with the same shape.
    """

    cu_seqlens_q: torch.Tensor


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
    head_dim: int,
    block_table_width: int,
    dtype: torch.dtype,
) -> tuple:
    return (
        device,
        capture_size,
        max_qlen,
        num_heads,
        head_dim,
        block_table_width,
        dtype,
    )


def lookup_fa4_graph_buffers(
    *,
    device: torch.device,
    capture_size: int,
    max_qlen: int,
    num_heads: int,
    head_dim: int,
    block_table_width: int,
    dtype: torch.dtype,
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
            head_dim=head_dim,
            block_table_width=block_table_width,
            dtype=dtype,
        )
    )


def get_fa4_graph_buffers(
    *,
    device: torch.device,
    capture_size: int,
    max_qlen: int,
    num_heads: int,
    head_dim: int,
    block_table_width: int,
    dtype: torch.dtype,
) -> Fa4GraphBuffers:
    """Return the capture-time buffers for one large-head capture geometry.

    The cache is keyed by every argument that can change the buffer contents or
    the captured kernel launch, and bounded by ``_FA4_BUFFER_CACHE_MAX``.
    """
    key = _fa4_buffer_key(
        device=device,
        capture_size=capture_size,
        max_qlen=max_qlen,
        num_heads=num_heads,
        head_dim=head_dim,
        block_table_width=block_table_width,
        dtype=dtype,
    )
    buffers = _FA4_BUFFER_CACHE.get(key)
    if buffers is not None:
        _FA4_BUFFER_CACHE.move_to_end(key)
        return buffers
    cu_seqlens_q = torch.arange(
        0,
        (capture_size + 1) * max_qlen,
        max_qlen,
        dtype=torch.int32,
        device=device,
    )
    buffers = Fa4GraphBuffers(cu_seqlens_q=cu_seqlens_q)
    _FA4_BUFFER_CACHE[key] = buffers
    if len(_FA4_BUFFER_CACHE) > _FA4_BUFFER_CACHE_MAX:
        _FA4_BUFFER_CACHE.popitem(last=False)
    return buffers


def clear_fa4_buffer_cache() -> None:
    """Drop all capture-time buffers. Call when the capture shapes change."""
    _FA4_BUFFER_CACHE.clear()


def get_fa4_scheduler_metadata(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    seqused_k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = True,
) -> torch.Tensor:
    """Build the static scheduler metadata for a paged varlen capture.

    Must run outside the capture stream (the builder calls it before
    ``torch.npu.graph()`` opens), because the FA4 helper inspects host values
    and allocates workspace. The max lengths are passed in from host metadata so
    the call never synchronizes a device tensor.
    """
    try:
        capturing = _EXTRA_CTX.capturing
    except AssertionError:
        # Graph-capture metadata is built before any forward context exists,
        # and that build is exactly where this helper must run.
        capturing = False
    if capturing:
        raise RuntimeError(
            "get_fa4_scheduler_metadata() must be called outside the capture stream; "
            "build it in the metadata builder before torch.npu.graph() opens."
        )
    fa4 = _load_fa4()
    return fa4.get_scheduler_metadata(
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        nheads=num_heads,
        nheads_kv=num_kv_heads,
        headdim=head_size,
        num_splits=1,
        causal=causal,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
    )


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
    scheduler_metadata: torch.Tensor | None = None,
) -> torch.Tensor:
    """Varlen queries against a paged KV cache in BBND layout.

    ``key_cache``/``value_cache`` are ``[num_blocks, block_size, num_kv_heads,
    head_dim]``; ``seqused_k`` holds the per-request context lengths and
    ``cu_seqlens_q`` the cumulative query lengths. ``out`` is the static output
    buffer captured by the graph. Both max lengths are host scalars so the call
    stays valid inside a capture stream.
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
        scheduler_metadata=scheduler_metadata,
    )
    if out is None:
        return result
    out.copy_(result)
    return out


__all__ = [
    "Fa4GraphBuffers",
    "clear_fa4_buffer_cache",
    "fa4_available",
    "fa4_varlen_paged_attention",
    "get_fa4_graph_buffers",
    "get_fa4_scheduler_metadata",
    "lookup_fa4_graph_buffers",
]
