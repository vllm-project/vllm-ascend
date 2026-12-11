# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Scatter INT8-GQA K/V payloads and K descale into the paged packet views.

The kernels write only the addressed bytes, consuming the packet views'
strides explicitly (the mxfp_k_scale pattern). Design history and the
rationale for the program mapping live in docs/qfa_kv_scatter.md.
"""

import torch
from vllm.triton_utils import tl, triton


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# The PA_NZ fragment lane width (bytes) the packet cache and these kernels
# share. Must be a tl.constexpr for the Triton compiler to inline it inside
# the kernel body (a plain Python int global raises NameError on Triton
# Ascend 3.6.0post2's name resolution).
LANE_BYTES = 32
_LANE_BYTES = tl.constexpr(LANE_BYTES)
# A2/A3 Triton caps a 1D launch grid at 65535 programs. Prefill batches can
# exceed that (16384 tokens x 4 heads), so the wrappers cap the grid and the
# kernels stride over the remaining work (review finding).
_MAX_GRID_0 = 65535


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_kv_payload_kernel(
    source_ptr,
    cache_ptr,
    block_ids_ptr,
    pos_ids_ptr,
    num_tokens,
    num_heads: tl.constexpr,
    num_frags: tl.constexpr,
    block_stride: tl.constexpr,
    head_stride: tl.constexpr,
    frag_stride: tl.constexpr,
    pos_stride: tl.constexpr,
    block_index_stride: tl.constexpr,
    pos_index_stride: tl.constexpr,
):
    # One program moves one (token, head) payload: num_frags lanes of
    # _LANE_BYTES. Source bytes are contiguous; the destination breaks into
    # num_frags fragments at frag_stride apart. num_warps=4 lets four warps
    # cover the tile's loads/stores (head_dim bytes per program). The grid
    # is capped at _MAX_GRID_0, so each program strides over the (token,
    # head) pairs beyond the cap.
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    total = num_tokens * num_heads
    for work in range(pid, total, stride):
        token = work // num_heads
        head = work % num_heads
        frag_offs = tl.arange(0, num_frags)
        lane_offs = tl.arange(0, _LANE_BYTES)
        block = tl.load(block_ids_ptr + token * block_index_stride).to(tl.int64)
        pos = tl.load(pos_ids_ptr + token * pos_index_stride).to(tl.int64)
        src_offs = (token * num_heads + head) * (num_frags * _LANE_BYTES) + (
            frag_offs[:, None] * _LANE_BYTES + lane_offs[None, :]
        )
        value = tl.load(source_ptr + src_offs)
        dst_offs = (
            block * block_stride
            + head.to(tl.int64) * head_stride
            + pos * pos_stride
            + frag_offs[:, None].to(tl.int64) * frag_stride
            + lane_offs[None, :]
        )
        tl.store(cache_ptr + dst_offs, value)


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_k_descale_kernel(
    source_ptr,
    cache_ptr,
    block_ids_ptr,
    pos_ids_ptr,
    num_tokens,
    num_heads: tl.constexpr,
    block_stride: tl.constexpr,
    head_stride: tl.constexpr,
    pos_stride: tl.constexpr,
    block_index_stride: tl.constexpr,
    pos_index_stride: tl.constexpr,
):
    # One program scatters one token's per-head FP32 descale row [N] into
    # (blocks, N, Bs); a single [num_heads] row fits one warp (num_warps=1).
    # The grid is capped at _MAX_GRID_0 and the program strides over the
    # remaining tokens.
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    for work in range(pid, num_tokens, stride):
        token = work
        head_offs = tl.arange(0, num_heads)
        block = tl.load(block_ids_ptr + token * block_index_stride).to(tl.int64)
        pos = tl.load(pos_ids_ptr + token * pos_index_stride).to(tl.int64)
        value = tl.load(source_ptr + token * num_heads + head_offs)
        dst_offs = block * block_stride + head_offs.to(tl.int64) * head_stride + pos * pos_stride
        tl.store(cache_ptr + dst_offs, value)


def scatter_kv_payload(
    payload: torch.Tensor,
    cache: torch.Tensor,
    slot_index: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Scatter one quantized payload [T, N, D] into a 5-D PA_NZ packet view.

    ``cache`` is ``(blocks, N, D // 32, block_size, 32)`` with dim0 stride
    equal to the packet pitch (the per-page ``[K | K_descale | V]`` sections
    interleave, so dim0 stride never equals the shape's inner product); the
    last axis must be 32 contiguous bytes with unit stride -- the kernel adds
    lane offsets directly, so the wrapper validates the lane layout before
    launching.
    ``slot_index`` is the step-shared ``(block_ids, pos_ids)`` pair derived
    from the slot mapping. Padded rows arrive clamped to slot 0 upstream and
    land in the null block, which the block pool never hands to a request.

    Capture safe: no host-device sync, no data-dependent shapes.
    """
    block_ids, pos_ids = slot_index
    num_tokens = block_ids.numel()
    if num_tokens == 0:
        return
    num_heads, num_frags = cache.shape[1], cache.shape[2]
    if not (_is_pow2(num_heads) and _is_pow2(num_frags)):
        raise ValueError(
            "scatter_kv_payload requires power-of-two head and fragment counts "
            f"(got heads={num_heads}, frags={num_frags})."
        )
    if cache.shape[-1] != 32 or cache.stride(-1) != 1:
        raise ValueError(
            "scatter_kv_payload requires the packet view's last axis to be 32 "
            f"contiguous bytes (got shape[-1]={cache.shape[-1]}, "
            f"stride[-1]={cache.stride(-1)}): the kernel adds lane offsets directly."
        )
    source = payload.contiguous().view(torch.int8).view(-1)
    num_elements = source.numel()
    expected_elements = num_tokens * num_heads * num_frags * 32
    if num_elements != expected_elements:
        raise ValueError(f"KV payload contains {num_elements} elements; expected {expected_elements}.")
    _scatter_kv_payload_kernel[(min(num_tokens * num_heads, _MAX_GRID_0),)](
        source,
        cache,
        block_ids,
        pos_ids,
        num_tokens,
        num_heads,
        num_frags,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        cache.stride(3),
        block_ids.stride(0),
        pos_ids.stride(0),
        num_warps=4,
    )


def scatter_k_descale(
    k_descale_tok: torch.Tensor,
    cache: torch.Tensor,
    slot_index: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Scatter per-token K descales [T, N] FP32 into the (blocks, N, Bs) view.

    ``slot_index`` is the same (block_ids, pos_ids) pair the payload scatter
    consumes, so a step's K payload and its descale land in the same slots.
    Capture safe: no host-device sync, no data-dependent shapes.
    """
    block_ids, pos_ids = slot_index
    num_tokens = block_ids.numel()
    if num_tokens == 0:
        return
    num_heads = cache.shape[1]
    if not _is_pow2(num_heads):
        raise ValueError(f"scatter_k_descale requires a power-of-two head count (got {num_heads}).")
    source = k_descale_tok.contiguous()
    if source.numel() != num_tokens * num_heads:
        raise ValueError(f"K descale contains {source.numel()} elements; expected {num_tokens * num_heads}.")
    _scatter_k_descale_kernel[(min(num_tokens, _MAX_GRID_0),)](
        source,
        cache,
        block_ids,
        pos_ids,
        num_tokens,
        num_heads,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        block_ids.stride(0),
        pos_ids.stride(0),
        num_warps=1,
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _scatter_qfa_kv_kernel(
    key_ptr,
    value_ptr,
    key_descale_ptr,
    k_cache_ptr,
    v_cache_ptr,
    descale_cache_ptr,
    block_ids_ptr,
    pos_ids_ptr,
    num_tokens,
    num_heads: tl.constexpr,
    num_frags: tl.constexpr,
    block_stride: tl.constexpr,
    head_stride: tl.constexpr,
    frag_stride: tl.constexpr,
    pos_stride: tl.constexpr,
    descale_block_stride: tl.constexpr,
    descale_head_stride: tl.constexpr,
    descale_pos_stride: tl.constexpr,
    block_index_stride: tl.constexpr,
    pos_index_stride: tl.constexpr,
):
    # One program owns a token/head pair. The cache allocator gives K and V
    # the same strides, so their fragment offsets are identical.
    pid = tl.program_id(0)
    grid_stride = tl.num_programs(0)
    frag = tl.arange(0, num_frags)[:, None]
    lane = tl.arange(0, _LANE_BYTES)[None, :]
    for work in range(pid, num_tokens * num_heads, grid_stride):
        token = work // num_heads
        head = (work % num_heads).to(tl.int64)
        block = tl.load(block_ids_ptr + token * block_index_stride).to(tl.int64)
        pos = tl.load(pos_ids_ptr + token * pos_index_stride).to(tl.int64)
        src = work * num_frags * _LANE_BYTES + frag * _LANE_BYTES + lane
        dst = block * block_stride + head * head_stride + pos * pos_stride + frag.to(tl.int64) * frag_stride + lane
        descale_dst = block * descale_block_stride + head * descale_head_stride + pos * descale_pos_stride
        tl.store(k_cache_ptr + dst, tl.load(key_ptr + src))
        tl.store(v_cache_ptr + dst, tl.load(value_ptr + src))
        tl.store(descale_cache_ptr + descale_dst, tl.load(key_descale_ptr + work))


def scatter_qfa_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    key_descale: torch.Tensor,
    kv_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    slot_index: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Write INT8 K/V rows [T, H, D] and FP32 descales [T, H] in place.

    ``kv_cache`` holds the K and V PA_NZ payload views and the FP32 descale
    in physical packet order (K, K descale, V). The payload views share one
    shape and stride tuple, with a 32-byte contiguous innermost lane.

    The caller shares ``slot_index`` (page, position) across layers and routes
    padded rows to the reserved null slot. The kernel only touches the
    addressed packet rows and supports ACL Graph capture and replay.
    """
    block_ids, pos_ids = slot_index
    num_tokens = block_ids.numel()
    if block_ids.ndim != 1 or pos_ids.ndim != 1 or pos_ids.numel() != num_tokens:
        raise ValueError("QFA page and position indices must be one-dimensional and have the same length.")
    if block_ids.dtype not in (torch.int32, torch.int64) or pos_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("QFA page and position indices must be int32 or int64.")

    k_cache, descale_cache, v_cache = kv_cache
    if k_cache.ndim != 5 or k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
        raise ValueError("QFA K and V packet views must be five-dimensional INT8 tensors.")
    num_blocks, num_heads, num_frags, block_size, lanes = k_cache.shape
    if not (_is_pow2(num_heads) and _is_pow2(num_frags)):
        raise ValueError(f"QFA scatter requires power-of-two head and fragment counts, got {num_heads}, {num_frags}.")
    if lanes != LANE_BYTES or k_cache.stride(-1) != 1:
        raise ValueError(f"QFA scatter requires {LANE_BYTES} contiguous bytes in the last payload axis.")
    if v_cache.shape != k_cache.shape or v_cache.stride() != k_cache.stride():
        raise ValueError("QFA K and V packet views must have matching shapes and strides.")
    descale_cache_shape = (num_blocks, num_heads, block_size)
    if descale_cache.dtype != torch.float32 or descale_cache.shape not in (
        descale_cache_shape,
        (*descale_cache_shape, 1),
    ):
        raise ValueError("QFA K descale cache must be FP32 and match the payload block, head and position axes.")

    payload_shape = (num_tokens, num_heads, num_frags * LANE_BYTES)
    if (
        key.dtype != torch.int8
        or value.dtype != torch.int8
        or key.shape != payload_shape
        or value.shape != payload_shape
    ):
        raise ValueError(f"QFA K and V payloads must each be INT8 with shape {payload_shape}.")
    if key_descale.dtype != torch.float32 or key_descale.shape != (num_tokens, num_heads):
        raise ValueError(f"QFA K descale must be FP32 with shape {(num_tokens, num_heads)}.")
    if num_tokens == 0:
        return

    _scatter_qfa_kv_kernel[(min(num_tokens * num_heads, _MAX_GRID_0),)](
        key.contiguous(),
        value.contiguous(),
        key_descale.contiguous(),
        k_cache,
        v_cache,
        descale_cache,
        block_ids,
        pos_ids,
        num_tokens,
        num_heads,
        num_frags,
        *k_cache.stride()[:4],
        *descale_cache.stride()[:3],
        block_ids.stride(0),
        pos_ids.stride(0),
        num_warps=4,
    )
