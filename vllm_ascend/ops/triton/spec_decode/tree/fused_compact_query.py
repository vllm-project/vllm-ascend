# SPDX-License-Identifier: Apache-2.0
"""Wave 3A / B3: Fused in-place accepted-path query compaction for A5 tree decode.

Replaces the 15+ fragmented PyTorch ops in ``kv_layout.compact_tree_query_along_path``
with 2 Triton launches (plan+positions + fused dual-payload in-place relocation),
using column-partitioned UB staging for 100% alias-safe, bit-exact compaction with
zero payload temporary HBM buffer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod

import torch
from vllm.triton_utils import tl, triton

_SUPPORTED_DTYPES = {
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.int32,
    torch.int64,
}


@triton.jit
def _fused_compact_plan_and_pos_kernel(
    PATH,
    QSL,
    ACTIVE,
    POS,
    SRC,
    DST,
    N_TOKENS: tl.constexpr,
    PATH_W: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    PATH_INCLUDES_ROOT: tl.constexpr,
    HAS_POS: tl.constexpr,
):
    r = tl.program_id(0)
    d = tl.arange(0, BK)
    begin = tl.load(QSL + r).to(tl.int64)
    end = tl.load(QSL + r + 1).to(tl.int64)
    active = tl.load(ACTIVE + r) != 0

    req_valid = active & (begin >= 0) & (begin < end) & (end <= N_TOKENS)
    p = d if PATH_INCLUDES_ROOT else (d - 1)
    path_mask = req_valid & (p >= 0) & (p < PATH_W) & (d < K)
    safe_p = tl.maximum(p, 0)
    node = tl.load(PATH + r * PATH_W + safe_p, mask=path_mask, other=-1).to(tl.int64)
    if not PATH_INCLUDES_ROOT:
        node = tl.where(d == 0, 0, node)

    length = end - begin
    valid = req_valid & (d < K) & (d < length) & (node >= 0) & (node < length)
    safe_node = tl.where(valid, node, 0)
    src = begin + safe_node
    dst = begin + d

    out_mask = d < K
    out_off = r * K + d
    tl.store(SRC + out_off, tl.where(valid, src, -1), mask=out_mask)
    tl.store(DST + out_off, tl.where(valid, dst, -1), mask=out_mask)

    if HAS_POS:
        safe_begin = tl.where(req_valid, begin, 0)
        base_pos = tl.load(POS + safe_begin, mask=req_valid, other=0).to(tl.int64)
        new_pos = base_pos + d
        safe_dst = tl.where(valid, dst, 0)
        pos_mask = valid & (d != 0)
        tl.store(POS + safe_dst, new_pos, mask=pos_mask)


@triton.jit
def _fused_compact_rows_inplace_kernel(
    X,
    SRC,
    DST,
    N_TOKENS: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    N_COL_BLOCKS: tl.constexpr,
):
    pid = tl.program_id(0)
    req = pid // N_COL_BLOCKS
    col_block = pid % N_COL_BLOCKS

    row = tl.arange(0, BK)
    col = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
    row_mask = row < K

    src = tl.load(SRC + req * K + row, mask=row_mask, other=-1).to(tl.int64)
    dst = tl.load(DST + req * K + row, mask=row_mask, other=-1).to(tl.int64)
    valid = row_mask & (src >= 0) & (src < N_TOKENS) & (dst >= 0) & (dst < N_TOKENS)
    safe_src = tl.where(valid, src, 0)
    safe_dst = tl.where(valid, dst, 0)

    mask = valid[:, None] & (col[None, :] < D)
    src_offset = safe_src[:, None] * D + col[None, :].to(tl.int64)
    dst_offset = safe_dst[:, None] * D + col[None, :].to(tl.int64)

    values = tl.load(X + src_offset, mask=mask, other=0)
    tl.debug_barrier()
    tl.store(X + dst_offset, values, mask=mask)


@triton.jit
def _fused_compact_two_rows_kernel(
    X0,
    X1,
    SRC,
    DST,
    N_TOKENS: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NB0: tl.constexpr,
    NB1: tl.constexpr,
):
    pid = tl.program_id(0)
    nb = NB0 + NB1
    req = pid // nb
    b = pid % nb

    row = tl.arange(0, BK)
    lane = tl.arange(0, BLOCK_D)
    src = tl.load(SRC + req * K + row, mask=row < K, other=-1).to(tl.int64)
    dst = tl.load(DST + req * K + row, mask=row < K, other=-1).to(tl.int64)
    valid = (row < K) & (src >= 0) & (src < N_TOKENS) & (dst >= 0) & (dst < N_TOKENS)
    src = tl.where(valid, src, 0)
    dst = tl.where(valid, dst, 0)

    if b < NB0:
        col = b * BLOCK_D + lane
        mask = valid[:, None] & (col[None, :] < D0)
        v = tl.load(X0 + src[:, None] * D0 + col[None, :].to(tl.int64), mask=mask, other=0)
        tl.debug_barrier()
        tl.store(X0 + dst[:, None] * D0 + col[None, :].to(tl.int64), v, mask=mask)
    else:
        col = (b - NB0) * BLOCK_D + lane
        mask = valid[:, None] & (col[None, :] < D1)
        v = tl.load(X1 + src[:, None] * D1 + col[None, :].to(tl.int64), mask=mask, other=0)
        tl.debug_barrier()
        tl.store(X1 + dst[:, None] * D1 + col[None, :].to(tl.int64), v, mask=mask)


@dataclass
class CompactQueryWorkspace:
    src: torch.Tensor
    dst: torch.Tensor

    @classmethod
    def allocate(
        cls,
        num_reqs: int,
        k: int,
        device: torch.device | str,
    ) -> CompactQueryWorkspace:
        return cls(
            src=torch.empty((num_reqs, k), device=device, dtype=torch.int64),
            dst=torch.empty((num_reqs, k), device=device, dtype=torch.int64),
        )


def _byte_range(x: torch.Tensor) -> tuple[int, int]:
    p = x.data_ptr()
    return p, p + x.numel() * x.element_size()


def _has_overlap(writes: Sequence[torch.Tensor], reads: Sequence[torch.Tensor]) -> bool:
    write_ranges = [_byte_range(x) for x in writes]
    read_ranges = [_byte_range(x) for x in reads]
    for i, (a, b) in enumerate(write_ranges):
        for c, d in write_ranges[i + 1 :] + read_ranges:
            if a < d and c < b:
                return True
    return False


def fused_compact_tree_query_(
    *,
    tensors: Sequence[torch.Tensor],
    path_node_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    active: torch.Tensor,
    linearize_positions: torch.Tensor | None,
    workspace: CompactQueryWorkspace,
    path_includes_root: bool = False,
    block_d: int = 256,
) -> bool:
    """Return True if fused path executed, False to fall back to stock."""
    if not tensors or path_node_ids.ndim != 2:
        return False
    r, path_w = path_node_ids.shape
    if r == 0:
        return True
    k = path_w if path_includes_root else path_w + 1
    if not (1 <= k <= 16) or path_w == 0 or r > 32 or block_d not in (64, 128, 256, 512):
        return False
    if query_start_loc.shape != (r + 1,) or active.shape != (r,) or active.dtype != torch.bool:
        return False
    if path_node_ids.dtype not in (torch.int32, torch.int64) or query_start_loc.dtype not in (torch.int32, torch.int64):
        return False
    device = tensors[0].device
    if device.type != "npu":
        return False
    n_tokens = tensors[0].shape[0]
    if n_tokens == 0:
        return True
    for x in tensors:
        if (
            x.ndim < 2
            or x.shape[0] != n_tokens
            or not x.is_contiguous()
            or x.dtype not in _SUPPORTED_DTYPES
            or x.device != device
            or prod(x.shape[1:]) == 0
        ):
            return False
    for x in (path_node_ids, query_start_loc, active):
        if x.device != device or not x.is_contiguous():
            return False
    if linearize_positions is not None:
        if (
            linearize_positions.shape != (n_tokens,)
            or linearize_positions.dtype not in (torch.int32, torch.int64)
            or linearize_positions.device != device
            or not linearize_positions.is_contiguous()
        ):
            return False
    for w in (workspace.src, workspace.dst):
        if w.shape != (r, k) or w.dtype != torch.int64 or w.device != device or not w.is_contiguous():
            return False
    writes = [*tensors, workspace.src, workspace.dst]
    if linearize_positions is not None:
        writes.append(linearize_positions)
    if _has_overlap(writes, [path_node_ids, query_start_loc, active]):
        return False

    bk = max(8, triton.next_power_of_2(k))
    pos_ptr = linearize_positions if linearize_positions is not None else workspace.src

    _fused_compact_plan_and_pos_kernel[(r,)](
        path_node_ids,
        query_start_loc,
        active,
        pos_ptr,
        workspace.src,
        workspace.dst,
        N_TOKENS=n_tokens,
        PATH_W=path_w,
        K=k,
        BK=bk,
        PATH_INCLUDES_ROOT=path_includes_root,
        HAS_POS=linearize_positions is not None,
    )

    if len(tensors) == 2 and tensors[0].dtype == tensors[1].dtype:
        x0, x1 = tensors
        d0 = prod(x0.shape[1:])
        d1 = prod(x1.shape[1:])
        nb0 = triton.cdiv(d0, block_d)
        nb1 = triton.cdiv(d1, block_d)
        _fused_compact_two_rows_kernel[(r * (nb0 + nb1),)](
            x0,
            x1,
            workspace.src,
            workspace.dst,
            N_TOKENS=n_tokens,
            D0=d0,
            D1=d1,
            K=k,
            BK=bk,
            BLOCK_D=block_d,
            NB0=nb0,
            NB1=nb1,
        )
        return True

    for x in tensors:
        d = prod(x.shape[1:])
        nblocks = triton.cdiv(d, block_d)
        _fused_compact_rows_inplace_kernel[(r * nblocks,)](
            x,
            workspace.src,
            workspace.dst,
            N_TOKENS=n_tokens,
            D=d,
            K=k,
            BK=bk,
            BLOCK_D=block_d,
            N_COL_BLOCKS=nblocks,
        )
    return True
