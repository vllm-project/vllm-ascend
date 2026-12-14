"""Evaluate native eight-query GBSA with a logical key order independent of adjacent queries."""

import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton
from vllm_ascend.models.qwen4_exp.gbsa_union import _run_union_gbsa
from vllm_ascend.ops import gbsa


@triton.jit
def _mark(ids, lookup, offset, start, width, sr, sc):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    n = start + row + 1
    groups = tl.load(ids + row * sr + col * sc)
    valid = (groups >= 0) & (groups < n // 4) & (groups < width)
    tl.store(lookup + (row + offset) * width + groups, 15, mask=valid)
    lane = tl.arange(0, 4)
    tail = tl.load(ids + row * sr + (512 + lane) * sc, mask=lane < 3, other=-1)
    valid_tail = (tail >= 0) & (tail < n) & (tail // 4 == n // 4)
    # The three residual indices always refer to distinct tokens in the last block.
    mask = tl.sum(tl.where(valid_tail, 1 << (tail % 4), 0).to(tl.int32), 0)
    tl.store(lookup + (row + offset) * width + n // 4, mask, mask=(mask != 0) & (n // 4 < width))


@triton.jit
def _masks(lookup, idx, cnt, out, start, width, BLOCK: tl.constexpr):
    g = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    count = (start + (g + 1) * 8) // 4
    tl.store(idx + g * width + col, tl.where(col < count, col, -1), mask=col < width)
    if tl.program_id(1) == 0:
        tl.store(cnt + g, count)
    m0 = tl.full((BLOCK,), 0, tl.int32)
    m1 = tl.full((BLOCK,), 0, tl.int32)
    m2 = tl.full((BLOCK,), 0, tl.int32)
    m3 = tl.full((BLOCK,), 0, tl.int32)
    for r in tl.static_range(8):
        v = tl.load(lookup + (g * 8 + r) * width + col, mask=col < width, other=0).to(tl.int32)
        m0 = m0 | ((v & 1) << r)
        m1 = m1 | (((v >> 1) & 1) << r)
        m2 = m2 | (((v >> 2) & 1) << r)
        m3 = m3 | (((v >> 3) & 1) << r)
    adr = out + (g * width + col) * 4
    tl.store(adr, m0, mask=col < width)
    tl.store(adr + 1, m1, mask=col < width)
    tl.store(adr + 2, m2, mask=col < width)
    tl.store(adr + 3, m3, mask=col < width)


def pack(ids, start, full_prompt):
    first = start // 8 * 8
    end = (start + len(ids) + 7) // 8 * 8
    rows = end - first
    width = (full_prompt + 7) // 8 * 2
    opts = dict(device=ids.device, dtype=torch.int32)
    lut = torch.zeros((rows, width), device=ids.device, dtype=torch.uint8)
    idx = torch.empty((1, rows // 8, width), **opts)
    cnt = torch.empty((1, rows // 8), **opts)
    mask = torch.empty((1, rows // 8, width * 4), **opts)
    _mark[(len(ids),)](ids, lut, start - first, start, width, *ids.stride())
    _masks[(rows // 8, triton.cdiv(width, 128))](lut, idx, cnt, mask, first, width, 128)
    return idx, cnt, mask


def logical_prompt(q, k, v, ids, table, start, out, *, full_prompt):
    if not (2048 <= start < start + len(q) <= full_prompt <= 8192):
        raise ValueError("Logical union prompt requires a sparse interval within 8192 tokens")
    first = start // 8 * 8
    end = (start + len(q) + 7) // 8 * 8
    left = start - first
    right = end - start - len(q)
    query = F.pad(q, (0, 0, 0, 0, left, right)) if left or right else q
    mask = pack(ids, start, full_prompt)
    cu = torch.tensor([0, len(query)], dtype=torch.int64, device=q.device)
    lens = torch.tensor([end], dtype=torch.int32, device=q.device)
    dst = (
        out
        if not left and not right and out.is_contiguous()
        else torch.empty_like(query, memory_format=torch.contiguous_format)
    )
    _run_union_gbsa(gbsa, query, k, v, mask, cu, lens, table, dst, max_query_length=len(query))
    if dst is not out:
        out.copy_(dst[left : left + len(q)])
    return out
