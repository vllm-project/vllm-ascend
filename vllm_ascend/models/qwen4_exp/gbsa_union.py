# SPDX-License-Identifier: Apache-2.0
"""Experimental prefill-only union GBSA integration for Qwen4Exp.

The official transformer operator package is required; decode keeps the stock GBSA path.
Union construction stays on the device, including the exact per-query mask.
"""

import os
from types import ModuleType
from typing import Any

import torch

from .gbsa import resolve_qsa_kv_layout

UNION_SIZE = 8
BLOCK_Y = 4
GBSA_PAGE_SIZE = 128


def _cann_union_inputs(compact_indices: torch.Tensor, prepared: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Translate Qwen compact rows into the CANN UnionSparseGen input contract."""
    from cann_ops_nn import union_sparse_gen

    # The last three columns are saved residual token positions, not block IDs.
    blocks = compact_indices[:, :-3]
    indices = blocks.contiguous().unsqueeze(0)
    # CANN ignores negative IDs. Read the full prefix even when holes precede valid IDs.
    counts = prepared.sparse_counts
    q_len = prepared.fixed_q_length
    kv_len = prepared.fixed_kv_length
    return union_sparse_gen(
        indices,
        counts,
        cu_sqlen_q=None if q_len is not None else prepared.cu_q_cpu,
        seq_used_kv=None if kv_len is not None else prepared.seq_lens_cpu,
        max_q_seqlen=q_len if q_len is not None else -1,
        max_kv_seqlen=kv_len if kv_len is not None else -1,
        block_shape=(1, BLOCK_Y),
        union_size=UNION_SIZE,
        mask_type=1,
        residual_block_mode=1,
        is_input_idx_sorted=False,
    )


def _run_union_gbsa(
    union_ops: ModuleType,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    union_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    cu_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    output: torch.Tensor,
    *,
    max_query_length: int,
) -> torch.Tensor:
    """Use the same native attention contract for single and packed requests."""
    kv_heads, layout_kv = resolve_qsa_kv_layout(key_cache)
    q_heads = query.shape[1]
    if kv_heads < 1 or q_heads < 1 or q_heads % kv_heads or q_heads // kv_heads > 16:
        raise ValueError("Union GBSA requires 1 to 16 Q heads per KV head and evenly sized head groups")
    if kv_heads > 1:
        # The QSA indexer selects the same blocks for all KV heads.
        union_inputs = tuple(t.expand(kv_heads, *t.shape[1:]).contiguous() for t in union_inputs)
    union_idx, union_count, exact = union_inputs
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=seq_lens,
        layout_q="TND",
        layout_kv=layout_kv,
        layout_sparse_pattern=4,
        mask_mode=3,
        quant_mode=0,
        softmax_precision=0,
        win_left=-1,
        win_right=-1,
        residual_block_mode=0,
        is_consistent_topk=False,
    )
    shape = [UNION_SIZE, BLOCK_Y]
    metadata = union_ops.generic_block_sparse_attention_metadata(
        union_idx,
        union_count,
        q_heads,
        kv_heads,
        query.shape[-1],
        shape,
        max_seqlen_q=max_query_length,
        max_seqlen_kv=block_table.shape[1] * GBSA_PAGE_SIZE,
        **common,
    )
    # A native superset alone does not guarantee the Python wrapper accepts out.
    supports_out = "out" in (getattr(union_ops.generic_block_sparse_attention, "__kwdefaults__", None) or {})
    native_out = hasattr(torch.ops._C_ascend, "npu_generic_block_sparse_attention_out")
    output_args = {"out": output} if supports_out and native_out and output.is_contiguous() else {}
    result, _ = union_ops.generic_block_sparse_attention(
        query.contiguous(),
        key_cache,
        value_cache,
        union_idx,
        union_count,
        shape,
        metadata=metadata,
        block_table=block_table.contiguous(),
        attn_mask=exact,
        softmax_scale=query.shape[-1] ** -0.5,
        return_softmax_lse=False,
        **output_args,
        **common,
    )
    if result is not output:
        output.copy_(result)
    return output


def qsa_union_gbsa_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    *,
    request_index: int,
    prepared: Any,
) -> torch.Tensor:
    # Lazy import isolates the optional vendor package from model discovery and
    # from stock decode/graph capture. Missing support must fail visibly.
    from vllm_ascend.ops import gbsa as union_ops

    union_inputs = _cann_union_inputs(compact_indices, prepared)
    cu_q = prepared.cu_q
    selected_lengths = prepared.seq_lens
    selected_table = prepared.block_table
    max_query_length = prepared.max_query_length
    return _run_union_gbsa(
        union_ops,
        query,
        key_cache,
        value_cache,
        union_inputs,
        cu_q,
        selected_lengths,
        selected_table,
        output,
        max_query_length=max_query_length,
    )


def qsa_union_gbsa_attention_batch(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    *,
    query_starts: tuple[int, ...],
    request_indices: tuple[int, ...],
    prepared: Any,
) -> torch.Tensor:
    """Run adjacent packed Prefill requests in one union GBSA launch."""
    from vllm_ascend.ops import gbsa as union_ops

    if not request_indices or len(request_indices) + 1 != len(query_starts):
        raise ValueError("Each packed query segment must have one request")
    union_inputs = _cann_union_inputs(compact_indices, prepared)
    cu_q = prepared.cu_q
    table = prepared.block_table
    lengths = prepared.seq_lens
    max_query_length = prepared.max_query_length
    return _run_union_gbsa(
        union_ops,
        query,
        key_cache,
        value_cache,
        union_inputs,
        cu_q,
        lengths,
        table,
        output,
        max_query_length=max_query_length,
    )


if os.environ.get("QWEN4_RL_ALIGNMENT") == "1":
    import torch.nn.functional as F
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _qwen4_mark(ids, lookup, offset, start, width, sr, sc):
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
    def _qwen4_masks(lookup, idx, cnt, out, start, width, BLOCK: tl.constexpr):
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

    def qwen4_pack(ids, start, full_prompt):
        first = start // 8 * 8
        end = (start + len(ids) + 7) // 8 * 8
        rows = end - first
        width = (full_prompt + 7) // 8 * 2
        opts = dict(device=ids.device, dtype=torch.int32)
        lut = torch.zeros((rows, width), device=ids.device, dtype=torch.uint8)
        idx = torch.empty((1, rows // 8, width), **opts)
        cnt = torch.empty((1, rows // 8), **opts)
        mask = torch.empty((1, rows // 8, width * 4), **opts)
        _qwen4_mark[(len(ids),)](ids, lut, start - first, start, width, *ids.stride())
        _qwen4_masks[(rows // 8, triton.cdiv(width, 128))](lut, idx, cnt, mask, first, width, 128)
        return idx, cnt, mask

    def qwen4_logical_prompt(q, k, v, ids, table, start, out, *, full_prompt):
        from vllm_ascend.models.qwen4_exp.gbsa_union import _run_union_gbsa
        from vllm_ascend.ops import gbsa

        if not (2048 <= start < start + len(q) <= full_prompt <= 8192):
            raise ValueError("Logical union prompt requires a sparse interval within 8192 tokens")
        first = start // 8 * 8
        end = (start + len(q) + 7) // 8 * 8
        left = start - first
        right = end - start - len(q)
        query = F.pad(q, (0, 0, 0, 0, left, right)) if left or right else q
        mask = qwen4_pack(ids, start, full_prompt)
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

    @triton.jit
    def _qwen4_pack(ids, pages, visible, indices, counts, bits, rows, cols, sr, sc):
        row = tl.program_id(0)
        src = row % rows
        limit = tl.load(visible + row)
        lane = tl.arange(0, 512)
        g = tl.load(ids + src * sr + lane * sc)
        allowed = (g >= 0) & (g < limit // 4) & (g // 32 < cols)
        page = tl.load(pages + row * cols + g // 32, mask=allowed, other=-1)
        valid = allowed & (page >= 0)
        count = tl.sum(valid.to(tl.int32), 0)
        # Integer sort keys fit inside the exact FP32 encoding used by Ascend sort.
        encoded = tl.where(valid, g + 0x00800000, 0x7F000000).to(tl.float32, bitcast=True)
        sorted_keys = tl.extra.cann.extension.sort(encoded[None, :], dim=1, descending=False)
        groups = sorted_keys.reshape((512,)).to(tl.int32, bitcast=True) - 0x00800000
        j = tl.arange(0, 4)
        tail = tl.load(ids + src * sr + (512 + j) * sc, mask=j < 3, other=-1)
        allowed_tail = (tail >= 0) & (tail < limit) & (tail // 128 < cols)
        tail_page = tl.load(pages + row * cols + tail // 128, mask=allowed_tail, other=-1)
        valid_tail = allowed_tail & (tail_page >= 0)
        tail_group = tl.max(tl.where(valid_tail, tail // 4, -1), 0)
        has_tail = tail_group >= 0
        tl.store(counts + row, count + has_tail.to(tl.int32))
        tl.store(
            indices + row * 513 + lane,
            tl.where(lane < count, groups, tl.where((lane == count) & has_tail, tail_group, -1)),
        )
        tl.store(indices + row * 513 + 512, tl.where((count == 512) & has_tail, tail_group, -1))
        # Write the mask in contiguous lanes. Each tail bit is a membership
        # test in the three validated positions, including the last group.
        sentinel = -8
        t0 = tl.max(tl.where(valid_tail & (j == 0), tail, sentinel), 0)
        t1 = tl.max(tl.where(valid_tail & (j == 1), tail, sentinel), 0)
        t2 = tl.max(tl.where(valid_tail & (j == 2), tail, sentinel), 0)
        col = tl.arange(0, 2048)
        target = 4 * tail_group + col % 4
        hit = (target == t0) | (target == t1) | (target == t2)
        mask = (col // 4 < count) | ((col // 4 == count) & hit)
        tl.store(bits + row * 2052 + col, mask.to(tl.int32))
        last = 4 * tail_group + j
        include = (last == t0) | (last == t1) | (last == t2)
        tl.store(bits + row * 2052 + 2048 + j, ((count == 512) & include).to(tl.int32))

    @triton.jit
    def _qwen4_short_table(
        table,
        req,
        pos,
        lengths,
        take,
        pages,
        visible,
        cu,
        rows,
        nreq,
        st,
        sc,
        sr,
        sp,
        sl,
        capacity: tl.constexpr,
    ):
        i = tl.program_id(0)
        source = i % rows
        request = tl.load(req + source * sr)
        request = tl.where(request < 0, request + nreq, request)
        loc = tl.load(pos + source * sp)
        length = tl.load(lengths + request * sl)
        cols = tl.arange(0, 32)
        tl.store(pages + i * 32 + cols, tl.load(table + request * st + cols * sc))
        tl.store(take + i, source)
        tl.store(cu + i, i)
        if i == 0:
            tl.store(cu + capacity, capacity)
        tl.store(visible + i, tl.maximum(0, tl.minimum(loc + 1, length)))

    def _qwen4_response_geometry(table, req, pos, lengths, capacity):
        from vllm_ascend.ascend_forward_context import qwen4_long_capture

        if qwen4_long_capture.get() and table.shape[1] >= 32:
            # The router only uses this graph for 2049..4096 tokens.
            take = torch.empty((capacity,), device=pos.device, dtype=torch.int64)
            pages = table.new_empty((capacity, 32))
            visible = pos.new_empty((capacity,), dtype=torch.int32)
            cu = take.new_empty(capacity + 1)
            _qwen4_short_table[(capacity,)](
                table,
                req,
                pos,
                lengths,
                take,
                pages,
                visible,
                cu,
                len(pos),
                len(lengths),
                *table.stride(),
                req.stride(0),
                pos.stride(0),
                lengths.stride(0),
                capacity,
            )
            return take, pages, visible, cu
        take = torch.arange(capacity, device=pos.device) % len(pos)
        requests = req.long()
        if len(pos) != capacity:
            requests = requests.index_select(0, take)
            pos = pos.index_select(0, take)
        requests = torch.where(requests < 0, requests + len(lengths), requests)
        pages = table.index_select(0, requests).contiguous()
        visible = (
            torch.minimum(pos + 1, lengths.index_select(0, requests))
            .clamp(0, 128 * pages.shape[1])
            .int()
            .contiguous()
        )
        cu = torch.arange(capacity + 1, dtype=torch.int64, device=pos.device)
        return take, pages, visible, cu

    def _qwen4_block(q, k, v, ids, table, req, pos, lengths, out, all_sparse, bank):
        from vllm_ascend.models.qwen4_exp.gbsa_union import _run_union_gbsa
        from vllm_ascend.ops import gbsa

        rows = len(q)
        capacity = 32 if rows <= 32 else 64
        if bank is None:
            geometry = _qwen4_response_geometry(table, req, pos, lengths, capacity)
        else:
            key = (
                "q4_response_union",
                q.device,
                capacity,
                tuple(
                    (x.data_ptr(), tuple(x.shape), x.stride(), x.dtype) for x in (table, req, pos, lengths)
                ),
            )
            if key not in bank:
                bank[key] = _qwen4_response_geometry(table, req, pos, lengths, capacity)
            geometry = bank[key]
        take, pages, visible, cu = geometry
        opts = dict(dtype=torch.int32, device=q.device)
        idx = torch.empty((1, capacity, 513), **opts)
        cnt = torch.empty((1, capacity), **opts)
        mask = torch.empty((1, capacity, 2052), **opts)
        _qwen4_pack[(capacity,)](ids, pages, visible, idx, cnt, mask, rows, pages.shape[1], *ids.stride())
        query = q if capacity == rows else q.index_select(0, take)
        direct = capacity == rows and all_sparse and out.is_contiguous()
        dst = out if direct else torch.empty_like(query, memory_format=torch.contiguous_format)
        _run_union_gbsa(gbsa, query, k, v, (idx, cnt, mask), cu, visible, pages, dst, max_query_length=1)
        if not direct:
            out.copy_(dst[:rows] if all_sparse else torch.where(pos[:, None, None] >= 2048, dst[:rows], out))

    def qwen4_response(q, k, v, ids, table, req, pos, lengths, out, *, all_sparse):
        from vllm_ascend.models.qwen4_exp.gbsa import qwen4_decode_scope

        bank = qwen4_decode_scope.get()
        for first in range(0, len(q), 64):
            s = slice(first, first + 64)
            _qwen4_block(q[s], k, v, ids[s], table, req[s], pos[s], lengths, out[s], all_sparse, bank)
        return out
