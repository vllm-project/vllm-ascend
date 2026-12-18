# SPDX-License-Identifier: Apache-2.0
"""Adapt the generic CANN GBSA operator to Qwen4Exp QSA semantics."""

import torch
from vllm_ascend.qwen4_alignment.q4_gbsa_inputs import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.gbsa import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)

GBSA_COMPRESS_RATIO = 4
GBSA_RESIDUAL_TOKENS = GBSA_COMPRESS_RATIO - 1
GBSA_PAGE_SIZE = 128


def qsa_gbsa_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    prepared_metadata: torch.Tensor | None = None,
    *,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int | None = None,
    dense_only: bool = False,
    packed_stable: bool = False,
) -> torch.Tensor:
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("QSA GBSA requires 4-D K/V caches")
    if key_cache.shape != value_cache.shape:
        raise ValueError("QSA GBSA requires matching K/V cache shapes")
    # The table width counts logical kernel pages; pool rows also include
    # packed gaps and therefore do not describe the sequence-length bound.
    logical_max_seqlen_kv = block_table.shape[1] * GBSA_PAGE_SIZE
    num_kv_heads = key_cache.shape[2]
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("QSA GBSA requires FP16/BF16 query")
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise ValueError("QSA GBSA requires matching Q/K/V dtypes")
    if compact_indices.shape[1] <= GBSA_RESIDUAL_TOKENS:
        raise ValueError("QSA GBSA requires compact LI-v2 indices")
    if min(key_cache.shape[:3]) == 0 or min(block_table.shape) == 0:
        raise ValueError("QSA GBSA requires nonempty KV cache and block table")
    if key_cache.shape != value_cache.shape or key_cache.shape[-1] != query.shape[-1]:
        raise ValueError("QSA GBSA requires matching KV shapes and Q/K head dimensions")
    if key_cache.shape[1] != GBSA_PAGE_SIZE:
        raise ValueError("QSA GBSA requires 128-token paged KV cache")
    if query.shape[1] % num_kv_heads:
        raise ValueError("QSA GBSA requires query heads divisible by KV heads")
    if seq_lens.shape != (block_table.shape[0],):
        raise ValueError("QSA GBSA sequence lengths must match block table rows")
    if token_to_req.shape != (query.shape[0],):
        raise ValueError("QSA GBSA request mapping must match query rows")
    if logical_positions.shape != (query.shape[0],):
        raise ValueError("QSA GBSA logical positions must match query rows")

    if query_start_loc is not None:
        if query_start_loc.shape != (block_table.shape[0] + 1,):
            raise ValueError("QSA GBSA needs one query boundary per request plus the final offset")
        if query_start_loc.dtype != torch.int64:
            raise ValueError("QSA GBSA query boundaries must be int64")
        if query_start_loc.device != query.device:
            raise ValueError("QSA GBSA query boundaries must match query device")
    if max_query_len is None:
        if query_start_loc is not None and prepared_metadata is None:
            raise ValueError("QSA GBSA packed query layout requires max_query_len")
        effective_max_query_len = 1
    elif max_query_len < 1:
        raise ValueError("QSA GBSA max_query_len must be positive")
    else:
        effective_max_query_len = max_query_len

    if (
        prepared_metadata is None
        and query_start_loc is not None
        and max_query_len == 1
        and query.shape[0] == block_table.shape[0]
    ):
        # Single-token draft graphs replay one query per row, including padded requests.
        query_start_loc = torch.arange(query.shape[0] + 1, dtype=torch.int64, device=query.device)

    sparse_idx, sparse_count, kv_lengths, cu_q, page_table = prepare_qsa_gbsa_inputs(
        compact_indices,
        logical_positions,
        seq_lens,
        token_to_req,
        block_table,
        num_kv_heads,
        query_start_loc,
        dense_only=dense_only,
    )
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=kv_lengths,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=1,
        quant_mode=0,
        softmax_precision=0,
        residual_block_mode=1,
        is_consistent_topk=False,
    )
    metadata = prepared_metadata
    if metadata is None:
        metadata = generic_block_sparse_attention_metadata(
            sparse_idx,
            sparse_count,
            query.shape[1],
            num_kv_heads,
            query.shape[-1],
            [1, GBSA_COMPRESS_RATIO],
            max_seqlen_q=effective_max_query_len,
            max_seqlen_kv=int(logical_max_seqlen_kv),
            **common,
        )
    if packed_stable:
        from vllm_ascend.qwen4_alignment.q4_gbsa_whole_rows import whole_rows

        metadata = whole_rows(metadata)
    use_direct_output = output.is_contiguous() and hasattr(
        torch.ops._C_ascend, "npu_generic_block_sparse_attention_out"
    )
    output_args = {"out": output} if use_direct_output else {}
    result, _ = generic_block_sparse_attention(
        query.contiguous(),
        key_cache,
        value_cache,
        sparse_idx,
        sparse_count,
        [1, GBSA_COMPRESS_RATIO],
        metadata=metadata,
        block_table=page_table,
        softmax_scale=query.shape[-1] ** -0.5,
        **output_args,
        **common,
    )
    if not use_direct_output:
        output.copy_(result)
    return output


__all__ = ["qsa_gbsa_attention"]


def _ordered_qsa_exact(
    query, key_cache, value_cache, compact_indices, block_table, token_to_req, logical_positions, seq_lens, output
):
    n, h, d = query.shape
    if n == 0:
        return output
    kv = key_cache.shape[2]
    m = h // kv
    width = compact_indices.shape[1] - 3
    offs = torch.arange(4, dtype=torch.int32, device=query.device)
    for a in range(0, n, 128):
        b = min(n, a + 128)
        t = b - a
        q_sl = query[a:b]
        idx_sl = compact_indices[a:b]
        r_sl = token_to_req[a:b]
        lp_sl = logical_positions[a:b]
        # Pad every tile with t < 16 (including tail tiles when n % 128 < 16, e.g. n = 129, 130)
        # up to 16 rows so torch.bmm PV never enters Split-K on Ascend CANN (for any m=4/8/16).
        if t < 16:
            rep = (16 + t - 1) // t
            q_sl = q_sl.repeat(rep, 1, 1)[:16].contiguous()
            idx_sl = idx_sl.repeat(rep, 1)[:16].contiguous()
            r_sl = r_sl.repeat(rep)[:16].contiguous()
            lp_sl = lp_sl.repeat(rep)[:16].contiguous()
            t_eff = 16
        else:
            t_eff = t
        r = r_sl.long().clamp(0, len(seq_lens) - 1)
        length = seq_lens.index_select(0, r).int()
        end = torch.minimum(length, lp_sl.int() + 1).clamp(min=0)
        idx = idx_sl.int()
        groups = idx[:, :width]
        tail_tok = idx[:, width:]
        valid = (groups >= 0) & (groups < (end[:, None] // 4))
        groups = torch.sort(torch.where(valid, groups, 2147483647), dim=-1).values
        groups = groups.masked_fill(groups == 2147483647, -1)
        ids = torch.cat(((groups.unsqueeze(-1) * 4 + offs).flatten(1), tail_tok), dim=-1)
        mask = (ids >= 0) & (ids < end[:, None])
        pos = ids.masked_fill(~mask, 0).long()
        table = block_table.index_select(0, r)
        page = table.gather(1, pos // 128).long().clamp(0, len(key_cache) - 1)
        slot = pos % 128

        def fetch(cache, page=page, slot=slot, mask=mask, t_eff=t_eff):
            x = cache[page, slot].masked_fill(~mask[:, :, None, None], 0)
            return x.transpose(1, 2).reshape(t_eff * kv, -1, d).float()

        q = q_sl.reshape(t_eff * kv, m, d).float()
        logits = torch.bmm(q, fetch(key_cache).transpose(1, 2)).view(t_eff, h, -1) * (d**-0.5)
        logits = logits.masked_fill(~mask[:, None, :], -torch.inf)
        probs = logits.softmax(-1).masked_fill(~mask[:, None, :], 0).view(t_eff * kv, m, -1)
        out = torch.bmm(probs, fetch(value_cache)).reshape(t_eff, h, d)
        output[a:b].copy_(out[:t].to(query.dtype))
    return output


def _ordered_qsa_gbsa(
    query,
    key_cache,
    value_cache,
    compact_indices,
    block_table,
    token_to_req,
    logical_positions,
    seq_lens,
    output,
    dense_only=False,
):
    n = query.shape[0]
    if n == 0:
        return output
    # prepare_qsa_gbsa_inputs inside qsa_gbsa_attention already sorts complete groups in Triton.
    # Repeat n < 32 up to 32 rows so CANN GBSA never enters Split-K, keeping 100% bitwise equality
    # across all dense tokens (logical_positions < 2048) between prefill/actor and decode/vllm.
    if n >= 32:
        return qsa_gbsa_attention(
            query,
            key_cache,
            value_cache,
            compact_indices,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
            output,
            dense_only=dense_only,
        )
    rep = (32 + n - 1) // n
    q_p = query.repeat(rep, 1, 1)[:32].contiguous()
    s_p = compact_indices.repeat(rep, 1)[:32].contiguous()
    r_p = token_to_req.repeat(rep)[:32].contiguous()
    p_p = logical_positions.repeat(rep)[:32].contiguous()
    o_p = torch.empty_like(q_p)
    qsa_gbsa_attention(q_p, key_cache, value_cache, s_p, block_table, r_p, p_p, seq_lens, o_p, dense_only=dense_only)
    output.copy_(o_p[:n])
    return output


def ordered_qsa(
    query,
    key_cache,
    value_cache,
    compact_indices,
    block_table,
    token_to_req,
    logical_positions,
    seq_lens,
    output,
    max_seq_len=None,
    is_full_graph=False,
    **kwargs,
):
    from vllm_ascend.qwen4_alignment.q4_sparse_attention import sparse_rows

    has_sparse = is_full_graph or max_seq_len is None or max_seq_len > 2048
    _ordered_qsa_gbsa(
        query,
        key_cache,
        value_cache,
        compact_indices,
        block_table,
        token_to_req,
        logical_positions,
        seq_lens,
        output,
        dense_only=has_sparse,
    )
    if has_sparse:
        sparse_rows(
            query,
            key_cache,
            value_cache,
            compact_indices,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
            output,
            compact=is_full_graph,
        )
    return output
