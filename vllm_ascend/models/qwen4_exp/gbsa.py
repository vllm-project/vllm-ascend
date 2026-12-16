# SPDX-License-Identifier: Apache-2.0
"""Adapt the generic CANN GBSA operator to Qwen4Exp QSA semantics."""

import torch

from vllm_ascend.ops.gbsa import (
    generic_block_sparse_attention,
    generic_block_sparse_attention_metadata,
)
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs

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

    sparse_idx, sparse_count, row_visible_lens, cu_q, row_block_table = prepare_qsa_gbsa_inputs(
        compact_indices, logical_positions, seq_lens, token_to_req, block_table, num_kv_heads
    )

    from vllm.platforms import current_platform as _cp
    if not _cp.is_cuda_alike():
        _TOKEN_TO_REQ.clear(); _TOKEN_TO_REQ.append(token_to_req)
        _QPOS.clear(); _QPOS.append(logical_positions.to(torch.int64))
        return _qsa_gbsa_attention_torch(
            query, key_cache, value_cache,
            sparse_idx, sparse_count, row_visible_lens, row_block_table,
            num_kv_heads, output,
        )
    common = dict(
        cu_seqlens_q=cu_q,
        seqused_kv=row_visible_lens,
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
            max_seqlen_q=1,
            max_seqlen_kv=int(logical_max_seqlen_kv),
            **common,
        )
    result, _ = generic_block_sparse_attention(
        query.contiguous(),
        key_cache,
        value_cache,
        sparse_idx,
        sparse_count,
        [1, GBSA_COMPRESS_RATIO],
        metadata=metadata,
        block_table=row_block_table,
        softmax_scale=query.shape[-1] ** -0.5,
        **common,
    )
    output.copy_(result)
    return output


__all__ = ["qsa_gbsa_attention"]


def _qsa_gbsa_attention_torch(
    query: torch.Tensor,          # [rows, q_heads, head_dim] fp16
    key_cache: torch.Tensor,      # [pages, 128, kv_heads, head_dim]
    value_cache: torch.Tensor,    # same shape
    sparse_idx: torch.Tensor,     # [kv_heads, rows, groups] int32 group ids
    sparse_count: torch.Tensor,   # [kv_heads, rows] int32
    visible_lens: torch.Tensor,   # [rows] int32
    row_block_table: torch.Tensor,# [rows, table_width]
    num_kv_heads: int,
    output: torch.Tensor,         # [rows, q_heads, head_dim]
) -> torch.Tensor:
    """Torch mirror of aclnnGenericBlockSparseAttention (310P bring-up).

    For each query row and each of its selected full groups: standard scaled
    dot-product attention over the 4 tokens of that group (compress_ratio=4),
    softmax over all selected groups jointly, then the implicit residual tail
    (residual_block_mode=1) contributes the trailing 1-3 tokens via a causal
    mask. Group attention and residual are computed in one softmax (mask_mode
    =1 causal over the concatenated KV).
    """
    device = query.device
    rows, q_heads, head_dim = query.shape
    group_tokens = 4
    page_size = key_cache.shape[1]
    scale = head_dim ** -0.5

    req64 = token_to_req.to(torch.int64) if False else None  # placeholder
    # token_to_req is not passed here; derive request per row from cu/visible is
    # complex, but the caller (qsa.py) guarantees row r belongs to request
    # token_to_req[r]; recover it from row_block_table usage below instead.
    # NOTE: caller passes token_to_req into prepare; simplest correct approach:
    # recompute from sparse_idx page mapping is not possible, so accept that the
    # mirror needs token_to_req — the function signature above keeps the same
    # order as prepare, and we thread it through a closure variable set by the
    # caller.
    return _qsa_gbsa_attention_torch_impl(query, key_cache, value_cache,
        sparse_idx, sparse_count, visible_lens, row_block_table, num_kv_heads,
        output, _TOKEN_TO_REQ[-1] if _TOKEN_TO_REQ else None)


_TOKEN_TO_REQ: list = []
_REQ_START_SLOTS: list = []  # [num_reqs] first global token position per request


def _qsa_gbsa_attention_torch_impl(
    query, key_cache, value_cache, sparse_idx, sparse_count, visible_lens,
    row_block_table, num_kv_heads, output, token_to_req,
):
    device = query.device
    rows, q_heads, head_dim = query.shape
    page_size = key_cache.shape[1]
    group_tokens = 4  # GBSA_COMPRESS_RATIO
    scale = head_dim ** -0.5
    fp32 = torch.float32

    out_acc = torch.zeros(rows, q_heads, head_dim, dtype=fp32, device=device)

    req = token_to_req.to(torch.int64)
    qpos_all = _QPOS[-1].to(torch.int64) if _QPOS else None
    for h in range(num_kv_heads):
        counts = sparse_count[h][:rows].to(torch.int64)
        qh_per_kv = q_heads // num_kv_heads
        for r in range(rows):
            cnt = int(counts[r])
            vis = int(visible_lens[r])
            # full groups selected by the indexer
            gids = sparse_idx[h][r][:cnt].to(torch.int64)
            gids = gids[(gids >= 0)]
            token_ids = gids * group_tokens
            token_ids = token_ids[(token_ids >= 0) & (token_ids < vis)]
            # implicit residual tail: the trailing tokens after the last full
            # group, up to the query position (residual_block_mode=1). These are
            # always visible, even when zero full groups exist (step 0).
            qpos = int(qpos_all[r].item()) if qpos_all is not None else vis
            tail_start = vis
            tail_ids = (torch.arange(tail_start, max(tail_start, qpos), device=device, dtype=torch.int64)
                        if qpos > tail_start else torch.zeros(0, device=device, dtype=torch.int64))
            token_ids = torch.cat([token_ids, tail_ids]) if tail_ids.numel() else token_ids
            if token_ids.numel() == 0:
                continue
            # PR #25587 semantics: the 310P manager allocates 640-token pages;
            # block_table rows are manager pages and must expand to 128-token
            # GBSA pages (manager_page * 5 + offset). Request global token start
            # = manager_page * 640 from block_table row head.
            manager_first = int(row_block_table[r][0].item())
            req_start = manager_first * 640
            global_tokens = req_start + token_ids
            page_ids = global_tokens // page_size
            offs = global_tokens % page_size
            k_sel = key_cache[page_ids, offs, h].float()  # [n, head_dim]
            v_sel = value_cache[page_ids, offs, h].float()
            q_h = query[r, h * qh_per_kv:(h + 1) * qh_per_kv].float()  # [gq, d]
            logits = (q_h @ k_sel.T) * scale  # [gq, n]
            # causal within request: query sees KV at positions < qpos.
            qpos = int(_QPOS[-1][r].item()) if _QPOS else vis
            kv_pos = token_ids
            causal = (kv_pos < qpos).reshape(1, -1)  # [1, n] broadcast over gq
            logits = logits.masked_fill(~causal, float("-inf"))
            p = torch.softmax(logits, dim=-1)
            ctx = p @ v_sel  # [gq, d]
            out_acc[r, h * qh_per_kv:(h + 1) * qh_per_kv] = ctx
            if not getattr(_qsa_gbsa_attention_torch_impl, "_probed2", False):
                _qsa_gbsa_attention_torch_impl._probed2 = True
                with open("/logs/qsa_probe2.txt", "w") as _pf:
                    _pf.write(f"r={r} h={h} cnt={cnt} ntok={token_ids.numel()} "
                              f"vis={vis} qpos={qpos} "
                              f"ksel mean={k_sel.mean().item():.5f} "
                              f"vsel mean={v_sel.mean().item():.5f} "
                              f"logits max={logits.max().item():.4f} "
                              f"p sum={p.sum().item():.4f} ctx mean={ctx.mean().item():.5f}")

    out_f = out_acc.to(output.dtype)
    if not getattr(_qsa_gbsa_attention_torch_impl, "_probed", False):
        _qsa_gbsa_attention_torch_impl._probed = True
        try:
            with open("/logs/qsa_probe.txt", "w") as _pf:
                _pf.write(f"rows={rows} out mean={out_f.float().mean().item():.6f} "
                          f"std={out_f.float().std().item():.6f} nan={torch.isnan(out_f.float()).any().item()} "
                          f"maxabs={out_f.float().abs().max().item():.4f} "
                          f"query mean={query.float().mean().item():.6f} "
                          f"qstd={query.float().std().item():.6f} qnan={torch.isnan(query.float()).any().item()}")
        except Exception:
            pass
    output.copy_(out_f)
    return output


_QPOS: list = []

