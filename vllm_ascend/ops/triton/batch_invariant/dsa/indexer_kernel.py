# SPDX-License-Identifier: Apache-2.0
"""Paged DSA index selection: packed H64 and generic layouts."""

import torch
import triton
import triton.language as tl

from .metadata import prepare_query_metadata


@triton.jit
def triton_index_kernel(
        q_ptr,
        k_ptr,
        o_ptr,
        q_s_ptr,
        owners,
        B,
        H: tl.constexpr,
        M,
        N,
        K: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        PACKED: tl.constexpr = False,
):
    """
    Performs a matrix multiplication operation on FP8 matrices with scaling factors.

    Args:
        q_ptr (tl.tensor): Pointer to the Q.
        k_ptr (tl.tensor): Pointer to the K.
        o_ptr (tl.tensor): Pointer to the index score.
        q_s_ptr (tl.tensor): Pointer to scaling factors for Q (float), or weights.
        B : batch size.
        H (tl.constexpr): Number of Q heads.
        M : Q sequence length.
        N : K sequence length.
        K (tl.constexpr): dim length.
        BLOCK_SIZE_N (tl.constexpr): Block size for the N dimension.

    Returns:
        None
    """
    pid_m = tl.program_id(axis=0)
    batch_id = pid_m // M
    if PACKED:
        batch_id = tl.load(owners + pid_m)
    offs_h = tl.arange(0, H)
    offs_k = tl.arange(0, K)
    offs_n = tl.arange(0, BLOCK_SIZE_N)

    num_blocks = tl.cdiv(N, BLOCK_SIZE_N)

    q_ptrs = q_ptr + pid_m * H * K + offs_h[:, None] * K + offs_k[None, :]
    q_s_ptrs = q_s_ptr + pid_m * H + offs_h
    q = tl.load(q_ptrs)
    q_s = tl.load(q_s_ptrs)

    for i in range(num_blocks):
        k_ptrs = (
                k_ptr
                + batch_id * N * K
                + i * BLOCK_SIZE_N * K
                + offs_n[:, None] * K
                + offs_k[None, :]
        )

        mask = i * BLOCK_SIZE_N + offs_n < N
        k = tl.load(k_ptrs, mask=mask[:, None], other=0.0)

        o = tl.sum(tl.maximum(tl.dot(q, tl.trans(k)), 0.0) * q_s[:, None], axis=0)

        o_ptrs = o_ptr + pid_m * N + i * BLOCK_SIZE_N + offs_n
        tl.store(o_ptrs, o, mask=mask)


def original_indexer_scores(query, weights, key):
    if query.ndim != 4 or weights.shape != query.shape[:3] or key.ndim != 3:
        raise ValueError("expected query[B,M,H,D], weights[B,M,H], key[B,N,D]")
    if not query.is_contiguous() or not key.is_contiguous():
        raise ValueError("query and key must be contiguous")
    batch, length, heads, dim = query.shape
    if key.shape[0] != batch or key.shape[-1] != dim:
        raise ValueError("query/key batch and head dimensions must match")
    # Each valid score is unconditionally stored by triton_index_kernel.
    # Clearing this potentially large FP32 buffer adds a redundant device pass.
    output = torch.empty(batch, length, key.shape[1], device=query.device, dtype=torch.float32)
    triton_index_kernel[(batch * length,)](
        query, key, output, weights, output, batch, heads, length, key.shape[1], dim,
        BLOCK_SIZE_N=256, enable_mixed_cv=True, enable_auto_bind_sub_block=True,
        disable_tightly_coupled_buffer_reuse=True)
    return output


def paged_cache_to_dense(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    zero_invalid_blocks: bool = True,
) -> torch.Tensor:
    """Gather a PA_BSND cache into padded dense [B, capacity, D] layout.

    Adapters may skip clearing padded block-table entries when later sequence
    masks or valid sparse indices make those tail tokens unreachable.
    """
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("cache must use PA_BSND layout [blocks,page,1,dim]")
    if block_table.ndim != 2:
        raise ValueError("block_table must have shape [batch,max_blocks]")
    if cache.shape[0] == 0:
        raise ValueError("cache must contain at least one physical block")

    safe_blocks = block_table.to(torch.int64).clamp(0, cache.shape[0] - 1)
    batch, logical_blocks = block_table.shape
    gathered = cache.index_select(0, safe_blocks.reshape(-1)).reshape(
        batch,
        logical_blocks,
        cache.shape[1],
        cache.shape[2],
        cache.shape[3],
    )
    if zero_invalid_blocks:
        valid_blocks = (block_table >= 0) & (block_table < cache.shape[0])
        gathered = torch.where(
            valid_blocks[:, :, None, None, None],
            gathered,
            torch.zeros((), dtype=cache.dtype, device=cache.device),
        )
    return gathered[:, :, :, 0, :].reshape(
        batch, logical_blocks * cache.shape[1], cache.shape[3]
    )


def _validate_indexer_metadata(
    query: torch.Tensor,
    block_table: torch.Tensor,
    cumulative_query_lens: torch.Tensor,
    sequence_lens: torch.Tensor,
) -> int:
    num_requests = sequence_lens.numel()
    if query.ndim != 3:
        raise ValueError("query must have packed TND shape [T,H,D]")
    if num_requests == 0:
        raise ValueError("at least one request is required")
    if block_table.shape[0] < num_requests:
        raise ValueError("block_table has fewer rows than requests")
    if cumulative_query_lens.shape != sequence_lens.shape:
        raise ValueError("cumulative_query_lens and sequence_lens must have equal shape")
    return num_requests


def triton_lightning_indexer_external_scores(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    cumulative_query_lens: torch.Tensor,
    sequence_lens: torch.Tensor,
) -> torch.Tensor:
    """Run the original Indexer after external unpaging of packed requests."""
    num_requests = _validate_indexer_metadata(
        query, block_table, cumulative_query_lens, sequence_lens
    )
    if weights.shape != query.shape[:2]:
        raise ValueError("weights must have shape [T,H]")

    dense_key = paged_cache_to_dense(
        key_cache,
        block_table[:num_requests],
        zero_invalid_blocks=False,
    )
    positions = torch.arange(dense_key.shape[1], device=query.device)
    tokens, heads, dim = query.shape
    if tokens == num_requests:
        query_len = 1
        scores = original_indexer_scores(
            query.contiguous().reshape(
                num_requests, query_len, query.shape[1], query.shape[2]
            ),
            weights.contiguous().reshape(
                num_requests, query_len, weights.shape[1]
            ),
            dense_key,
        )
        causal_ends = (
            sequence_lens[:, None]
            - query_len
            + torch.arange(query_len, device=query.device)[None, :]
            + 1
        )
        return scores.masked_fill(
            positions[None, None, :] >= causal_ends[:, :, None],
            -float("inf"),
        ).reshape(query.shape[0], dense_key.shape[1])

    # Keep the score arithmetic; only the KV owner and causal length vary on replay.
    owners, lengths, _ = prepare_query_metadata(cumulative_query_lens, sequence_lens, tokens)
    capacity = dense_key.shape[1]
    scores = torch.empty((tokens, capacity), dtype=torch.float32, device=query.device)
    triton_index_kernel[(tokens,)](
        query.contiguous(), dense_key, scores, weights.contiguous(), owners,
        num_requests, heads, 1, capacity, dim, BLOCK_SIZE_N=256, PACKED=True,
        enable_mixed_cv=True, enable_auto_bind_sub_block=True,
        disable_tightly_coupled_buffer_reuse=True)
    return scores.masked_fill(positions[None, :] >= lengths[:, None], -float("inf"))


def triton_lightning_indexer_external_adapter(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    cumulative_query_lens: torch.Tensor,
    sequence_lens: torch.Tensor,
    sparse_count: int = 2048,
) -> torch.Tensor:
    """Drop-in packed-request adapter around the unchanged original Indexer."""
    if sparse_count <= 0:
        raise ValueError("sparse_count must be positive")
    scores = triton_lightning_indexer_external_scores(
        query,
        key_cache,
        weights,
        block_table,
        cumulative_query_lens,
        sequence_lens,
    )
    selected_count = min(sparse_count, scores.shape[-1])
    values, indices = torch.topk(scores, selected_count, dim=-1, sorted=True)
    indices = torch.where(
        torch.isfinite(values), indices, torch.full_like(indices, -1)
    )
    if selected_count < sparse_count:
        indices = torch.cat(
            (
                indices,
                torch.full(
                    (indices.shape[0], sparse_count - selected_count),
                    -1,
                    dtype=indices.dtype,
                    device=indices.device,
                ),
            ),
            dim=-1,
        )
    return indices.to(torch.int32).unsqueeze(1)


@triton.jit
def _packed_scores(Q, K, W, OWNERS, O, N, H: tl.constexpr, D: tl.constexpr,
                   BN: tl.constexpr, SINGLE_QUERY: tl.constexpr):
    token = tl.program_id(0)
    if SINGLE_QUERY:
        owner = token
    else:
        owner = tl.load(OWNERS + token)
    hs = tl.arange(0, H)
    ds = tl.arange(0, D)
    offsets = tl.arange(0, BN)
    q = tl.load(Q + token * H * D + hs[:, None] * D + ds[None, :])
    w = tl.load(W + token * H + hs)
    for block in range(tl.cdiv(N, BN)):
        ns = block * BN + offsets
        keys = tl.load(K + owner * N * D + ns[:, None] * D + ds[None, :],
                       mask=ns[:, None] < N, other=0.)
        scores = tl.sum(tl.maximum(tl.dot(q, tl.trans(keys)), 0.0) * w[:, None], axis=0)
        tl.store(O + token * N + ns, scores, mask=ns < N)


def packed_indexer_scores(query, key_cache, weights, block_table,
                          cumulative_query_lens, sequence_lens):
    requests = _validate_indexer_metadata(query, block_table, cumulative_query_lens, sequence_lens)
    if (query.shape[1:] != (64, 128) or weights.shape != query.shape[:2]
            or query.dtype != torch.bfloat16 or key_cache.dtype != torch.bfloat16
            or weights.dtype != torch.float32):
        raise ValueError('Packed Indexer requires H64/D128 BF16 query/cache and FP32 weights')
    tensors = (query, key_cache, weights, block_table, cumulative_query_lens, sequence_lens)
    if query.device.type != 'npu' or any(x.device != query.device for x in tensors):
        raise ValueError('Packed Indexer inputs must reside on the same NPU')
    tokens = query.shape[0]
    dense = paged_cache_to_dense(key_cache, block_table[:requests], zero_invalid_blocks=False)
    query, weights = query.contiguous(), weights.contiguous()
    capacity = dense.shape[1]
    if tokens == requests:
        owners, lengths = cumulative_query_lens, sequence_lens
    else:
        owners, lengths, _ = prepare_query_metadata(cumulative_query_lens, sequence_lens, tokens)
    scores = torch.empty((tokens, capacity), device=query.device, dtype=torch.float32)
    _packed_scores[(tokens,)](query, dense, weights, owners, scores, capacity,
                              H=64, D=128, BN=256, SINGLE_QUERY=(tokens == requests),
                              enable_mixed_cv=True, enable_auto_bind_sub_block=True,
                              disable_tightly_coupled_buffer_reuse=True)
    return scores.masked_fill(torch.arange(capacity, device=query.device)[None, :]
                              >= lengths[:, None], -float('inf'))


def packed_indexer(query, key_cache, weights, block_table, cumulative_query_lens,
            sequence_lens, sparse_count=2048):
    if sparse_count <= 0:
        raise ValueError('sparse_count must be positive')
    scores = packed_indexer_scores(query, key_cache, weights.float(), block_table,
                                   cumulative_query_lens, sequence_lens)
    selected = min(sparse_count, scores.shape[-1])
    values, indices = torch.topk(scores, selected, dim=-1, sorted=True)
    indices = torch.where(torch.isfinite(values), indices, torch.full_like(indices, -1))
    if selected < sparse_count:
        indices = torch.cat((indices, torch.full((indices.shape[0], sparse_count-selected),
                             -1, dtype=indices.dtype, device=indices.device)), dim=-1)
    return indices.to(torch.int32).unsqueeze(1)
