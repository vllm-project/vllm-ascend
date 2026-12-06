# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Python interface of the FlashMLA sparse operators, mirroring the upstream ``flash_mla`` package.

Adapted from ``flash_mla/flash_mla_interface.py`` of https://github.com/deepseek-ai/FlashMLA.
Only the sparse operators are built for Ascend; the dense ``flash_attn_varlen*`` entry points
are CUDA-only and therefore not provided.
"""

import dataclasses

import torch

from ._load import get_op


@dataclasses.dataclass
class FlashMLASchedMeta:
    """Scheduler metadata of FlashMLA, allocated by the first sparse decode call and reused after."""

    @dataclasses.dataclass
    class Config:
        b: int
        s_q: int
        h_q: int
        page_block_size: int
        h_k: int
        causal: bool
        is_fp8_kvcache: bool
        topk: int | None
        extra_page_block_size: int | None
        extra_topk: int | None
        enable_batch_invariant: bool

    have_initialized: bool = False
    config: Config | None = None
    # (num_sm_parts, DecodingSchedMetaSize // 4), int32
    tile_scheduler_metadata: torch.Tensor | None = None
    # (batch_size + 1), int32
    num_splits: torch.Tensor | None = None


def get_mla_metadata(*args, **kwargs) -> tuple[FlashMLASchedMeta, None]:
    """Return an empty ``FlashMLASchedMeta`` for ``flash_mla_with_kvcache``.

    The scheduling metadata is allocated during the first invocation of ``flash_mla_with_kvcache``.
    The arguments are ignored and only accepted for compatibility with the old interface.
    """
    return FlashMLASchedMeta(), None


def flash_mla_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor | None,
    cache_seqlens: torch.Tensor | None,
    head_dim_v: int,
    tile_scheduler_metadata: FlashMLASchedMeta,
    num_splits: None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    is_fp8_kvcache: bool = True,
    indices: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    extra_k_cache: torch.Tensor | None = None,
    extra_indices_in_kvcache: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
    enable_batch_invariant: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the sparse attention decode forward.

    Args:
        q: (batch_size, seq_len_q, num_heads_q, head_dim), bfloat16. `head_dim` must be 512 and
            `num_heads_q` must be 64 or 128.
        k_cache: (num_blocks, page_block_size, num_heads_k, bytes_per_token). dtype must be
            torch.float8_e4m3fn, torch.int8 or torch.uint8, and `num_heads_k` must be 1 (only MQA
            is supported). The format is detected from `bytes_per_token`: 528 (V4.1 fp8) or 288
            (V4.1 fp4, only valid for an extra cache next to a V4.1 fp8 main cache). Each token
            stores its quantized raw data first, followed immediately by its scales. See the
            FlashMLA repository (`tests/quant.py`) for the layout details.
        block_table: ignored, kept for compatibility with the old interface.
        cache_seqlens: ignored, kept for compatibility with the old interface.
        head_dim_v: Head_dim of v. Must be 512.
        tile_scheduler_metadata: FlashMLASchedMeta, returned by get_mla_metadata. You may reuse the
            same `tile_scheduler_metadata` across different invocations, but only when the tensor
            shapes and the values of topk_length and extra_topk_length remain the same. Note that
            the values are NOT checked at runtime: reusing it with different `topk_length` /
            `extra_topk_length` values silently reuses stale split-KV scheduling metadata.
        num_splits: must be None (kept for compatibility with the old interface; the split counts
            are returned inside `tile_scheduler_metadata`).
        softmax_scale: float. The scaling of QK^T before applying softmax. Default to
            1 / sqrt(head_dim_k).
        causal: bool. Must be False, since only sparse attention is supported.
        is_fp8_kvcache: bool. Must be True, since only sparse attention with a quantized KV cache
            is supported.
        indices: (batch_size, seq_len_q, topk). KV indices when sparse attention is enabled.
            indices_in_kvcache[i][j][k] = (the index of the page block where token t resides) *
            block_size + (the offset of token t among the page block), where t is the k-th token
            of the j-th q-sequence in the i-th batch. The decoding kernel treats an index as
            invalid only when it is exactly -1; it performs no upper-bound check, so any other
            out-of-range positive value produces out-of-bounds addresses. Invalid entries must be
            set to -1.
        attn_sink: Optional[torch.Tensor], (num_heads_q, ), torch.float32. If presented, the final
            output will be scaled by exp(lse) / (exp(lse) + exp(attn_sink)). Has no effect on the
            returned softmax_lse. +inf will cause the result to become 0, while -inf has no effect.
        extra_k_cache and extra_indices_in_kvcache: If provided, will attend to these extra tokens
            in addition to those in k_cache and indices_in_kvcache. Their format requirements are
            the same as k_cache and indices_in_kvcache respectively.
        topk_length/extra_topk_length: (batch_size, ), torch.int32. If provided, only the leftmost
            topk_length indices will be processed. Useful when the actual topk for different queries
            are different so that we can save some computation, compared to masking.
        enable_batch_invariant: bool. If True, the split-KV decoding path is disabled so that results
            do not depend on how the batch is partitioned (`enable_batch_invariant=True` on the
            first invocation must be kept on every reuse of the same `tile_scheduler_metadata`).

    Return:
        out: (batch_size, seq_len_q, num_heads_q, head_dim_v).
        softmax_lse: (batch_size, num_heads_q, seq_len_q), torch.float32.
    """
    sched_meta = tile_scheduler_metadata
    indices_in_kvcache = indices
    assert isinstance(sched_meta, FlashMLASchedMeta), "tile_scheduler_metadata must be of type FlashMLASchedMeta"
    assert num_splits is None, "num_splits must be None"

    assert indices_in_kvcache is not None, "Sparse attention is required: `indices` must be provided"
    assert not causal, "causal must be False when sparse attention is enabled"
    assert is_fp8_kvcache, (
        "is_fp8_kvcache must be True, since only sparse attention with a quantized KV cache is supported"
    )

    topk = indices_in_kvcache.shape[-1]
    extra_k_page_block_size = extra_k_cache.shape[1] if extra_k_cache is not None else None
    extra_topk = extra_indices_in_kvcache.shape[-1] if extra_indices_in_kvcache is not None else None
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)

    if not sched_meta.have_initialized:
        # Initialize the tile scheduler metadata during the first invocation.
        sched_meta.have_initialized = True
        sched_meta.config = FlashMLASchedMeta.Config(
            b=q.shape[0],
            s_q=q.shape[1],
            h_q=q.shape[2],
            page_block_size=k_cache.shape[1],
            h_k=k_cache.shape[2],
            causal=causal,
            is_fp8_kvcache=is_fp8_kvcache,
            topk=topk,
            extra_page_block_size=extra_k_page_block_size,
            extra_topk=extra_topk,
            enable_batch_invariant=enable_batch_invariant,
        )
    else:
        # Check whether the input arguments are consistent with sched_meta
        helper_msg = (
            " Your input arguments are inconsistent with sched_meta. Please make sure the input "
            "arguments are consistent across different invocations of flash_mla_with_kvcache on "
            "the same sched_meta."
        )
        assert sched_meta.config is not None
        assert sched_meta.config.b == q.shape[0], "sched_meta.config.b must be equal to batch_size." + helper_msg
        assert sched_meta.config.s_q == q.shape[1], "sched_meta.config.s_q must be equal to seq_len_q." + helper_msg
        assert sched_meta.config.h_q == q.shape[2], "sched_meta.config.h_q must be equal to num_heads_q." + helper_msg
        assert sched_meta.config.page_block_size == k_cache.shape[1], (
            "sched_meta.config.page_block_size must be equal to page_block_size." + helper_msg
        )
        assert sched_meta.config.h_k == k_cache.shape[2], (
            "sched_meta.config.h_k must be equal to num_heads_k." + helper_msg
        )
        assert sched_meta.config.causal == causal, "sched_meta.config.causal must be equal to causal." + helper_msg
        assert sched_meta.config.is_fp8_kvcache == is_fp8_kvcache, (
            "sched_meta.config.is_fp8_kvcache must be equal to is_fp8_kvcache." + helper_msg
        )
        assert sched_meta.config.enable_batch_invariant == enable_batch_invariant, (
            "sched_meta.config.enable_batch_invariant must be equal to enable_batch_invariant." + helper_msg
        )
        assert sched_meta.config.topk == topk, (
            "sched_meta.config.topk must be equal to the last dim of indices_in_kvcache." + helper_msg
        )
        assert sched_meta.config.extra_page_block_size == extra_k_page_block_size, (
            "sched_meta.config.extra_page_block_size must be equal to the page_block_size of extra_k_cache."
            + helper_msg
        )
        assert sched_meta.config.extra_topk == extra_topk, (
            "sched_meta.config.extra_topk must be equal to the last dim of extra_indices_in_kvcache." + helper_msg
        )

    out, lse, new_tile_scheduler_metadata, new_num_splits = get_op("sparse_decode_fwd")(
        q=q,
        kv=k_cache,
        indices=indices_in_kvcache,
        topk_length=topk_length,
        attn_sink=attn_sink,
        tile_scheduler_metadata=sched_meta.tile_scheduler_metadata,
        num_splits=sched_meta.num_splits,
        extra_kv=extra_k_cache,
        extra_indices=extra_indices_in_kvcache,
        extra_topk_length=extra_topk_length,
        d_v=head_dim_v,
        sm_scale=softmax_scale,
        enable_batch_invariant=enable_batch_invariant,
    )
    sched_meta.tile_scheduler_metadata = new_tile_scheduler_metadata
    sched_meta.num_splits = new_num_splits
    return (out, lse)


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the sparse attention prefill kernel.

    Args:
        q: [s_q, h_q, d_qk], bfloat16. `d_qk` must be 512 and `h_q` must be 64 or 128.
        kv: [s_kv, h_kv, d_qk], bfloat16
        indices: [s_q, h_kv, topk], int32. Invalid indices should be set to -1 or numbers >= s_kv
        sm_scale: float
        d_v: The dimension of value vectors. Can only be 512
        attn_sink: optional, [h_q], float32.
            If attn_sink is provided, when computing output, output will be additionally multiplied
            by exp(lse) / (exp(lse) + exp(attn_sink)). +-inf in attn_sink will be handled normally
            (i.e., -inf has no effect, +inf will make corresponding output all zeros). This argument
            has no effect on lse and max_logits.
        topk_length: optional, [s_q], int32. If provided, the i-th q token will only attend to k
            tokens specified by indices[i, :, :topk_length[i]], ignoring later k/v tokens (even if
            provided in indices). In extremely rare cases (topk_length provided, there is a valid
            topk index between topk_length[i] ~ s_kv, and that topk index points to a k token
            containing NaN), operator output will contain NaN, so please avoid this situation.

    Returns:
        (output, max_logits, lse). See the FlashMLA repository (`tests/ref.py`) for the precise
        definitions of max_logits and lse.
        - output: [s_q, h_q, d_v], bfloat16
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float, log-sum-exp of attention scores
    """
    results = get_op("sparse_prefill_fwd")(
        q=q, kv=kv, indices=indices, sm_scale=sm_scale, d_v=d_v, attn_sink=attn_sink, topk_length=topk_length
    )
    return tuple(results)
