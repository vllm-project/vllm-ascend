"""Kimi K3.1 Lightning Indexer adapter for the ``cann_ops_transformer`` operators.

The repository's ``_C_ascend.npu_lightning_indexer_v2`` and the CANN-shipped
``cann_ops_transformer.lightning_indexer`` family compute the same sparse
Top-K, but differ in interface details:

* ``cann_ops_transformer`` registers its torch ops lazily, so the package must
  be imported before ``torch.ops.cann_ops_transformer`` is touched.
* Its TND query layout takes ``cu_seqlens_q`` *with* a leading zero, whereas the
  repository metadata carries cumulative lengths without it.
* Its ``weights`` argument is pre-scaled by ``head_dim ** -0.5``; the reference
  implementation applies that scale before the call.
* Keys use the ``PA_BBND`` paged layout. Only axis 0 may carry padding, which
  the production indexer cache satisfies (one fused K/scale page per block).

Only the operator call lives here; the caller owns routing and metadata reuse.
"""

from __future__ import annotations

from functools import cache

import torch

_LIGHTNING_INDEXER_HEAD_DIM_SCALE_EXPONENT = -0.5


@cache
def _cann_ops():
    """Import the package once so its torch namespace is registered."""
    import cann_ops_transformer.ops  # noqa: F401

    return torch.ops.cann_ops_transformer


def build_dsl_li_metadata(
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    num_heads: int,
    head_dim: int,
    topk: int,
    *,
    quantized: bool,
    mask_mode: int = 3,
) -> torch.Tensor:
    """Build the operator's per-batch tiling metadata.

    ``cu_seqlens_q`` must already include the leading zero. ``batch_size`` is
    derived on the host from the request count, which is static per batch.
    """
    ops = _cann_ops()
    metadata_op = ops.quant_lightning_indexer_metadata if quantized else ops.lightning_indexer_metadata
    quant_args = {"quant_mode": 3} if quantized else {}
    return metadata_op(
        num_heads_q=num_heads,
        num_heads_k=1,
        head_dim=head_dim,
        topk=topk,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
        batch_size=int(seqused_k.numel()),
        max_seqlen_q=-1,
        max_seqlen_k=-1,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=mask_mode,
        cmp_ratio=1,
        **quant_args,
    )


def dsl_lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_scale: torch.Tensor | None,
    key_scale: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    metadata: torch.Tensor,
    topk: int,
    *,
    mask_mode: int = 3,
    return_scores: bool = False,
):
    """Run the sparse Top-K and return ``[T, 1, topk]`` int32 local indices.

    When ``query_scale`` is given the MXFP8 operator is used: data is E4M3 and
    scales are E8M0 with one scale per 32 elements, reinterpreted in place as
    ``[head_dim // 64, 2]`` exactly like the reference implementation. The
    caller must produce those bytes; no numeric cast happens here.
    """
    ops = _cann_ops()
    num_tokens = int(query.shape[0])
    common = {
        "topk": topk,
        "cu_seqlens_q": cu_seqlens_q,
        "seqused_k": seqused_k,
        "block_table": block_table,
        "metadata": metadata,
        "layout_q": "TND",
        "layout_k": "PA_BBND",
        "mask_mode": mask_mode,
        "cmp_ratio": 1,
        "return_value": int(return_scores),
    }
    # The operator prototype takes FP32 weights (the repository kernel applies the
    # same conversion) pre-scaled by head_dim ** -0.5.
    weights = (weights.float() * query.shape[-1] ** _LIGHTNING_INDEXER_HEAD_DIM_SCALE_EXPONENT).contiguous()
    if query_scale is None:
        indices, scores = ops.lightning_indexer(q=query.contiguous(), k=key, w=weights, **common)
    else:
        if key_scale is None:
            raise ValueError("The MXFP8 lightning indexer requires a key scale cache.")
        indices, scores = ops.quant_lightning_indexer(
            query=query.contiguous(),
            key=key.view(torch.float8_e4m3fn),
            weights=weights,
            query_dequant_scale=query_scale.view(torch.float8_e8m0fnu),
            # PA_BBND + quant_mode=3 requires a 5D scale: [blocks, block, 1, head_dim//64, 2].
            key_dequant_scale=(
                key_scale if key_scale.dim() == 5 else key_scale.view(*key_scale.shape[:-1], query.shape[-1] // 64, 2)
            ).view(torch.float8_e8m0fnu),
            quant_mode=3,
            **common,
        )
    indices = indices.reshape(num_tokens, 1, topk).to(torch.int32)
    if return_scores:
        return indices, scores.reshape(num_tokens, 1, topk)
    return indices
