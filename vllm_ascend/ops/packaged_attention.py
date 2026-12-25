# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the upstream CANN software repository for the full text of the License.


"""Torch dispatcher contracts for the packaged A5 DSV4.1 operators.

Load the operator package lazily so tracing can use fake implementations
without importing the DSL compiler.
"""

from functools import cache
from importlib import import_module

import torch


@cache
def _get_dsl_ops(name: str):
    """Load matching compute and metadata APIs from the operator package."""
    suffix = "_dsl" if name == "quant_sparse_lightning_indexer" else ""
    compute = import_module(f"ops.{name}{suffix}")
    metadata = import_module(f"ops.{name}_metadata{suffix}")
    return getattr(compute, name), getattr(metadata, f"{name}_metadata")


@cache
def _get_repo_mqsmla_ops():
    """Load MixedQuantSparseFlashMla from the ops-transformer package."""
    import_module("cann_ops_transformer")
    namespace = torch.ops.cann_ops_transformer
    return namespace.mixed_quant_sparse_flash_mla, namespace.mixed_quant_sparse_flash_mla_metadata


_STOCK_MQSMLA_LOCAL_Q_HEADS = 64


def _try_get_repo_mqsmla_ops():
    try:
        return _get_repo_mqsmla_ops()
    except (ImportError, AttributeError, RuntimeError):
        return None


def _resolve_mqsmla_backend(quant_mode: int, num_heads_q: int):
    """Select a matching backend and quant_mode for both mqsmla metadata and compute.

    For ``quant_mode == 4`` (A5 packed mixed FP8/FP4 cache):
      * Prefer ``cann_ops_transformer`` (mode-1 metadata scheduler, mode-4 compute)
        whenever available.
      * When ``cann_ops_transformer`` is unavailable and ``num_heads_q == 64``
        (stock TP=1), fall back to the pinned ``cannbot-arena-net-ops`` DSL ops
        with ``quant_mode=1`` for both metadata and compute.
      * When ``cann_ops_transformer`` is unavailable and ``num_heads_q != 64``
        (sharded heads, TP > 1), raise a clear dependency error.

    For all other ``quant_mode`` values, route both metadata and compute to the
    DSL ops with the caller's ``quant_mode`` unchanged.
    """
    if quant_mode == 4:
        repo_ops = _try_get_repo_mqsmla_ops()
        if repo_ops is not None:
            return "repo", repo_ops, quant_mode
        if num_heads_q != _STOCK_MQSMLA_LOCAL_Q_HEADS:
            raise RuntimeError(
                f"MixedQuantSparseFlashMla with sharded Q heads (num_heads_q={num_heads_q}, TP > 1) "
                "requires cann_ops_transformer.mixed_quant_sparse_flash_mla (quant_mode=4), "
                "which is unavailable in this environment. The fallback cannbot-arena-net-ops "
                f"DSL operator only supports num_heads_q={_STOCK_MQSMLA_LOCAL_Q_HEADS} with quant_mode=1."
            )
        return "dsl", _get_dsl_ops("mixed_quant_sparse_flash_mla"), 1
    return "dsl", _get_dsl_ops("mixed_quant_sparse_flash_mla"), quant_mode


@cache
def _get_cann_qli_ops():
    cann_ops = import_module("cann_ops_transformer.ops")
    return cann_ops.quant_lightning_indexer, cann_ops.quant_lightning_indexer_metadata


torch.library.define(
    "vllm_ascend::quant_lightning_indexer_metadata",
    "(Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, Tensor? seqused_k=None, "
    "Tensor? cmp_residual_k=None, *, int? batch_size=None, int max_seqlen_q=-1, int max_seqlen_k=-1, int "
    "num_heads_q, int num_heads_k, int head_dim, int topk, int mask_mode=0, int cmp_ratio=1, str "
    'layout_q="TND", str layout_k="TND", int candidate_topk_blocks=-1, int candidate_block_size=-1) -> Tensor',
)


torch.library.define(
    "vllm_ascend::quant_lightning_indexer",
    "(Tensor q, Tensor k, Tensor w, Tensor descale_q, Tensor descale_k, int topk, int quant_mode, *, Tensor? "
    "cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, Tensor? seqused_k=None, Tensor? "
    "cmp_residual_k=None, Tensor? block_table=None, Tensor? output_idx_offset=None, Tensor? metadata=None, int"
    ' max_seqlen_q=-1, int mask_mode=0, int cmp_ratio=1, str layout_q="TND", str layout_k="TND", bool '
    "return_value=False, int candidate_topk_blocks=-1, int candidate_block_size=-1) -> (Tensor, Tensor, "
    "Tensor, Tensor)",
)


@torch.library.register_fake("vllm_ascend::quant_lightning_indexer_metadata")
def _quant_lightning_indexer_metadata_fake(
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    *,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_k=-1,
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    candidate_topk_blocks=-1,
    candidate_block_size=-1,
):
    if layout_q != "TND" or layout_k not in ("PA_BBND", "TND"):
        raise ValueError("layout_q must be TND and layout_k must be PA_BBND or TND")
    device = next(
        (t.device for t in (cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k) if t is not None), None
    )
    if device is None:
        device = torch.device("npu", torch.npu.current_device())
    return torch.empty((1024,), dtype=torch.int32, device=device)


@torch.library.register_fake("vllm_ascend::quant_lightning_indexer")
def _quant_lightning_indexer_fake(
    q,
    k,
    w,
    descale_q,
    descale_k,
    topk,
    quant_mode,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    max_seqlen_q=-1,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    return_value=False,
    candidate_topk_blocks=-1,
    candidate_block_size=-1,
):
    if layout_q != "TND" or layout_k not in ("PA_BBND", "TND"):
        raise ValueError("layout_q must be TND and layout_k must be PA_BBND or TND")
    heads = k.shape[1] if layout_k == "TND" else k.shape[2]
    output_shape = (q.shape[0], heads, topk)
    sparse_indices = torch.empty(output_shape, dtype=torch.int32, device=q.device)
    sparse_values_shape = output_shape if return_value else (0,)
    sparse_values = torch.empty(sparse_values_shape, dtype=torch.bfloat16, device=q.device)
    candidate_indices_shape: tuple[int, ...]
    candidate_length_shape: tuple[int, ...]
    if candidate_topk_blocks > 0:
        candidate_indices_shape = (q.shape[0], heads, candidate_topk_blocks)
        candidate_length_shape = (q.shape[0], heads)
    else:
        candidate_indices_shape = (0,)
        candidate_length_shape = (0,)
    candidate_block_indices = torch.empty(candidate_indices_shape, dtype=torch.int32, device=q.device)
    candidate_block_length = torch.empty(candidate_length_shape, dtype=torch.int32, device=q.device)
    return (sparse_indices, sparse_values, candidate_block_indices, candidate_block_length)


@torch.library.impl("vllm_ascend::quant_lightning_indexer", "PrivateUse1")
def _quant_lightning_indexer_impl(
    q,
    k,
    w,
    descale_q,
    descale_k,
    topk,
    quant_mode,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    max_seqlen_q=-1,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    return_value=False,
    candidate_topk_blocks=-1,
    candidate_block_size=-1,
):
    """Run QLI through the Torch NPU dispatcher."""
    compute, _ = _get_cann_qli_ops()

    # The CANN QLI API expects E8M0 scales as typed tensors.
    return compute(
        q,
        k,
        w,
        descale_q.view(torch.float8_e8m0fnu),
        descale_k.view(torch.float8_e8m0fnu),
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k,
        block_table=block_table,
        output_idx_offset=output_idx_offset,
        metadata=metadata,
        topk=topk,
        quant_mode=quant_mode,
        max_seqlen_q=max_seqlen_q,
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_q=layout_q,
        layout_k=layout_k,
        return_value=return_value,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
    )


@torch.library.impl("vllm_ascend::quant_lightning_indexer_metadata", "CompositeExplicitAutograd")
def _quant_lightning_indexer_metadata_impl(
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    *,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_k=-1,
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    candidate_topk_blocks=-1,
    candidate_block_size=-1,
):
    _, build_metadata = _get_cann_qli_ops()

    return build_metadata(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k,
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_heads_q=num_heads_q,
        num_heads_k=num_heads_k,
        head_dim=head_dim,
        topk=topk,
        quant_mode=5,  # CANN MXFP4 mode
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_q=layout_q,
        layout_k=layout_k,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
    )


torch.library.define(
    "vllm_ascend::quant_sparse_lightning_indexer_metadata",
    "(Tensor candidate_block_length, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? "
    "seqused_q=None, Tensor? seqused_k=None, Tensor? cmp_residual_k=None, *, int? batch_size=None, int "
    "max_seqlen_q=-1, int max_seqlen_k=-1, int num_heads_q, int num_heads_k, int head_dim, int topk, int "
    'quant_mode, int candidate_block_size, int mask_mode=0, int cmp_ratio=1, str layout_q="TND", str '
    'layout_k="TND") -> Tensor',
)


torch.library.define(
    "vllm_ascend::quant_sparse_lightning_indexer",
    "(Tensor q, Tensor k, Tensor w, Tensor descale_q, Tensor candidate_block_indices, Tensor "
    "candidate_block_length, int topk, int quant_mode, int candidate_block_size, *, Tensor? descale_k=None, "
    "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, Tensor? seqused_k=None, "
    "Tensor? cmp_residual_k=None, Tensor? block_table=None, Tensor? output_idx_offset=None, Tensor? "
    'metadata=None, int max_seqlen_q=-1, int mask_mode=0, int cmp_ratio=1, str layout_q="TND", str '
    'layout_k="TND", bool return_value=False) -> (Tensor, Tensor)',
)


@torch.library.register_fake("vllm_ascend::quant_sparse_lightning_indexer_metadata")
def _quant_sparse_lightning_indexer_metadata_fake(
    candidate_block_length,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    *,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_k=-1,
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    quant_mode,
    candidate_block_size,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
):
    if layout_q != "TND" or layout_k not in ("PA_BBND", "TND"):
        raise ValueError("layout_q must be TND and layout_k must be PA_BBND or TND")
    device = candidate_block_length.device
    return torch.empty((1024,), dtype=torch.int32, device=device)


@torch.library.register_fake("vllm_ascend::quant_sparse_lightning_indexer")
def _quant_sparse_lightning_indexer_fake(
    q,
    k,
    w,
    descale_q,
    candidate_block_indices,
    candidate_block_length,
    topk,
    quant_mode,
    candidate_block_size,
    *,
    descale_k=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    max_seqlen_q=-1,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    return_value=False,
):
    if layout_q != "TND" or layout_k not in ("PA_BBND", "TND"):
        raise ValueError("layout_q must be TND and layout_k must be PA_BBND or TND")
    output_shape = (q.shape[0], candidate_block_indices.shape[1], topk)
    sparse_indices = torch.empty(output_shape, dtype=torch.int32, device=q.device)
    sparse_values_shape = output_shape if return_value else (0,)
    sparse_values = torch.empty(sparse_values_shape, dtype=torch.bfloat16, device=q.device)
    return (sparse_indices, sparse_values)


@torch.library.impl("vllm_ascend::quant_sparse_lightning_indexer", "PrivateUse1")
def _quant_sparse_lightning_indexer_impl(
    q,
    k,
    w,
    descale_q,
    candidate_block_indices,
    candidate_block_length,
    topk,
    quant_mode,
    candidate_block_size,
    *,
    descale_k=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    metadata=None,
    max_seqlen_q=-1,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
    return_value=False,
):
    """Run the CANNBotDSL QSLI kernel through the Torch NPU dispatcher."""
    dsl_quant_sparse_lightning_indexer, _ = _get_dsl_ops("quant_sparse_lightning_indexer")

    return dsl_quant_sparse_lightning_indexer(
        q,
        k,
        w,
        descale_q,
        candidate_block_indices,
        candidate_block_length,
        descale_k=descale_k,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k,
        block_table=block_table,
        output_idx_offset=output_idx_offset,
        metadata=metadata,
        topk=topk,
        quant_mode=quant_mode,
        candidate_block_size=candidate_block_size,
        max_seqlen_q=max_seqlen_q,
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_q=layout_q,
        layout_k=layout_k,
        return_value=return_value,
    )


@torch.library.impl("vllm_ascend::quant_sparse_lightning_indexer_metadata", "CompositeExplicitAutograd")
def _quant_sparse_lightning_indexer_metadata_impl(
    candidate_block_length,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    *,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_k=-1,
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    quant_mode,
    candidate_block_size,
    mask_mode=0,
    cmp_ratio=1,
    layout_q="TND",
    layout_k="TND",
):
    _, dsl_metadata = _get_dsl_ops("quant_sparse_lightning_indexer")

    return dsl_metadata(
        candidate_block_length,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        cmp_residual_k,
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_heads_q=num_heads_q,
        num_heads_k=num_heads_k,
        head_dim=head_dim,
        topk=topk,
        quant_mode=quant_mode,
        candidate_block_size=candidate_block_size,
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_q=layout_q,
        layout_k=layout_k,
    )


torch.library.define(
    "vllm_ascend::mixed_quant_sparse_flash_mla_metadata",
    "(Tensor ori_topk_length, Tensor cmp_topk_length, *, Tensor? cu_seqlens_q=None, Tensor? seqused_q=None, "
    "Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, int? batch_size=None, int? max_seqlen_q=None, "
    "int? max_seqlen_ori_kv=None, int? max_seqlen_cmp_kv=None, int num_heads_q, int num_heads_kv, int "
    'head_dim, int quant_mode, str layout_q="TND", str layout_kv="PA_BBND", bool has_ori_kv=True, bool '
    "has_cmp_kv=True, int ori_topk=0, int cmp_topk=0, int rope_head_dim=64, int cmp_ratio=1, "
    "int ori_mask_mode=0, int cmp_mask_mode=0, int ori_win_left=-1, int ori_win_right=-1) -> Tensor",
)


torch.library.define(
    "vllm_ascend::mixed_quant_sparse_flash_mla",
    "(Tensor q, *, Tensor? ori_kv=None, Tensor? cmp_kv=None, Tensor? ori_sparse_indices=None, Tensor? "
    "cmp_sparse_indices=None, Tensor? ori_block_table=None, Tensor? cmp_block_table=None, Tensor? "
    "cu_seqlens_q=None, Tensor? seqused_q=None, Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
    "Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, Tensor? sinks=None, Tensor? metadata=None, "
    'int quant_mode, float? softmax_scale=None, str layout_q="TND", str layout_kv="PA_BBND", bool '
    "return_softmax_lse=False) -> (Tensor, Tensor)",
)


@torch.library.register_fake("vllm_ascend::mixed_quant_sparse_flash_mla_metadata")
def _mixed_quant_sparse_flash_mla_metadata_fake(
    ori_topk_length: torch.Tensor,
    cmp_topk_length: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_ori_kv: torch.Tensor | None = None,
    seqused_cmp_kv: torch.Tensor | None = None,
    batch_size: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_ori_kv: int | None = None,
    max_seqlen_cmp_kv: int | None = None,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    quant_mode: int,
    layout_q: str = "TND",
    layout_kv: str = "PA_BBND",
    has_ori_kv: bool = True,
    has_cmp_kv: bool = True,
    ori_topk: int = 0,
    cmp_topk: int = 0,
    rope_head_dim: int = 64,
    cmp_ratio: int = 1,
    ori_mask_mode: int = 0,
    cmp_mask_mode: int = 0,
    ori_win_left: int = -1,
    ori_win_right: int = -1,
):
    return torch.empty((1024,), dtype=torch.int32, device=ori_topk_length.device)


@torch.library.register_fake("vllm_ascend::mixed_quant_sparse_flash_mla")
def _mixed_quant_sparse_flash_mla_fake(
    q,
    *,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    quant_mode,
    softmax_scale=None,
    layout_q="TND",
    layout_kv="PA_BBND",
    return_softmax_lse=False,
):
    attn_out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    lse_shape: tuple[int, ...]
    if return_softmax_lse:
        n2 = ori_kv.shape[2]
        if layout_q == "TND":
            lse_shape = (n2, q.shape[0], q.shape[1] // n2)
        else:
            lse_shape = (q.shape[0], n2, q.shape[1], q.shape[2] // n2)
    else:
        lse_shape = (0,)
    softmax_lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
    return (attn_out, softmax_lse)


@torch.library.impl("vllm_ascend::mixed_quant_sparse_flash_mla_metadata", "CompositeExplicitAutograd")
def _mixed_quant_sparse_flash_mla_metadata_impl(
    ori_topk_length: torch.Tensor,
    cmp_topk_length: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_ori_kv: torch.Tensor | None = None,
    seqused_cmp_kv: torch.Tensor | None = None,
    batch_size: int | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_ori_kv: int | None = None,
    max_seqlen_cmp_kv: int | None = None,
    num_heads_q: int,
    num_heads_kv: int,
    head_dim: int,
    quant_mode: int,
    layout_q: str = "TND",
    layout_kv: str = "PA_BBND",
    has_ori_kv: bool = True,
    has_cmp_kv: bool = True,
    ori_topk: int = 0,
    cmp_topk: int = 0,
    rope_head_dim: int = 64,
    cmp_ratio: int = 1,
    ori_mask_mode: int = 0,
    cmp_mask_mode: int = 0,
    ori_win_left: int = -1,
    ori_win_right: int = -1,
):
    """Generate the core task table through the selected mqsmla backend."""
    backend, (_, metadata_op), resolved_quant_mode = _resolve_mqsmla_backend(quant_mode, num_heads_q)
    if backend == "repo":
        has_cmp = bool(has_cmp_kv)
        resolved_batch = batch_size
        if resolved_batch is None and cu_seqlens_q is not None:
            resolved_batch = cu_seqlens_q.shape[0] - 1
        # Mode 4 (packed FP8/FP4) shares the mode 1 metadata scheduler. CANN
        # 9.3.0.P253's ACLNN metadata entry accepts quant_mode in [1, 3].
        metadata_quant_mode = 1 if resolved_quant_mode == 4 else resolved_quant_mode
        return metadata_op(
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            quant_mode=metadata_quant_mode,
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=seqused_q,
            seqused_ori_kv=seqused_ori_kv,
            seqused_cmp_kv=seqused_cmp_kv,
            ori_topk_length=ori_topk_length if has_ori_kv else None,
            cmp_topk_length=cmp_topk_length if has_cmp else None,
            batch_size=resolved_batch if resolved_batch is not None else 0,
            max_seqlen_q=max_seqlen_q if max_seqlen_q is not None else 0,
            max_seqlen_ori_kv=max_seqlen_ori_kv if max_seqlen_ori_kv is not None else 0,
            max_seqlen_cmp_kv=max_seqlen_cmp_kv if max_seqlen_cmp_kv is not None else 0,
            ori_topk=ori_topk if has_ori_kv else 0,
            cmp_topk=cmp_topk if has_cmp else 0,
            rope_head_dim=rope_head_dim,
            cmp_ratio=cmp_ratio,
            ori_mask_mode=ori_mask_mode,
            cmp_mask_mode=cmp_mask_mode,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
            layout_q=layout_q,
            layout_kv=layout_kv,
            has_ori_kv=bool(has_ori_kv),
            has_cmp_kv=has_cmp,
        )

    return metadata_op(
        ori_topk_length,
        cmp_topk_length,
        cu_seqlens_q=cu_seqlens_q,
        seqused_q=seqused_q,
        seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv,
        batch_size=batch_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_ori_kv=max_seqlen_ori_kv,
        max_seqlen_cmp_kv=max_seqlen_cmp_kv,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
        quant_mode=resolved_quant_mode,
        layout_q=layout_q,
        layout_kv=layout_kv,
        has_ori_kv=has_ori_kv,
        has_cmp_kv=has_cmp_kv,
    )


def _mixed_quant_sparse_flash_mla_impl(
    q,
    *,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    quant_mode,
    softmax_scale=None,
    layout_q="TND",
    layout_kv="PA_BBND",
    return_softmax_lse=False,
):
    """Run the selected mqsmla backend matching metadata backend selection."""
    num_heads_q = q.shape[1] if layout_q == "TND" else q.shape[2]
    backend, (attention_op, _), resolved_quant_mode = _resolve_mqsmla_backend(quant_mode, num_heads_q)
    if backend == "repo":
        return attention_op(
            q,
            resolved_quant_mode,
            ori_kv=ori_kv,
            cmp_kv=cmp_kv,
            ori_sparse_indices=ori_sparse_indices,
            cmp_sparse_indices=cmp_sparse_indices,
            ori_block_table=ori_block_table,
            cmp_block_table=cmp_block_table,
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=seqused_q,
            seqused_ori_kv=seqused_ori_kv,
            seqused_cmp_kv=seqused_cmp_kv,
            ori_topk_length=ori_topk_length,
            cmp_topk_length=cmp_topk_length,
            sinks=sinks,
            metadata=metadata,
            rope_head_dim=64,
            softmax_scale=softmax_scale,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q=layout_q,
            layout_kv=layout_kv,
            topk_value_mode=1,
            return_softmax_lse=return_softmax_lse,
            key_dtype=None,
            value_dtype=None,
        )

    attn_out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    lse_shape: tuple[int, ...]
    if return_softmax_lse:
        n2 = ori_kv.shape[2]
        if layout_q == "TND":
            lse_shape = (n2, q.shape[0], q.shape[1] // n2)
        else:
            lse_shape = (q.shape[0], n2, q.shape[1], q.shape[2] // n2)
    else:
        lse_shape = (0,)
    softmax_lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
    attention_op(
        q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        ori_sparse_indices=ori_sparse_indices,
        cmp_sparse_indices=cmp_sparse_indices,
        ori_block_table=ori_block_table,
        cmp_block_table=cmp_block_table,
        cu_seqlens_q=cu_seqlens_q,
        seqused_q=seqused_q,
        seqused_ori_kv=seqused_ori_kv,
        seqused_cmp_kv=seqused_cmp_kv,
        ori_topk_length=ori_topk_length,
        cmp_topk_length=cmp_topk_length,
        sinks=sinks,
        metadata=metadata,
        quant_mode=resolved_quant_mode,
        softmax_scale=softmax_scale,
        layout_q=layout_q,
        layout_kv=layout_kv,
        return_softmax_lse=return_softmax_lse,
        out=attn_out,
        lse=softmax_lse,
    )
    # Temporary workaround for eager execution. CannBotDSL records these
    # temporaries on the submission stream. Retire those uses after a device
    # event so the allocator can reuse the buffers without synchronizing the
    # host. Graph capture retains the buffer lifetimes.
    # TODO(lihefei): Remove this workaround once CannBotDSL manages eager
    # buffer lifetimes without caller-side cleanup.
    if not torch.npu.is_current_stream_capturing():
        from torch_npu.npu.utils import _erase_stream

        stream = torch.npu.current_stream(q.device)
        submitted = stream.record_event()
        stream.wait_event(submitted)
        _erase_stream(q, stream)
        _erase_stream(attn_out, stream)
    return (attn_out, softmax_lse)


torch.library.impl("vllm_ascend::mixed_quant_sparse_flash_mla", "PrivateUse1", _mixed_quant_sparse_flash_mla_impl)


quant_lightning_indexer_metadata = torch.ops.vllm_ascend.quant_lightning_indexer_metadata.default


quant_lightning_indexer = torch.ops.vllm_ascend.quant_lightning_indexer.default


quant_sparse_lightning_indexer_metadata = torch.ops.vllm_ascend.quant_sparse_lightning_indexer_metadata.default


quant_sparse_lightning_indexer = torch.ops.vllm_ascend.quant_sparse_lightning_indexer.default


mixed_quant_sparse_flash_mla_metadata = torch.ops.vllm_ascend.mixed_quant_sparse_flash_mla_metadata.default


mixed_quant_sparse_flash_mla = torch.ops.vllm_ascend.mixed_quant_sparse_flash_mla.default


__all__ = [
    "quant_lightning_indexer_metadata",
    "quant_lightning_indexer",
    "quant_sparse_lightning_indexer_metadata",
    "quant_sparse_lightning_indexer",
    "mixed_quant_sparse_flash_mla_metadata",
    "mixed_quant_sparse_flash_mla",
]
