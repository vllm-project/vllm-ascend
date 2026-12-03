# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 DSA sparse attention adapters.

Two entry points mirror the CANN pair the model calls:

* :func:`kimi_k31_qsfa_dsl` -- quantized KV (``kv_quant_sparse_flash_attention``)
* :func:`kimi_k31_sfa_dsl`  -- non-quantized KV (``sparse_flash_attention``)

Both prefer the CANN DSL distribution, which resolves a prebuilt kernel by
exact configuration match. Its published tables only cover a fixed set of query
head counts (``qsfa``: 8/64/96/128, ``sfa``: 64/96/128), so a tensor parallel
shard with an unpublished head count falls back to the equivalently named
operator from ``cann_ops_transformer`` / ``torch_npu``, which have no table.
The Python functions are exposed as torch custom ops so they stay capturable by
the compiled graph; the LSE pair stays enabled because Kimi trims trailing
invalid candidates with it.
"""

import torch

from vllm.logger import logger

_KIMI_DSA_HEAD_DIM_V = 512
_DSL_QSFA_HEADS = frozenset({8, 64, 96, 128})
_DSL_SFA_HEADS = frozenset({64, 96, 128})


def _resolve_cann_op(name: str) -> torch._ops.OpOverload:
    """Resolve a ``cann_ops_transformer`` operator; the package registers lazily."""
    import cann_ops_transformer.ops  # noqa: F401  # registers torch.ops.cann_ops_transformer

    packet = getattr(torch.ops.cann_ops_transformer, name, None)
    if packet is None:
        raise RuntimeError(
            f"cann_ops_transformer exposes no {name} operator; "
            "install a package that provides the corresponding torch API."
        )
    return packet.default


def _dsl_kv_quant_sparse_flash_attention():
    from ops.kv_quant_sparse_flash_attention import kv_quant_sparse_flash_attention

    return kv_quant_sparse_flash_attention


def _dsl_sparse_flash_attention():
    from ops.sparse_flash_attention import sparse_flash_attention

    return sparse_flash_attention


@torch.library.custom_op("vllm_ascend::kimi_k31_qsfa_dsl", mutates_args=())
def kimi_k31_qsfa_dsl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    block_table: torch.Tensor,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    sparse_block_size: int,
    layout_query: str,
    layout_kv: str,
    sparse_mode: int,
    attention_mode: int,
    quant_scale_repo_mode: int,
    tile_size: int,
    rope_head_dim: int,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heads = int(query.shape[-2])
    if heads in _DSL_QSFA_HEADS:
        out, softmax_max, softmax_sum = _dsl_kv_quant_sparse_flash_attention()(
            query,
            key,
            value,
            sparse_indices,
            scale_value,
            key_quant_mode,
            value_quant_mode,
            block_table=block_table,
            actual_seq_lengths_query=actual_seq_lengths_query,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            sparse_block_size=sparse_block_size,
            layout_query=layout_query,
            layout_kv=layout_kv,
            sparse_mode=sparse_mode,
            attention_mode=attention_mode,
            quant_scale_repo_mode=quant_scale_repo_mode,
            tile_size=tile_size,
            rope_head_dim=rope_head_dim,
            sinks=sinks,
            return_softmax_lse=True,
        )
    else:
        # The DSL table has no variant for this head count (e.g. a TP8 shard of
        # 96 query heads is 12). The public CANN operator resolves at run time.
        logger.info_once(
            "Kimi K3.1 QSFA: %d query heads is not in the DSL table %s; using cann_ops_transformer",
            heads,
            tuple(sorted(_DSL_QSFA_HEADS)),
            scope="process",
        )
        out, softmax_max, softmax_sum = _resolve_cann_op("kv_quant_sparse_flash_attention")(
            query,
            key,
            value,
            sparse_indices,
            scale_value,
            key_quant_mode,
            value_quant_mode,
            block_table=block_table,
            actual_seq_lengths_query=actual_seq_lengths_query,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            sparse_block_size=sparse_block_size,
            layout_query=layout_query,
            layout_kv=layout_kv,
            sparse_mode=sparse_mode,
            attention_mode=attention_mode,
            quant_scale_repo_mode=quant_scale_repo_mode,
            tile_size=tile_size,
            rope_head_dim=rope_head_dim,
            sinks=sinks,
            return_softmax_lse=True,
        )
    # torch.library.custom_op rejects returns that alias inputs or each other,
    # and the kernels hand back two views of one shared softmax buffer.
    return out, softmax_max.clone(), softmax_sum.clone()


# Rejected (layout_kv, heads) combinations are remembered so the fallback only
# pays one failing call, not one per layer and step.
_DSL_SFA_REJECTED: dict[tuple[str, int], str] = {}


def _dsl_sfa_unsupported_reason(layout_kv: str, heads: int) -> str | None:
    """Mirror the DSL's own validation so the common misses never call it."""
    if layout_kv != "PA_BSND":
        return f"layout_kv={layout_kv} is not PA_BSND"
    if heads not in _DSL_SFA_HEADS:
        return f"{heads} query heads is not in {tuple(sorted(_DSL_SFA_HEADS))}"
    return None


def _fallback_sparse_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    sparse_block_size: int,
    block_table: torch.Tensor,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    layout_query: str,
    layout_kv: str,
    sparse_mode: int,
    attention_mode: int,
    return_softmax_lse: bool,
    query_rope: torch.Tensor | None,
    key_rope: torch.Tensor | None,
    reason: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the repository kernel first: private layouts (PA_KR_BSND) live only there."""
    logger.warning_once(
        "Kimi K3.1 SFA: DSL unavailable (%s); falling back to the repository operator",
        reason,
        scope="process",
    )
    kwargs = dict(
        query=query,
        key=key,
        value=value,
        sparse_indices=sparse_indices,
        scale_value=scale_value,
        sparse_block_size=sparse_block_size,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_kv=actual_seq_lengths_kv,
        query_rope=query_rope,
        key_rope=key_rope,
        layout_query=layout_query,
        layout_kv=layout_kv,
        sparse_mode=sparse_mode,
        attention_mode=attention_mode,
        return_softmax_lse=return_softmax_lse,
    )
    packet = getattr(torch.ops, "_C_ascend", None)
    repository_op = getattr(packet, "npu_sparse_flash_attention", None) if packet is not None else None
    if repository_op is not None:
        return repository_op(**kwargs)
    return torch.ops.npu.npu_sparse_flash_attention(
        query, key, value, sparse_indices, scale_value, **{k: v for k, v in kwargs.items() if k not in (
            "query", "key", "value", "sparse_indices", "scale_value"
        )}
    )


@torch.library.custom_op("vllm_ascend::kimi_k31_sfa_dsl", mutates_args=())
def kimi_k31_sfa_dsl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    sparse_block_size: int,
    block_table: torch.Tensor,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    layout_query: str,
    layout_kv: str,
    sparse_mode: int,
    attention_mode: int,
    return_softmax_lse: bool,
    query_rope: torch.Tensor | None = None,
    key_rope: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heads = int(query.shape[-2])
    cache_key = (layout_kv, heads)
    reason = _DSL_SFA_REJECTED.get(cache_key) or _dsl_sfa_unsupported_reason(layout_kv, heads)
    if reason is None:
        try:
            out, softmax_max, softmax_sum = _dsl_sparse_flash_attention()(
                query,
                key,
                value,
                sparse_indices,
                scale_value,
                block_table=block_table,
                actual_seq_lengths_query=actual_seq_lengths_query,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                query_rope=query_rope,
                key_rope=key_rope,
                sinks=sinks,
                sparse_block_size=sparse_block_size,
                layout_query=layout_query,
                layout_kv=layout_kv,
                sparse_mode=sparse_mode,
                attention_mode=attention_mode,
                return_softmax_lse=return_softmax_lse,
            )
            return out, softmax_max.clone(), softmax_sum.clone()
        except (ValueError, RuntimeError, TypeError, AttributeError, ImportError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            _DSL_SFA_REJECTED[cache_key] = reason
    out, softmax_max, softmax_sum = _fallback_sparse_flash_attention(
        query,
        key,
        value,
        sparse_indices,
        scale_value,
        sparse_block_size,
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        layout_query,
        layout_kv,
        sparse_mode,
        attention_mode,
        return_softmax_lse,
        query_rope,
        key_rope,
        reason,
    )
    return out, softmax_max.clone(), softmax_sum.clone()


@kimi_k31_qsfa_dsl.register_fake
def _kimi_k31_qsfa_dsl_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    key_quant_mode: int,
    value_quant_mode: int,
    block_table: torch.Tensor,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    sparse_block_size: int,
    layout_query: str,
    layout_kv: str,
    sparse_mode: int,
    attention_mode: int,
    quant_scale_repo_mode: int,
    tile_size: int,
    rope_head_dim: int,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = query.new_empty((*query.shape[:-1], _KIMI_DSA_HEAD_DIM_V))
    stats_shape = (1, int(query.shape[0]), int(query.shape[-2]))
    return (
        out,
        query.new_empty(stats_shape, dtype=torch.float32),
        query.new_empty(stats_shape, dtype=torch.float32),
    )


@kimi_k31_sfa_dsl.register_fake
def _kimi_k31_sfa_dsl_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sparse_indices: torch.Tensor,
    scale_value: float,
    sparse_block_size: int,
    block_table: torch.Tensor,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_kv: torch.Tensor,
    layout_query: str,
    layout_kv: str,
    sparse_mode: int,
    attention_mode: int,
    return_softmax_lse: bool,
    query_rope: torch.Tensor | None = None,
    key_rope: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = query.new_empty((*query.shape[:-1], _KIMI_DSA_HEAD_DIM_V))
    stats_shape = (1, int(query.shape[0]), int(query.shape[-2]))
    return (
        out,
        query.new_empty(stats_shape, dtype=torch.float32),
        query.new_empty(stats_shape, dtype=torch.float32),
    )
