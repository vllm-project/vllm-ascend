# SPDX-License-Identifier: Apache-2.0
"""Host adapters for the native DSA schemas. Never override the native fallback."""

import inspect
import math

import torch

# Native schema defaults and supported BF16 DSA dimensions, not tuning parameters.
_ALL = 2**63 - 1
_TOPK = 2048
_INDEX_DIM = 128
_LATENT_DIM = 512
_ROPE_DIM = 64


class _DSAOperator:
    """Intercept ordinary calls only. Explicit overloads still belong to the native packet."""

    def __init__(self, native, adapter):
        self.native = native
        self.adapter = adapter
        params = inspect.signature(adapter).parameters
        self.keywords = frozenset(params) - {"_native"}
        self.positional = sum(p.kind == p.POSITIONAL_OR_KEYWORD for p in params.values())

    def __getattr__(self, name):
        return getattr(self.native, name)

    def __call__(self, *args, **kwargs):
        # Preserve new or specialized native signatures without catching kernel errors.
        if len(args) > self.positional or not self.keywords.issuperset(kwargs):
            return self.native(*args, **kwargs)
        return self.adapter(*args, **kwargs, _native=self.native)


def register(namespace, name, adapter):
    native = getattr(namespace, name, None)
    if native is not None and not isinstance(native, _DSAOperator):
        setattr(namespace, name, _DSAOperator(native, adapter))


def _packed_metadata_ok(query, table, cumulative, lengths):
    # Shape/stride checks only: do not synchronize to inspect device values.
    return (
        all(
            x is not None and x.device == query.device and x.dtype in (torch.int32, torch.int64)
            for x in (table, cumulative, lengths)
        )
        and lengths.ndim == cumulative.ndim == 1
        and cumulative.shape == lengths.shape
        and 0 < lengths.shape[0] <= query.shape[0]
        and cumulative.stride(0) == lengths.stride(0) == 1
        and table.ndim == 2
        and table.shape[0] >= lengths.shape[0]
        and table.shape[1] > 0
        and table.stride(-1) == 1
    )


def npu_lightning_indexer(
    query,
    key,
    weights,
    *,
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    block_table=None,
    layout_query="BSND",
    layout_key="BSND",
    sparse_count=_TOPK,
    sparse_mode=3,
    pre_tokens=_ALL,
    next_tokens=_ALL,
    return_value=False,
    _native=None,
):
    # Confirmed against torch_npu Meta for BF16 Q/K/weights, return_value=False.
    if (
        not return_value
        and query.device.type == "npu"
        and layout_query == "TND"
        and layout_key == "PA_BSND"
        and sparse_count == _TOPK
        and sparse_mode == 3
        and pre_tokens == next_tokens == _ALL
        and query.ndim == 3
        and query.shape[-1] == _INDEX_DIM
        and query.shape[1] > 0
        and (query.shape[1] & (query.shape[1] - 1)) == 0
        and key.ndim == 4
        and key.shape[2:] == (1, _INDEX_DIM)
        and weights.shape == query.shape[:2]
        and key.shape[0] > 0
        and key.shape[1] > 0
        and all(x.dtype == torch.bfloat16 for x in (query, key, weights))
        and weights.stride(-1) == 1
        and _packed_metadata_ok(query, block_table, actual_seq_lengths_query, actual_seq_lengths_key)
        and all(x.dtype == torch.int32 for x in (block_table, actual_seq_lengths_query, actual_seq_lengths_key))
        and key.device == weights.device == query.device
    ):
        indices = indexer(
            query,
            key,
            weights,
            block_table,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            sparse_count=sparse_count,
        )
        return indices, query.new_empty((0,))
    if _native is None:
        import torch_npu

        _native = torch_npu.npu_lightning_indexer
    return _native(
        query,
        key,
        weights,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_key=actual_seq_lengths_key,
        block_table=block_table,
        layout_query=layout_query,
        layout_key=layout_key,
        sparse_count=sparse_count,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        return_value=return_value,
    )


def _attention_inputs_ok(query, key, query_rope, key_rope, sparse_indices, block_table, cumulative, sequence, scale):
    return (
        query.device.type == "npu"
        and query_rope is not None
        and key_rope is not None
        and query.ndim == 3
        and (0 < query.shape[1] <= 64 or query.shape[1] == 128)
        and query.shape[-1] == _LATENT_DIM
        and isinstance(scale, (int, float))
        and math.isfinite(scale)
        and scale > 0
        and query_rope.shape == (*query.shape[:2], _ROPE_DIM)
        and key.ndim == 4
        and key.shape[2:] == (1, _LATENT_DIM)
        and key.shape[0] > 0
        and key.shape[1] > 0
        and key_rope.shape == (*key.shape[:3], _ROPE_DIM)
        and sparse_indices.ndim == 3
        and sparse_indices.shape[:2] == (query.shape[0], 1)
        and sparse_indices.shape[-1] > 0
        and sparse_indices.stride(-1) == 1
        and sparse_indices.dtype in (torch.int32, torch.int64)
        and _packed_metadata_ok(query, block_table, cumulative, sequence)
        and key.device == query_rope.device == key_rope.device == sparse_indices.device == query.device
        and all(x.dtype == torch.bfloat16 and x.stride(-1) == 1 for x in (query, key, query_rope, key_rope))
    )


def npu_sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    *,
    block_table=None,
    actual_seq_lengths_query=None,
    actual_seq_lengths_kv=None,
    query_rope=None,
    key_rope=None,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=3,
    pre_tokens=_ALL,
    next_tokens=_ALL,
    attention_mode=2,
    return_softmax_lse=False,
    _native=None,
):
    # The tiled kernel accepts both full and padded 128-head groups.
    if (
        key is value
        and layout_query == "TND"
        and layout_kv == "PA_BSND"
        and sparse_block_size == 1
        and sparse_mode == 3
        and attention_mode == 2
        and pre_tokens == next_tokens == _ALL
        and _attention_inputs_ok(
            query,
            key,
            query_rope,
            key_rope,
            sparse_indices,
            block_table,
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
            scale_value,
        )
    ):
        out = attention(
            query=query,
            key=key,
            query_rope=query_rope,
            key_rope=key_rope,
            sparse_indices=sparse_indices,
            block_table=block_table,
            cumulative=actual_seq_lengths_query,
            sequence=actual_seq_lengths_kv,
            scale=scale_value,
            return_softmax_lse=return_softmax_lse,
        )
        if return_softmax_lse:
            return out
        return out, query.new_empty((0,), dtype=torch.float32), query.new_empty((0,), dtype=torch.float32)
    if _native is None:
        _native = torch.ops._C_ascend.npu_sparse_flash_attention
    return _native(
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
        sparse_block_size=sparse_block_size,
        layout_query=layout_query,
        layout_kv=layout_kv,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        attention_mode=attention_mode,
        return_softmax_lse=return_softmax_lse,
    )


def indexer(query, key_cache, weights, block_table, cumulative_query_lens, sequence_lens, sparse_count=_TOPK):
    from .indexer_kernel import paged_indexer

    return paged_indexer(
        query, key_cache, weights.float(), block_table, cumulative_query_lens, sequence_lens, sparse_count
    )


def attention(
    *,
    query,
    query_rope,
    key,
    key_rope,
    sparse_indices,
    block_table,
    cumulative,
    sequence,
    scale,
    return_softmax_lse=False,
):
    from .attention_kernel import unified_attention

    return unified_attention(
        query=query,
        query_rope=query_rope,
        key=key,
        key_rope=key_rope,
        sparse_indices=sparse_indices,
        block_table=block_table,
        cumulative=cumulative,
        sequence=sequence,
        scale=scale,
        return_softmax_lse=return_softmax_lse,
    )
