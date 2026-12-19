# SPDX-License-Identifier: Apache-2.0
"""Host adapters for the native DSA schemas. Never override the native fallback."""

import inspect
import math

import torch


_ALL = 2**63 - 1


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
        all(x is not None and x.device == query.device and x.dtype in (torch.int32, torch.int64)
            for x in (table, cumulative, lengths))
        and lengths.ndim == cumulative.ndim == 1 and cumulative.shape == lengths.shape
        and 0 < lengths.shape[0] <= query.shape[0]
        and cumulative.stride(0) == lengths.stride(0) == 1
        and table.ndim == 2 and table.shape[0] >= lengths.shape[0]
        and table.shape[1] > 0 and table.stride(-1) == 1
    )


def npu_lightning_indexer(
    query, key, weights, *, actual_seq_lengths_query=None, actual_seq_lengths_key=None,
    block_table=None, layout_query="BSND", layout_key="BSND", sparse_count=2048,
    sparse_mode=3, pre_tokens=_ALL, next_tokens=_ALL, return_value=False, _native=None,
):
    # Confirmed against torch_npu Meta for BF16 Q/K/weights, return_value=False.
    if (
        not return_value and query.device.type == "npu"
        and layout_query == "TND" and layout_key == "PA_BSND"
        and sparse_count == 2048 and sparse_mode == 3 and pre_tokens == next_tokens == _ALL
        and query.ndim == 3 and query.shape[-1] == 128 and query.shape[1] > 0
        and (query.shape[1] & (query.shape[1] - 1)) == 0
        and key.ndim == 4 and key.shape[2:] == (1, 128) and weights.shape == query.shape[:2]
        and key.shape[0] > 0 and key.shape[1] > 0
        and all(x.dtype == torch.bfloat16 for x in (query, key, weights))
        and weights.stride(-1) == 1
        and _packed_metadata_ok(query, block_table, actual_seq_lengths_query, actual_seq_lengths_key)
        and all(x.dtype == torch.int32
                for x in (block_table, actual_seq_lengths_query, actual_seq_lengths_key))
        and key.device == weights.device == query.device
    ):
        indices = indexer(query, key, weights, block_table, actual_seq_lengths_query,
                          actual_seq_lengths_key, sparse_count=sparse_count)
        return indices, query.new_empty((0,))
    if _native is None:
        import torch_npu

        _native = torch_npu.npu_lightning_indexer
    return _native(
        query, key, weights, actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_key=actual_seq_lengths_key, block_table=block_table,
        layout_query=layout_query, layout_key=layout_key, sparse_count=sparse_count,
        sparse_mode=sparse_mode, pre_tokens=pre_tokens, next_tokens=next_tokens,
        return_value=return_value,
    )


def npu_sparse_flash_attention(
    query, key, value, sparse_indices, scale_value, *, block_table=None,
    actual_seq_lengths_query=None, actual_seq_lengths_kv=None, query_rope=None,
    key_rope=None, sparse_block_size=1, layout_query="BSND", layout_kv="BSND",
    sparse_mode=3, pre_tokens=_ALL, next_tokens=_ALL, attention_mode=2,
    return_softmax_lse=False, _native=None,
):
    # Padded DCP groups (128 heads) and NoPE calls must stay native.
    if (
        key is value and query.device.type == "npu"
        and layout_query == "TND" and layout_kv == "PA_BSND"
        and sparse_block_size == 1 and sparse_mode == 3 and attention_mode == 2
        and pre_tokens == next_tokens == _ALL
        and all(x is not None for x in (query_rope, key_rope, block_table,
                                        actual_seq_lengths_query, actual_seq_lengths_kv))
        and query.ndim == 3 and 0 < query.shape[1] <= 64 and query.shape[-1] == 512
        and isinstance(scale_value, (int, float)) and math.isfinite(scale_value) and scale_value > 0
        and query_rope.shape == (*query.shape[:2], 64)
        and key.ndim == 4 and key.shape[2:] == (1, 512)
        and key.shape[0] > 0 and key.shape[1] > 0
        and key_rope.shape == (*key.shape[:3], 64)
        and sparse_indices.ndim == 3 and sparse_indices.shape[:2] == (query.shape[0], 1)
        and sparse_indices.shape[-1] > 0 and sparse_indices.stride(-1) == 1
        and sparse_indices.dtype in (torch.int32, torch.int64)
        and _packed_metadata_ok(query, block_table, actual_seq_lengths_query, actual_seq_lengths_kv)
        and all(x.device == query.device for x in (key, query_rope, key_rope, sparse_indices,
                                                    block_table, actual_seq_lengths_query, actual_seq_lengths_kv))
        and all(x.dtype == torch.bfloat16 and x.stride(-1) == 1
                for x in (query, key, query_rope, key_rope))
    ):
        out = attention(query=query, key=key, query_rope=query_rope, key_rope=key_rope,
                        sparse_indices=sparse_indices, block_table=block_table,
                        cumulative=actual_seq_lengths_query, sequence=actual_seq_lengths_kv,
                        scale=scale_value, return_softmax_lse=return_softmax_lse)
        if return_softmax_lse:
            return out
        return out, query.new_empty((0,), dtype=torch.float32), query.new_empty((0,), dtype=torch.float32)
    if _native is None:
        _native = torch.ops._C_ascend.npu_sparse_flash_attention
    return _native(
        query, key, value, sparse_indices, scale_value, block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_query, actual_seq_lengths_kv=actual_seq_lengths_kv,
        query_rope=query_rope, key_rope=key_rope, sparse_block_size=sparse_block_size,
        layout_query=layout_query, layout_kv=layout_kv, sparse_mode=sparse_mode,
        pre_tokens=pre_tokens, next_tokens=next_tokens, attention_mode=attention_mode,
        return_softmax_lse=return_softmax_lse,
    )


def indexer(query, key_cache, weights, block_table, cumulative_query_lens, sequence_lens, sparse_count=2048):
    from .indexer_kernel import packed_indexer, triton_lightning_indexer_external_adapter

    # Validated fixed H64/D128 BF16 path; preserve the existing V3 reference
    # adapter for other input contracts, never dispatch to V1/V2.
    if (query.shape[1:] == (64, 128) and query.dtype == torch.bfloat16
            and key_cache.dtype == torch.bfloat16):
        return packed_indexer(query, key_cache, weights, block_table,
                              cumulative_query_lens, sequence_lens, sparse_count)
    return triton_lightning_indexer_external_adapter(
        query, key_cache, weights.float(), block_table, cumulative_query_lens, sequence_lens,
        sparse_count=sparse_count)


def attention(*, query, query_rope, key, key_rope, sparse_indices, block_table,
              cumulative, sequence, scale, return_softmax_lse=False):
    # Keep the exact validated split4, probability compensation, and tile256.
    from .attention_kernel import sparse_flash_attention_v3, unified_attention

    return unified_attention(query=query, query_rope=query_rope, key=key, key_rope=key_rope,
        sparse_indices=sparse_indices, block_table=block_table, cumulative=cumulative,
        sequence=sequence, scale=scale, splits=4, decode=sparse_flash_attention_v3,
        prefill=None, concatenate=None, record=lambda event: None, query_tile=256,
        return_softmax_lse=return_softmax_lse)
