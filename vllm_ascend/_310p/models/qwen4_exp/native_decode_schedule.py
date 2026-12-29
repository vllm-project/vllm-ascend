# SPDX-License-Identifier: Apache-2.0
"""310P native request-batched QSA schedule shared by compatible layers."""

from dataclasses import dataclass

import torch

from vllm_ascend.models.qwen4_exp.gbsa import gbsa_kwargs
from vllm_ascend.models.qwen4_exp.lightning_indexer import lightning_indexer_kwargs
from vllm_ascend.ops import gbsa
from vllm_ascend.ops.triton.qwen4_exp import qsa_layout

GROUP_SIZE = qsa_layout.GBSA_COMPRESS_RATIO
GBSA_PAGE = qsa_layout.GBSA_PAGE_SIZE
INDEXER_HEAD_DIM = qsa_layout.INDEXER_HEAD_DIM
# Keep the rounded indexer scale to preserve TopK ordering.
INDEXER_WEIGHT = 181 / 2048
MAIN_HEAD_DIM = 256
INDEXER_Q_HEADS = 4


def supports_native_heads(q_heads: int, kv_heads: int, head_dim: int, scale: float) -> bool:
    """Shared LI/GBSA constraints on the local TP shard, independent of page packing."""
    return (
        0 < kv_heads <= q_heads <= 16 * kv_heads
        and q_heads % kv_heads == 0
        and head_dim > 0
        and scale == head_dim**-0.5
    )


def prepare_li(weights, topk, cu_q, lengths):
    groups = lengths // GROUP_SIZE
    args = lightning_indexer_kwargs(cu_q, groups, lengths - groups * GROUP_SIZE, GROUP_SIZE)
    metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
        weights.shape[1], 1, INDEXER_HEAD_DIM, topk, batch_size=lengths.numel(), **args
    )
    return args, metadata


def run_li(query, keys, weights, topk, table, args, metadata):
    indices, _ = torch.ops.cann_ops_transformer.lightning_indexer(
        query, keys, weights, topk, block_table=table, metadata=metadata, return_value=0, **args
    )
    return indices


def prepare_gbsa(sparse, counts, heads, dim, max_q, max_kv, cu_q, lengths, layout):
    args = gbsa_kwargs(cu_q, lengths, layout)
    metadata = gbsa.generic_block_sparse_attention_metadata(
        sparse,
        counts,
        heads,
        sparse.shape[0],
        dim,
        [1, GROUP_SIZE],
        max_seqlen_q=max_q,
        max_seqlen_kv=max_kv,
        **args,
    )
    return args, metadata


def run_gbsa(q, k, v, sparse, counts, table, scale, args, metadata):
    result, _ = gbsa.generic_block_sparse_attention(
        q,
        k,
        v,
        sparse,
        counts,
        [1, GROUP_SIZE],
        metadata=metadata,
        block_table=table,
        softmax_scale=scale,
        **args,
    )
    return result


@dataclass(frozen=True)
class NativeDecodeSchedule:
    n_q_heads: int
    n_kv_heads: int
    max_seq_len: int
    query_len: int
    head_dim: int
    layout: str
    cu_q: torch.Tensor
    cu_q_li: torch.Tensor
    score_weights: torch.Tensor
    sparse_shape: torch.Tensor

    @classmethod
    def allocate(
        cls,
        n_q_heads,
        n_kv_heads,
        max_seq_len,
        device,
        batch_size=1,
        *,
        query_len=1,
        topk=512,
        index_heads=INDEXER_Q_HEADS,
        head_dim=MAIN_HEAD_DIM,
        layout="PA_BBND",
    ):
        rows = batch_size * query_len
        return cls(
            n_q_heads,
            n_kv_heads,
            max_seq_len,
            query_len,
            head_dim,
            layout,
            torch.arange(0, rows + 1, query_len, dtype=torch.int64, device=device),
            torch.arange(0, rows + 1, query_len, dtype=torch.int32, device=device),
            torch.full((rows, index_heads), INDEXER_WEIGHT, dtype=torch.float32, device=device),
            torch.full((n_kv_heads, rows, topk), -1, dtype=torch.int32, device=device),
        )

    def prepare(self, visible, *, indices=None):
        """Build once per step for native LI decode and GBSA Mode A."""
        # LI and GBSA use one final KV length per request, but one count per query.
        topk = self.sparse_shape.shape[-1]
        lengths = visible.to(torch.int32)
        length = lengths[self.query_len - 1 :: self.query_len].contiguous()
        li = li_meta = None
        if indices is None:
            li, li_meta = prepare_li(self.score_weights, topk, self.cu_q_li, length)
            groups = li["seqused_k"] if self.query_len == 1 else lengths // GROUP_SIZE
            count = groups.clamp(max=topk)
        else:
            count = ((indices >= 0) & (indices < (lengths // GROUP_SIZE)[:, None])).sum(-1, dtype=torch.int32)
        count = count.view(1, -1).expand(self.n_kv_heads, -1).contiguous()
        gb, gb_meta = prepare_gbsa(
            self.sparse_shape,
            count,
            self.n_q_heads,
            self.head_dim,
            self.query_len,
            self.max_seq_len,
            self.cu_q,
            length,
            self.layout,
        )
        return li, li_meta, gb, gb_meta, count

    def run_layer(self, prepared, iq, cached_index, index_table, q, k, v, page_table, *, indices=None):
        """Read physical pages directly. Tables and cache layouts are fixed per graph."""
        li, li_meta, gb, gb_meta, count = prepared
        if indices is None:
            indices = run_li(
                iq, cached_index, self.score_weights, self.sparse_shape.shape[-1], index_table, li, li_meta
            )
        else:
            indices = indices.unsqueeze(1)
        sparse = indices.transpose(0, 1).expand(self.n_kv_heads, -1, -1).contiguous()
        out = run_gbsa(q, k, v, sparse, count, page_table, self.head_dim**-0.5, gb, gb_meta)
        return indices.squeeze(1), out


def split_page_table(manager_table, pages_per_block):
    """Expand physical pages, preserving negative padding and local page zero."""
    if pages_per_block < 1:
        raise ValueError("Expected a positive number of GBSA pages per manager block")
    if pages_per_block == 1:
        return manager_table.to(torch.int32).contiguous()
    offsets = torch.arange(pages_per_block, dtype=torch.int32, device=manager_table.device)
    table = manager_table.to(torch.int32).unsqueeze(-1)
    return torch.where(table >= 0, table * pages_per_block + offsets, -1).flatten(1)
