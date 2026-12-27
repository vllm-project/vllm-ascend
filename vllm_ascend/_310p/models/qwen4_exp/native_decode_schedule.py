# SPDX-License-Identifier: Apache-2.0
"""310P native single-query QSA schedule shared by compatible layers."""

from dataclasses import dataclass

import torch

MAX_NATIVE_CONTEXT = 65537
# Supported CANN kernel profile. Other configurations use the Torch path.
MAX_NATIVE_BATCH = 32
INDEXER_PAGE = 128
INDEXER_HEAD_DIM = 128
GROUP_SIZE = 4
TOPK = 512
# Keep the rounded indexer scale to preserve TopK ordering.
INDEXER_WEIGHT = 181 / 2048
GBSA_PAGE = 128
MAIN_HEAD_DIM = 256
MAIN_SOFTMAX_SCALE = MAIN_HEAD_DIM**-0.5
INDEXER_Q_HEADS = 4


def supports_native_heads(q_heads: int, kv_heads: int, head_dim: int, scale: float) -> bool:
    """Shared LI/GBSA constraints on the local TP shard, independent of page packing."""
    return (
        0 < kv_heads <= q_heads <= 16 * kv_heads
        and q_heads % kv_heads == 0
        and head_dim == MAIN_HEAD_DIM
        and scale == MAIN_SOFTMAX_SCALE
    )


@dataclass(frozen=True)
class NativeDecodeSchedule:
    n_q_heads: int
    n_kv_heads: int
    max_seq_len: int
    cu_q: torch.Tensor
    cu_q_li: torch.Tensor
    score_weights: torch.Tensor
    sparse_shape: torch.Tensor

    @classmethod
    def allocate(cls, n_q_heads, n_kv_heads, max_seq_len, device, batch_size=1):
        return cls(
            n_q_heads,
            n_kv_heads,
            max_seq_len,
            torch.arange(batch_size + 1, dtype=torch.int64, device=device),
            torch.arange(batch_size + 1, dtype=torch.int32, device=device),
            torch.full((batch_size, INDEXER_Q_HEADS), INDEXER_WEIGHT, dtype=torch.float32, device=device),
            torch.full((n_kv_heads, batch_size, TOPK), -1, dtype=torch.int32, device=device),
        )

    def prepare(self, visible):
        """Build once per step for native LI decode and GBSA Mode A."""
        ops = torch.ops.cann_ops_transformer
        length = visible.to(torch.int32)
        groups = torch.bitwise_right_shift(length, 2)
        li = {
            "cu_seqlens_q": self.cu_q_li,
            "seqused_k": groups,
            "cmp_residual_k": length - groups * GROUP_SIZE,
            "layout_q": "TND",
            "layout_k": "PA_BBND",
            "mask_mode": 3,
            "cmp_ratio": GROUP_SIZE,
        }
        li_meta = ops.lightning_indexer_metadata(
            INDEXER_Q_HEADS, 1, INDEXER_HEAD_DIM, TOPK, batch_size=length.numel(), **li
        )
        # LI emits exactly min(512, floor(L/4)) unique full groups for one
        # decoded query. GBSA Mode A metadata reads the count and shape.
        count = groups.clamp(max=TOPK).view(1, -1).expand(self.n_kv_heads, -1).contiguous()
        gb = {
            "cu_seqlens_q": self.cu_q,
            "seqused_kv": length,
            "layout_q": "TND",
            "layout_kv": "PA_BBND",
            "layout_sparse_pattern": 4,
            "mask_mode": 1,
            "quant_mode": 0,
            "softmax_precision": 0,
            "residual_block_mode": 1,
            "is_consistent_topk": False,
        }
        gb_meta = ops.generic_block_sparse_attention_metadata(
            self.sparse_shape,
            count,
            self.n_q_heads,
            self.n_kv_heads,
            MAIN_HEAD_DIM,
            [1, GROUP_SIZE],
            max_seqlen_q=1,
            max_seqlen_kv=self.max_seq_len,
            **gb,
        )
        return li, li_meta, gb, gb_meta, count

    def run_layer(self, prepared, iq, cached_index, index_table, q, k, v, page_table):
        """Read physical pages directly. Tables and cache layouts are fixed per graph."""
        ops = torch.ops.cann_ops_transformer
        li, li_meta, gb, gb_meta, count = prepared
        indices, _ = ops.lightning_indexer(
            iq,
            cached_index,
            self.score_weights,
            TOPK,
            block_table=index_table,
            metadata=li_meta,
            return_value=0,
            **li,
        )
        sparse = indices.view(1, -1, TOPK).expand(self.n_kv_heads, -1, TOPK).contiguous()
        out, _ = ops.generic_block_sparse_attention(
            q,
            k,
            v,
            sparse,
            count,
            [1, GROUP_SIZE],
            metadata=gb_meta,
            block_table=page_table,
            softmax_scale=MAIN_SOFTMAX_SCALE,
            **gb,
        )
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


def batch_pages(rows, batch_size, page_size):
    # Each request starts at its own page boundary, including partial tails.
    rows = rows.view(batch_size, -1)
    padding = -rows.shape[1] % page_size
    if padding:
        rows = torch.cat((rows, rows[:, -1:].expand(-1, padding)), dim=1)
    gather = rows.flatten()
    table = torch.arange(gather.numel() // page_size, device=rows.device, dtype=torch.int32)
    return gather, table.view(batch_size, -1)
