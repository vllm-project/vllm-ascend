# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional single-request prefill plan for aclnnSparseFlashAttentionV2."""

from dataclasses import dataclass

import torch
import torch_npu


_PAGE_SIZE = 128


@dataclass(frozen=True)
class SparsePrefillPlan:
    """Prepare outside graph capture and rebuild when page ownership changes.

    Page IDs must describe exactly one request, without unused table entries.
    The caller owns the validity of the logical indices and sequence lengths.
    """

    table: torch.Tensor
    start: int | None
    token_map: torch.Tensor | None

    @classmethod
    def prepare(cls, pages: torch.Tensor, device: torch.device, *, map_pages: bool = False) -> "SparsePrefillPlan":
        """Snapshot the CPU page table, optionally mapping permutations of a dense page range."""
        if pages.device.type != "cpu" or pages.dtype != torch.int32 or pages.ndim != 1 or not pages.numel():
            raise ValueError("Expected non-empty CPU int32 page IDs")
        table = pages.contiguous().view(1, -1).to(device, copy=True)
        first = int(pages.min())
        if first < 0 or pages.numel() > torch.iinfo(torch.int32).max // _PAGE_SIZE:
            return cls(table, None, None)
        relative = pages - first
        expected = torch.arange(pages.numel(), dtype=torch.int32)
        if torch.equal(relative, expected):
            return cls(table, first, None)
        if map_pages and torch.equal(relative.sort().values, expected):
            # DeepSelect BF16 kernel_body.h uses page ID * page size + in-page offset.
            # Precompute this lookup once. Never reorder the selected tokens.
            mapping = relative[:, None] * _PAGE_SIZE + torch.arange(_PAGE_SIZE, dtype=torch.int32)
            return cls(table, first, mapping.flatten().to(device))
        return cls(table, None, None)

    def __call__(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        query_lengths: torch.Tensor,
        kv_lengths: torch.Tensor,
        sinks: torch.Tensor | None,
        scale: float,
        *,
        full_valid_topk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run causal BF16 attention with shared K/V, no LSE, and page size 128.

        Set full_valid_topk only when the whole page range is live and every
        selected ID is valid and causal, with no padding or future tokens.
        Otherwise the original paged operator is used.
        """
        table = self.table
        mode = 3
        layout = "PA_BSND"
        if (
            full_valid_topk
            and self.start is not None
            and kv.ndim == 4
            and kv.shape[1:] == (_PAGE_SIZE, 1, 512)
            and self.start + table.numel() <= kv.shape[0]
            and kv.is_contiguous()
            and query.ndim == 3
            and query.shape[0] >= 64
            and query.shape[1] in (64, 128)
            and query.shape[2] == 512
            and query.dtype == kv.dtype == torch.bfloat16
            and query_lengths.numel() == kv_lengths.numel() == 1
            and indices.shape[:-1] == (query.shape[0], 1)
            and indices.shape[-1] in (1024, 2048)
            and indices.dtype == torch.int32
            and indices.is_contiguous()
            and (self.token_map is None or query.shape[1] == 64)
        ):
            kv = kv.narrow(0, self.start, table.numel()).view(-1, 1, 512)
            table = None
            layout = "TND"
            if self.token_map is not None:
                indices = self.token_map.index_select(0, indices.view(-1)).view_as(indices)
                mode = 0
        return torch_npu.npu_sparse_flash_attention(
            query,
            kv,
            kv,
            indices,
            scale_value=scale,
            block_table=table,
            actual_seq_lengths_query=query_lengths,
            actual_seq_lengths_kv=kv_lengths,
            layout_query="TND",
            layout_kv=layout,
            sparse_block_size=1,
            sparse_mode=mode,
            attention_mode=2,
            return_softmax_lse=False,
            sinks=sinks,
        )
