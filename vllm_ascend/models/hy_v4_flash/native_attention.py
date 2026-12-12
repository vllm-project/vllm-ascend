# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional CATLASS entry points over the shared HY4 attention implementation."""

import torch

from vllm_ascend.logger import init_logger_ascend
from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention as TargetAttention
from vllm_ascend.models.hy_v4_flash.attention_backend import FlashAttentionBackend as FlashAttentionBackend
from vllm_ascend.models.hy_v4_flash.attention_backend import _SparsePrefillAttention
from vllm_ascend.ops.catlass.hy_v4_flash import sparse_catlass
from vllm_ascend.ops.catlass.hy_v4_flash.sparse_catlass_decode import attend as attend_decode

logger = init_logger_ascend(__name__)


class CatlassPrefillAttention(_SparsePrefillAttention):
    def __init__(self, layer, query, cache, block_table, block_size, seq_len, all_prefill):
        super().__init__(layer, query, cache, block_table, block_size, seq_len, all_prefill)
        self.catlass_candidate = (
            all_prefill
            and (self.ratio, self.budget) == (4, 511)
            and self.full_history
            and query.shape[0] >= sparse_catlass.MIN_QUERY_ROWS
            and sparse_catlass.supports_layout(query, cache, block_table, block_size, seq_len, self.sink)
        )

    def prepare_pages(self):
        if not self.catlass_candidate:
            super().prepare_pages()

    def attend(self):
        if self.catlass_candidate:
            selected = self.rows[0] if len(self.rows) == 1 else torch.cat(self.rows, dim=0)
            if selected.shape == (self.query.shape[0], sparse_catlass.SPARSE_TOPK):
                context = sparse_catlass.attend(
                    self.query,
                    self.cache,
                    self.block_table,
                    selected,
                    self.seq_len,
                    self.sink,
                    self.scale,
                    self.block_size,
                )
                logger.info_once(
                    "HYV4 sparse prefill used CATLASS: queries=%d seq_len=%d", self.query.shape[0], self.seq_len
                )
                return selected, context
        return super().attend()


class AscendHYV4FlashAttention(TargetAttention):
    prefill_attention_cls = CatlassPrefillAttention

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._short_indexpool_capture = False

    def attend_paged_c8(self, query, cache, table, block_size, selected, seq_lens):
        return attend_decode(query, cache, table, block_size, selected, seq_lens, self.learnable_sink_param, self.scale)
