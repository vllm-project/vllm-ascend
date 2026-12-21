# SPDX-License-Identifier: Apache-2.0
"""Device-side FA3 scheduling for the six-layer Qwen3 DFlash draft on A3."""

from dataclasses import dataclass, replace

import torch
from flash_attn_npu_3 import get_scheduler_metadata

from vllm_ascend.attention.dflash_cache import draft_fia_read_views
from vllm_ascend.attention.flash_attention_v3 import (
    AscendFlashAttentionBackend,
    AscendFlashAttentionImpl,
    AscendFlashAttentionMetadata,
    AscendFlashAttentionMetadataBuilder,
    _get_window_size,
)

_KERNEL_PAGE = 128


@dataclass(kw_only=True)
class DFlashMetadata(AscendFlashAttentionMetadata):
    # Capture retains the runner-owned inputs. Derived tensors are overwritten
    # inside the graph, never used as inputs to their own next update.
    live_lengths: torch.Tensor
    live_table: torch.Tensor
    columns: torch.Tensor
    window_table: torch.Tensor | None = None


class DFlashBuilder(AscendFlashAttentionMetadataBuilder):
    supports_draft_decode_metadata_update = True

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # The graph manager releases the capture closure between buckets.
        # Keep constants created outside the graph alive across all replays.
        self._query_offsets = {}
        self._page_columns = {}

    def build_for_cudagraph_capture(self, common_attn_metadata):
        common = common_attn_metadata
        n = common.num_reqs
        width = common.max_query_len
        if width not in (4, 6) or common.num_actual_tokens != n * width:
            raise ValueError("DFlash FA3 requires uniform four- or six-token query rows")
        lengths = common.seq_lens[:n]
        table = common.block_table_tensor[:n]
        # The real query offsets stop at the last live row. Give padding its
        # own query positions. PAD_SLOT_ID suppresses all writes for these rows.
        if width not in self._query_offsets:
            self._query_offsets[width] = torch.arange(
                0, (self.max_num_reqs + 1) * width, width, dtype=torch.int32, device=lengths.device
            )
        pages = table.shape[1]
        if pages not in self._page_columns:
            self._page_columns[pages] = torch.arange(pages, dtype=table.dtype, device=table.device)
        return DFlashMetadata(
            num_actual_tokens=common.num_actual_tokens,
            num_input_tokens=common.num_actual_tokens,
            num_decode_tokens=common.num_actual_tokens,
            query_start_loc=self._query_offsets[width][: n + 1],
            seq_lens=lengths,
            live_lengths=lengths,
            block_tables=table,
            live_table=table,
            columns=self._page_columns[pages],
            slot_mapping=common.slot_mapping[: common.num_actual_tokens],
            max_query_len=width,
            causal=common.causal,
        )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = self.build_for_cudagraph_capture(common_attn_metadata)
        self.update_draft_decode_metadata(metadata)
        return metadata

    def update_draft_decode_metadata(self, metadata: DFlashMetadata) -> None:
        # Called by DFlashSpeculator._prepare_graph_forward inside FULL graphs.
        # Padded requests have zero length and may have stale block IDs.
        live = metadata.live_lengths
        metadata.seq_lens = live.clamp_min(metadata.max_query_len)
        metadata.block_tables = torch.where(live[:, None] > 0, metadata.live_table, 0)
        for spec in self.scheduler_specs:
            heads, kv_heads, dim, dtype, _, softcap, window = spec
            # A KV group can contain both layer types. Use the layer's actual
            # window, not the last layer's causality from the group dictionary.
            causal = window is not None
            if causal:
                # A3 may fetch a full tile to the left of the SWA boundary.
                # A masked NaN in V still poisons the reduction. Only alias
                # pages wholly outside the union of all query windows.
                left = (metadata.seq_lens - metadata.max_query_len - (window - 1)).clamp_min(0)
                first_page = (left // _KERNEL_PAGE)[:, None]
                first_id = metadata.block_tables.gather(1, first_page.long())
                metadata.window_table = torch.where(metadata.columns < first_page, first_id, metadata.block_tables)
            metadata.scheduler_metadata[spec] = get_scheduler_metadata(
                batch_size=live.shape[0],
                max_seqlen_q=metadata.max_query_len,
                max_seqlen_k=metadata.live_table.shape[1] * _KERNEL_PAGE,
                num_heads_q=heads,
                num_heads_kv=kv_heads,
                headdim=dim,
                cache_seqlens=metadata.seq_lens,
                qkv_dtype=dtype,
                cu_seqlens_q=metadata.query_start_loc,
                page_size=_KERNEL_PAGE,
                causal=causal,
                window_size=_get_window_size(window, causal),
                has_softcap=softcap != 0.0,
                num_splits=0,
            )


class DFlashImpl(AscendFlashAttentionImpl):
    scheduler_page_size = _KERNEL_PAGE

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None, output_block_scale=None
    ):
        if attn_metadata is None:
            return output.zero_()

        # Both context inserts and query writes must use the original slots.
        if key is not None and value is not None:
            n = attn_metadata.num_actual_tokens
            self.do_kv_cache_update(layer, key[:n], value[:n], kv_cache, attn_metadata.slot_mapping[:n])

        k, v = kv_cache[0], kv_cache[1]
        table = attn_metadata.window_table if self.sliding_window is not None else attn_metadata.block_tables
        if not k.is_contiguous():
            k, v, table = draft_fia_read_views(k, v, table)
        metadata = replace(attn_metadata, causal=self.sliding_window is not None, block_tables=table)
        return super().forward(layer, query, None, None, (k, v), metadata, output, output_scale, output_block_scale)


class DFlashFA3Backend(AscendFlashAttentionBackend):
    # The draft graph manager must not issue any FIA task updates on replay.
    dflash_device_schedule = True

    @staticmethod
    def get_impl_cls():
        return DFlashImpl

    @staticmethod
    def get_builder_cls():
        return DFlashBuilder
