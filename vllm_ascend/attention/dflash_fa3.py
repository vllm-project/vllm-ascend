# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-side FA3 scheduling for dense DFlash drafts on A3."""

from dataclasses import dataclass, field, replace

import torch
from vllm.config import VllmConfig
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.attention.selector import AttentionSelectorConfig

from vllm_ascend.attention.dflash_cache import draft_fia_read_views
from vllm_ascend.attention.flash_attention_v3 import (
    AscendFlashAttentionBackend,
    AscendFlashAttentionImpl,
    AscendFlashAttentionMetadata,
    AscendFlashAttentionMetadataBuilder,
)


@dataclass(kw_only=True)
class DFlashMetadata(AscendFlashAttentionMetadata):
    # Capture retains the runner-owned inputs. Derived tensors are overwritten
    # inside the graph, never used as inputs to their own next update.
    live_lengths: torch.Tensor
    live_table: torch.Tensor
    columns: torch.Tensor
    causal_by_layer: dict[str, bool]
    window_tables: dict[int, torch.Tensor] = field(default_factory=dict)
    schedules: dict[bool, dict[tuple, torch.Tensor]] = field(default_factory=dict)

    def layer_causal(self, name: str) -> bool:
        """Uniform drafts may only expose the KV group's mask."""
        return self.causal_by_layer.get(name, self.causal)


class DFlashBuilder(AscendFlashAttentionMetadataBuilder):
    supports_draft_decode_metadata_update = True

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._causal_by_layer: dict[str, bool] = {}
        self._layers_by_window: dict[int | None, list[str]] = {}
        layers = vllm_config.compilation_config.static_forward_context
        for name in layer_names:
            self._layers_by_window.setdefault(layers[name].impl.sliding_window, []).append(name)
        # The graph manager releases the capture closure between buckets.
        # Keep constants created outside the graph alive across all replays.
        self._query_offsets: dict[int, torch.Tensor] = {}
        self._page_columns: dict[int, torch.Tensor] = {}

    def set_draft_layer_causality(self, causal: dict[str, bool]) -> None:
        """Bind the model's resolved masks before capture, even for mixed KV groups."""
        self._causal_by_layer = causal

    def build_for_cudagraph_capture(self, common_attn_metadata) -> DFlashMetadata:
        common = common_attn_metadata
        n = common.num_reqs
        width = common.max_query_len
        if width <= 0 or not 0 < n <= self.max_num_reqs or common.num_actual_tokens != n * width:
            raise ValueError("DFlash FA3 requires nonempty uniform query rows")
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
            causal_by_layer=self._causal_by_layer,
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
        # A3 may fetch a full tile left of the SWA boundary. A masked NaN in V
        # still poisons the reduction. Only alias pages outside every query's
        # window, once per distinct window, keeping the full table intact.
        for window in self._layers_by_window:
            if window is None:
                continue
            left = (metadata.seq_lens - metadata.max_query_len - (window - 1)).clamp_min(0)
            first_page = (left // self.block_size)[:, None]
            first_id = metadata.block_tables.gather(1, first_page.long())
            metadata.window_tables[window] = torch.where(metadata.columns < first_page, first_id, metadata.block_tables)
        for spec in self.scheduler_specs:
            names = self._layers_by_window[spec[-1]]
            for causal in {metadata.layer_causal(name) for name in names}:
                schedules = metadata.schedules.setdefault(causal, {})
                schedules[spec] = self._schedule(
                    spec,
                    seq_lens=metadata.seq_lens,
                    query_start_loc=metadata.query_start_loc,
                    max_query_len=metadata.max_query_len,
                    num_pages=metadata.live_table.shape[1],
                    causal=causal,
                )


class DFlashImpl(AscendFlashAttentionImpl):
    # Warm up with the kernel page even when a hybrid manager groups several pages.
    scheduler_page_size = AscendFlashAttentionBackend.kernel_block_size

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
        window = self.sliding_window
        table = attn_metadata.window_tables[window] if window is not None else attn_metadata.block_tables
        if not k.is_contiguous():
            k, v, table = draft_fia_read_views(k, v, table)
        causal = attn_metadata.layer_causal(layer.layer_name)
        metadata = replace(
            attn_metadata, causal=causal, block_tables=table, scheduler_metadata=attn_metadata.schedules[causal]
        )
        return super().forward(layer, query, None, None, (k, v), metadata, output, output_scale, output_block_scale)


class DFlashFA3Backend(AscendFlashAttentionBackend):
    # The draft graph manager must not issue any FIA task updates on replay.
    dflash_device_schedule = True

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]

    @classmethod
    def supports_layer(cls, config: VllmConfig, selector: AttentionSelectorConfig) -> bool:
        """Check the local layer after vLLM has partitioned its Q and KV heads."""
        # The tiling key uses the cache dtype, while forward looks it up with Q's dtype.
        kv_dtype = kv_cache_dtype_str_to_dtype(selector.kv_cache_dtype or "auto", config.model_config)
        return (
            cls.supports_head_size(selector.head_size)
            and cls.supports_block_size(config.cache_config.block_size)
            and kv_dtype == selector.dtype
        )

    @staticmethod
    def get_impl_cls():
        return DFlashImpl

    @staticmethod
    def get_builder_cls():
        return DFlashBuilder
