# SPDX-License-Identifier: Apache-2.0
"""Run QSA over KV pages managed by the HiSparse connector."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder, get_sparse_mla_index_group_max_rows
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.hisparse.runtime import HiSparseCacheHandle
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.sfa_hisparse import (
    AscendHiSparsePrefillMetadata,
    build_hisparse_prefill_staging_plan,
    finish_hisparse_kv_update,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.qwen4_exp.qsa import try_expand_qsa_decode_indices

from .c8_formats import QSAKVCacheFormat, qsa_c8_row_width
from .gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE, GBSA_RESIDUAL_TOKENS, qsa_gbsa_attention
from .hisparse_c8 import attend_resolved_qsa_c8, attend_staged_qsa_c8, pack_qsa_c8_rows
from .lightning_indexer import QSAIndexerMetadataProtocol
from .qsa import AscendQSABackend, AscendQwen4ExpQSAAttention, _store_qsa_cache_rows


@dataclass
class AscendQSAHiSparseMetadata(Qwen4ExpQSAMetadata):
    num_reqs: int
    num_decodes: int
    num_decode_tokens: int
    block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    prefill: AscendHiSparsePrefillMetadata | None
    hisparse_for_capture: bool = False


class AscendQSAHiSparseMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    reorder_batch_threshold: int
    supports_update_block_table = False
    supports_draft_decode_metadata_update = False

    def __init__(
        self, kv_cache_spec: AttentionSpec, layer_names: list[str], vllm_config: VllmConfig, device: torch.device
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        self.token_to_req_buffer = torch.empty(
            max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.compilation_config.max_cudagraph_capture_size or 0,
            ),
            dtype=torch.int32,
            device=device,
        )

    def build_for_cudagraph_capture(self, common_attn_metadata: CommonAttentionMetadata) -> AscendQSAHiSparseMetadata:
        metadata = super().build_for_cudagraph_capture(common_attn_metadata)
        metadata.hisparse_for_capture = True
        return metadata

    def build(
        self, common_prefix_len: int, common_attn_metadata: CommonAttentionMetadata, fast_build: bool = False
    ) -> AscendQSAHiSparseMetadata:
        common = common_attn_metadata
        metadata = super().build(common_prefix_len, common, fast_build)
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common, self.reorder_batch_threshold
        )
        block_size = self.kv_cache_spec.block_size
        prefill = None
        if num_prefills:
            from vllm.v1.hisparse.runtime import hisparse_staging_block_capacity

            # The V2 metadata builder supplies a CPU upper bound for every batch.
            lengths = cast(torch.Tensor, common.seq_lens_cpu_upper_bound)
            prefill = AscendHiSparsePrefillMetadata(
                build_hisparse_prefill_staging_plan(
                    common.block_table_tensor[num_decodes:],
                    common.seq_lens[num_decodes:],
                    block_size,
                    hisparse_staging_block_capacity(lengths[num_decodes:], block_size),
                )
            )
        return AscendQSAHiSparseMetadata(
            **vars(metadata),
            num_reqs=common.num_reqs,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            block_size=block_size,
            req_id_per_token=common.token_to_req_indices(self.token_to_req_buffer),
            query_start_loc=common.query_start_loc,
            prefill=prefill,
        )


class AscendQSAHiSparseBackend(AscendQSABackend):
    uses_qsa_page_major_kv_view = False

    @staticmethod
    def get_builder_cls() -> type[AscendQSAHiSparseMetadataBuilder]:
        return AscendQSAHiSparseMetadataBuilder

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        # HiSparse moves complete token rows with K and V adjacent.
        return spec

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.BLNHC,)


def bind_qsa_hisparse_kv_caches(forward_context: dict[str, AttentionLayerBase], layer_names: Iterable[str]) -> None:
    """Expose each side cache's layer view without changing the connector's allocation."""
    for layer_name in layer_names:
        # Connector-only allocations have no layer. Use the views that already
        # carry the kernel block remapping for the layers that do exist.
        layer = forward_context.get(layer_name)
        kv_cache = getattr(layer, "kv_cache", None)
        if not isinstance(kv_cache, torch.Tensor):
            continue
        if isinstance(layer, MambaBase) or (
            isinstance(layer, AscendQwen4ExpQSAAttention) and getattr(layer, "hisparse_cache", None) is None
        ):
            layer.bind_kv_cache(kv_cache)
        elif isinstance(layer, (qsa_indexer.QSARawKeyCache, qsa_indexer.QSACompressedKeyCache)):
            if kv_cache.ndim == 4 and kv_cache.shape[1] == 1:
                layer.bind_kv_cache(kv_cache)


def init_qsa_hisparse(layer: AscendQwen4ExpQSAAttention, config: VllmConfig) -> None:
    kv_format = layer.qsa_kv_format
    if kv_format is QSAKVCacheFormat.BF16:
        if layer.kv_cache_torch_dtype != torch.bfloat16:
            raise NotImplementedError("Unquantized QSA HiSparse requires BF16 KV")
        row_width = layer.num_kv_heads * 2 * layer.head_dim
        cache_dtype = layer.kv_cache_dtype
    else:
        # Use the normal byte-copy resolver ABI and bypass the MLA-specific C8
        # runtime layout. These BF16 words are storage, never attention values.
        row_width = qsa_c8_row_width(kv_format, layer.num_kv_heads, layer.head_dim) // 2
        cache_dtype = "bfloat16"
    rows = get_sparse_mla_index_group_max_rows(config)
    # The resolver also needs a slot for each token in the partial group.
    scratch = layer.topk_indices_buffer.new_empty((rows, layer.indexer.output_width))
    layer.index_group, _ = SparseMLAIndexGroupBuilder(scratch, rows).register_layer(
        True, config, row_width=row_width, kv_cache_dtype=cache_dtype
    )
    layer.hisparse_cache = layer.index_group.cache(0)
    layer._hisparse_triton_decode_indices = (
        kv_format is not QSAKVCacheFormat.BF16
        and config.model_config.enforce_eager
        and config.speculative_config is None
        and config.parallel_config.prefill_context_parallel_size == 1
        and (get_ascend_device_type(), kv_format)
        in (
            (AscendDeviceType.A3, QSAKVCacheFormat.INT8_C8),
            (AscendDeviceType.A5, QSAKVCacheFormat.MXFP8_C8),
        )
    )
    if (
        layer._hisparse_triton_decode_indices
        and kv_format is QSAKVCacheFormat.INT8_C8
        and get_ascend_device_type() == AscendDeviceType.A3
    ):
        cache = layer.hisparse_cache
        # Core publishes these live flags before the connector invalidates slots.
        cache.runtime._ascend_qsa_eager_slot_invalidation = lambda: cache.decode_batch and not cache.dummy_batch
    layer.attn_backend = AscendQSAHiSparseBackend


def _expand_decode_indices(compact: torch.Tensor) -> torch.Tensor:
    groups = compact[:, :-GBSA_RESIDUAL_TOKENS]
    offsets = torch.arange(GBSA_COMPRESS_RATIO, device=compact.device, dtype=compact.dtype)
    tokens = groups.unsqueeze(-1) * GBSA_COMPRESS_RATIO + offsets
    tokens.masked_fill_(groups.unsqueeze(-1) < 0, -1)
    return torch.cat((tokens.flatten(1), compact[:, -GBSA_RESIDUAL_TOKENS:]), dim=1)


def _attend_resolved_rows(
    query: torch.Tensor,
    packed: torch.Tensor,
    physical: torch.Tensor,
    num_kv_heads: int,
    output: torch.Tensor,
) -> None:
    """Pack the resolver's BF16 token rows into pages for GBSA."""
    num_queries, _, dim = query.shape
    width = physical.shape[1]
    pages = (width + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE
    # Physical IDs include inter-block gaps in the hot cache's row space.
    blocks, block_size, _ = packed.shape
    row_stride = packed.stride(1)
    num_rows = (blocks - 1) * (packed.stride(0) // row_stride) + block_size
    physical = physical.masked_fill(physical >= num_rows, -1)
    valid = physical >= 0
    lengths = valid.sum(dim=1, dtype=torch.int32)
    # The BF16 resolver preserves holes. Move invalid lanes last while keeping
    # group order and leaving the causal tail after all complete groups.
    lanes = torch.arange(width, device=physical.device, dtype=torch.float32)
    order = torch.where(valid, lanes, lanes + width).argsort(dim=1)
    indices = torch.nn.functional.pad(physical.gather(1, order), (0, pages * GBSA_PAGE_SIZE - width), value=-1)
    rows = packed.as_strided((num_rows, num_kv_heads, 2 * dim), (row_stride, 2 * dim, 1))
    selected = rows.index_select(0, indices.clamp_min(0).long().flatten())
    selected.masked_fill_(indices.reshape(-1, 1, 1) < 0, 0)
    key, value = selected.reshape(num_queries * pages, GBSA_PAGE_SIZE, num_kv_heads, 2 * dim).split(dim, dim=-1)

    group_ids = torch.arange(width // GBSA_COMPRESS_RATIO, device=query.device, dtype=torch.int32)
    tail_start = lengths[:, None] // GBSA_COMPRESS_RATIO * GBSA_COMPRESS_RATIO
    tail = tail_start + torch.arange(GBSA_RESIDUAL_TOKENS, device=query.device, dtype=torch.int32)
    compact = torch.cat((group_ids.expand(num_queries, -1), tail.masked_fill(tail >= lengths[:, None], -1)), dim=1)
    table = torch.arange(num_queries * pages, device=query.device, dtype=torch.int32).reshape(num_queries, pages)
    requests = torch.arange(num_queries, device=query.device, dtype=torch.int32)
    qsa_gbsa_attention(
        query, key.contiguous(), value.contiguous(), compact, table, requests, lengths - 1, lengths, output
    )
    output.masked_fill_(lengths[:, None, None] == 0, 0)


def run_qsa_hisparse(
    layer: AscendQwen4ExpQSAAttention,
    metadata: AscendQSAHiSparseMetadata,
    indexer_metadata: QSAIndexerMetadataProtocol,
    selected: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> None:
    group = layer.index_group
    cache = cast(HiSparseCacheHandle, layer.hisparse_cache)
    num_tokens = metadata.num_actual_tokens
    kv_format = getattr(layer, "qsa_kv_format", QSAKVCacheFormat.BF16)
    c8 = kv_format is not QSAKVCacheFormat.BF16
    group.prepare_for_batch(0, metadata)
    resident, slots, num_written = cache.write_target(num_tokens, metadata.slot_mapping.shape[0])
    if num_written > 0:
        key_rows, value_rows = key[:num_written], value[:num_written]
        if c8:
            packed = pack_qsa_c8_rows(layer, key_rows, value_rows)
            store_view = resident.view(torch.uint8)
        else:
            packed = torch.cat((key_rows, value_rows), dim=-1).flatten(1)
            store_view = resident
        _store_qsa_cache_rows(store_view.unsqueeze(2), slots, packed)
    finish_hisparse_kv_update(cache, metadata)

    group_topk = layer.indexer.token_topk // GBSA_COMPRESS_RATIO
    compact = selected[:num_tokens, : group_topk + GBSA_RESIDUAL_TOKENS]
    num_decode_tokens = metadata.num_decode_tokens
    if num_decode_tokens:
        decode = slice(num_decode_tokens)
        logical = group.logical_topk_indices[decode]
        decode_indices = compact[decode]
        use_triton_indices = (
            getattr(layer, "_hisparse_triton_decode_indices", False)
            and not metadata.hisparse_for_capture
            and num_decode_tokens == num_tokens == metadata.num_input_tokens == metadata.num_decodes
        )
        if not use_triton_indices or not try_expand_qsa_decode_indices(decode_indices, logical, GBSA_COMPRESS_RATIO):
            logical.copy_(_expand_decode_indices(decode_indices))
        group.set_logical_topk_ready(0)
        physical = cache.swap_in(
            metadata.req_id_per_token[decode],
            block_table=cache.source_block_table,
            logical_topk_indices=logical,
            block_size=metadata.block_size,
            num_valid_rows=metadata.query_start_loc[-1:],
        )
        physical_cache = group.physical_kv_cache(0)
        decode_output = output[decode]
        if c8:
            lengths = attend_resolved_qsa_c8(
                layer,
                query[decode],
                physical_cache,
                physical,
                decode_output,
                allow_fused_gather=(
                    kv_format is QSAKVCacheFormat.INT8_C8
                    and not metadata.hisparse_for_capture
                    and num_decode_tokens == num_tokens == metadata.num_decodes
                ),
            )
            decode_output.masked_fill_(lengths[:, None, None] == 0, 0)
        else:
            _attend_resolved_rows(query[decode], physical_cache, physical, layer.num_kv_heads, decode_output)
    if num_decode_tokens == num_tokens:
        return

    prefill = slice(num_decode_tokens, num_tokens)
    # Split the registered Host tensor's row axis without copying its storage.
    host = cache.runtime.host_cache.unflatten(0, (-1, metadata.block_size))
    staged, table, requests = group.stage_prefill_rows(0, host, metadata)
    requests = requests[: num_tokens - num_decode_tokens]
    positions = indexer_metadata.logical_positions[prefill]
    lengths = indexer_metadata.seq_lens[metadata.num_decodes : metadata.num_reqs]
    if c8:
        attend_staged_qsa_c8(
            layer, query[prefill], staged, compact[prefill], table, requests, positions, lengths, output[prefill]
        )
        return
    keys, values = staged.unflatten(-1, (layer.num_kv_heads, 2 * layer.head_dim)).split(layer.head_dim, dim=-1)
    # Staging has already remapped the pages, including long prefill chunks.
    qsa_gbsa_attention(
        query[prefill],
        keys.contiguous(),
        values.contiguous(),
        compact[prefill],
        table,
        requests,
        positions,
        lengths,
        output[prefill],
    )
