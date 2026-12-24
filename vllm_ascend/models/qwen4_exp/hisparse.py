# SPDX-License-Identifier: Apache-2.0
"""Run QSA over KV pages managed by the HiSparse connector."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
import torch_npu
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
from vllm_ascend.hisparse.backend import packed_cache_row_capacity
from vllm_ascend.ops.triton.qwen4_exp.qsa_hisparse import expand_qsa_decode_indices
from vllm_ascend.utils import vllm_version_is

from .c8_formats import QSAKVCacheFormat, layer_kv_format, qsa_c8_row_width
from .cache_config import qsa_cold_range, qsa_lru_groups, qsa_resident_max_len
from .gbsa import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS, qsa_gbsa_attention
from .hisparse_c8 import (
    ResidentQsaBatch,
    attend_resident_qsa_c8,
    attend_resolved_qsa_c8,
    attend_staged_qsa_c8,
    bind_resident_qsa_c8,
    pack_qsa_c8_rows,
    prepare_resident_qsa_c8,
    store_resident_qsa_c8,
)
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
    resident_batch: ResidentQsaBatch | None = None
    offload_batch: object | None = None


class AscendQSAHiSparseMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    reorder_batch_threshold: int
    supports_update_block_table = False
    supports_draft_decode_metadata_update = False

    def __init__(
        self, kv_cache_spec: AttentionSpec, layer_names: list[str], vllm_config: VllmConfig, device: torch.device
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._resident = qsa_resident_max_len(vllm_config) is not None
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
        if num_prefills and not self._resident:
            from vllm.v1.hisparse.runtime import hisparse_staging_block_capacity

            # The V2 metadata builder supplies a CPU upper bound for every batch.
            lengths = cast(torch.Tensor, common.seq_lens_cpu_upper_bound)
            prefill = AscendHiSparsePrefillMetadata(
                build_hisparse_prefill_staging_plan(
                    common.block_table_tensor[num_decodes:],
                    common.seq_lens[num_decodes:],
                    block_size,
                    hisparse_staging_block_capacity(lengths[num_decodes:], block_size),
                    first_request=num_decodes,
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
    kv_format = layer_kv_format(layer)
    limit = qsa_resident_max_len(config)
    if limit is not None and not kv_format.is_mx:
        raise ValueError("Resident HiSparse QSA requires MXFP8 C8 or MXFP4 C4")
    if limit is not None:
        layer._resident_qsa_limit = limit
        cold = qsa_cold_range(config)
        if cold[1]:
            layer._qsa_cold_range = cold
            layer._qsa_lru_groups = qsa_lru_groups(config)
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
    scratch = layer.topk_indices_buffer.new_empty((rows, layer.indexer.token_topk + GBSA_RESIDUAL_TOKENS))
    layer.index_group, _ = SparseMLAIndexGroupBuilder(scratch, rows).register_layer(
        True, config, row_width=row_width, kv_cache_dtype=cache_dtype
    )
    layer.indexer.hisparse_enabled = True
    layer.hisparse_cache = layer.index_group.cache(0)
    if kv_format is QSAKVCacheFormat.BF16:
        # C8 needs fixed group and tail slots until native pages are packed.
        layer.hisparse_cache.runtime._ascend_compact_attention_rows = True
    layer.attn_backend = AscendQSAHiSparseBackend


def _order_mxfp8_decode_groups(compact: torch.Tensor) -> torch.Tensor:
    """Match ordinary GBSA's logical group order before packing private pages."""
    groups = compact[:, :-GBSA_RESIDUAL_TOKENS]
    tail = compact[:, -GBSA_RESIDUAL_TOKENS:]
    sentinel = torch.iinfo(groups.dtype).max
    ordered = groups.masked_fill(groups < 0, sentinel).sort(dim=-1).values
    return torch.cat((ordered.masked_fill(ordered == sentinel, -1), tail), dim=1)


def _expand_decode_indices(compact: torch.Tensor) -> torch.Tensor:
    groups = compact[:, :-GBSA_RESIDUAL_TOKENS].unsqueeze(-1)
    offsets = torch.arange(GBSA_COMPRESS_RATIO, device=compact.device, dtype=compact.dtype)
    tokens = groups * GBSA_COMPRESS_RATIO + offsets
    tokens.masked_fill_(groups < 0, -1)
    return torch.cat((tokens.flatten(1), compact[:, -GBSA_RESIDUAL_TOKENS:]), dim=1)


def _attend_resolved_rows(
    query: torch.Tensor,
    packed: torch.Tensor,
    physical: torch.Tensor,
    num_kv_heads: int,
    output: torch.Tensor,
) -> None:
    """Attend to in-bounds rows compacted by the resolver, followed by -1 padding."""
    num_queries, _, dim = query.shape
    num_rows = packed_cache_row_capacity(packed)
    rows = packed.as_strided((num_rows, num_kv_heads, 2 * dim), (packed.stride(1), 2 * dim, 1))
    invalid = physical < 0
    fallback = physical[:, :1]

    # Keep masked lanes away from unmapped storage, which may contain NaNs.
    source_indices = torch.where(invalid, fallback.clamp_min(0), physical)
    selected = rows.index_select(0, source_indices.long().flatten())
    key, value = selected.view(num_queries, -1, num_kv_heads, 2 * dim).transpose(1, 2).split(dim, dim=-1)

    empty = fallback < 0
    result, _ = torch_npu.npu_fused_infer_attention_score(
        query.unsqueeze(2).contiguous(),
        key.contiguous(),
        value.contiguous(),
        num_heads=query.shape[1],
        num_key_value_heads=key.shape[1],
        input_layout="BNSD",
        scale=query.shape[-1] ** -0.5,
        atten_mask=invalid[:, None, None, :],
    )
    output.copy_(result.squeeze(2)).masked_fill_(empty[:, :, None], 0)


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
    """Write new rows, resolve decode selections, and stage any remaining prefill requests."""
    group = layer.index_group
    cache = cast(HiSparseCacheHandle, layer.hisparse_cache)
    num_tokens = metadata.num_actual_tokens
    kv_format = layer_kv_format(layer)
    c8 = kv_format is not QSAKVCacheFormat.BF16
    group.prepare_for_batch(0, metadata)
    limit = getattr(layer, "_resident_qsa_limit", None)
    if limit is not None:
        if cache.view is None or cache.block_table is None or cache.slot_mapping is None:
            raise RuntimeError("Resident QSA needs a bound HiSparse device group")
        if getattr(layer, "_qsa_cold_range", None) is not None:
            from .hisparse_offload import run_offload

            run_offload(layer, cache, metadata, indexer_metadata, selected, query, key, value, output)
            return
        native = getattr(layer, "_resident_qsa_c8", None)
        if (
            native is None
            or native.pages is not cache.block_table
            or getattr(layer, "_resident_qsa_storage", None) is not cache.view.cache
        ):
            native = bind_resident_qsa_c8(layer, cache.view.cache, cache.block_table, limit)
            layer._resident_qsa_c8 = native
            layer._resident_qsa_storage = cache.view.cache
        if metadata.resident_batch is None:
            states = cache.runtime.request_state_indices
            if states is None:
                raise RuntimeError("Resident QSA requires HiSparse request state indices")
            forward = getattr(cache, "forward", None)
            metadata.resident_batch = prepare_resident_qsa_c8(
                native,
                metadata,
                indexer_metadata,
                states,
                cache.slot_mapping[getattr(forward, "token_offset", 0) :],
                request_offset=getattr(forward, "request_offset", 0),
            )
        batch = metadata.resident_batch
        store_resident_qsa_c8(layer, native, batch.slots, key, value)
        width = layer.indexer.token_topk // GBSA_COMPRESS_RATIO + GBSA_RESIDUAL_TOKENS
        attend_resident_qsa_c8(
            layer, native, batch, selected[:num_tokens, :width], query[:num_tokens], output[:num_tokens]
        )
        return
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
        # GBSA sorts full groups on tiles of at least 32 lanes. After
        # packing private pages the original logical IDs are no longer available.
        if kv_format is QSAKVCacheFormat.MXFP8_C8 and group_topk > 16:
            decode_indices = _order_mxfp8_decode_groups(decode_indices)
        if compact.device.type == "npu":
            expand_qsa_decode_indices(decode_indices, logical, GBSA_COMPRESS_RATIO)
        else:
            logical.copy_(_expand_decode_indices(decode_indices))
        group.set_logical_topk_ready(0)
        if vllm_version_is("0.35.0"):
            resolve_residency = cache.swap_in
            host_block_table = cache.source_block_table
        else:
            resolve_residency = cache.resolve_residency
            host_block_table = cache.host_block_table
        physical = resolve_residency(
            metadata.req_id_per_token[decode],
            block_table=host_block_table,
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
                    kv_format is QSAKVCacheFormat.MXFP8_C8
                    or (
                        kv_format is QSAKVCacheFormat.INT8_C8
                        and not metadata.hisparse_for_capture
                        and num_decode_tokens == num_tokens == metadata.num_decodes
                    )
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
