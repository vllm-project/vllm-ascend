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

from .gbsa import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    prepare_qsa_gbsa_inputs,
    qsa_gbsa_attention,
    run_packed_qsa_gbsa,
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
    if layer.kv_cache_torch_dtype != torch.bfloat16:
        raise NotImplementedError("QSA HiSparse requires BF16 KV")
    rows = get_sparse_mla_index_group_max_rows(config)
    # The resolver also needs a slot for each token in the partial group.
    scratch = layer.topk_indices_buffer.new_empty((rows, layer.indexer.output_width))
    layer.index_group, _ = SparseMLAIndexGroupBuilder(scratch, rows).register_layer(
        True, config, row_width=layer.num_kv_heads * 2 * layer.head_dim, kv_cache_dtype=layer.kv_cache_dtype
    )
    layer.hisparse_cache = layer.index_group.cache(0)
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
) -> torch.Tensor:
    """Pack the resolver's BF16 token rows into pages for GBSA."""
    num_queries = query.shape[0]
    width = physical.shape[1]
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
    indices = physical.gather(1, order)
    counts = (lengths // GBSA_COMPRESS_RATIO).expand(num_kv_heads, -1).contiguous()
    cu_q = torch.arange(num_queries + 1, device=query.device, dtype=torch.int64)
    return run_packed_qsa_gbsa(query, packed, indices, counts, lengths, None, cu_q, output)


def attend_resident_qsa(
    query: torch.Tensor,
    resident: torch.Tensor,
    compact: torch.Tensor,
    block_table: torch.Tensor,
    request_states: torch.Tensor,
    inputs: QSAIndexerMetadataProtocol,
    num_reqs: int,
    num_kv_heads: int,
    output: torch.Tensor,
) -> torch.Tensor:
    # LI-v2 metadata uses batch order, while the connector indexes its table
    # by persistent request state. Translate only the active request rows.
    table = block_table.index_select(0, request_states[:num_reqs].long())
    groups, counts, visible, cu_q, source_table = prepare_qsa_gbsa_inputs(
        compact,
        inputs.logical_positions[: query.shape[0]],
        inputs.seq_lens[:num_reqs],
        inputs.token_to_req[: query.shape[0]],
        table,
        num_kv_heads,
    )
    return run_packed_qsa_gbsa(query, resident, groups, counts, visible, source_table, cu_q, output)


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
    group.prepare_for_batch(0, metadata)
    resident, slots, num_written = cache.write_target(num_tokens, metadata.slot_mapping.shape[0])
    if num_written > 0:
        packed = torch.cat((key[:num_written], value[:num_written]), dim=-1).flatten(1)
        _store_qsa_cache_rows(resident.unsqueeze(2), slots, packed)
    finish_hisparse_kv_update(cache, metadata)

    group_topk = layer.indexer.token_topk // GBSA_COMPRESS_RATIO
    compact = selected[:num_tokens, : group_topk + GBSA_RESIDUAL_TOKENS]
    num_decode_tokens = metadata.num_decode_tokens
    if num_decode_tokens:
        decode = slice(num_decode_tokens)
        decode_output = output[decode]
        # Replay resolves live residency before packing the selected physical rows.
        if (
            not metadata.hisparse_for_capture
            and num_decode_tokens == num_tokens
            and cache.all_context_pages_resident
            and resident.shape[1] == GBSA_PAGE_SIZE
        ):
            # Core binds the residency table and request states during cache initialization.
            lengths = attend_resident_qsa(
                query[decode],
                resident,
                compact,
                cast(torch.Tensor, cache.block_table),
                cast(torch.Tensor, cache.runtime.request_state_indices),
                indexer_metadata,
                metadata.num_reqs,
                layer.num_kv_heads,
                decode_output,
            )
        else:
            logical = group.logical_topk_indices[decode]
            logical.copy_(_expand_decode_indices(compact[decode]))
            group.set_logical_topk_ready(0)
            physical = cache.swap_in(
                metadata.req_id_per_token[decode],
                block_table=cache.source_block_table,
                logical_topk_indices=logical,
                block_size=metadata.block_size,
                num_valid_rows=metadata.query_start_loc[-1:],
            )
            lengths = _attend_resolved_rows(
                query[decode], group.physical_kv_cache(0), physical, layer.num_kv_heads, decode_output
            )
        decode_output.masked_fill_(lengths[:, None, None] == 0, 0)
    if num_decode_tokens == num_tokens:
        return

    prefill = slice(num_decode_tokens, num_tokens)
    # Split the registered Host tensor's row axis without copying its storage.
    host = cache.runtime.host_cache.unflatten(0, (-1, metadata.block_size))
    staged, table, requests = group.stage_prefill_rows(0, host, metadata)
    keys, values = staged.unflatten(-1, (layer.num_kv_heads, 2 * layer.head_dim)).split(layer.head_dim, dim=-1)
    # Staging has already remapped the pages, including long prefill chunks.
    qsa_gbsa_attention(
        query[prefill],
        keys.contiguous(),
        values.contiguous(),
        compact[prefill],
        table,
        requests[: num_tokens - num_decode_tokens],
        indexer_metadata.logical_positions[prefill],
        indexer_metadata.seq_lens[metadata.num_decodes : metadata.num_reqs],
        output[prefill],
    )
