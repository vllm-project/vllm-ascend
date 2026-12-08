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
from vllm_ascend.ops.triton.qwen4_exp.qsa import expand_qsa_decode_indices

from .gbsa import GBSA_COMPRESS_RATIO, GBSA_PAGE_SIZE, GBSA_RESIDUAL_TOKENS, qsa_gbsa_attention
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
    layer.hisparse_cache.runtime._ascend_compact_attention_rows = True
    layer.attn_backend = AscendQSAHiSparseBackend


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
    *,
    lengths: torch.Tensor | None = None,
) -> None:
    """Attend to the selected BF16 KV rows."""
    num_queries, _, dim = query.shape
    width = physical.shape[1]
    pages = (width + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE
    # Physical IDs include inter-block gaps in the hot cache's row space.
    blocks, block_size, _ = packed.shape
    row_stride = packed.stride(1)
    num_rows = (blocks - 1) * (packed.stride(0) // row_stride) + block_size
    dense_decode = query.device.type == "npu" and lengths is not None
    if lengths is None:
        # The eager resident lookup preserves holes. Keep the order of groups
        # and their causal tail when moving invalid rows to the end.
        physical = physical.masked_fill(physical >= num_rows, -1)
        valid = physical >= 0
        lengths = valid.sum(dim=1, dtype=torch.int32)
        lanes = torch.arange(width, device=physical.device, dtype=torch.float32)
        order = torch.where(valid, lanes, lanes + width).argsort(dim=1)
        physical = physical.gather(1, order)
    indices = torch.nn.functional.pad(physical, (0, pages * GBSA_PAGE_SIZE - width), value=-1)
    rows = packed.as_strided((num_rows, num_kv_heads, 2 * dim), (row_stride, 2 * dim, 1))
    if dense_decode:
        # Keep masked lanes away from unmapped storage, which may contain NaNs.
        # Empty rows are cleared after attention.
        source_indices = torch.where(indices < 0, indices[:, :1].clamp_min(0), indices)
    else:
        source_indices = indices.clamp_min(0)
    selected = rows.index_select(0, source_indices.long().flatten())

    if dense_decode:
        # The resolver has already packed full groups and their causal tail into a dense prefix.
        offsets = torch.arange(pages * GBSA_PAGE_SIZE, dtype=lengths.dtype, device=query.device)
        mask = offsets[None, None, None, :] >= lengths[:, None, None, None]
        key, value = selected.view(num_queries, -1, num_kv_heads, 2 * dim).transpose(1, 2).split(dim, dim=-1)

        result, _ = torch_npu.npu_fused_infer_attention_score(
            query.unsqueeze(2).contiguous(),
            key.contiguous(),
            value.contiguous(),
            num_heads=query.shape[1],
            num_key_value_heads=num_kv_heads,
            input_layout="BNSD",
            scale=dim**-0.5,
            atten_mask=mask,
        )
        output.copy_(result.squeeze(2)).masked_fill_(lengths[:, None, None] == 0, 0)
        return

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
        lengths = None
        if (
            num_decode_tokens == num_tokens
            and not metadata.hisparse_for_capture
            and cache.all_context_pages_resident
            and resident.shape[1] == GBSA_PAGE_SIZE
        ):
            logical = _expand_decode_indices(compact[decode])
            # The resident table is indexed by persistent request state, not batch order.
            block_table = cast(torch.Tensor, cache.block_table)
            request_states = cast(torch.Tensor, cache.runtime.request_state_indices)
            states = request_states.index_select(0, metadata.req_id_per_token[decode].long())
            block_size = resident.shape[1]
            logical_pages = logical // block_size
            page_indices = logical_pages.clamp(0, block_table.shape[1] - 1).long()
            state_rows = states.clamp_min(0).long()
            pages = block_table[state_rows[:, None], page_indices]
            physical = pages * (resident.stride(0) // resident.stride(1)) + logical.remainder(block_size)
            # Core reserves resident block zero for unmapped pages.
            valid = (states[:, None] >= 0) & (pages > 0) & (logical_pages < block_table.shape[1]) & (logical >= 0)
            physical.masked_fill_(~valid, -1)
            packed = resident
        else:
            logical_topk = group.logical_topk_indices[decode]
            if compact.device.type == "npu":
                expand_qsa_decode_indices(compact[decode], logical_topk, GBSA_COMPRESS_RATIO)
            else:
                logical_topk.copy_(_expand_decode_indices(compact[decode]))
            group.set_logical_topk_ready(0)
            physical, lengths = cache.swap_in(
                metadata.req_id_per_token[decode],
                block_table=cache.source_block_table,
                logical_topk_indices=logical_topk,
                block_size=metadata.block_size,
                num_valid_rows=metadata.query_start_loc[-1:],
                return_valid_counts=True,
            )
            packed = group.physical_kv_cache(0)
        _attend_resolved_rows(query[decode], packed, physical, layer.num_kv_heads, output[decode], lengths=lengths)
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
