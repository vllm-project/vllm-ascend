# SPDX-License-Identifier: Apache-2.0
"""Run QSA over KV pages managed by the HiSparse connector."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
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
from vllm_ascend.hisparse.cache_ops import packed_cache_row_capacity
from vllm_ascend.ops.triton.qwen4_exp.qsa import expand_qsa_decode_indices
from vllm_ascend.ops.triton.qwen4_exp.qsa_resident import gather_resident_qsa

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


def configure_qsa_resident_decode_graph(config: VllmConfig) -> bool:
    """Configure the QSA layers after the runner resolves the graph mode."""
    parallel = config.parallel_config
    supported = (
        config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        and parallel.data_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and config.speculative_config is None
        and config.kv_transfer_config is not None
        and config.kv_transfer_config.kv_connector == "HiSparseConnector"
        and get_ascend_device_type() == AscendDeviceType.A3
    )
    enabled = False
    for layer in config.compilation_config.static_forward_context.values():
        if (
            isinstance(layer, AscendQwen4ExpQSAAttention)
            and (cache := getattr(layer, "hisparse_cache", None)) is not None
        ):
            cache.runtime._ascend_resident_decode_graph = supported
            enabled |= supported
    return enabled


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


def _attend_npu_kv(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    invalid: torch.Tensor,
    empty: torch.Tensor,
    output: torch.Tensor,
) -> None:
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


def _attend_resolved_rows(
    query: torch.Tensor,
    packed: torch.Tensor,
    physical: torch.Tensor,
    num_kv_heads: int,
    output: torch.Tensor,
    *,
    compact_rows: bool = False,
) -> None:
    """Attend to the selected BF16 KV rows."""
    num_queries, _, dim = query.shape
    width = physical.shape[1]
    num_rows = packed_cache_row_capacity(packed)
    rows = packed.as_strided((num_rows, num_kv_heads, 2 * dim), (packed.stride(1), 2 * dim, 1))
    if query.device.type == "npu":
        invalid = physical < 0
        if compact_rows:
            fallback = physical[:, :1]
        else:
            invalid = invalid | (physical >= num_rows)
            fallback = physical.masked_fill(invalid, -1).amax(dim=1, keepdim=True)

        # Keep masked lanes away from unmapped storage, which may contain NaNs.
        source_indices = torch.where(invalid, fallback.clamp_min(0), physical)
        selected = rows.index_select(0, source_indices.long().flatten())
        key, value = selected.view(num_queries, -1, num_kv_heads, 2 * dim).transpose(1, 2).split(dim, dim=-1)

        _attend_npu_kv(query, key, value, invalid, fallback < 0, output)
        return

    physical = physical.masked_fill(physical >= num_rows, -1)
    valid = physical >= 0
    lengths = valid.sum(dim=1, dtype=torch.int32)
    if not compact_rows:
        # GBSA expects a dense prefix in group and causal-tail order.
        lanes = torch.arange(width, device=physical.device, dtype=torch.float32)
        order = torch.where(valid, lanes, lanes + width).argsort(dim=1)
        physical = physical.gather(1, order)
    pages = (width + GBSA_PAGE_SIZE - 1) // GBSA_PAGE_SIZE
    indices = torch.nn.functional.pad(physical, (0, pages * GBSA_PAGE_SIZE - width), value=-1)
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
    group.prepare_for_batch(0, metadata)
    resident, slots, num_written = cache.write_target(num_tokens, metadata.slot_mapping.shape[0])
    if num_written > 0:
        packed = torch.cat((key[:num_written], value[:num_written]), dim=-1).flatten(1)
        _store_qsa_cache_rows(resident.unsqueeze(2), slots, packed)
    finish_hisparse_kv_update(cache, metadata)

    group_topk = layer.indexer.token_topk // GBSA_COMPRESS_RATIO
    compact = selected[:num_tokens, : group_topk + GBSA_RESIDUAL_TOKENS]
    num_decode_tokens = metadata.num_decode_tokens
    if (
        getattr(cache.runtime, "_ascend_resident_decode_graph", False)
        and num_decode_tokens > 0
        and num_decode_tokens == num_tokens
        and (metadata.hisparse_for_capture or cache.all_context_pages_resident)
    ):
        keys, values, invalid = gather_resident_qsa(
            resident,
            compact,
            cast(torch.Tensor, cache.block_table),
            cast(torch.Tensor, cache.runtime.request_state_indices),
            metadata.req_id_per_token[:num_decode_tokens],
            metadata.query_start_loc[-1:],
            layer.head_dim,
            GBSA_COMPRESS_RATIO,
        )
        _attend_npu_kv(query[:num_tokens], keys, values, invalid, invalid.all(1, keepdim=True), output[:num_tokens])
        return
    if num_decode_tokens:
        decode = slice(num_decode_tokens)
        logical = group.logical_topk_indices[decode]
        if compact.device.type == "npu":
            expand_qsa_decode_indices(compact[decode], logical, GBSA_COMPRESS_RATIO)
        else:
            logical.copy_(_expand_decode_indices(compact[decode]))
        resident_decode = (
            num_decode_tokens == num_tokens and not metadata.hisparse_for_capture and cache.all_context_pages_resident
        )
        if resident_decode:
            # The resident table uses persistent request state and the resident page size.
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
            group.set_logical_topk_ready(0)
            physical = cache.swap_in(
                metadata.req_id_per_token[decode],
                block_table=cache.source_block_table,
                logical_topk_indices=logical,
                block_size=metadata.block_size,
                num_valid_rows=metadata.query_start_loc[-1:],
            )
            packed = group.physical_kv_cache(0)
        _attend_resolved_rows(
            query[decode], packed, physical, layer.num_kv_heads, output[decode], compact_rows=not resident_decode
        )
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
