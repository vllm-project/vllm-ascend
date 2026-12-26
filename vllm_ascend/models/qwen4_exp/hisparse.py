# SPDX-License-Identifier: Apache-2.0
"""Run QSA over KV pages managed by the HiSparse connector."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast

import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group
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

from vllm_ascend.attention.context_parallel.common_cp import get_cp_max_num_reqs
from vllm_ascend.attention.sfa_hisparse import (
    AscendHiSparsePrefillMetadata,
    build_hisparse_prefill_staging_plan,
    finish_hisparse_kv_update,
)
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata, has_requests_to_run_as_prefill
from vllm_ascend.hisparse.backend import packed_cache_row_capacity
from vllm_ascend.hisparse.pcp import prepare_pcp_query_metadata, prepare_pcp_query_states
from vllm_ascend.ops.triton.qwen4_exp.qsa_hisparse import expand_qsa_decode_indices
from vllm_ascend.utils import vllm_version_is

from .gbsa import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS, qsa_gbsa_attention
from .lightning_indexer import QSAIndexerMetadataProtocol
from .qsa import AscendQSABackend, AscendQwen4ExpQSAAttention, _qsa_metadata_options, _store_qsa_cache_rows


@dataclass
class AscendQSAHiSparseMetadata(Qwen4ExpQSAMetadata):
    num_reqs: int
    num_decodes: int
    num_decode_tokens: int
    num_input_tokens: int
    block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    prefill: AscendHiSparsePrefillMetadata | None
    hisparse_for_capture: bool = False
    pcp_has_global_prefill: bool = False
    hisparse_num_write_tokens: int | None = None
    hisparse_request_state_indices: torch.Tensor | None = None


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
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        if self.pcp_size > 1:
            self.pcp_request_states = torch.empty(get_cp_max_num_reqs(vllm_config), dtype=torch.int32, device=device)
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
        common = cast(AscendCommonAttentionMetadata, common_attn_metadata)
        pcp_context = common.pcp_context
        full_graph, _ = _qsa_metadata_options.get()
        if pcp_context is not None and (full_graph or common.graph_pad_size >= 0):
            # A cached live-token mapping can be shorter than the padded graph input.
            common = common.replace(num_actual_tokens=common.num_input_tokens, _token_to_req_indices_cache=None)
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
                    first_request=num_decodes,
                )
            )
        metadata = AscendQSAHiSparseMetadata(
            **vars(metadata),
            num_reqs=common.num_reqs,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_input_tokens=common.num_input_tokens,
            block_size=block_size,
            req_id_per_token=common.token_to_req_indices(self.token_to_req_buffer),
            query_start_loc=common.query_start_loc,
            prefill=prefill,
        )
        if pcp_context is not None:
            metadata.pcp_has_global_prefill = has_requests_to_run_as_prefill(pcp_context.global_batch)
            # HiSparse excludes DCP, so PCP shards decode requests as well as prefill.
            prepare_pcp_query_metadata(
                metadata, self.pcp_request_states, pcp_context.local_request_state_indices, self.pcp_size
            )
        return metadata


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
    scratch = layer.topk_indices_buffer.new_empty((rows, layer.indexer.token_topk + GBSA_RESIDUAL_TOKENS))
    layer.index_group, _ = SparseMLAIndexGroupBuilder(scratch, rows).register_layer(
        True, config, row_width=layer.num_kv_heads * 2 * layer.head_dim, kv_cache_dtype=layer.kv_cache_dtype
    )
    layer.indexer.hisparse_enabled = True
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
    group = layer.index_group
    cache = cast(HiSparseCacheHandle, layer.hisparse_cache)
    num_tokens = metadata.num_actual_tokens
    group.prepare_for_batch(0, metadata)
    expected_rows = metadata.hisparse_num_write_tokens
    if expected_rows is None:
        resident, slots, num_written = cache.write_target(num_tokens, metadata.slot_mapping.shape[0])
        if num_written:
            packed = torch.cat((key[:num_written], value[:num_written]), dim=-1).flatten(1)
    else:
        prepare_pcp_query_states(cache, metadata)
        local = torch.cat((key, value), dim=-1).flatten(1)
        packed = get_pcp_group().all_gather(local.contiguous(), dim=0)
        # Truncating gathered rows would shift the next rank's KV slots.
        assert cache.view is not None and cache.slot_mapping is not None
        if packed.size(0) != expected_rows or cache.slot_mapping.size(0) < expected_rows:
            raise ValueError(
                f"QSA PCP expected {expected_rows} KV rows, "
                f"got {packed.size(0)} gathered rows and {cache.slot_mapping.size(0)} slots"
            )
        num_written = expected_rows
        resident, slots = cache.view.cache, cache.slot_mapping[:num_written]
    if num_written:
        _store_qsa_cache_rows(resident.unsqueeze(2), slots, packed)
    finish_hisparse_kv_update(cache, metadata)

    group_topk = layer.indexer.token_topk // GBSA_COMPRESS_RATIO
    compact = selected[:num_tokens, : group_topk + GBSA_RESIDUAL_TOKENS]
    num_decode_tokens = metadata.num_decode_tokens
    if num_decode_tokens:
        decode = slice(num_decode_tokens)
        logical = group.logical_topk_indices[decode]
        if compact.device.type == "npu":
            expand_qsa_decode_indices(compact[decode], logical, GBSA_COMPRESS_RATIO)
        else:
            logical.copy_(_expand_decode_indices(compact[decode]))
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
        packed = group.physical_kv_cache(0)
        _attend_resolved_rows(query[decode], packed, physical, layer.num_kv_heads, output[decode])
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
