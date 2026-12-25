# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse MLA with Ling CSA rotary coordinates and strided hybrid cache pages."""

from dataclasses import dataclass

import torch
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import CommonAttentionMetadata

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.sfa_v1 import AscendSFABackend, AscendSFAImpl, AscendSFAMetadata, AscendSFAMetadataBuilder
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.bailing_moe_v3 import (
    DSPARK_GRAPH_QUERY_LEN,
    DSPARK_GRAPH_SEQ_LENS,
    use_ling_dspark_dual_graph,
    use_ling_dspark_graph,
)


class BailingSFABackend(AscendSFABackend):
    """Selected explicitly by the Ling CSA layer, without changing platform dispatch."""

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls():
        return BailingSFAImpl

    @staticmethod
    def get_builder_cls():
        return BailingSFAMetadataBuilder


@dataclass
class BailingSFAMetadata(AscendSFAMetadata):
    indexer_cos: torch.Tensor | None = None
    indexer_sin: torch.Tensor | None = None
    query_start_loc_cpu: torch.Tensor | None = None
    indexer_max_seq_len: int = 0
    prefill_gather_pages: int | None = None
    dspark_graph: bool = False
    grouped_prefill: bool = False


def _get_indexer_max_seq_len(common: CommonAttentionMetadata, graph_capture: bool) -> int:
    """Bound prefill scoring by live sequences, including cached prefixes."""
    max_seq_len = getattr(common, "max_seq_len", 0)
    if graph_capture or getattr(common, "max_query_len", 1) <= 1 or not common.num_reqs:
        return max_seq_len

    # Hybrid MRv2 can supply the model limit even for a short chunk. The
    # scheduler's CPU upper bound includes previous chunks without a device sync.
    upper = getattr(common, "seq_lens_cpu_upper_bound", None)
    if upper is None or not upper.is_cpu or upper.numel() < common.num_reqs:
        return max_seq_len
    batch_max = upper[: common.num_reqs].max().item()
    return batch_max if 0 < batch_max < max_seq_len else max_seq_len


def _gather_strided_sfa_cache(
    kv_cache: tuple[torch.Tensor, ...],
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    capacity: int | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Gather the live PA pages without copying the entire hybrid cache pool."""
    from vllm_ascend.models.bailing_moe_v3.csa_cache import try_gather_strided_prefill

    key, rope = kv_cache[:2]
    page_size = key.shape[1]
    capacity = block_table.numel() if capacity is None else capacity
    local_key = key.new_empty((capacity, *key.shape[1:]))
    local_rope = rope.new_empty((capacity, *rope.shape[1:]))
    if block_table.shape[0] == 1 and seq_lens.numel() == 1 and seq_lens.dtype == torch.int32:
        local_table = block_table.new_empty(block_table.shape)
        if try_gather_strided_prefill(
            key, rope, block_table, seq_lens, local_key, local_rope, local=local_table
        ):
            return (local_key, local_rope), local_table
    # Allocate by the graph's table capacity, but copy only the live pages.
    # Device-side prefix sums keep the mapping current after graph replay.
    pages = (seq_lens.to(torch.int32) + page_size - 1) // page_size
    offsets = torch.cat((pages.new_zeros(1), pages.cumsum(0, dtype=torch.int32)))
    columns = torch.arange(block_table.shape[1], dtype=torch.int32, device=key.device)
    local_table = offsets[:-1, None] + columns
    if not try_gather_strided_prefill(key, rope, block_table, offsets, local_key, local_rope):
        raise RuntimeError("Strided Bailing SFA requires a supported MLA page gather.")
    return (local_key, local_rope), local_table


def _gather_csa_decode(
    kv_cache: tuple[torch.Tensor, ...], block_table: torch.Tensor, indices: torch.Tensor
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack selected rows of equal-width requests as independent one-token queries.

    A strided 1M context would reserve over 1 GiB per request if a graph
    allocated the full PA capacity. A decode needs at most 2,051 tokens.
    The resulting dense pages still feed the normal sparse attention op.
    """
    key, rope = kv_cache[:2]
    page_size = key.shape[1]
    batch, _, width = indices.shape
    requests = block_table.shape[0]
    if not requests or batch % requests:
        raise ValueError("Ling CSA decode requires equal numbers of queries per request.")
    pages = cdiv(width, page_size)
    # Fold each request's query rows together instead of expanding its 1M
    # page table. Restore the original query order before packing the KV.
    valid = (indices[:, 0] >= 0) & (indices[:, 0] < block_table.shape[1] * page_size)
    logical = indices[:, 0].masked_fill(~valid, 0).long()
    columns = (logical // page_size).reshape(requests, -1)
    blocks = block_table.gather(1, columns).reshape_as(logical)
    valid &= (blocks > 0) & (blocks < key.shape[0])
    blocks = blocks.masked_fill(~valid, 0).long()
    rows = logical % page_size

    def gather(cache: torch.Tensor) -> torch.Tensor:
        dim = cache.shape[-1]
        if cache.stride(0) % dim or cache.stride(1) != dim or cache.stride(-1) != 1:
            raise ValueError("Ling CSA decode requires row-aligned component-major pages.")
        stride = cache.stride(0) // dim
        storage = cache.as_strided(((cache.shape[0] - 1) * stride + page_size, dim), (dim, 1))
        slots = blocks * stride + rows
        slots = torch.nn.functional.pad(slots, (0, pages * page_size - width))
        return storage.index_select(0, slots.flatten()).view(batch * pages, page_size, 1, dim)

    local_table = torch.arange(batch * pages, dtype=torch.int32, device=key.device).view(batch, pages)
    local_indices = torch.arange(width, dtype=torch.int32, device=key.device).expand(batch, -1)
    local_indices = local_indices.masked_fill(~valid, -1).unsqueeze(1)
    return (gather(key), gather(rope)), local_table, local_indices, valid.sum(dim=1, dtype=torch.int32)


class BailingSFAMetadataBuilder(AscendSFAMetadataBuilder):
    # The graph manager sets this on the worker's own builders for both
    # warmup and capture. The dummy batch has no historical context.
    dspark_capture_max_seq_len = DSPARK_GRAPH_SEQ_LENS[0]

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, metadata_cls=BailingSFAMetadata)
        layers = vllm_config.compilation_config.static_forward_context
        layer = layers[layer_names[0]]
        self.bailing_rotary_emb = layer.impl.rotary_emb
        if any(layers[name].impl.rotary_emb is not self.bailing_rotary_emb for name in layer_names):
            raise ValueError("Bailing MLA layers in one attention group must share their rotary embedding")
        self.indexer_rotary_cache: torch.Tensor | None = None
        if self.use_pcp:
            raise NotImplementedError("Bailing SFA M-RoPE currently requires prefill_context_parallel_size=1")
        if self.bailing_rotary_emb.rotary_dim != layer.qk_rope_head_dim:
            raise ValueError("Bailing SFA rotary dimension must match qk_rope_head_dim")
        # Keep the addresses stable across graph replays.
        shape = (vllm_config.scheduler_config.max_num_batched_tokens, 1, 1, layer.qk_rope_head_dim)
        self.cos_cache = torch.empty(shape, dtype=self.bailing_rotary_emb.cos_sin_cache.dtype, device=device)
        self.sin_cache = torch.empty_like(self.cos_cache)
        if self.bailing_rotary_emb.scaling_factor is None:
            # Plain Ling CSA rotates index keys and queries in FP32 before
            # quantization. Recompute frequencies before the MLA cache's
            # BF16 rounding, once for the entire attention group.
            with torch.device(device):
                self.indexer_rotary_cache = self.bailing_rotary_emb._compute_cos_sin_cache()
            self.indexer_cos_cache = torch.empty((shape[0], shape[-1] // 2), dtype=torch.float32, device=device)
            self.indexer_sin_cache = torch.empty_like(self.indexer_cos_cache)

    def _get_rotary(self, positions, num_input_tokens, draft_index):
        input_positions = positions[..., :num_input_tokens].long()
        cos, sin = self.bailing_rotary_emb.select_cos_sin(input_positions)
        # SFA expects both halves of the head, with singleton batch and head axes.
        cos = torch.cat((cos, cos), dim=-1)[:, None, None, :]
        sin = torch.cat((sin, sin), dim=-1)[:, None, None, :]
        if draft_index is None:
            cos = self.cos_cache[:num_input_tokens].copy_(cos)
            sin = self.sin_cache[:num_input_tokens].copy_(sin)
        return input_positions, cos, sin

    def build_for_cudagraph_capture(self, common_attn_metadata, **kwargs):
        meta = super().build_for_cudagraph_capture(common_attn_metadata, **kwargs)
        if not use_ling_dspark_graph(self.vllm_config):
            return meta
        requests = common_attn_metadata.num_reqs
        width = meta.max_query_len
        dual = use_ling_dspark_dual_graph(self.vllm_config)
        if (
            not 1 <= requests <= self.vllm_config.scheduler_config.max_num_seqs
            or not (width == DSPARK_GRAPH_QUERY_LEN or (dual and width == 1))
            or meta.num_input_tokens != requests * width
            or meta.query_start_loc_cpu[: requests + 1].tolist() != list(range(0, meta.num_input_tokens + 1, width))
            or meta.block_table.shape[0] != requests
            or meta.block_table.shape[1] * meta.block_size < self.vllm_config.model_config.max_model_len
        ):
            raise ValueError("Ling DSpark capture requires uniform verification blocks and a full KV table per request")
        # The capture batch is shorter than real contexts. Replay is bounded at dispatch.
        meta.indexer_max_seq_len = self.dspark_capture_max_seq_len
        meta.prefill_gather_pages = None
        meta.dspark_graph = True
        return meta

    def _build(self, common_attn_metadata, draft_index=None, pcp_context=None):
        metadata = super()._build(common_attn_metadata, draft_index, pcp_context)
        num_input_tokens = metadata.num_input_tokens
        if self.indexer_rotary_cache is None:
            # YaRN uses the main attention's rotary precision.
            metadata.indexer_cos, metadata.indexer_sin = metadata.cos, metadata.sin
        else:
            cos, sin = self.bailing_rotary_emb.select_cos_sin(metadata.positions, self.indexer_rotary_cache)
            if draft_index is None:
                cos = self.indexer_cos_cache[:num_input_tokens].copy_(cos)
                sin = self.indexer_sin_cache[:num_input_tokens].copy_(sin)
            metadata.indexer_cos, metadata.indexer_sin = cos, sin

        metadata.query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        # Only uniform decode is captured. The bound is used by eager prefill only.
        metadata.indexer_max_seq_len = _get_indexer_max_seq_len(common_attn_metadata, graph_capture=False)
        if metadata.max_query_len > 1:
            num_reqs = common_attn_metadata.num_reqs
            block_size = metadata.block_size
            block_table = metadata.block_table
            # Mixed/prefill batches execute eagerly. Count the historical
            # pages per request instead of reserving batch * max_model_len.
            upper = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
            if upper is not None and upper.is_cpu and upper.numel() >= num_reqs:
                pages = (upper[:num_reqs].to(torch.int64) + block_size - 1) // block_size
                metadata.prefill_gather_pages = max(1, int(pages.clamp(0, block_table.shape[1]).sum()))
        return metadata


class BailingSFAImpl(AscendSFAImpl):
    def __init__(self, *args, **kwargs):
        if get_ascend_config().sparse_kv_offload_config.enabled:
            raise NotImplementedError("Ling CSA requires device-resident KV cache")
        self.rotary_emb = kwargs["rotary_emb"]
        if not callable(getattr(self.rotary_emb, "select_cos_sin", None)):
            raise NotImplementedError("Ling CSA requires Bailing M-RoPE with mrope_section")
        super().__init__(*args, **kwargs)

    def _fused_preprocess_type(self):
        # The indexer needs the unquantized normalized query.
        return None

    def exec_kv(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        key, rope = kv_cache[:2]
        attn_metadata.grouped_prefill = False
        if (
            self.enable_sparse_sfa_c8
            or self.enable_sparse_sfa_turboquant
            or (key.is_contiguous() and rope.is_contiguous())
        ):
            return super().exec_kv(kv_no_split, cos, sin, kv_cache, slots, attn_metadata)
        # The native KV op materializes strided arguments. Normalize only
        # the incoming rows, then scatter them back to the actual slots.
        count = kv_no_split.shape[0]
        # A single causal suffix on A3 can keep the selected groups intact.
        # IndexCache consumers, mixed batches and decode all require token IDs.
        attn_metadata.grouped_prefill = (
            count >= 128
            and count == attn_metadata.num_actual_tokens == attn_metadata.max_query_len
            and attn_metadata.block_table.shape[0] == 1
            and not self.use_index_cache
            and get_ascend_device_type() == AscendDeviceType.A3
            and getattr(self.indexer, "ratio", None) == 4
            and self.indexer.topk_tokens == 2048
            and self.num_heads == 8
            and key.shape[1:] == (128, 1, 512)
            and rope.shape[1:] == (128, 1, 64)
            and key.dtype == rope.dtype == kv_no_split.dtype == torch.bfloat16
        )
        blocks = cdiv(count, key.shape[1])
        dense_key = key.new_empty((blocks, *key.shape[1:]))
        dense_rope = rope.new_empty((blocks, *rope.shape[1:]))
        indices = torch.arange(count, device=slots.device, dtype=torch.int64)
        super().exec_kv(kv_no_split, cos, sin, (dense_key, dense_rope), indices, attn_metadata)
        DeviceOperator.reshape_and_cache(
            key=dense_key.flatten(0, 1)[:count],
            value=dense_rope.flatten(0, 1)[:count],
            key_cache=key,
            value_cache=rope,
            slot_mapping=slots,
        )
        return None, None

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        if (
            not self.enable_sparse_sfa_c8
            and not self.enable_sparse_sfa_turboquant
            and not (kv_cache[0].is_contiguous() and kv_cache[1].is_contiguous())
        ):
            table = attn_metadata.block_table if block_table is None else block_table
            if attn_metadata.dspark_graph:
                from vllm_ascend.models.bailing_moe_v3.csa_cache import try_gather_csa_decode

                # CSA produces aligned full groups followed by one partial group.
                # Each verification row owns a compact cache after the gather.
                if (
                    get_ascend_device_type() == AscendDeviceType.A3
                    and getattr(self.indexer, "ratio", None) == 4
                    and self.indexer.topk_tokens == 2048
                    and self.num_heads == 8
                    and not self.use_index_cache
                ):
                    packed = try_gather_csa_decode(*kv_cache[:2], table, topk_indices)
                    if packed is not None:
                        kv, local, selected, lengths, query_ends = packed
                        return DeviceOperator.execute_sparse_flash_attention_process(
                            self, ql_nope, q_pe, kv, selected, attn_metadata, query_ends,
                            lengths, block_table=local, sparse_block_size=4,
                        )
                # The indexer already masked future keys separately for each verification row.
                rows = topk_indices.shape[0]
                kv_cache, block_table, topk_indices, actual_seq_lengths_key = _gather_csa_decode(
                    kv_cache, table, topk_indices
                )
                actual_seq_lengths_query = torch.arange(1, rows + 1, device=table.device, dtype=torch.int32)
            elif attn_metadata.max_query_len == 1 and topk_indices.shape[0] == table.shape[0]:
                kv_cache, block_table, topk_indices, actual_seq_lengths_key = _gather_csa_decode(
                    kv_cache, table, topk_indices
                )
            else:
                kv_cache, block_table = _gather_strided_sfa_cache(
                    kv_cache, table, actual_seq_lengths_key, attn_metadata.prefill_gather_pages
                )
                # Short prefixes and non-LI fallbacks still return 2051 token
                # slots. Only the grouped packer emits 512 groups plus a tail.
                if attn_metadata.grouped_prefill and topk_indices.shape[-1] == 513:
                    return DeviceOperator.execute_sparse_flash_attention_process(
                        self,
                        ql_nope,
                        q_pe,
                        kv_cache,
                        topk_indices,
                        attn_metadata,
                        actual_seq_lengths_query,
                        actual_seq_lengths_key,
                        block_table=block_table,
                        sparse_block_size=4,
                    )
        return super()._execute_sparse_flash_attention_process(
            ql_nope,
            q_pe,
            kv_cache,
            topk_indices,
            attn_metadata,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table,
        )
