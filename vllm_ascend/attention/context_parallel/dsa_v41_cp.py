# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V4.1 PCP attention with replicated or DCP-sharded caches."""

import dataclasses
from collections.abc import Callable, Hashable
from contextlib import contextmanager
from dataclasses import dataclass, fields
from typing import Any, ClassVar

import torch
from vllm.distributed import get_dcp_group, get_pcp_group
from vllm.forward_context import get_forward_context

from vllm_ascend.attention import dsa_v41 as v41
from vllm_ascend.attention.context_parallel.dsa_cp import (
    AscendDSAPCPMetadataBuilder,
)
from vllm_ascend.attention.context_parallel.dsa_v41_dcp import DCPReadLayout
from vllm_ascend.attention.dsa_v41 import (
    AscendDSAV41AttentionMetadataBuilder,
    AscendDSAV41FoldedIndexMetadataBuilder,
    AscendDSAV41Impl,
    AscendDSAV41IndexerMetadataBuilder,
    AscendDSAV41Metadata,
    AscendDSAV41MetadataBuilder,
)
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    has_requests_to_run_as_prefill,
    is_pcp_enabled,
    iter_pcp_segment_ranges,
)
from vllm_ascend.core.kv_cache_interface import get_kv_cache_compression_ratio
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa, get_full_cos_and_sin_dsa_for_layer
from vllm_ascend.ops.triton.packed_cache_slot_mapping import build_grouped_slot_coordinates
from vllm_ascend.worker.device_metadata import DeviceMetadataStage, DeviceMetadataTask, wait_for_device_metadata


def get_v41_cp_classes():
    if is_pcp_enabled():
        return AscendDSAV41PCPMetadataBuilder, AscendDSAV41PCPImpl
    return AscendDSAV41MetadataBuilder, AscendDSAV41Impl


class _ReplicatedCacheMetadataBuilder(AscendDSAV41MetadataBuilder):
    """Keep global cache metadata independent from local query buffers."""

    _global_metadata_builder_cls = AscendDSAV41MetadataBuilder

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, *, build_local_compressor_metadata=False):
        super().__init__(
            kv_cache_spec,
            layer_names,
            vllm_config,
            device,
            build_compressor_metadata=build_local_compressor_metadata,
        )
        self._global_builder = self._global_metadata_builder_cls(
            kv_cache_spec, layer_names, vllm_config, device, build_query_metadata=False
        )

    def prepare_source_rope(self):
        # Both metadata owners need source tables before MRV2 warmup/capture.
        super().prepare_source_rope()
        self._global_builder.prepare_source_rope()

    def enable_device_metadata(self):
        super().enable_device_metadata()
        self._global_builder.enable_device_metadata()

    def take_device_metadata_tasks(self):
        return (
            *self._global_builder.take_device_metadata_tasks(),
            *super().take_device_metadata_tasks(),
        )

    @contextmanager
    def defer_device_metadata(self, *, in_graph: bool = False):
        # Enter the global guard first: the outer enable method enables both.
        with (
            self._global_builder.defer_device_metadata(in_graph=in_graph),
            super().defer_device_metadata(in_graph=in_graph),
        ):
            yield

    def _build_global_metadata(self, common_prefix_len, common, fast_build, kwargs):
        global_kwargs = dict(kwargs)
        shared = kwargs.get("common_v41_metadata")
        if shared is not None:
            global_kwargs["common_v41_metadata"] = shared.setdefault("cp_global", {})
        batch_shared = kwargs.get("common_v41_batch_metadata")
        if batch_shared is not None:
            global_kwargs["common_v41_batch_metadata"] = batch_shared.setdefault("cp_global", {})
        return self._global_builder.build(common_prefix_len, common, fast_build, **global_kwargs)


class _ReplicatedCacheImpl(AscendDSAV41Impl):
    def _global_layer_metadata(self, metadata_by_prefix):
        global_by_prefix = {}
        # The runner also includes DSpark's native DSA metadata in this map.
        # Resolve only the cache planes consumed by this target layer.
        for prefix in (
            self.swa_prefix,
            self.long_kv_source_prefix,
            self.index_k_source_prefix,
            self.compressor_state_prefix,
        ):
            if prefix is None:
                continue
            metadata = metadata_by_prefix[prefix]
            global_by_prefix[prefix] = metadata.global_metadata
        return self._get_layer_metadata(global_by_prefix)


@dataclass(frozen=True)
class V41PCPC2Metadata:
    """Rows exchanged for C2 pairing and per-request ring updates."""

    # Token rows in this rank's local projections.
    send_token_indices: torch.Tensor
    send_valid_mask: torch.Tensor
    # One predecessor per local chunk: gathered row or -1 to keep the old ring row.
    prev_token_row_indices: torch.Tensor
    # Gathered rows to write into each global request's persistent ring.
    ring_source_row_indices: torch.Tensor
    ring_request_indices: torch.Tensor
    # Request-relative offsets; the writer resolves slots from device positions.
    ring_token_offsets: torch.Tensor


def build_v41_pcp_c2_metadata(
    batch,
    world,
    rank,
    device,
    *,
    rank_segments,
    min_send_rows,
    num_local_reqs,
    num_ring_rows,
    buffers,
    buffer_capacity,
):
    """Use runner segment ownership; send chunk ends and each request's ring tail."""
    num_reqs = batch.num_reqs
    if batch.is_dummy:
        # Capture and idle DP skip partitioning. Keep padded collectives but no valid ring writes.
        rank_segments = [[] for _ in range(world)]
        num_reqs = 0
    elif rank_segments is None:
        raise ValueError("Missing PCP segments for V4.1 C2 metadata")
    elif len(rank_segments) != world:
        raise ValueError(f"Expected segments for {world} PCP ranks, got {len(rank_segments)}.")

    query_start_rows = batch.query_start_loc_np
    rank_send_rows = []
    for peer_segments in rank_segments:
        global_to_local_rows = {}
        for req_idx, chunk_start_row, local_start, length in iter_pcp_segment_ranges(peer_segments, query_start_rows):
            chunk_end_row = min(chunk_start_row + length, batch.num_tokens)
            if chunk_end_row <= chunk_start_row:
                continue
            ring_tail_start_row = max(
                chunk_start_row, min(int(query_start_rows[req_idx + 1]), batch.num_tokens) - STATE_RING_ROWS
            )
            for global_row in {*range(ring_tail_start_row, chunk_end_row), chunk_end_row - 1}:
                global_to_local_rows[global_row] = local_start + global_row - chunk_start_row
        rank_send_rows.append(sorted(global_to_local_rows.items()))
    num_send_rows = max(1, min_send_rows, *(len(rows) for rows in rank_send_rows))
    global_to_gathered_rows: dict[int, int] = {}
    for peer_rank, row_pairs in enumerate(rank_send_rows):
        for send_row_idx, (global_row, _) in enumerate(row_pairs):
            # Replicated tokens use the first copy in the rank-major gather.
            global_to_gathered_rows.setdefault(global_row, peer_rank * num_send_rows + send_row_idx)
    prev_token_row_indices = []
    for req_idx, chunk_start_row, _, _ in iter_pcp_segment_ranges(rank_segments[rank], query_start_rows):
        # CPU lengths can be optimistic after draft rejection. The pooling
        # kernel uses the exact device start to decide whether it needs this row.
        prev_token_row_indices.append(
            global_to_gathered_rows[chunk_start_row - 1]
            if query_start_rows[req_idx] < chunk_start_row < batch.num_tokens
            else -1
        )
    ring_source_row_indices, ring_request_indices, ring_token_offsets = [], [], []
    for req_idx in range(num_reqs):
        request_end_row = min(int(query_start_rows[req_idx + 1]), batch.num_tokens)
        for global_row in range(
            max(int(query_start_rows[req_idx]), request_end_row - STATE_RING_ROWS), request_end_row
        ):
            ring_source_row_indices.append(global_to_gathered_rows[global_row])
            ring_request_indices.append(req_idx)
            ring_token_offsets.append(global_row - int(query_start_rows[req_idx]))
    send_token_indices = [local_row for _, local_row in rank_send_rows[rank]]

    def to_device_tensor(name, values, size, fill, dtype):
        value = torch.tensor(values + [fill] * (size - len(values)), dtype=dtype)
        if device.type != "cpu":
            value = value.pin_memory()
        if buffers is None:
            return value.to(device=device, non_blocking=True)
        if name not in buffers:
            buffers[name] = torch.empty(buffer_capacity, dtype=dtype, device=device)
        result = buffers[name][:size]
        result.copy_(value, non_blocking=True)
        return result

    # Pad on the host and copy directly into the final graph-stable buffers.
    ring_rows = num_ring_rows or len(ring_source_row_indices)
    return V41PCPC2Metadata(
        send_token_indices=to_device_tensor("send_token_indices", send_token_indices, num_send_rows, 0, torch.int64),
        send_valid_mask=to_device_tensor(
            "send_valid_mask", [True] * len(send_token_indices), num_send_rows, False, torch.bool
        ),
        prev_token_row_indices=to_device_tensor(
            "prev_token_row_indices", prev_token_row_indices, num_local_reqs, -1, torch.int64
        ),
        ring_source_row_indices=to_device_tensor(
            "ring_source_row_indices", ring_source_row_indices, ring_rows, 0, torch.int64
        ),
        ring_request_indices=to_device_tensor("ring_request_indices", ring_request_indices, ring_rows, -1, torch.int64),
        ring_token_offsets=to_device_tensor("ring_token_offsets", ring_token_offsets, ring_rows, 0, torch.int64),
    )


@dataclass(kw_only=True)
class AscendDSAV41PCPMetadata(AscendDSAV41Metadata):
    """Rank-local query metadata with a canonical replicated-cache view."""

    local_num_tokens_after_padding: int
    # Maps scheduler token order to the rank-major gathered layout.
    hidden_restore_idx: torch.Tensor
    c2_metadata: V41PCPC2Metadata | None

    @classmethod
    def from_local_metadata(
        cls,
        local: AscendDSAV41Metadata,
        global_metadata: AscendDSAV41Metadata | None,
        local_num_tokens_after_padding: int,
        hidden_restore_idx: torch.Tensor,
        c2_metadata: V41PCPC2Metadata | None,
    ) -> "AscendDSAV41PCPMetadata":
        values = {field.name: getattr(local, field.name) for field in fields(AscendDSAV41Metadata)}
        values["global_metadata"] = global_metadata
        return cls(
            **values,
            local_num_tokens_after_padding=local_num_tokens_after_padding,
            hidden_restore_idx=hidden_restore_idx,
            c2_metadata=c2_metadata,
        )


class AscendDSAV41PCPMetadataBuilder(_ReplicatedCacheMetadataBuilder):
    """Build PCP-local queries and scheduler-global cache-write controls."""

    _request_capacity_factor: ClassVar[int] = 2

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, build_local_compressor_metadata=True)
        self._pcp_world_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size if is_pcp_enabled(vllm_config) else 1
        self._pcp_rank = get_pcp_group().rank_in_group
        self._is_decode_sharded = vllm_config.parallel_config.pcp_shard_decode_requests
        self._max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self._hidden_restore_idx_buffer = torch.empty(self._max_tokens, dtype=torch.int64, device=device)

        # DualChunkSwap doubles prefill rows; decode graphs also pad requests.
        max_reqs = vllm_config.scheduler_config.max_num_seqs
        capture_sizes = vllm_config.compilation_config.cudagraph_capture_sizes or ()
        graph_reqs = max(capture_sizes, default=0)
        self._resize_request_buffers(self, max(self._request_capacity_factor * max_reqs, graph_reqs) + 1)
        self._resize_request_buffers(self._global_builder, max(max_reqs, graph_reqs) + 1)

        self._pcp_context_owner = self
        self._pcp_rope_buffers: dict[str, tuple[torch.Tensor, ...]] = {}
        self._c2_metadata_buffers: dict[str, torch.Tensor] = {}

    @staticmethod
    def prepare_shared_buffers(builders) -> None:
        """Choose stable batch buffer owners before warmup and graph capture.

        A runtime cache alone is insufficient: a different first builder must
        not change the addresses referenced by an already captured graph.
        """
        by_config: dict[int, list[AscendDSAV41PCPMetadataBuilder]] = {}
        for builder in builders:
            by_config.setdefault(id(builder.vllm_config), []).append(builder)
        for config_builders in by_config.values():
            config_builders.sort(key=lambda builder: tuple(builder.layer_names))
            owner = config_builders[0]
            rope_buffers: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
            for builder in config_builders:
                builder._pcp_context_owner = owner
                for layer_name, buffers in builder._pcp_rope_buffers.items():
                    key = (buffers[0].data_ptr(), buffers[1].data_ptr())
                    # The model config fixes capacity; the source tables fix
                    # the remaining dimensions of these preallocated buffers.
                    builder._pcp_rope_buffers[layer_name] = rope_buffers.setdefault(key, buffers)

    @staticmethod
    def _resize_request_buffers(builder, capacity: int) -> None:
        # Resize before graph capture.
        for name in ("_seq_lens", "_cache_seq_lens", "_cmp_residual"):
            buffer = getattr(builder, name)
            setattr(builder, name, buffer.new_zeros(capacity))
        if builder._build_compressor_metadata:
            # C2 metadata rows: 0=start position, 1=valid token count,
            # 2=output row base (reserved), 3=input row base, 4=state block ID.
            builder._c2_ring_metadata = builder._c2_ring_metadata.new_zeros(5 * capacity)

    def prepare_source_rope(self) -> None:
        super().prepare_source_rope()
        if self._cache_kind != "swa" or self._pcp_rope_buffers:
            return
        by_table: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
        for cache_name in self.layer_names:
            layer_name = cache_name.removesuffix(".swa_cache") + ".attn"
            full_cos, full_sin = get_full_cos_and_sin_dsa_for_layer(layer_name)
            key = (full_cos.data_ptr(), full_sin.data_ptr())
            buffers = by_table.get(key)
            if buffers is None:
                # Keep Q/KV RoPE buffers graph-stable and independent of the draft.
                shape = (self._max_tokens, *full_cos.shape[1:])
                # Full tables, local Q cos/sin, global KV cos/sin.
                buffers = (
                    full_cos,
                    full_sin,
                    full_cos.new_empty(shape),
                    full_sin.new_empty(shape),
                    full_cos.new_empty(shape),
                    full_sin.new_empty(shape),
                )
                by_table[key] = buffers
            self._pcp_rope_buffers[layer_name] = buffers

    def _build_pcp_rope_views(self, common: AscendCommonAttentionMetadata, *, global_cache: bool, shared_rope=None):
        if self._cache_kind != "swa":
            return None
        assert self._pcp_rope_buffers, "Prepare V4.1 PCP RoPE before building attention metadata"
        num_tokens = common.num_input_tokens
        gathered = {} if shared_rope is None else shared_rope
        positions = gathered.get("positions")
        if positions is None:
            positions = common.positions[:num_tokens].long()
            gathered["positions"] = positions
        cos_views, sin_views = {}, {}
        for layer_name, buffers in self._pcp_rope_buffers.items():
            full_cos, full_sin = buffers[:2]
            key = (full_cos.data_ptr(), full_sin.data_ptr())
            views = gathered.get(key)
            if views is None:
                offset = 4 if global_cache else 2
                cos, sin = buffers[offset : offset + 2]
                cos, sin = cos[:num_tokens], sin[:num_tokens]
                if num_tokens:
                    indices = positions.reshape(-1, 1, 1, 1).expand(num_tokens, 1, 1, full_cos.shape[-1])
                    torch.gather(full_cos, 0, indices, out=cos)
                    torch.gather(full_sin, 0, indices, out=sin)
                views = (cos, sin)
                gathered[key] = views
            cos_views[layer_name], sin_views[layer_name] = views
        return cos_views, sin_views

    def _build_empty_local_metadata(self, common: AscendCommonAttentionMetadata) -> AscendDSAV41Metadata:
        # Clear controls retained by captured graphs, including local C2 pooling.
        self._device_metadata_tasks = ()
        self._smla_metadata.zero_()
        self._qli_metadata.zero_()
        self._c2_ring_metadata.zero_()
        if self._a5_smla_metadata is not None:
            self._a5_smla_metadata.zero_()
        num_tokens, num_reqs = common.num_input_tokens, common.num_reqs
        is_state = self._cache_kind == "compressor_state"
        slots = self._slot_mapping if is_state else self._slot_mapping_2d
        return AscendDSAV41Metadata(
            block_table=common.block_table_tensor[:num_reqs],
            query_start_loc=common.query_start_loc[: num_reqs + 1],
            query_start_loc_cpu=common.query_start_loc_cpu,
            seq_lens=self._seq_lens[:num_reqs].zero_(),
            seq_lens_cpu=common.seq_lens_cpu,
            cache_seq_lens=self._cache_seq_lens[:num_reqs].zero_(),
            slot_mapping=slots[:num_tokens].fill_(-1),
            flat_slot_mapping=self._flat_slot_mapping[:num_tokens].fill_(-1),
            compress_ratio=int(self.kv_cache_spec.tokens_per_state),
            storage_block_size=self.kv_cache_spec.num_states,
            logical_block_size=self.kv_cache_spec.block_size,
            is_compressor_state=is_state,
            cache_kind=self._cache_kind,
            positions=common.positions[:num_tokens],
            num_input_tokens=num_tokens,
            num_reqs=num_reqs,
            attn_state=common.attn_state,
            is_prefilling=common.is_prefilling,
            causal=common.causal,
        )

    def _prepare_graph_pcp_context(
        self,
        pcp_context,
        full_graph_mode: bool,
    ):
        """Prepare graph-stable V4.1 tensors without changing the PCP batch layout."""
        global_batch = pcp_context.global_batch
        num_actual_tokens = global_batch.num_tokens

        # FULL graphs replay the fixed padded batch, so the restore indices
        # must cover every padded row. Other modes run the DSA cache update
        # with the actual token extent, and compact indices avoid restoring
        # placeholder rows that would be trimmed before the cache write anyway.
        num_restore_tokens = global_batch.num_tokens_after_padding if full_graph_mode else num_actual_tokens
        # Use the preallocated buffer to keep the address fixed for graph replay.
        hidden_restore_idx = self._hidden_restore_idx_buffer[:num_restore_tokens]
        hidden_restore_idx[:num_actual_tokens].copy_(pcp_context.hidden_restore_idx[:num_actual_tokens])
        hidden_restore_idx[num_actual_tokens:].zero_()

        # The upstream dummy path only invalidates gathered slot mappings.
        # DSA also consumes the scheduler-global mapping, so clear it here.
        if global_batch.is_dummy:
            pcp_context.global_slot_mappings.fill_(-1)

        return dataclasses.replace(
            pcp_context,
            hidden_restore_idx=hidden_restore_idx,
        )

    def _build_local_common_attn_metadata(
        self,
        pcp_context,
        common_attn_metadata: AscendCommonAttentionMetadata,
        cache_group_idx: int,
        has_prefill: bool,
    ) -> AscendCommonAttentionMetadata:
        num_local_padded_tokens = common_attn_metadata.num_input_tokens
        # Sharded decode owns different requests per rank, so it uses the same
        # rank-local slot slice as prefill. Replicated decode writes every rank.
        if has_prefill or self._is_decode_sharded:
            gathered_slot_mapping = common_attn_metadata.slot_mapping
            if pcp_context.global_batch.is_dummy:
                gathered_slot_mapping.fill_(-1)
            local_slot_mapping = gathered_slot_mapping.view(
                self._pcp_world_size,
                num_local_padded_tokens,
            )[self._pcp_rank]
        else:
            # Decode tokens are replicated, so every rank must write its own
            # SWA cache. The gathered mapping masks these writes off rank 0.
            local_slot_mapping = pcp_context.global_slot_mappings[cache_group_idx]
            if pcp_context.global_batch.is_dummy:
                local_slot_mapping.fill_(-1)
            assert local_slot_mapping.shape[0] == num_local_padded_tokens
        return common_attn_metadata.replace(
            slot_mapping=local_slot_mapping,
        )

    def _attach_dcp_read_layout(self, metadata: AscendDSAV41Metadata, *, global_cache: bool = False) -> None:
        if self.dcp_size > 1 and self._cache_kind in {"long_kv", "index_k"}:
            # C2 cache lengths in metadata are already compressed. Page striping
            # uses the original batch lengths and the logical block size.
            builder = self._global_builder if global_cache else self
            batch = builder.common_v41_batch_metadata["batch"]
            metadata.dcp_read_layout = DCPReadLayout.build(
                metadata.block_table,
                batch["seq_lens"],
                batch["max_cache_seq_len"],
                metadata.logical_block_size,
                self.dcp_size,
            )

    def build(
        self,
        common_prefix_len,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build=False,
        num_actual_reqs: int | None = None,
        **kwargs: Any,
    ) -> AscendDSAV41Metadata:
        if not common_attn_metadata.pcp_partitioned:
            # Replicated draft decode uses the ordinary metadata on every rank.
            if num_actual_reqs is not None:
                kwargs["num_actual_reqs"] = num_actual_reqs
            metadata = super().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
            self._attach_dcp_read_layout(metadata)
            return metadata
        pcp_context = common_attn_metadata.pcp_context
        pcp_cache_group_idx = common_attn_metadata.pcp_cache_group_idx
        assert pcp_context is not None and pcp_cache_group_idx is not None
        batch_shared = kwargs.get("common_v41_batch_metadata")
        if batch_shared is None:
            batch_shared = {}
        # Query overrides do not change PCP request layout. Query-dependent
        # outputs are scoped separately by the base metadata builder.
        shared = batch_shared.setdefault(("v41_pcp_specialized", id(self.vllm_config), None), {})
        full_graph_mode = bool(kwargs.get("full_graph_mode", False))
        signature = (
            common_attn_metadata.num_reqs,
            common_attn_metadata.num_input_tokens,
            common_attn_metadata.num_actual_tokens,
            num_actual_reqs,
            full_graph_mode,
        )
        cached_signature = shared.setdefault("signature", signature)
        if cached_signature != signature:
            raise ValueError("V4.1 PCP metadata sharing requires matching batch signatures")
        mode = shared.get("mode")
        if mode is None:
            has_prefill = has_requests_to_run_as_prefill(pcp_context.global_batch)
            mode = (has_prefill, has_prefill or self._is_decode_sharded)
            shared["mode"] = mode
        has_prefill, needs_global_metadata = mode
        self._global_builder.take_device_metadata_tasks()

        if needs_global_metadata:
            prepared_context = shared.get("pcp_context")
            if prepared_context is None:
                prepared_context = self._pcp_context_owner._prepare_graph_pcp_context(
                    pcp_context, full_graph_mode=full_graph_mode
                )
                shared["pcp_context"] = prepared_context
            pcp_context = prepared_context
            assert pcp_context is not None
            global_common = shared.get("global_common")
            if global_common is None:
                global_common = AscendDSAPCPMetadataBuilder._build_global_common_attn_metadata(
                    pcp_context, pcp_cache_group_idx, common_attn_metadata
                )
                if full_graph_mode:
                    global_common = AscendDSAPCPMetadataBuilder._build_graph_common_attn_metadata(
                        global_common, pcp_context.global_batch.num_reqs
                    )
                shared["global_common"] = global_common
            else:
                global_common = global_common.replace(
                    block_table_tensor=pcp_context.global_block_tables[pcp_cache_group_idx],
                    slot_mapping=pcp_context.global_slot_mappings[pcp_cache_group_idx],
                    max_seq_len=common_attn_metadata.max_seq_len,
                    causal=common_attn_metadata.causal,
                )

        local_common = self._build_local_common_attn_metadata(
            pcp_context, common_attn_metadata, pcp_cache_group_idx, has_prefill
        )
        if full_graph_mode:
            offsets = shared.get("local_graph_offsets")
            if offsets is None:
                local_common = AscendDSAPCPMetadataBuilder._build_graph_common_attn_metadata(
                    local_common, num_actual_reqs
                )
                offsets = (local_common.query_start_loc, local_common.query_start_loc_cpu)
                shared["local_graph_offsets"] = offsets
            else:
                local_common = local_common.replace(query_start_loc=offsets[0], query_start_loc_cpu=offsets[1])

        kwargs["common_v41_batch_metadata"] = shared
        if "v41_group_slots" in kwargs:
            # Replicated decode normally masks one row at a time. The first
            # batched conversion reads every group, including later rows.
            if not needs_global_metadata and pcp_context.global_batch.is_dummy and "swa_slots_masked" not in shared:
                pcp_context.global_slot_mappings.fill_(-1)
                shared["swa_slots_masked"] = True
            owner = self._pcp_context_owner
            kwargs["v41_group_slots"] = (pcp_context.global_slot_mappings, pcp_cache_group_idx)
            kwargs["v41_swa_slot_owner"] = owner._global_builder if needs_global_metadata else owner
        if needs_global_metadata:
            global_kwargs = dict(kwargs)
            global_kwargs.update(
                num_actual_reqs=pcp_context.global_batch.num_reqs,
                build_query=False,
                update_cache=True,
            )
            global_rope = self._build_pcp_rope_views(
                global_common, global_cache=True, shared_rope=shared.setdefault("global_rope", {})
            )
            if global_rope is not None:
                global_kwargs["rope_views"] = global_rope
            global_metadata = self._build_global_metadata(common_prefix_len, global_common, fast_build, global_kwargs)
            self._attach_dcp_read_layout(global_metadata, global_cache=True)

        if needs_global_metadata and local_common.num_actual_tokens == 0:
            local_metadata = self._build_empty_local_metadata(local_common)
            local_metadata.is_runtime_idle_dp = kwargs.get("is_runtime_idle_dp", False)
        else:
            local_kwargs = dict(kwargs)
            local_kwargs.update(
                num_actual_reqs=local_common.num_reqs if num_actual_reqs is None else num_actual_reqs,
                build_query=True,
                # C2 needs each local chunk's start, length and ring page;
                # token cache writes still use the global metadata.
                update_cache=not needs_global_metadata or self._cache_kind == "compressor_state",
            )
            for name in ("common_v41_metadata", "common_v41_batch_metadata"):
                cache = kwargs.get(name)
                if cache is not None:
                    local_kwargs[name] = cache.setdefault("pcp_local", {})
            local_rope = self._build_pcp_rope_views(
                local_common, global_cache=False, shared_rope=shared.setdefault("local_rope", {})
            )
            if local_rope is not None:
                local_kwargs["rope_views"] = local_rope
            local_metadata = super().build(common_prefix_len, local_common, fast_build, **local_kwargs)

        if not needs_global_metadata:
            self._attach_dcp_read_layout(local_metadata)
            return local_metadata
        if (layout := global_metadata.dcp_read_layout) is not None:
            # All ranks pack the global request list in the same order. Kernels
            # index rows in local query order, including repeated PCP fragments.
            rows = pcp_context.local_to_global_req_indices
            if rows is None:
                if not pcp_context.global_batch.is_dummy:
                    raise ValueError("Missing global request rows for V4.1 PCP+DCP")
                rows = (0,) * local_metadata.num_reqs
            key = ("dcp_query_rows", layout.block_table.device, rows)
            indices = shared.get(key)
            if indices is None:
                indices = torch.tensor(rows, device=layout.block_table.device, dtype=torch.long)
                shared[key] = indices
            local_metadata.dcp_read_layout = layout.for_query_rows(indices, local_metadata.num_reqs)
        c2_metadata = shared.get("c2_metadata")
        if c2_metadata is None and kwargs.get("build_compressor_metadata", True):
            c2_metadata = build_v41_pcp_c2_metadata(
                pcp_context.global_batch,
                self._pcp_world_size,
                self._pcp_rank,
                self._seq_lens.device,
                rank_segments=pcp_context.segments_by_rank,
                min_send_rows=local_common.num_input_tokens if full_graph_mode else 0,
                num_local_reqs=local_common.num_reqs,
                num_ring_rows=global_common.num_input_tokens if full_graph_mode else 0,
                buffers=self._pcp_context_owner._c2_metadata_buffers if full_graph_mode else None,
                buffer_capacity=max(self._max_tokens, self._seq_lens.numel()),
            )
            shared["c2_metadata"] = c2_metadata
        return AscendDSAV41PCPMetadata.from_local_metadata(
            local_metadata, global_metadata, local_common.num_input_tokens, pcp_context.hidden_restore_idx, c2_metadata
        )


class AscendDSAV41PCPStateMetadataBuilder(
    AscendDSAV41PCPMetadataBuilder,
    v41.AscendDSAV41StateMetadataBuilder,
):
    _global_metadata_builder_cls = v41.AscendDSAV41StateMetadataBuilder


class AscendDSAV41PCPSWAMetadataBuilder(
    AscendDSAV41PCPMetadataBuilder,
    v41.AscendDSAV41SWAMetadataBuilder,
):
    _global_metadata_builder_cls = v41.AscendDSAV41SWAMetadataBuilder


class AscendDSAV41PCPAttentionMetadataBuilder(
    AscendDSAV41PCPMetadataBuilder,
    AscendDSAV41AttentionMetadataBuilder,
):
    _global_metadata_builder_cls = AscendDSAV41AttentionMetadataBuilder


class AscendDSAV41PCPIndexerMetadataBuilder(
    AscendDSAV41PCPMetadataBuilder,
    AscendDSAV41IndexerMetadataBuilder,
):
    _global_metadata_builder_cls = AscendDSAV41IndexerMetadataBuilder


class AscendDSAV41PCPFoldedIndexMetadataBuilder(
    AscendDSAV41PCPMetadataBuilder,
    AscendDSAV41FoldedIndexMetadataBuilder,
):
    _global_metadata_builder_cls = AscendDSAV41FoldedIndexMetadataBuilder


@dataclass(frozen=True)
class AscendDSAV41PCPTailMetadataBuilder:
    """Build local queries once per cache kind and ratio, and global SWA writes once per step."""

    builders: list[tuple[int, list[str], AscendDSAV41MetadataBuilder]]
    group_ids: set[int]
    query_owners: dict[tuple[str, int], AscendDSAV41MetadataBuilder]
    swa_group_id: int
    swa: AscendDSAV41PCPSWAMetadataBuilder
    swa_rows: dict[int, int]  # SWA builder index -> unique (group_id, num_states) row
    swa_coordinate_buffers: tuple[torch.Tensor, torch.Tensor] | None
    rope_names: tuple[str, ...]

    @classmethod
    def from_builders(
        cls, builders: list[tuple[int, list[str], AscendDSAV41MetadataBuilder]], slots: torch.Tensor
    ) -> "AscendDSAV41PCPTailMetadataBuilder | None":
        """Choose the owners and allocate compact SWA slot buffers before warmup."""
        swa = None
        swa_rows: dict[int, int] = {}
        swa_specs: dict[tuple[int, int], int] = {}
        for idx, (group_id, _, builder) in enumerate(builders):
            if isinstance(builder, AscendDSAV41PCPSWAMetadataBuilder) and builder._supports_device_ops:
                if swa is None:
                    swa_group_id, swa = group_id, builder
                spec = (group_id, builder.kv_cache_spec.num_states)
                swa_rows[idx] = swa_specs.setdefault(spec, len(swa_specs))
        if swa is None:
            return None

        coordinate_buffers = None
        if not swa._uses_a5_packed_cache:
            specs = torch.tensor(list(swa_specs), dtype=torch.int32, device=slots.device)
            coords = specs.new_empty((len(swa_specs) * slots.shape[1], 2))
            coordinate_buffers = (specs, coords)
        query_owners: dict[tuple[str, int], AscendDSAV41MetadataBuilder] = {}
        for _, _, builder in builders:
            key = builder._cache_kind, get_kv_cache_compression_ratio(builder.kv_cache_spec)
            query_owners.setdefault(key, builder)
        tail = cls(
            builders=builders,
            group_ids={group_id for group_id, _, _ in builders},
            query_owners=query_owners,
            swa_group_id=swa_group_id,
            swa=swa,
            swa_rows=swa_rows,
            swa_coordinate_buffers=coordinate_buffers,
            rope_names=tuple(name for idx in swa_rows for name in builders[idx][2].layer_names),
        )
        tail.build_swa_coordinates(slots[:, :1], warmup=True)
        return tail

    def build_swa_coordinates(self, slots: torch.Tensor, *, warmup: bool = False) -> torch.Tensor | None:
        if self.swa_coordinate_buffers is None:
            return None  # Packed cache writes use the original flat slots.
        specs, buffer = self.swa_coordinate_buffers
        groups, tokens = specs.shape[0], slots.shape[1]
        coords = buffer[: groups * tokens].view(groups, tokens, 2)
        build_grouped_slot_coordinates(slots, specs, coords, warmup=warmup)
        return coords

    def build(
        self,
        common: AscendCommonAttentionMetadata,
        block_tables: tuple[torch.Tensor, ...],
        *,
        smla_plan_ratios: tuple[int, ...] | None,
        indexer_ratios: set[int],
        tasks: list[DeviceMetadataTask] | None,
    ) -> dict[str, AscendDSAV41Metadata]:
        """Bind the compact local and global metadata to each physical cache group."""
        context = common.pcp_context
        assert context is not None
        global_common = AscendDSAPCPMetadataBuilder._build_global_common_attn_metadata(
            context, self.swa_group_id, common
        )
        canonical = self.swa._global_builder.build(
            0, global_common, build_query=False, update_cache=False, reuse_seq_lens=True
        )
        global_slots = context.global_slot_mappings
        coords = self.build_swa_coordinates(global_slots)

        # The local batch is already partitioned. Only SWA uses the replay floor.
        has_queries = common.num_actual_tokens > 0
        if has_queries:
            rope = get_cos_and_sin_dsa(common.positions, use_cache=False, layer_names=self.rope_names)
            compressed = common.replace(replay_start=None)
        else:
            # The zero-length placeholder has no request to classify on this rank.
            common = compressed = common.replace(is_prefilling=None, replay_start=None)
            rope = None
        shared: dict[Hashable, Any] = {}
        planes = {}
        for key, owner in self.query_owners.items():
            kind, ratio = key
            planes[key] = AscendDSAV41MetadataBuilder.build(
                owner,
                0,
                common if kind == "swa" else compressed,
                num_actual_reqs=common.num_reqs if has_queries else 0,
                common_v41_batch_metadata=shared,
                build_query=has_queries and (kind != "index_k" or ratio in indexer_ratios),
                update_cache=False,
                reuse_seq_lens=True,
                rope_views=rope,
                smla_plan_ratios=smla_plan_ratios,
            )
            if tasks is not None:
                tasks.extend(owner.take_device_metadata_tasks())

        metadata = {}
        for idx, (group_id, names, builder) in enumerate(self.builders):
            spec = builder.kv_cache_spec
            kind, ratio = builder._cache_kind, get_kv_cache_compression_ratio(spec)
            physical = dict(logical_block_size=spec.block_size, storage_block_size=spec.num_states)
            global_plane = None
            if idx in self.swa_rows:
                global_plane = dataclasses.replace(
                    canonical,
                    block_table=context.global_block_tables[group_id],
                    slot_mapping=coords[self.swa_rows[idx]] if coords is not None else canonical.slot_mapping,
                    flat_slot_mapping=global_slots[group_id] if coords is None else None,
                    **physical,
                )
            query = dataclasses.replace(planes[kind, ratio], block_table=block_tables[group_id], **physical)
            value = AscendDSAV41PCPMetadata.from_local_metadata(
                query, global_plane, common.num_input_tokens, context.hidden_restore_idx, None
            )
            metadata.update(dict.fromkeys(names, value))
        return metadata


class AscendDSAV41PCPImpl(_ReplicatedCacheImpl):
    """Update global caches, then read the pages needed for rank-local attention."""

    supports_pcp: ClassVar[bool] = True

    def _read_index_cache(self, attn, read_metadata):
        source_cache, read_metadata = super()._read_index_cache(attn, read_metadata)
        if (layout := read_metadata.dcp_read_layout) is not None:
            group = get_dcp_group()
            source_cache = tuple(layout.gather(plane, group) for plane in source_cache)
            read_metadata = dataclasses.replace(read_metadata, block_table=layout.block_table)
        return source_cache, read_metadata

    def _forward_attention(self, attn, q, metadata, compressed_indices, *, source_cache=None):
        attention = metadata.attention
        if attention is not None and (layout := attention.dcp_read_layout) is not None:
            if source_cache is None and self.role.has_long_context:
                source_cache = get_forward_context().no_compile_layers[self.long_kv_source_prefix].kv_cache
            source_cache = layout.gather(source_cache, get_dcp_group())
            metadata = dataclasses.replace(
                metadata, attention=dataclasses.replace(attention, block_table=layout.block_table)
            )
        return super()._forward_attention(attn, q, metadata, compressed_indices, source_cache=source_cache)

    def _supply_cache_pages(self, attn, metadata, forward_context):
        # Another PCP rank may have queries for pages held by this rank.
        # Match its index-plane collectives followed by its long-KV collective.
        if metadata.indexer is not None and metadata.indexer.cache.dcp_read_layout and self.role.is_index_source:
            self._read_index_cache(attn, metadata.indexer.cache)
        if metadata.attention is not None and (layout := metadata.attention.dcp_read_layout) is not None:
            source = forward_context.no_compile_layers[self.long_kv_source_prefix].kv_cache
            layout.gather(source, get_dcp_group())

    def _prepare_inputs_and_caches(self, attn, hidden_states, metadata, metadata_by_prefix):
        swa = metadata.swa
        if not isinstance(swa, AscendDSAV41PCPMetadata):
            return super()._prepare_inputs_and_caches(attn, hidden_states, metadata, metadata_by_prefix)
        projector = attn.dsa_attn.dsa_attn.impl
        global_metadata = self._global_layer_metadata(metadata_by_prefix)
        start_swa_cache_write = None
        if (
            global_metadata.swa.num_prefills
            and self.multistream_dsv4_dsa_overlap
            and getattr(attn, "packed_cache_ops", None) is None
        ):

            def start_write(kv: torch.Tensor) -> Callable[[], None]:
                restore_rows = self._start_swa_rows_gather(kv, swa)

                def finish():
                    AscendDSAV41Impl._write_swa_cache(attn, global_metadata.swa, restore_rows())

                return finish

            start_swa_cache_write = start_write
        prepared = self._preprocess(
            attn, hidden_states, metadata, global_metadata, start_swa_cache_write=start_swa_cache_write
        )
        projector._parallel_o_proj.all_gather_weights()
        return prepared

    @staticmethod
    def _pack_cache_rows(rows, metadata):
        if rows.shape[0] == metadata.local_num_tokens_after_padding:
            return rows.contiguous()
        padded = rows.new_zeros((metadata.local_num_tokens_after_padding, *rows.shape[1:]))
        padded[: rows.shape[0]].copy_(rows)
        return padded

    @classmethod
    def _gather_cache_rows(cls, rows, metadata):
        padded = cls._pack_cache_rows(rows, metadata)
        gathered = get_pcp_group().all_gather(padded, dim=0)
        return torch.index_select(gathered, 0, metadata.hidden_restore_idx)

    @classmethod
    def _start_swa_rows_gather(cls, rows, metadata) -> Callable[[], torch.Tensor]:
        send = cls._pack_cache_rows(rows, metadata)
        gathered, work = all_gather_async(send, get_pcp_group())

        def finish():
            # Keep the send alive and register the consumer of an aux-stream allocation.
            _ = send
            if work is not None:
                work.wait()
            gathered.record_stream(torch.npu.current_stream())
            return torch.index_select(gathered, 0, metadata.hidden_restore_idx)

        return finish

    def _compress_local_c2(self, attn, hidden_states, local_metadata, global_metadata):
        """Pool each local chunk with its predecessor, then update the persistent request rings."""
        from vllm_ascend.ops.triton.compressor.compressor_triton import write_pcp_ring_rows

        c2_metadata = local_metadata.swa.c2_metadata
        assert c2_metadata is not None
        compressor = attn.compressor
        hidden_states_fp32 = hidden_states.float()
        kv, scores = compressor.wkv(hidden_states_fp32), compressor.wgate(hidden_states_fp32)
        send_kv_scores = kv.new_zeros((c2_metadata.send_token_indices.numel(), 2 * compressor.width))
        if hidden_states.shape[0]:
            send_kv_scores.copy_(
                torch.cat((kv, scores), dim=-1).index_select(
                    0, c2_metadata.send_token_indices.clamp_max(hidden_states.shape[0] - 1)
                )
            )
            valid_send_rows = c2_metadata.send_valid_mask & (c2_metadata.send_token_indices < hidden_states.shape[0])
            send_kv_scores.masked_fill_(~valid_send_rows[:, None], 0)
        gathered_kv_scores = get_pcp_group().all_gather(send_kv_scores, dim=0)
        ring_state = compressor.state_cache.kv_cache.squeeze(-2)
        if hidden_states.shape[0]:
            local_state_metadata = local_metadata.compressor.state
            if local_state_metadata.c2_metadata_group_id is not None:
                wait_for_device_metadata(DeviceMetadataStage.COMPRESSOR, local_state_metadata.c2_metadata_group_id)
            latent = compressor.pool_projected(
                kv,
                scores,
                local_state_metadata,
                prev_rows=gathered_kv_scores,
                prev_row_indices=c2_metadata.prev_token_row_indices,
            )
        else:
            latent = hidden_states.new_empty((0, compressor.width), dtype=torch.bfloat16)
        global_state_metadata = global_metadata.compressor.state
        if global_state_metadata.c2_metadata_group_id is not None:
            wait_for_device_metadata(DeviceMetadataStage.COMPRESSOR, global_state_metadata.c2_metadata_group_id)
        # Write the latest request tails to the persistent rings after local reads.
        write_pcp_ring_rows(
            gathered_kv_scores,
            ring_state,
            global_state_metadata.c2_ring_metadata,
            c2_metadata.ring_source_row_indices,
            c2_metadata.ring_request_indices,
            c2_metadata.ring_token_offsets,
        )
        return latent

    @staticmethod
    def _write_swa_cache(attn, metadata, value):
        if isinstance(metadata, AscendDSAV41PCPMetadata):
            value = AscendDSAV41PCPImpl._gather_cache_rows(value, metadata)
            metadata = metadata.global_metadata
        AscendDSAV41Impl._write_swa_cache(attn, metadata, value)

    def _compress_and_write_caches(
        self, attn, hidden_states, cos, sin, local_metadata, global_metadata, *, prepared_indexer=None
    ):
        if not isinstance(local_metadata.swa, AscendDSAV41PCPMetadata):
            return super()._compress_and_write_caches(
                attn,
                hidden_states,
                cos,
                sin,
                local_metadata,
                global_metadata,
                prepared_indexer=prepared_indexer,
            )
        self._quantize_indexer_query(attn, prepared_indexer, local_metadata)
        if self.role.compress_ratio == 2:
            latent = self._compress_local_c2(attn, hidden_states, local_metadata, global_metadata)
            source_state_metadata = global_metadata.compressor.state
            source_cos, source_sin = source_state_metadata.c2_source_cos, source_state_metadata.c2_source_sin
            if source_cos is None or source_sin is None:
                source_cos, source_sin = get_cos_and_sin_dsa(source_state_metadata.c2_source_positions)
                source_cos = source_cos[attn.rotary_emb.layername]
                source_sin = source_sin[attn.rotary_emb.layername]
        else:
            latent = attn.compressor(hidden_states)
            source_cos, source_sin = global_metadata.rope(
                attn.rotary_emb.layername, global_metadata.swa.num_input_tokens
            )
        latent = self._gather_cache_rows(latent, local_metadata.swa)
        self._write_compressed_caches(attn, latent, source_cos, source_sin, global_metadata)

    def forward(self, attn, positions, hidden_states, output=None):
        # Every layer has SWA metadata carrying the batch's PCP and prefill state.
        metadata = (
            get_forward_context().attn_metadata[self.swa_prefix]
            if get_forward_context().attn_metadata is not None
            else None
        )
        if isinstance(metadata, AscendDSAV41PCPMetadata):
            needs_global_metadata = True
            assert metadata.global_metadata is not None
            has_prefill = metadata.global_metadata.num_prefills > 0
        else:
            needs_global_metadata = False
            has_prefill = False
        projector = attn.dsa_attn.dsa_attn.impl
        # V4 owns the quantized O modules and their batch-scoped collective mode.
        # V4.1 already projects padded output even on empty query ranks.
        with projector._parallel_o_proj.batch(needs_global_metadata=needs_global_metadata, has_prefill=has_prefill):
            return super().forward(attn, positions, hidden_states, output)
