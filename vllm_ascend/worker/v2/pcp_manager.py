# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/pcp_manager.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.pcp_manager import PCPManager, RankSegment
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.utils import apply_prefill_as_decode_mask, has_requests_to_run_as_prefill
from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.utils import (
    is_pd_decode_recompute_scheduler_enabled,
    vllm_version_is,
)
from vllm_ascend.worker.v2.attn_utils import build_attn_state
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import BatchReqState
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import AdmittedDraftCounts
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    DraftAllocation = tuple[torch.Tensor, torch.Tensor, int, AdmittedDraftCounts | None]


@dataclass(frozen=True)
class ShardedAVDispatch:
    """One allocation shared by graph dispatch, target preparation and PCP partitioning."""

    idx_mapping: torch.Tensor
    allocation: "DraftAllocation"
    query_lens: np.ndarray
    chunks_by_rank: list[list[tuple[int, int, int]]] | None


@dataclass(frozen=True)
class AscendPCPAttentionContext:
    """Canonical global PCP view for one attention step."""

    # The global batch and its associated metadata, used to build DSA attention metadata.
    global_batch: AscendInputBatch
    global_block_tables: tuple[torch.Tensor, ...]
    global_slot_mappings: torch.Tensor
    hidden_restore_idx: torch.Tensor
    padded_gather_idx: torch.Tensor | None = None
    gathered_kv_write_mask: torch.Tensor | None = None
    # Device snapshot of allocated manager-block counts in global request order.
    global_block_table_num_blocks: torch.Tensor | None = None
    # Original batch row for each local request, in upstream segment order.
    local_to_global_req_indices: tuple[int, ...] | None = None
    # Actual local tokens in the unpartitioned batch, excluding padding.
    local_token_indices: torch.Tensor | None = None
    # Width of the selected uniform FULL graph; None preserves AV offsets.
    graph_uniform_query_len: int | None = None
    # Padded tensor width consumed by each rank's model forward.
    local_num_tokens: int | None = None
    # Local request order, including dual-chunk duplicates and graph padding.
    local_request_state_indices: torch.Tensor | None = None
    # CPU slices before padding, in the exact order used to partition this step.
    segments_by_rank: list[list[RankSegment]] | None = None

    # Shared across steps, with storage isolated from the local Group mapping.
    _kernel_block_table_groups: dict[int, tuple[AttentionGroup, torch.Tensor | None]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def for_attention_group(self, attn_group: AttentionGroup) -> "AscendPCPAttentionContext":
        """Expose global tables in the same units as this Group's local table."""
        if attn_group.kernel_block_size is None:
            return self
        assert attn_group.kernel_block_table is not None
        group_id = attn_group.kv_cache_group_id
        block_table = self.global_block_tables[group_id]
        blocks_per_manager = attn_group.kv_cache_spec.block_size // attn_group.kernel_block_size
        cached = self._kernel_block_table_groups.get(id(attn_group))
        if cached is None:
            global_group = replace(attn_group, kernel_block_table=torch.empty_like(attn_group.kernel_block_table))
            counts_buffer = None
        else:
            global_group, counts_buffer = cached
        # Cache binding can set a stride after metadata builders are created.
        global_group.kernel_block_stride = attn_group.kernel_block_stride
        assert global_group.kernel_block_table is not None
        if (
            block_table.shape[0] > global_group.kernel_block_table.shape[1]
            or block_table.shape[1] * blocks_per_manager > global_group.kernel_block_table.shape[2]
        ):
            raise RuntimeError("PCP global block table exceeds the AttentionGroup mapping capacity.")
        global_tables = list(self.global_block_tables)
        global_tables[group_id] = global_group.map_to_kernel_block_table(block_table)
        global_counts = self.global_block_table_num_blocks
        if global_counts is not None:
            if counts_buffer is None:
                counts_buffer = torch.empty(
                    (global_counts.shape[0], global_group.kernel_block_table.shape[1]),
                    dtype=global_counts.dtype,
                    device=global_counts.device,
                )
            counts = counts_buffer[:, : global_counts.shape[1]]
            counts.copy_(global_counts)
            counts[group_id].mul_(blocks_per_manager)
            global_counts = counts
        self._kernel_block_table_groups[id(attn_group)] = (global_group, counts_buffer)
        return replace(
            self,
            global_block_tables=tuple(global_tables),
            global_block_table_num_blocks=global_counts,
        )


class AscendPCPManager(PCPManager):
    """PCP manager that refreshes Ascend-only local-batch metadata."""

    vllm_config: VllmConfig
    kv_cache_config: KVCacheConfig | None = None
    _hidden_restore_idx: torch.Tensor | None
    _global_batch_slot_mappings: torch.Tensor | None
    _gathered_kv_slot_mappings: torch.Tensor | None
    _pad_slot_id: torch.Tensor
    # The runner's global input buffers, which back global graph metadata.
    global_input_buffers: AscendInputBuffers | None = None
    # Draft-only attention layers; metadata built only for them runs replicated.
    _draft_layer_names: frozenset[str] = frozenset()
    # MTP/Eagle3 shard draft prefill. DFlash and its subclasses use the global batch.
    _is_draft_prefill_sharded: bool = False
    # The batch restore_for_sampling handed to sampling and the speculator.
    _sampling_global_batch: InputBatch | None = None
    # Draft input buffers and row count overwritten by staged rank-local
    # draft prefill inputs; the rows are stashed in the _draft_*_stash buffers.
    _staged_draft_inputs: tuple[InputBuffers, int] | None = None
    # Short prefills that PCP dispatches through the decode path. The runner
    # publishes this before graph dispatch; partition_batch later receives the
    # same mask on AscendInputBatch and keeps the original request phase intact.
    _dispatch_prefill_runs_as_decode_np: np.ndarray | None = None
    _adaptive_global_num_tokens: int | None = None
    sharded_av: ShardedAVDispatch | None = None
    _graph_uniform_query_len: int | None = None

    def __init__(
        self,
        pcp_world_size: int,
        pcp_rank: int,
        device: torch.device,
        shard_decode_requests: bool = False,
        max_num_reqs: int | None = None,
        max_num_tokens: int | None = None,
        block_tables: BlockTables | None = None,
        dcp_world_size: int = 1,
        dcp_rank: int = 0,
        cp_interleave: int = 1,
        moe_gathers_tokens: bool = False,
    ) -> None:
        super().__init__(
            pcp_world_size=pcp_world_size,
            pcp_rank=pcp_rank,
            device=device,
            shard_decode_requests=shard_decode_requests,
            max_num_reqs=max_num_reqs,
            max_num_tokens=max_num_tokens,
            block_tables=block_tables,
            dcp_world_size=dcp_world_size,
            dcp_rank=dcp_rank,
            cp_interleave=cp_interleave,
            moe_gathers_tokens=moe_gathers_tokens,
        )
        self._kernel_block_table_groups: dict[int, tuple[AttentionGroup, torch.Tensor | None]] = {}
        self._segments_by_rank: list[list[RankSegment]] | None = None

        if max_num_reqs is not None and max_num_tokens is not None:
            # Global draft input rows overwritten while the rank-local draft
            # prefill inputs are staged; restore_draft_prefill copies them back.
            # Each active stash slice is copied in full before it is read.
            self._draft_input_ids_stash = torch.empty(max_num_tokens, dtype=torch.int32, device=device)
            self._draft_positions_stash = torch.empty(max_num_tokens, dtype=torch.int64, device=device)
            self._draft_is_padding_stash = torch.empty(max_num_tokens, dtype=torch.bool, device=device)
            # Restore indices cover the global graph extent, which can exceed
            # the scheduled tokens that upstream assigns to rank segments.
            # _pad_hidden_restore_idx writes both scheduled and padding rows.
            self._hidden_restore_idx_buffer = torch.empty(max_num_tokens, dtype=torch.int64, device=device)

    def should_partition_profile(self, is_profile: bool) -> bool:
        # NPUModelRunner.profile_run already computes a rank-local budget
        # including replicated requests and graph padding. Do not shard it twice.
        return False

    def set_block_tables(self, block_tables: BlockTables | None) -> None:
        super().set_block_tables(block_tables)
        if block_tables is None:
            return
        slot_dtype = block_tables.slot_mappings.dtype
        # PCP supplies its own output buffers to compute_slot_mappings, so their
        # dtype must match Ascend block-table slots for cache-write operators.
        if self._global_batch_slot_mappings is not None and self._global_batch_slot_mappings.dtype != slot_dtype:
            shape = self._global_batch_slot_mappings.shape
            device = self._global_batch_slot_mappings.device
            self._global_batch_slot_mappings = None
            self._global_batch_slot_mappings = torch.empty(shape, dtype=slot_dtype, device=device)
        if self._gathered_kv_slot_mappings is not None and self._gathered_kv_slot_mappings.dtype != slot_dtype:
            shape = self._gathered_kv_slot_mappings.shape
            device = self._gathered_kv_slot_mappings.device
            self._gathered_kv_slot_mappings = None
            self._gathered_kv_slot_mappings = torch.empty(shape, dtype=slot_dtype, device=device)
        if self._pad_slot_id.dtype != slot_dtype:
            self._pad_slot_id = self._pad_slot_id.to(slot_dtype)

    def set_runner_state(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        global_input_buffers: AscendInputBuffers,
    ) -> None:
        """Set runner state that upstream's constructor does not receive."""
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.global_input_buffers = global_input_buffers

    def set_speculator(self, speculator: "DraftModelSpeculator") -> None:
        """Only target-dependent AR drafts consume the local prefill batch."""
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

        self._draft_layer_names = frozenset(speculator.draft_attn_layer_names)
        # Match the caller of PCPManager.prepare_draft_prefill. Physical PCP
        # size is shared by all drafts and says nothing about their aux rows.
        self._is_draft_prefill_sharded = isinstance(speculator, TargetDependentARSpeculator)

    def clear_adaptive_dispatch(self) -> None:
        """Clear the previous step's budget before dummy or non-AV execution."""
        self._adaptive_global_num_tokens = None
        self.sharded_av = None

    def set_adaptive_dispatch(
        self,
        *,
        num_tokens_after_av: int,
        num_scheduled_tokens: np.ndarray,
        num_draft_tokens: np.ndarray,
        is_prefilling: np.ndarray,
    ) -> None:
        """Save a replicated AV budget. No per-request host transfer is needed."""
        self.clear_adaptive_dispatch()
        verification = num_draft_tokens > 0
        num_verify_reqs = int(np.count_nonzero(verification))
        if not verification[:num_verify_reqs].all():
            raise ValueError("Adaptive PCP requires verification requests to form a contiguous prefix.")
        if self.shard_decode_requests:
            raise ValueError("Sharded PCP requires per-request draft allocation before dispatch.")
        if is_prefilling[:num_verify_reqs].any():
            raise ValueError("Adaptive PCP requires the scheduler to disable prefill draft placeholders.")
        removed = int(num_scheduled_tokens.sum()) - num_tokens_after_av
        if not 0 <= removed <= int(num_draft_tokens.sum()):
            raise ValueError("Adaptive PCP budget must retain all non-draft input rows.")
        self._adaptive_global_num_tokens = num_tokens_after_av

    def set_sharded_adaptive_dispatch(
        self,
        batch_state: "BatchReqState",
        idx_mapping: torch.Tensor,
        allocation: "DraftAllocation",
    ) -> None:
        """Materialize exact widths once, before selecting a rank-local graph."""
        self.clear_adaptive_dispatch()
        drafts = batch_state.num_draft_tokens_np
        assert self.shard_decode_requests and drafts is not None
        scheduled = batch_state.num_scheduled_tokens
        if np.any(batch_state.is_prefilling_np & (drafts > 0)):
            raise ValueError("Adaptive PCP requires the scheduler to disable prefill draft placeholders.")
        _, _, budget, admitted = allocation
        if budget == 0:
            widths = scheduled - drafts
        elif budget == int(drafts.sum()):
            widths = scheduled
        else:
            if admitted is None:
                raise RuntimeError("Sharded PCP requires admitted draft counts for partial verification.")
            kept = admitted.wait()
            if kept.shape != drafts.shape or np.any((kept < 0) | (kept > drafts)):
                raise ValueError("Invalid per-request PCP draft allocation.")
            widths = scheduled - drafts + kept
        if int(widths.sum()) != batch_state.num_tokens or np.any(widths <= 0):
            raise ValueError("PCP query lengths do not match the adaptive verification budget.")
        prefilling = apply_prefill_as_decode_mask(
            batch_state.is_prefilling_np, self._dispatch_prefill_runs_as_decode_np
        )
        chunks = None if prefilling.any() else self._balance_decode_chunks(widths)
        self.sharded_av = ShardedAVDispatch(idx_mapping, allocation, widths, chunks)

    def _balance_decode_chunks(self, widths: np.ndarray) -> list[list[tuple[int, int, int]]] | None:
        """Improve on round-robin without increasing the maximum requests per rank.

        Assign a wave of P requests in descending width to the P least-loaded
        ranks in order. Keep the original batch order within each shard, and
        retain upstream ownership on ties. All ranks use the same admitted widths.
        """
        size = self.pcp_world_size
        if len(widths) <= size:
            return None
        peak = max(int(widths[rank::size].sum()) for rank in range(size))
        if peak <= max(int(widths.max()), (int(widths.sum()) + size - 1) // size):
            return None

        lengths = widths.tolist()
        order = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)
        loads = [0] * size
        owners = [0] * len(lengths)
        for start in range(0, len(order), size):
            ranks = sorted(range(size), key=loads.__getitem__)
            for idx, rank in zip(order[start : start + size], ranks):
                owners[idx] = rank
                loads[rank] += lengths[idx]
        if max(loads) >= peak:
            return None
        chunks: list[list[tuple[int, int, int]]] = [[] for _ in range(size)]
        for idx, rank in enumerate(owners):
            chunks[rank].append((idx, 0, lengths[idx]))
        return chunks

    def _uses_adaptive_layout(self, batch: AscendInputBatch) -> bool:
        return (
            self._adaptive_global_num_tokens is not None
            and batch.num_draft_tokens_per_req is not None
            and not batch.is_dummy
        )

    def _build_batch_layout(
        self,
        num_scheduled_tokens: np.ndarray,
        num_computed_tokens: np.ndarray,
        is_prefilling: np.ndarray,
        query_start_loc_np: np.ndarray,
        padded_num_tokens: int | None = None,
    ) -> tuple[list[list[RankSegment]], list[int]]:
        # Parent partition_batch sets _global_batch before this call. Only the
        # partition counts change: the global scheduling bounds stay intact.
        batch = self._global_batch
        partition_num_tokens = num_scheduled_tokens
        if self.sharded_av is not None and batch is not None and not batch.is_dummy:
            partition_num_tokens = self.sharded_av.query_lens
        elif batch is not None and self._uses_adaptive_layout(batch):
            # CPU offsets preserve the total verification prefix, not individual
            # AV lengths. Every rank copies this entire prefix in the same order.
            partition_num_tokens = np.diff(query_start_loc_np[: batch.num_reqs + 1])
        segments, counts = super()._build_batch_layout(
            partition_num_tokens,
            num_computed_tokens,
            is_prefilling,
            query_start_loc_np,
            padded_num_tokens=padded_num_tokens,
        )
        self._segments_by_rank = segments
        return segments, counts

    def _restore_adaptive_metadata(self, global_batch: AscendInputBatch, local_batch: AscendInputBatch) -> None:
        """Restore device lengths and host bounds after partitioning and padding.

        Parent partition_batch creates local metadata from placeholder counts
        and clears local draft metadata. Use the untouched global batch to
        identify the replicated prefix; keep local CPU offsets as placeholders.
        """
        verification = global_batch.num_draft_tokens_per_req > 0
        num_verify_reqs = int(np.count_nonzero(verification))
        # sort_batch_req_ids places verification requests first; they are never
        # split or reordered when decode is replicated.
        # Prefix continuity and replication were checked once before dispatch.
        local_batch.query_start_loc[: num_verify_reqs + 1].copy_(global_batch.query_start_loc[: num_verify_reqs + 1])
        local_batch.seq_lens[:num_verify_reqs].copy_(global_batch.seq_lens[:num_verify_reqs])
        # Keep host lengths as scheduling bounds, as in ordinary AV preparation.
        local_batch.num_scheduled_tokens[:num_verify_reqs] = global_batch.num_scheduled_tokens[:num_verify_reqs]
        local_batch.seq_lens_cpu_upper_bound[:num_verify_reqs].copy_(
            global_batch.seq_lens_cpu_upper_bound[:num_verify_reqs]
        )
        local_batch.seq_lens_np[:num_verify_reqs] = global_batch.seq_lens_np[:num_verify_reqs]

    # TODO(vllm-project/vllm#69512): Remove the local short-prefill
    # classification, dispatch sizing, and PCP partitioning overrides
    # once all supported vLLM versions provide equivalent behavior.
    def prepare_pcp_batch_req_state(self, batch_state):
        """Classify cached one-token prompt tails as PCP decode work.

        Request lifecycle state remains in ``is_prefilling_np``. The separate
        mask controls graph dispatch and PCP partitioning for every attention
        backend. Fresh prompts normally stay on the prefill path.
        A PD consumer recomputes the last prompt token as decode, so DCP
        must replicate that query before attention splits the local batch.
        """
        if batch_state is None or not batch_state.has_prefill:
            return batch_state
        pd_recompute = self.dcp_world_size > 1 and is_pd_decode_recompute_scheduler_enabled(self.vllm_config)
        if not self.shard_decode_requests and not pd_recompute:
            return batch_state

        num_new_tokens = batch_state.num_scheduled_tokens
        num_draft_tokens = getattr(batch_state, "num_draft_tokens_np", None)
        if num_draft_tokens is not None:
            num_new_tokens = num_new_tokens - num_draft_tokens
        one_token_ext = num_new_tokens == 1
        if not pd_recompute:
            one_token_ext &= batch_state.num_computed_prefill_tokens_np > 0
        prefill_runs_as_decode = batch_state.is_prefilling_np & one_token_ext
        if not prefill_runs_as_decode.any():
            return batch_state
        decode_graph_eligible = bool((prefill_runs_as_decode | ~batch_state.is_prefilling_np).all())
        return batch_state._replace(
            prefill_runs_as_decode_np=prefill_runs_as_decode,
            decode_graph_eligible=decode_graph_eligible,
        )

    def set_dispatch_batch_req_state(self, batch_state) -> None:
        """Keep dispatch classification in the runner's final request order.

        FlashMLA can reorder requests after PCP classification. Dispatch must
        use the reordered mask, just like the subsequent batch partition.
        """
        self._dispatch_prefill_runs_as_decode_np = getattr(batch_state, "prefill_runs_as_decode_np", None)

    # TODO: Remove this override once all supported vLLM versions handle
    # empty PCP chunks without replicating prefills under DCP.
    def replicated_requests(self, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray) -> np.ndarray:
        # Upstream replicates short prefills because empty chunks can give
        # the sparse MLA indexer different local row counts and DCP gather
        # plans across ranks. Ascend plans KV gathers from the global batch,
        # so even ranks with no local queries participate. Only decode needs
        # replicated queries.
        return ~np.asarray(is_prefilling, dtype=np.bool_)

    def _iter_rank_chunks(
        self, rank: int, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray
    ) -> Iterator[tuple[int, int, int]]:
        dispatch = self.sharded_av
        if dispatch is not None and dispatch.chunks_by_rank is not None and num_scheduled_tokens is dispatch.query_lens:
            yield from dispatch.chunks_by_rank[rank]
            return
        yield from super()._iter_rank_chunks(rank, num_scheduled_tokens, is_prefilling)

    def get_num_tokens_for_dispatch(
        self,
        num_scheduled_tokens: np.ndarray,
        is_prefilling: np.ndarray,
    ) -> int:
        """Size dispatch from the same phase classification as partitioning."""
        effective_is_prefilling = apply_prefill_as_decode_mask(is_prefilling, self._dispatch_prefill_runs_as_decode_np)
        if self.sharded_av is not None:
            num_scheduled_tokens = self.sharded_av.query_lens
        num_tokens = super().get_num_tokens_for_dispatch(num_scheduled_tokens, effective_is_prefilling)
        if self._adaptive_global_num_tokens is None:
            return num_tokens
        removed = int(num_scheduled_tokens.sum()) - self._adaptive_global_num_tokens
        if not 0 <= removed <= num_tokens:
            raise ValueError("Adaptive PCP dispatch requires a valid replicated token budget.")
        return num_tokens - removed

    @staticmethod
    def validate_config(
        vllm_config: VllmConfig,
        supports_mm_inputs: bool,
    ) -> None:
        """Validate the graph-safe Ascend MRV2 PCP configuration."""
        model_config = vllm_config.model_config
        pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        if pcp_size <= 1:
            return

        if model_config.is_encoder_decoder:
            raise NotImplementedError("MRV2 PCP does not support encoder-decoder models yet.")
        if vllm_config.lora_config is not None:
            raise NotImplementedError("MRV2 PCP does not support LoRA yet.")

        speculative_config = vllm_config.speculative_config
        if speculative_config is not None:
            if speculative_config.method not in ("mtp", "eagle3", "dspark", "dflash"):
                raise NotImplementedError(
                    "Ascend MRV2 PCP supports speculative decoding only with MTP, Eagle3, DSpark and DFlash."
                )

        cudagraph_mode = vllm_config.compilation_config.cudagraph_mode
        if cudagraph_mode == CUDAGraphMode.FULL:
            raise NotImplementedError("MRV2 PCP does not support FULL CUDA graphs.")

    def get_global_graph_shape(self, batch_desc: BatchExecutionDescriptor) -> tuple[int, int] | None:
        """Global (requests, tokens) needed by graph-stable cache and restore buffers."""
        if not self.shard_decode_requests or batch_desc.cg_mode != CUDAGraphMode.FULL:
            return None
        assert batch_desc.num_reqs is not None
        return self._global_graph_shape(
            batch_desc.num_reqs, batch_desc.num_tokens, batch_desc.uniform_token_count, batch_desc.max_query_len
        )

    def _global_graph_shape(
        self, local_reqs: int, local_tokens: int, uniform_width: int | None, max_width: int | None
    ) -> tuple[int, int]:
        """Use the same capacities during dummy capture and real replay."""
        buffers = self.global_input_buffers
        assert buffers is not None
        reqs = min(local_reqs * self.pcp_world_size, buffers.max_num_reqs)
        if uniform_width is not None:
            reqs = min(reqs, buffers.max_num_tokens // uniform_width)
            return reqs, reqs * uniform_width

        # A varlen graph fixes token and request capacities independently.
        # The average width of its dummy batch is not a per-request limit.
        assert max_width is not None
        tokens = min(local_tokens * self.pcp_world_size, buffers.max_num_tokens, reqs * max_width)
        return reqs, tokens

    def _full_decode_requests_are_token_sized(self, global_batch: AscendInputBatch) -> bool:
        """Whether a FULL_DECODE_ONLY graph replays exactly one token per padded request.

        When that holds, request-shaped metadata must be padded to the token
        extent. Speculative (MTP/Eagle3) decode slots may carry more than one
        token, so their request metadata is kept at the request extent instead.
        """
        return (
            not has_requests_to_run_as_prefill(global_batch)
            and self.vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            and global_batch.num_draft_tokens == 0
            and not getattr(self.vllm_config.speculative_config, "enable_adaptive_verification", False)
        )

    def partition_batch(
        self,
        input_batch: AscendInputBatch,
        batch_desc: BatchExecutionDescriptor,
    ) -> AscendInputBatch:
        """Partition the batch and update Ascend-specific local metadata."""
        self._graph_uniform_query_len = (
            batch_desc.uniform_token_count if batch_desc.cg_mode == CUDAGraphMode.FULL else None
        )
        prefill_runs_as_decode = getattr(input_batch, "prefill_runs_as_decode_np", None)
        effective_is_prefilling = apply_prefill_as_decode_mask(input_batch.is_prefilling_np, prefill_runs_as_decode)
        partition_input = input_batch
        if not np.array_equal(effective_is_prefilling, input_batch.is_prefilling_np):
            # Upstream PCP accepts only one phase mask. Give it the compute-path
            # view while retaining the original InputBatch as the global view
            # used by prompt preparation, sampling, and request lifecycle code.
            # mypy skips the vLLM dataclass fields inherited by AscendInputBatch.
            partition_input = replace(  # type: ignore[call-arg]
                input_batch,
                is_prefilling_np=effective_is_prefilling,
                has_prefill=bool(effective_is_prefilling.any()),
            )
        local_batch = super().partition_batch(partition_input, batch_desc)
        assert isinstance(local_batch, AscendInputBatch)
        if vllm_version_is("0.36.0"):
            # v0.36.0's upstream partition_batch resets the local draft metadata;
            # main keeps the target verification width on every PCP rank.
            local_batch = replace(  # type: ignore[call-arg]
                local_batch,
                num_draft_tokens=input_batch.num_draft_tokens,
                num_draft_tokens_per_req=input_batch.num_draft_tokens_per_req,
            )
        self._global_batch = input_batch

        if prefill_runs_as_decode is not None:
            global_flags = {
                int(req_state): bool(flag)
                for req_state, flag in zip(
                    input_batch.idx_mapping_np[: input_batch.num_reqs],
                    prefill_runs_as_decode,
                )
            }
            local_flags: npt.NDArray[np.bool_] = np.zeros(local_batch.num_reqs_after_padding, dtype=np.bool_)
            local_flags[: local_batch.num_reqs] = np.fromiter(
                (global_flags[int(req_state)] for req_state in local_batch.idx_mapping_np[: local_batch.num_reqs]),
                dtype=np.bool_,
                count=local_batch.num_reqs,
            )
            local_batch = replace(  # type: ignore[call-arg]
                local_batch,
                prefill_runs_as_decode_np=local_flags,
                decode_graph_eligible=input_batch.decode_graph_eligible,
            )
        # A sharded decode graph is sized per rank, so upstream can pad the
        # local requests. Replicated decode graphs are padded below instead.
        padded_num_reqs = batch_desc.num_reqs if batch_desc.cg_mode == CUDAGraphMode.FULL else None
        local_batch = self._finalize_partition(input_batch, local_batch, padded_num_reqs)
        if self._uses_adaptive_layout(input_batch):
            self._restore_adaptive_metadata(input_batch, local_batch)
        # Upstream draft prefill reuses _local_batch; keep it the exact batch the
        # target ran, including Ascend FIA/graph padding, so the draft input
        # length equals the target metadata's last query offset.
        self._local_batch = local_batch
        self._sampling_global_batch = None
        return local_batch

    def _finalize_partition(
        self,
        global_batch: AscendInputBatch,
        local_batch: AscendInputBatch,
        padded_num_reqs: int | None,
    ) -> AscendInputBatch:
        """Refresh Ascend-only local metadata after upstream PCP partitioning."""
        self._pad_hidden_restore_idx(global_batch)
        if not self.shard_decode_requests:
            local_batch = self._pad_replicated_decode_graph(global_batch, local_batch)
        elif padded_num_reqs is not None:
            if self._graph_uniform_query_len is None:
                self._pad_sharded_varlen_query_start_loc(local_batch)
            else:
                self._pad_uniform_query_start_loc(local_batch, self._graph_uniform_query_len)

        if local_batch.num_tokens == 0:
            # An empty rank keeps one zero-token placeholder request whose
            # device sequence length upstream already sets to zero.
            local_batch.seq_lens_cpu_upper_bound.zero_()
        # PCP partitioning already materializes the local segment end positions on CPU.
        local_batch.seq_lens_np = local_batch.seq_lens_cpu_upper_bound.numpy()
        # Preserve the global attention state for decode-only batches, including
        # empty ranks, before upstream clears local draft metadata.
        if not has_requests_to_run_as_prefill(global_batch):
            return local_batch

        local_batch.attn_state = build_attn_state(
            self.vllm_config,
            local_batch.seq_lens_np[: local_batch.num_reqs],
            local_batch.num_reqs,
            local_batch.num_scheduled_tokens,
            local_batch.num_scheduled_tokens,
            kv_cache_config=self.kv_cache_config,
        )
        return local_batch

    def _pad_hidden_restore_idx(self, global_batch: AscendInputBatch) -> None:
        """Extend restore indices to the global padded extent.

        Rows past the scheduled tokens restore gathered row 0 and are zeroed
        by ``restore_hidden_states``.
        """
        assert self._hidden_restore_idx is not None
        num_tokens = global_batch.num_tokens
        restore_idx = self._hidden_restore_idx_buffer[: global_batch.num_tokens_after_padding]
        restore_idx[:num_tokens].copy_(self._hidden_restore_idx[:num_tokens])
        restore_idx[num_tokens:].zero_()
        self._hidden_restore_idx = restore_idx

    @staticmethod
    def _pad_sharded_varlen_query_start_loc(local_batch: AscendInputBatch) -> None:
        """Preserve admitted widths; assign all extra rows to dummy requests."""
        tokens = local_batch.num_tokens
        extra = local_batch.num_tokens_after_padding - tokens
        if not extra:
            return
        # The upstream placeholder on an idle rank is a dummy row too.
        actual = local_batch.num_reqs if tokens else 0
        padding = local_batch.num_reqs_after_padding - actual
        if padding <= 0 or extra < 0:
            raise ValueError("PCP variable-length decode graph cannot hold this shard.")
        offsets = local_batch.query_start_loc_np
        offsets[actual + 1 :] = tokens + np.arange(1, padding + 1, dtype=np.int32) * extra // padding
        async_tensor_h2d(offsets, out=local_batch.query_start_loc)

    @staticmethod
    def _pad_uniform_query_start_loc(local_batch: AscendInputBatch, query_len: int | None) -> None:
        """Give every row of a uniform FULL graph the captured query width.

        FIA needs query offsets that cover the whole padded input, including
        padding rows and the placeholder of an empty rank. Their sequence
        lengths and slots stay invalid.
        """
        if query_len is None:
            return
        num_reqs = local_batch.num_reqs_after_padding
        local_batch.query_start_loc_np[:] = np.arange(num_reqs + 1, dtype=np.int32) * query_len
        async_tensor_h2d(local_batch.query_start_loc_np, out=local_batch.query_start_loc)

    def _pad_replicated_decode_graph(
        self,
        global_batch: AscendInputBatch,
        local_batch: AscendInputBatch,
    ) -> AscendInputBatch:
        """Pad a replicated decode batch to the fixed FULL-graph layout."""
        graph_num_tokens = global_batch.num_tokens_after_padding
        is_decode_only = not has_requests_to_run_as_prefill(global_batch)
        is_full_decode_graph = self._full_decode_requests_are_token_sized(global_batch)
        graph_num_reqs = (
            global_batch.num_tokens_after_padding if is_full_decode_graph else global_batch.num_reqs_after_padding
        )
        # The base PCP manager may already honor ``padded_num_tokens`` while
        # leaving request-shaped metadata at the actual request count. Pad when
        # either extent is still short so the runtime metadata matches the fixed
        # graph capture layout.
        needs_token_padding = graph_num_tokens > local_batch.num_tokens_after_padding
        needs_request_padding = graph_num_reqs > local_batch.num_reqs_after_padding
        # Upstream may pad request capacity without extending query offsets.
        needs_query_padding = (
            global_batch.query_start_loc_np.size > graph_num_reqs
            and local_batch.query_start_loc_np[-1] != global_batch.query_start_loc_np[graph_num_reqs]
        )
        if not is_decode_only or not (needs_token_padding or needs_request_padding or needs_query_padding):
            return local_batch

        assert self._input_buffers is not None
        input_buffers = self._input_buffers
        actual_tokens = local_batch.num_tokens
        actual_reqs = local_batch.num_reqs
        if graph_num_tokens > input_buffers.max_num_tokens:
            raise RuntimeError(
                "PCP graph token count exceeds the local input buffer: "
                f"{graph_num_tokens} > {input_buffers.max_num_tokens}."
            )
        if graph_num_reqs > input_buffers.max_num_reqs:
            raise RuntimeError(
                "PCP graph request count exceeds the local input buffer: "
                f"{graph_num_reqs} > {input_buffers.max_num_reqs}."
            )
        input_buffers.input_ids[actual_tokens:graph_num_tokens].zero_()
        input_buffers.positions[actual_tokens:graph_num_tokens].zero_()
        input_buffers.is_padding[actual_tokens:graph_num_tokens].fill_(True)
        input_buffers.seq_lens[actual_reqs:graph_num_reqs].zero_()

        # Decode requests are replicated on every PCP rank, so the global
        # FULL-graph query layout is also the authoritative rank-local
        # layout, including any FIA dummy request.
        graph_query_start_loc_np = global_batch.query_start_loc_np[: graph_num_reqs + 1]
        async_tensor_h2d(
            graph_query_start_loc_np,
            out=input_buffers.query_start_loc[: graph_num_reqs + 1],
        )

        seq_lens_cpu_upper_bound = torch.zeros(
            graph_num_reqs,
            dtype=local_batch.seq_lens_cpu_upper_bound.dtype,
        )
        seq_lens_cpu_upper_bound[:actual_reqs].copy_(local_batch.seq_lens_cpu_upper_bound[:actual_reqs])
        return replace(  # type: ignore[call-arg]
            local_batch,
            num_reqs_after_padding=graph_num_reqs,
            num_tokens_after_padding=graph_num_tokens,
            query_start_loc=input_buffers.query_start_loc[: graph_num_reqs + 1],
            query_start_loc_np=graph_query_start_loc_np,
            seq_lens=input_buffers.seq_lens[:graph_num_reqs],
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            input_ids=input_buffers.input_ids[:graph_num_tokens],
            positions=input_buffers.positions[:graph_num_tokens],
            is_padding=input_buffers.is_padding[:graph_num_tokens],
        )

    def prepare_draft_prefill(self, input_batch: InputBatch, input_ids: torch.Tensor) -> None:
        """Shard draft prefill like the target, also for the unpadded batch.

        Fixed-K decode sharding hands sampling and the speculator an unpadded
        view of the global batch (``_expose_unpadded_global_batch``). It has
        the same token order, so it selects the same rank-local tokens.
        """
        if input_batch is self._sampling_global_batch:
            input_batch = self._global_batch
        super().prepare_draft_prefill(input_batch, input_ids)

    def restore_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Restore tokens to the global PCP layout, following the batch length.

        The FIA-padded global ``query_start_loc`` sizes upstream's restore
        indices to ``num_tokens_after_padding``; ``_pad_hidden_restore_idx``
        makes those padding rows valid, and they read as zeros here. Fixed-K
        speculative decode sharding restores to the unpadded global batch
        instead, returning the compact ``num_tokens`` rows.
        """
        # PP and draft states can be strided views; HCCL requires dense inputs.
        restored_hidden_states = super().restore_hidden_states(hidden_states.contiguous())
        if self._global_batch is None:
            return restored_hidden_states

        num_tokens = self._global_batch.num_tokens
        if num_tokens == self._global_batch.num_tokens_after_padding:
            return restored_hidden_states

        restored_hidden_states[num_tokens:].zero_()
        if self._restore_unpadded_global_batch():
            restored_hidden_states = restored_hidden_states[:num_tokens]
        return restored_hidden_states

    def _restore_unpadded_global_batch(self) -> bool:
        """Sampling and replicated drafting consume scheduled global tokens.

        Target graph padding stays private to target attention/capture views.
        The draft chooses its own execution padding after restoration.
        """
        return (
            self.vllm_config.speculative_config is not None
            and self.shard_decode_requests
            and self._global_batch is not None
            and not self._global_batch.is_dummy
        )

    def _expose_unpadded_global_batch(self, global_batch: InputBatch) -> InputBatch:
        """Expose real request boundaries and token extent at restoration."""
        # Preserve the target's batch; expose real request boundaries and
        # token extent at the global restoration boundary.
        return replace(
            global_batch,
            num_tokens_after_padding=global_batch.num_tokens,
            query_start_loc=global_batch.query_start_loc[: global_batch.num_reqs + 1],
            query_start_loc_np=global_batch.query_start_loc_np[: global_batch.num_reqs + 1],
        )

    def restore_for_sampling(
        self,
        hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None, InputBatch]:
        """Restore sampling inputs and remember the batch given to the draft.

        Aux hidden states feed only the speculator. Sharded drafts (Eagle3)
        consume them in the target's rank-local layout, next to the local
        last hidden states; replicated drafts (DSpark) consume them globally.
        """
        assert self._global_batch is not None
        if self._is_draft_prefill_sharded:
            # Keep local aux states for the sharded draft; only sampling needs
            # the main hidden states restored to the global layout.
            hidden_states, _, global_batch = super().restore_for_sampling(hidden_states, None)
        else:
            hidden_states, aux_hidden_states, global_batch = super().restore_for_sampling(
                hidden_states, aux_hidden_states
            )
        if self._restore_unpadded_global_batch():
            global_batch = self._expose_unpadded_global_batch(global_batch)
            num_tokens = global_batch.num_tokens
            hidden_states = hidden_states[:num_tokens]
            if not self._is_draft_prefill_sharded and aux_hidden_states is not None:
                aux_hidden_states = [states[:num_tokens] for states in aux_hidden_states]
        self._sampling_global_batch = global_batch
        return hidden_states, aux_hidden_states, global_batch

    def get_draft_input_buffers(
        self, input_buffers: InputBuffers, num_tokens: int
    ) -> tuple[InputBatch | InputBuffers, torch.Tensor]:
        """Stage rank-local draft prefill inputs at the draft's own addresses.

        Draft graphs are captured against the speculator's input buffers,
        while upstream would return the PCP-local batch buffers. Copy the
        local rows into the captured buffers and restore the overwritten
        global rows in ``restore_draft_prefill``: the speculator reads its
        global positions again after prefill.
        """
        local_batch = self.draft_prefill_batch
        if local_batch is None:
            return super().get_draft_input_buffers(input_buffers, num_tokens)
        num_staged_tokens = local_batch.num_tokens_after_padding
        self._draft_input_ids_stash[:num_staged_tokens].copy_(input_buffers.input_ids[:num_staged_tokens])
        self._draft_positions_stash[:num_staged_tokens].copy_(input_buffers.positions[:num_staged_tokens])
        self._draft_is_padding_stash[:num_staged_tokens].copy_(input_buffers.is_padding[:num_staged_tokens])
        self._staged_draft_inputs = (input_buffers, num_staged_tokens)
        input_buffers.input_ids[:num_staged_tokens].copy_(local_batch.input_ids[:num_staged_tokens])
        input_buffers.positions[:num_staged_tokens].copy_(local_batch.positions[:num_staged_tokens])
        input_buffers.is_padding[:num_staged_tokens].copy_(local_batch.is_padding[:num_staged_tokens])
        return input_buffers, local_batch.is_padding

    def restore_draft_prefill(
        self,
        last_hidden_states: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        staged = self._staged_draft_inputs
        if staged is not None:
            self._staged_draft_inputs = None
            input_buffers, num_tokens = staged
            input_buffers.input_ids[:num_tokens].copy_(self._draft_input_ids_stash[:num_tokens])
            input_buffers.positions[:num_tokens].copy_(self._draft_positions_stash[:num_tokens])
            input_buffers.is_padding[:num_tokens].copy_(self._draft_is_padding_stash[:num_tokens])
        return super().restore_draft_prefill(last_hidden_states, hidden_states)

    # TODO(vllm-project/vllm#65643): Once all supported vLLM versions mark
    # PCP capture and profiling batches, use `input_batch.pcp is not None` in
    # both default and hybrid model states. Remove this method and the
    # _draft_layer_names field populated by set_speculator().
    def is_target_attn_groups(self, attn_groups: list[list[AttentionGroup]]) -> bool:
        """Whether the groups contain a target layer and so need a PCP context.

        Target forwards and the sharded draft prefill use the target groups
        (possibly filtered, e.g. for profiling). Draft decode runs replicated
        on the global batch with its own draft-only groups.
        """
        return any(
            layer_name not in self._draft_layer_names
            for groups in attn_groups
            for group in groups
            for layer_name in group.layer_names
        )

    def refresh_gathered_slot_mappings(self, slot_mappings: torch.Tensor) -> None:
        """Publish updated global slots in the original rank-major PCP layout."""
        assert self._global_batch is not None
        assert self._global_batch_slot_mappings is not None
        global_slots = self._global_batch_slot_mappings[:, : self._global_batch.num_tokens]
        gathered_slots = self._convert_to_gathered_slot_mappings(global_slots)
        if gathered_slots.data_ptr() != slot_mappings.data_ptr():
            slot_mappings.copy_(gathered_slots)

    def _build_sharded_dummy_attention_context(
        self,
        input_batch: AscendInputBatch,
        query_len: int | None,
    ) -> AscendPCPAttentionContext:
        """Mirror the full global graph extent, including varlen token buckets."""
        assert self.global_input_buffers is not None
        assert self._block_tables is not None
        assert self._global_batch_slot_mappings is not None
        max_width = query_len or input_batch.max_query_len
        num_reqs, num_tokens = self._global_graph_shape(
            input_batch.num_reqs_after_padding, input_batch.num_tokens_after_padding, query_len, max_width
        )
        global_batch = AscendInputBatch.make_dummy(
            num_reqs,
            num_tokens,
            self.global_input_buffers,
            max_query_len=max_width,
        )
        # make_dummy refreshes the shared RoPE tables from the global
        # positions, but the model consumes the rank-local ones.
        update_cos_sin(input_batch.positions)
        # Capture and replay consume the same restore-index storage.
        hidden_restore_idx = self._hidden_restore_idx_buffer[:num_tokens]
        torch.arange(num_tokens, device=self.device, out=hidden_restore_idx)
        return AscendPCPAttentionContext(
            global_batch=global_batch,
            local_request_state_indices=input_batch.idx_mapping,
            local_num_tokens=input_batch.num_tokens_after_padding,
            _kernel_block_table_groups=self._kernel_block_table_groups,
            global_block_tables=self._block_tables.get_dummy_block_tables(num_reqs),
            global_slot_mappings=self._global_batch_slot_mappings[:, :num_tokens].fill_(-1),
            hidden_restore_idx=hidden_restore_idx,
        )

    def build_attention_context(
        self,
        input_batch: AscendInputBatch | None = None,
        block_tables: tuple[torch.Tensor, ...] | None = None,
        slot_mappings: torch.Tensor | None = None,
    ) -> AscendPCPAttentionContext:
        """Build PCP context for the current real, capture, or idle DP batch."""
        if input_batch is not None and input_batch.is_dummy:
            # Both capture and runtime dummy batches bypass partition_batch().
            # Saved layout state may be absent or belong to a previous request.
            assert block_tables is not None
            assert slot_mappings is not None
            num_tokens = input_batch.num_tokens_after_padding
            query_len, remainder = divmod(num_tokens, input_batch.num_reqs_after_padding)
            if self.shard_decode_requests:
                spec = getattr(self.vllm_config, "speculative_config", None)
                if getattr(spec, "enable_adaptive_verification", False) and input_batch.max_query_len is not None:
                    return self._build_sharded_dummy_attention_context(input_batch, query_len=None)
                if remainder == 0:
                    return self._build_sharded_dummy_attention_context(input_batch, query_len)
            global_block_table_num_blocks = None
            if self.dcp_world_size > 1:
                assert self._block_tables is not None
                # Match set_dummy_context's initialized spans, including its
                # promised query width and per-group table capacity. Dummy runs
                # have no allocated request-state rows to gather counts from.
                dummy_query_len = input_batch.max_query_len or int(input_batch.num_scheduled_tokens.max())
                seq_lens = input_batch.num_computed_tokens_np[: input_batch.num_reqs] + dummy_query_len
                num_blocks = np.stack(
                    [
                        np.minimum((seq_lens + block_size - 1) // block_size, block_table.shape[1])
                        for block_table, block_size in zip(block_tables, self._block_tables.block_sizes)
                    ]
                )
                global_block_table_num_blocks = torch.from_numpy(num_blocks).to(device=self.device, non_blocking=True)
            restore_start = self.pcp_rank * num_tokens
            return AscendPCPAttentionContext(
                global_batch=input_batch,
                local_request_state_indices=input_batch.idx_mapping,
                local_num_tokens=num_tokens,
                _kernel_block_table_groups=self._kernel_block_table_groups,
                local_to_global_req_indices=tuple(range(input_batch.num_reqs)),
                global_block_tables=block_tables,
                global_block_table_num_blocks=global_block_table_num_blocks,
                global_slot_mappings=slot_mappings.view(slot_mappings.shape[0], self.pcp_world_size, num_tokens)[
                    :, self.pcp_rank
                ],
                hidden_restore_idx=torch.arange(restore_start, restore_start + num_tokens, device=self.device),
            )

        global_batch = self._global_batch
        hidden_restore_idx = self._hidden_restore_idx
        assert global_batch is not None
        local_batch = self._local_batch if input_batch is None else input_batch
        assert local_batch is not None
        assert self._local_gather_idx is not None
        assert self._block_tables is not None
        assert self._global_batch_slot_mappings is not None
        assert hidden_restore_idx is not None
        global_block_table_num_blocks = None
        local_to_global_req_indices = None
        if self.dcp_world_size > 1 and has_requests_to_run_as_prefill(global_batch):
            global_block_table_num_blocks = torch.from_numpy(
                self._block_tables.num_blocks.np[:, global_batch.idx_mapping_np[: global_batch.num_reqs]]
            ).to(device=self.device, non_blocking=True)
            global_rows = {
                int(state): row for row, state in enumerate(global_batch.idx_mapping_np[: global_batch.num_reqs])
            }
            local_to_global_req_indices = tuple(
                global_rows[int(state)] for state in local_batch.idx_mapping_np[: local_batch.num_reqs]
            )
        return AscendPCPAttentionContext(
            global_batch=global_batch,
            local_request_state_indices=local_batch.idx_mapping,
            segments_by_rank=self._segments_by_rank,
            local_num_tokens=local_batch.num_tokens_after_padding,
            _kernel_block_table_groups=self._kernel_block_table_groups,
            local_to_global_req_indices=local_to_global_req_indices,
            local_token_indices=self._local_gather_idx[: local_batch.num_tokens],
            global_block_tables=self._block_tables.gather_block_tables(
                global_batch.idx_mapping,
                global_batch.num_reqs_after_padding,
            ),
            global_slot_mappings=self._global_batch_slot_mappings[:, : global_batch.num_tokens_after_padding],
            hidden_restore_idx=hidden_restore_idx,
            padded_gather_idx=self._padded_gather_idx,
            gathered_kv_write_mask=self._gathered_kv_write_mask,
            global_block_table_num_blocks=global_block_table_num_blocks,
            graph_uniform_query_len=self._graph_uniform_query_len,
        )
