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

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from heapq import merge
from operator import itemgetter
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu import pcp_manager
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.utils import apply_prefill_as_decode_mask, has_requests_to_run_as_prefill
from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.utils import (
    is_pd_decode_recompute_scheduler_enabled,
    vllm_version_is,
)
from vllm_ascend.worker.v2.attn_utils import build_attn_state
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers

# Both v0.36.0 and the main pin before vLLM #71466 use RankSegment.
if TYPE_CHECKING or hasattr(pcp_manager, "QuerySegment"):
    from vllm.v1.attention.ops.pcp import QuerySegment as PCPSegment
else:
    from vllm.v1.worker.gpu.pcp_manager import RankSegment as PCPSegment


if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    from vllm_ascend.ascend_config import AscendConfig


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
    # Padded tensor width consumed by each rank's model forward.
    local_num_tokens: int | None = None
    # Local request order, including dual-chunk duplicates and graph padding.
    local_request_state_indices: torch.Tensor | None = None
    # Upstream PCP partition segments before padding, in the exact order used to partition this step.
    segments_by_rank: list[list[PCPSegment]] | None = None
    # True when each scheduled token belongs to exactly one PCP rank.
    has_unique_rows: bool = False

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


@dataclass(frozen=True)
class PCPDecodePartitionPlan:
    """One CPU snapshot shared by graph/DP dispatch and batch partitioning."""

    req_ids: tuple[str, ...]
    num_scheduled_tokens: np.ndarray
    is_prefilling_np: np.ndarray
    owner_ranks: np.ndarray
    max_num_tokens: int
    max_num_local_rows: int


class AscendPCPManager(PCPManager):
    """PCP manager that refreshes Ascend-only local-batch metadata."""

    decode_balance_enabled: bool = False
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
    defer_sampling_restore: bool = False
    # Draft input buffers and row count overwritten by staged rank-local
    # draft prefill inputs; the rows are stashed in the _draft_*_stash buffers.
    _staged_draft_inputs: tuple[InputBuffers, int] | None = None
    # Short prefills that PCP dispatches through the decode path. The runner
    # publishes this before graph dispatch; partition_batch later receives the
    # same mask on AscendInputBatch and keeps the original request phase intact.
    _dispatch_prefill_runs_as_decode_np: np.ndarray | None = None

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
        self._segments_by_rank: list[list[PCPSegment]] | None = None
        self._num_assigned_tokens = 0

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
        ascend_config: "AscendConfig | None" = None,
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

    # TODO(vllm-project/vllm#69512): Remove the local classification and mask
    # handoff once all supported versions use the same one-token rule for
    # dispatch and partitioning with both sharded and replicated PCP decode.
    def prepare_pcp_batch_req_state(self, batch_state):
        """Run one-token prompt extensions with a computed prefix as PCP decode.

        Keep the prefill lifecycle intact. PCP-only assigns each decode to one
        rank, while PCP+DCP replicates it so every rank sees the full query.
        A PD consumer can also recompute a single token without a cached prefix.
        """
        if batch_state is None or not batch_state.has_prefill:
            return batch_state
        pd_recompute = self.dcp_world_size > 1 and is_pd_decode_recompute_scheduler_enabled(self.vllm_config)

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

    def set_dispatch_batch_req_state(self, batch_state, cost_context_lens: np.ndarray | None = None) -> None:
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

    def get_num_tokens_for_dispatch(
        self,
        num_scheduled_tokens: np.ndarray,
        is_prefilling: np.ndarray,
    ) -> int:
        """Size dispatch from the same phase classification as partitioning."""
        effective_is_prefilling = apply_prefill_as_decode_mask(is_prefilling, self._dispatch_prefill_runs_as_decode_np)
        return super().get_num_tokens_for_dispatch(num_scheduled_tokens, effective_is_prefilling)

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

    def get_global_graph_num_reqs(self, batch_desc: BatchExecutionDescriptor) -> int | None:
        """Global request capacity of a sharded FULL decode graph, if any.

        Dispatch sizes the graph for the largest rank-local batch, while the
        global batch keeps every request for cache updates and sampling.
        """
        if not self.shard_decode_requests or batch_desc.cg_mode != CUDAGraphMode.FULL:
            return None
        # FULL graphs are dispatched only for uniform decode batches.
        assert batch_desc.num_reqs is not None and batch_desc.uniform_token_count is not None
        return self._get_global_graph_num_reqs(batch_desc.num_reqs, batch_desc.uniform_token_count)

    def _get_global_graph_num_reqs(self, num_local_reqs: int, query_len: int) -> int:
        assert self.global_input_buffers is not None
        return min(
            num_local_reqs * self.pcp_world_size,
            self.global_input_buffers.max_num_reqs,
            self.global_input_buffers.max_num_tokens // query_len,
        )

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
        )

    def _build_batch_layout(
        self,
        num_scheduled_tokens: np.ndarray,
        num_computed_tokens: np.ndarray,
        is_prefilling: np.ndarray,
        query_start_loc_np: np.ndarray,
        padded_num_tokens: int | None = None,
    ):
        if hasattr(pcp_manager, "QuerySegment"):
            # Main sizes hidden_restore_idx from the last offset. Ascend graph
            # padding extends the offsets beyond the requests being partitioned.
            query_start_loc_np = query_start_loc_np[: len(num_scheduled_tokens) + 1]
        segments, counts = super()._build_batch_layout(
            num_scheduled_tokens, num_computed_tokens, is_prefilling, query_start_loc_np, padded_num_tokens
        )
        self._segments_by_rank = segments
        # Upstream counts include replicated rows but exclude rank padding.
        self._num_assigned_tokens = sum(counts)
        return segments, counts

    def _prepare_partition_input(self, input_batch: AscendInputBatch) -> AscendInputBatch:
        prefill_runs_as_decode = getattr(input_batch, "prefill_runs_as_decode_np", None)
        effective_is_prefilling = apply_prefill_as_decode_mask(input_batch.is_prefilling_np, prefill_runs_as_decode)
        if np.array_equal(effective_is_prefilling, input_batch.is_prefilling_np):
            return input_batch
        # Upstream PCP accepts only one phase mask. Give it the compute-path
        # view while retaining the original InputBatch as the global view
        # used by prompt preparation, sampling, and request lifecycle code.
        # mypy skips the vLLM dataclass fields inherited by AscendInputBatch.
        return replace(  # type: ignore[call-arg]
            input_batch,
            is_prefilling_np=effective_is_prefilling,
            has_prefill=bool(effective_is_prefilling.any()),
        )

    def partition_batch(
        self,
        input_batch: AscendInputBatch,
        batch_desc: BatchExecutionDescriptor,
    ) -> AscendInputBatch:
        """Partition the batch and update Ascend-specific local metadata."""
        partition_input = self._prepare_partition_input(input_batch)
        return self._partition_prepared_batch(input_batch, partition_input, batch_desc)

    def _partition_prepared_batch(
        self,
        input_batch: AscendInputBatch,
        partition_input: AscendInputBatch,
        batch_desc: BatchExecutionDescriptor,
    ) -> AscendInputBatch:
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

        prefill_runs_as_decode = getattr(input_batch, "prefill_runs_as_decode_np", None)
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
            self._pad_uniform_query_start_loc(global_batch, local_batch)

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
    def _pad_uniform_query_start_loc(global_batch: AscendInputBatch, local_batch: AscendInputBatch) -> None:
        """Give every row of a uniform FULL graph the captured query width.

        FIA needs query offsets that cover the whole padded input, including
        padding rows and the placeholder of an empty rank. Their sequence
        lengths and slots stay invalid.
        """
        num_reqs = local_batch.num_reqs_after_padding
        query_len = local_batch.num_tokens_after_padding // num_reqs
        if np.any(global_batch.num_scheduled_tokens != query_len):
            return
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
        # FULL_DECODE_ONLY graphs capture one token for every padded request.
        # Other graph modes may pad tokens without padding request metadata.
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

    def can_defer_sampling_restore(self) -> bool:
        if not self._is_draft_prefill_sharded or self._hidden_restore_idx is None:
            return False
        batch = self._global_batch
        return batch is not None and not batch.is_dummy and has_requests_to_run_as_prefill(batch)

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
        if self.defer_sampling_restore:
            # Keep the local rows, including PCP padding, intact until sample().
            global_batch = self._global_batch
        elif self._is_draft_prefill_sharded:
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
            if not self.defer_sampling_restore:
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
        query_len: int,
    ) -> AscendPCPAttentionContext:
        """Mirror the global view that prepare_inputs builds for a uniform graph.

        ``make_dummy`` spreads tokens evenly, so a dummy batch is uniform
        exactly when its tokens divide by its requests.
        """
        assert self.global_input_buffers is not None
        assert self._block_tables is not None
        assert self._global_batch_slot_mappings is not None
        num_reqs = self._get_global_graph_num_reqs(input_batch.num_reqs_after_padding, query_len)
        num_tokens = num_reqs * query_len
        global_batch = AscendInputBatch.make_dummy(
            num_reqs,
            num_tokens,
            self.global_input_buffers,
            max_query_len=query_len,
        )
        # make_dummy refreshes the shared RoPE tables from the global
        # positions, but the model consumes the rank-local ones.
        update_cos_sin(input_batch.positions)
        # Capture and replay consume the same restore-index storage.
        hidden_restore_idx = self._hidden_restore_idx_buffer[:num_tokens]
        torch.arange(num_tokens, device=self.device, out=hidden_restore_idx)
        return AscendPCPAttentionContext(
            global_batch=global_batch,
            # Match the shared local indices when graph capacity caps the batch at one rank's width.
            has_unique_rows=global_batch.num_tokens > input_batch.num_tokens_after_padding,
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
            if self.shard_decode_requests and remainder == 0:
                return self._build_sharded_dummy_attention_context(input_batch, query_len)
            restore_start = self.pcp_rank * num_tokens
            return AscendPCPAttentionContext(
                global_batch=input_batch,
                local_request_state_indices=input_batch.idx_mapping,
                local_num_tokens=num_tokens,
                _kernel_block_table_groups=self._kernel_block_table_groups,
                local_to_global_req_indices=tuple(range(input_batch.num_reqs)),
                global_block_tables=block_tables,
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
            has_unique_rows=self._num_assigned_tokens == global_batch.num_tokens,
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
        )


class AscendPCPDecodeBalanceManager(AscendPCPManager):
    """Balance sharded PCP decode requests while preserving prefill partitioning.

    Before graph dispatch, each PCP rank independently builds the same plan
    from CPU metadata without an extra collective. The estimated attention work
    for each decode request is its scheduled token count times its context length.
    It assigns the heaviest decode requests first, preferring ranks with fewer
    decode rows and breaking ties by the least estimated work.

    Prefill chunks reserve rows and tokens on their original ranks. The planner
    keeps round-robin placement unless the candidate fits the local buffers,
    stays within the round-robin peak token count, and lowers peak decode work
    to at most (1 + decode_balance_flatten_guard_tau) times the per-rank mean.

    Graph dispatch uses the peak token count to size the batch. The manager
    also checks that the planned rows fit the buffers and any full graph.
    Batch partitioning reuses the same request owners and then clears the plan.
    """

    # Maximum fractional excess over the mean attention work per rank.
    decode_balance_enabled = True
    decode_balance_flatten_guard_tau: float = 0.10
    _decode_partition_plan: PCPDecodePartitionPlan | None = None
    # Temporary owners for the chunk iterator during sizing and partitioning.
    _decode_owner_ranks: np.ndarray | None = None

    def clear_decode_partition_plan(self) -> None:
        self._decode_partition_plan = None
        self._decode_owner_ranks = None

    def set_runner_state(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        global_input_buffers: AscendInputBuffers,
        ascend_config: "AscendConfig | None" = None,
    ) -> None:
        super().set_runner_state(vllm_config, kv_cache_config, global_input_buffers, ascend_config)
        if ascend_config is not None:
            self.decode_balance_flatten_guard_tau = ascend_config.pcp_decode_balance_flatten_guard_tau

    def set_dispatch_batch_req_state(self, batch_state, cost_context_lens: np.ndarray | None = None) -> None:
        # A failed step can leave a plan behind. Clear it before collecting the
        # next step's state, then create a new plan from final CPU metadata.
        self.clear_decode_partition_plan()
        super().set_dispatch_batch_req_state(batch_state, cost_context_lens)
        if batch_state is None or cost_context_lens is None:
            return
        self.prepare_decode_partition(
            batch_state.req_ids,
            batch_state.num_scheduled_tokens,
            batch_state.is_prefilling_np,
            cost_context_lens,
        )

    def prepare_decode_partition(
        self,
        req_ids: list[str],
        num_scheduled_tokens: np.ndarray,
        is_prefilling: np.ndarray,
        cost_context_lens: np.ndarray,
    ) -> None:
        """Plan once from scheduler CPU counts, without waiting for device lengths."""
        self.clear_decode_partition_plan()
        if not self.shard_decode_requests:
            return
        counts = num_scheduled_tokens.copy()
        # Snapshot the effective phase mask, including prompt tails that run as
        # decode. The helper can return the original array without an override.
        prefilling = apply_prefill_as_decode_mask(is_prefilling, self._dispatch_prefill_runs_as_decode_np).copy()
        if (
            counts.ndim != 1
            or counts.shape != prefilling.shape
            or counts.shape != cost_context_lens.shape
            or len(req_ids) != len(counts)
            or np.any(counts < 0)
            or np.any(cost_context_lens < 0)
        ):
            raise ValueError("Invalid PCP decode planning metadata.")
        decode_indices = np.flatnonzero((counts > 0) & ~prefilling)
        if decode_indices.size == 0:
            return
        owners = self._balance_decode_owners(counts, prefilling, cost_context_lens, decode_indices)
        max_num_tokens, max_num_local_rows = self._get_partition_maxima(counts, prefilling, owners)
        # Keep the dispatch snapshot independent of mutable runner metadata.
        for values in (counts, prefilling, owners):
            values.setflags(write=False)
        self._decode_partition_plan = PCPDecodePartitionPlan(
            req_ids=tuple(req_ids),
            num_scheduled_tokens=counts,
            is_prefilling_np=prefilling,
            owner_ranks=owners,
            max_num_tokens=max_num_tokens,
            max_num_local_rows=max_num_local_rows,
        )
        self._validate_decode_plan_capacity()

    def _get_partition_maxima(self, counts: np.ndarray, prefilling: np.ndarray, owners: np.ndarray) -> tuple[int, int]:
        """Return the peak token and row counts for the planned placement."""
        if self.shard_decode_requests and not prefilling.any():
            # Each scheduled decode contributes one row to its owner rank.
            # Ranks without tokens still need a placeholder row.
            active = owners >= 0
            ranks = owners[active]
            tokens_by_rank: npt.NDArray[np.int64] = np.zeros(self.pcp_world_size, dtype=np.int64)
            np.add.at(tokens_by_rank, ranks, counts[active])
            rows_by_rank = np.bincount(ranks, minlength=self.pcp_world_size)
            return int(tokens_by_rank.max()), max(1, int(rows_by_rank.max()))

        # Use the partition iterator for prefill segments and replicated
        # queries so capacity follows the actual layout.
        self._decode_owner_ranks = owners
        try:
            max_tokens = 0
            max_rows = 1
            for chunks in self._get_rank_chunks(counts, prefilling):
                tokens = rows = 0
                for _, _, chunk_len in chunks:
                    tokens += chunk_len
                    rows += 1
                max_tokens = max(max_tokens, tokens)
                max_rows = max(max_rows, rows)
        finally:
            self._decode_owner_ranks = None
        return max_tokens, max_rows

    def get_num_tokens_for_dispatch(self, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray) -> int:
        """Size dispatch from the decode-balance plan when one is available."""
        plan = self._decode_partition_plan
        if plan is None:
            return super().get_num_tokens_for_dispatch(num_scheduled_tokens, is_prefilling)
        effective_is_prefilling = apply_prefill_as_decode_mask(is_prefilling, self._dispatch_prefill_runs_as_decode_np)
        if not (
            np.array_equal(plan.num_scheduled_tokens, num_scheduled_tokens)
            and np.array_equal(plan.is_prefilling_np, effective_is_prefilling)
        ):
            self.clear_decode_partition_plan()
            raise RuntimeError("PCP dispatch metadata changed after decode planning.")
        return plan.max_num_tokens

    def get_global_graph_num_reqs(self, batch_desc: BatchExecutionDescriptor) -> int | None:
        self.validate_decode_dispatch(batch_desc)
        return super().get_global_graph_num_reqs(batch_desc)

    def _get_local_request_capacity(self, num_global_reqs: int) -> int:
        # At most two prefill segments or one decode row per global request.
        # The logical bound also supports metadata-only managers without buffers.
        capacity = max(1, 2 * num_global_reqs)
        buffers = getattr(self, "_input_buffers", None)
        if buffers is not None:
            capacity = min(capacity, buffers.max_num_reqs)
        block_tables = getattr(self, "_local_block_tables", None)
        if block_tables is not None:
            for table in block_tables:
                capacity = min(capacity, table.shape[0])
        return capacity

    def _validate_decode_plan_capacity(
        self, padded_num_tokens: int | None = None, padded_num_reqs: int | None = None
    ) -> None:
        plan = self._decode_partition_plan
        if plan is None:
            return
        try:
            if padded_num_tokens is not None and padded_num_tokens < plan.max_num_tokens:
                raise RuntimeError("PCP graph token capacity is smaller than the decode plan.")
            if padded_num_reqs is not None and padded_num_reqs < plan.max_num_local_rows:
                raise RuntimeError("PCP graph request capacity is smaller than the decode plan.")
            rows = plan.max_num_local_rows if padded_num_reqs is None else padded_num_reqs
            tokens = plan.max_num_tokens if padded_num_tokens is None else padded_num_tokens
            # Padded graph rows can exceed twice the active request count, so
            # check their physical capacity separately from placement's bound.
            buffers = getattr(self, "_input_buffers", None)
            if buffers is not None and (rows > buffers.max_num_reqs or tokens > buffers.max_num_tokens):
                raise RuntimeError("PCP decode plan exceeds local input buffer capacity.")
            block_tables = getattr(self, "_local_block_tables", None)
            if block_tables is not None and any(rows > table.shape[0] for table in block_tables):
                raise RuntimeError("PCP decode plan exceeds local block table row capacity.")
        except RuntimeError:
            self.clear_decode_partition_plan()
            raise

    def validate_decode_dispatch(self, batch_desc: BatchExecutionDescriptor) -> None:
        """Check the final graph/DP descriptor before preparing global tensors."""
        plan = self._decode_partition_plan
        if plan is None:
            return
        self._validate_decode_plan_capacity(
            batch_desc.num_tokens,
            batch_desc.num_reqs if batch_desc.cg_mode == CUDAGraphMode.FULL else None,
        )
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            q = batch_desc.uniform_token_count
            if (
                q is None
                or q <= 0
                or batch_desc.num_reqs is None
                or bool(plan.is_prefilling_np.any())
                or not np.all(plan.num_scheduled_tokens == q)
                or batch_desc.num_reqs * q != batch_desc.num_tokens
            ):
                self.clear_decode_partition_plan()
                raise RuntimeError("PCP FULL graph requires a matching uniform decode plan.")
            if self.global_input_buffers is not None:
                global_rows = self._get_global_graph_num_reqs(batch_desc.num_reqs, q)
                if global_rows < len(plan.req_ids):
                    self.clear_decode_partition_plan()
                    raise RuntimeError("PCP FULL graph global request capacity is smaller than the decode plan.")

    def _balance_decode_owners(
        self, counts: np.ndarray, prefilling: np.ndarray, computed: np.ndarray, decode_indices: np.ndarray
    ) -> np.ndarray:
        """Place decode requests by estimated attention work within rank capacity.

        Prefill chunks reserve rows and tokens. Greedy placement prefers ranks
        with fewer decode rows, breaking ties by their estimated work. Keep
        round-robin if placement fails or the new peak is too high.
        """
        round_robin: npt.NDArray[np.int32] = np.full(len(counts), -1, dtype=np.int32)
        round_robin[decode_indices] = np.arange(len(decode_indices)) % self.pcp_world_size
        if len(decode_indices) <= 1 or self.pcp_world_size == 1:
            return round_robin

        # Prefill only reserves dispatch space. Tail chunks may have different
        # token counts even though PCP balances the overall prefill work.
        prefill_tokens = [0] * self.pcp_world_size
        prefill_rows = [0] * self.pcp_world_size
        if bool(prefilling.any()):
            for rank, chunks in enumerate(self._get_rank_chunks(counts, prefilling)):
                for req_idx, _, query_len in chunks:
                    if prefilling[req_idx]:
                        prefill_tokens[rank] += query_len
                        prefill_rows[rank] += 1

        round_robin_tokens = prefill_tokens.copy()
        attention_work: dict[int, int] = {}
        baseline_attention_work = [0] * self.pcp_world_size
        # Each of q scheduled queries scans c context positions in the indexer.
        # Use Python integers to avoid overflow when multiplying q and c.
        for req_idx in decode_indices.tolist():
            query_len = int(counts[req_idx])
            owner = int(round_robin[req_idx])
            round_robin_tokens[owner] += query_len
            attention_work[req_idx] = query_len * int(computed[req_idx])
            baseline_attention_work[owner] += attention_work[req_idx]

        baseline_peak = max(baseline_attention_work)
        total_work = sum(baseline_attention_work)
        guard_limit = (1.0 + self.decode_balance_flatten_guard_tau) * total_work / self.pcp_world_size
        # The peak is at least the largest whole request and the rounded-up
        # mean. If that lower bound fails either guard, no placement can pass.
        mean_ceiling = (total_work + self.pcp_world_size - 1) // self.pcp_world_size
        peak_lower_bound = max(max(attention_work.values()), mean_ceiling)
        if peak_lower_bound >= baseline_peak or peak_lower_bound > guard_limit:
            return round_robin

        # Keep the dispatch token count at or below the round-robin peak.
        request_capacity = self._get_local_request_capacity(len(counts))
        token_capacity = max(round_robin_tokens)
        buffers = getattr(self, "_input_buffers", None)
        if buffers is not None:
            token_capacity = min(token_capacity, buffers.max_num_tokens)
            # A fixed prefill chunk can exceed the buffer before adding decodes.
            if any(tokens > token_capacity for tokens in prefill_tokens):
                return round_robin

        rank_query_tokens = [0] * self.pcp_world_size
        rank_decode_reqs = [0] * self.pcp_world_size
        rank_attention_work = [0] * self.pcp_world_size

        owners = round_robin.copy()
        # Stable request order and rank-order ties make every PCP rank derive
        # the same owners without another collective. Rows lead the rank key:
        # uniform row counts keep graph buckets and dispatch shapes aligned
        # across ranks; the scan sum breaks row ties.
        for req_idx in sorted(attention_work, key=lambda idx: -attention_work[idx]):
            query_len = int(counts[req_idx])
            owner = min(
                (
                    rank
                    for rank in range(self.pcp_world_size)
                    if prefill_rows[rank] + rank_decode_reqs[rank] < request_capacity
                    and prefill_tokens[rank] + rank_query_tokens[rank] + query_len <= token_capacity
                ),
                key=lambda rank: (rank_decode_reqs[rank], rank_attention_work[rank]),
                default=-1,
            )
            if owner == -1:
                # Whole requests may not fit this budget, even if each one
                # fits individually. Dispatch will size the fallback layout;
                # only physical capacities remain hard limits in that case.
                return round_robin
            owners[req_idx] = owner
            rank_decode_reqs[owner] += 1
            rank_query_tokens[owner] += query_len
            rank_attention_work[owner] += attention_work[req_idx]

        peak = max(rank_attention_work)
        if peak >= baseline_peak or peak > guard_limit:
            return round_robin
        return owners

    def _get_rank_chunks(
        self, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray
    ) -> Sequence[Sequence[tuple[int, int, int]]]:
        """Return per-rank (req_idx, offset, length) segments across vLLM versions."""
        if hasattr(pcp_manager, "QuerySegment"):
            return self._partition_queries(num_scheduled_tokens, is_prefilling)
        return [
            list(self._iter_rank_chunks(rank, num_scheduled_tokens, is_prefilling))
            for rank in range(self.pcp_world_size)
        ]

    def _partition_queries(self, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray) -> list[list[PCPSegment]]:
        """Preserve prefill segments and apply planned PCP decode owners on vLLM main."""
        owners = self._decode_owner_ranks
        if self.dcp_world_size > 1 or owners is None:
            return super()._partition_queries(num_scheduled_tokens, is_prefilling)

        prefills_by_rank: list[list[PCPSegment]] = [[] for _ in range(self.pcp_world_size)]
        if is_prefilling.any():
            for rank, segments in enumerate(super()._partition_queries(num_scheduled_tokens, is_prefilling)):
                prefills_by_rank[rank] = [segment for segment in segments if is_prefilling[segment.request_index]]
        return [
            [
                PCPSegment(int(req_idx), 0, int(num_scheduled_tokens[req_idx]))
                for req_idx in np.flatnonzero(owners == rank)
            ]
            + prefills_by_rank[rank]
            for rank in range(self.pcp_world_size)
        ]

    def _iter_planned_rank_chunks(
        self, rank: int, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray, owners: np.ndarray
    ) -> Iterator[tuple[int, int, int]]:
        """Merge upstream prefill chunks with the rank's planned decodes in request order."""
        decode_chunks = (
            (int(req_idx), 0, int(num_scheduled_tokens[req_idx])) for req_idx in np.flatnonzero(owners == rank)
        )
        if not is_prefilling.any():
            yield from decode_chunks
            return

        # Keep upstream offsets even for short prefills with fewer chunks than ranks.
        prefill_chunks = (
            chunk
            for chunk in super()._iter_rank_chunks(rank, num_scheduled_tokens, is_prefilling)
            if is_prefilling[chunk[0]]
        )
        yield from merge(prefill_chunks, decode_chunks, key=itemgetter(0))

    def _iter_rank_chunks(
        self, rank: int, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray
    ) -> Iterator[tuple[int, int, int]]:
        """Preserve prefill segments and apply planned PCP decode owners."""
        owners = self._decode_owner_ranks
        if self.dcp_world_size <= 1 and owners is not None:
            yield from self._iter_planned_rank_chunks(rank, num_scheduled_tokens, is_prefilling, owners)
            return
        yield from super()._iter_rank_chunks(rank, num_scheduled_tokens, is_prefilling)

    def _apply_decode_partition_plan(
        self, partition_input: AscendInputBatch, batch_desc: BatchExecutionDescriptor
    ) -> None:
        """Validate the plan against the effective batch before installing its decode owners."""
        plan = self._decode_partition_plan
        if plan is None:
            if (
                self.shard_decode_requests
                and self.vllm_config.parallel_config.pipeline_parallel_size > 1
                and self.vllm_config.speculative_config is not None
                and bool(np.any((partition_input.num_scheduled_tokens > 0) & ~partition_input.is_prefilling_np))
            ):
                # PP stages derive the same layout independently. A single stage
                # falling back to round-robin would restore rows in the wrong order.
                raise RuntimeError("PCP decode plan lost under PP+speculation; refusing silent round-robin fallback.")
            return

        # Rejection correction may change context lengths after planning, but
        # ownership depends on the original request order, counts and phases.
        if not (
            plan.req_ids == tuple(partition_input.req_ids)
            and np.array_equal(plan.num_scheduled_tokens, partition_input.num_scheduled_tokens)
            and np.array_equal(plan.is_prefilling_np, partition_input.is_prefilling_np)
        ):
            raise RuntimeError("PCP partition metadata changed after decode planning.")
        self.validate_decode_dispatch(batch_desc)
        self._decode_owner_ranks = plan.owner_ranks

    def partition_batch(
        self,
        input_batch: AscendInputBatch,
        batch_desc: BatchExecutionDescriptor,
    ) -> AscendInputBatch:
        """Partition with the planned decode owners and clear the per-step plan."""
        partition_input = self._prepare_partition_input(input_batch)
        try:
            self._apply_decode_partition_plan(partition_input, batch_desc)
            return self._partition_prepared_batch(input_batch, partition_input, batch_desc)
        finally:
            # The plan and owner map belong to this step. Clear them on
            # success and on validation or partitioning failure.
            self.clear_decode_partition_plan()
