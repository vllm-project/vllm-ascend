# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/model_runner.py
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
import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_pp_group

# vLLM main (#56888) replaced buffer_utils.async_copy_to_gpu with
# torch_utils.async_tensor_h2d (gaining out=/device=None support).
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.pcp_manager import PCPManager, RankSegment
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.utils import apply_prefill_as_decode_mask, has_requests_to_run_as_prefill
from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.utils import get_max_replicated_pcp_prefill
from vllm_ascend.worker.v2.attn_utils import build_attn_state
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator


def get_pcp_replay_window(config: VllmConfig, window: int | None = None) -> int:
    """Return the window for V4.1's eager PCP replay layout."""
    parallel = config.parallel_config
    pcp_size = getattr(parallel, "prefill_context_parallel_size", 1)
    if (
        pcp_size <= 1
        or not getattr(getattr(config, "cache_config", None), "swa_bounded_replay", False)
        or parallel.decode_context_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or not parallel.enable_expert_parallel
        or parallel.use_ubatching
        or config.compilation_config.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY)
    ):
        return 0
    if window is None:
        window = config.model_config.hf_text_config.sliding_window
    return window if window >= pcp_size else 0


def get_pcp_local_request_capacity(max_num_reqs: int, max_num_tokens: int, replay_window: int) -> int:
    # Only prefills longer than the replay window can add a third segment.
    extra = min(max_num_reqs, max_num_tokens // (replay_window + 1)) if replay_window else 0
    return 2 * max_num_reqs + extra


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
    # Ownership and row order determined by the runner, shared with V4.1 builders.
    rank_segments: list[list[RankSegment]] | None = None
    replay_slot_mapping_is_local: bool = False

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
    # Whether the speculator shards draft prefill with the target, i.e. the
    # draft runs with the target's PCP topology (upstream MTP/Eagle3) rather
    # than replicated with PCP=1 (upstream DFlash/DSpark).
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
    _replay_window = 0
    _replay_keeps_rows: np.ndarray | None = None
    _balance_replay: np.ndarray | None = None
    _rank_segments: list[list[RankSegment]] | None = None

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
        # vLLM #60946 (main) added this argument and
        # `maybe_build_pcp_manager` always passes it.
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
        # PCP supplies its own output buffers to compute_slot_mappings, so their
        # dtype must match Ascend block-table slots for cache-write operators.
        if block_tables is not None:
            slot_dtype = block_tables.slot_mappings.dtype
            if self._global_batch_slot_mappings is not None:
                self._global_batch_slot_mappings = torch.empty_like(self._global_batch_slot_mappings, dtype=slot_dtype)
            if self._gathered_kv_slot_mappings is not None:
                self._gathered_kv_slot_mappings = torch.empty_like(self._gathered_kv_slot_mappings, dtype=slot_dtype)
            self._pad_slot_id = self._pad_slot_id.to(slot_dtype)

        # vLLM #53515 made the PCP-local buffers persistent and uses them for
        # graph capture. Preserve that ownership while providing the extra CPU
        # and NumPy sequence-length views required by AscendInputBatch.
        if max_num_reqs is not None and max_num_tokens is not None:
            self._input_buffers = self._make_input_buffers(2 * max_num_reqs, max_num_tokens)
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

    def _make_input_buffers(self, max_num_local_reqs: int, max_num_tokens: int) -> AscendInputBuffers:
        buffers = AscendInputBuffers(max_num_local_reqs, max_num_tokens, self.device)
        # Upstream copies into the whole offsets buffer. Exclude FIA's extra slot.
        buffers.query_start_loc = buffers.query_start_loc[:-1]
        return buffers

    def enable_replay_layout(self, window: int, keeps_rows: np.ndarray) -> None:
        """Reserve the local segment capacity before attaching KV block tables."""
        assert self._max_num_tokens is not None
        capacity = get_pcp_local_request_capacity(keeps_rows.size, self._max_num_tokens, window)
        if capacity != self._max_num_local_reqs:
            self._max_num_local_reqs = capacity
            self._input_buffers = self._make_input_buffers(capacity, self._max_num_tokens)
        self._replay_window = window
        self._replay_keeps_rows = keeps_rows

    def set_runner_state(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        global_input_buffers: AscendInputBuffers,
    ) -> None:
        """Set runner state that upstream's constructor does not receive."""
        self.bind_config(vllm_config)
        self.kv_cache_config = kv_cache_config
        self.global_input_buffers = global_input_buffers

    def set_speculator(self, speculator: "DraftModelSpeculator") -> None:
        """Record the draft layers and the draft route the speculator declares.

        The route follows the speculator's own parallel config, as upstream:
        a draft keeping the target's PCP size shards its prefill, while a
        draft built with PCP=1 runs replicated on the global batch.
        """
        self._draft_layer_names = frozenset(speculator.draft_attn_layer_names)
        self._is_draft_prefill_sharded = speculator.vllm_config.parallel_config.prefill_context_parallel_size > 1
        self._dispatch_prefill_runs_as_decode_np = None

    def bind_config(self, vllm_config: VllmConfig) -> None:
        self.vllm_config = vllm_config
        self.shard_decode_requests: bool = self.shard_decode_requests and self.is_decode_sharded

    # TODO(vllm-project/vllm#69512): Remove the local short-prefill
    # classification, dispatch sizing, and PCP partitioning overrides
    # once all supported vLLM versions provide equivalent behavior.
    def prepare_pcp_batch_req_state(self, batch_state):
        """Classify cached one-token prompt tails as PCP decode work.

        Request lifecycle state remains in ``is_prefilling_np``. The separate
        mask controls graph dispatch and PCP partitioning for every attention
        backend, without making a fresh one-token prompt use decode.
        This classification only applies to PCP-only decode request sharding.
        """
        if batch_state is None or not self.is_decode_sharded or not batch_state.has_prefill:
            return batch_state

        num_new_tokens = batch_state.num_scheduled_tokens
        num_draft_tokens = getattr(batch_state, "num_draft_tokens_np", None)
        if num_draft_tokens is not None:
            num_new_tokens = num_new_tokens - num_draft_tokens
        one_token_ext = (num_new_tokens == 1) & (batch_state.num_computed_prefill_tokens_np > 0)
        prefill_runs_as_decode = batch_state.is_prefilling_np & one_token_ext
        if not prefill_runs_as_decode.any():
            return batch_state
        decode_graph_eligible = bool((prefill_runs_as_decode | ~batch_state.is_prefilling_np).all())
        return batch_state._replace(
            prefill_runs_as_decode_np=prefill_runs_as_decode,
            decode_graph_eligible=decode_graph_eligible,
        )

    # Keep the old name for out-of-tree callers while the behavior is shared
    # by every PCP attention backend.
    prepare_mla_batch_req_state = prepare_pcp_batch_req_state

    def set_dispatch_batch_req_state(self, batch_state) -> None:
        """Keep dispatch classification in the runner's final request order.

        FlashMLA can reorder requests after PCP classification. Dispatch must
        use the reordered mask, just like the subsequent batch partition.
        """
        self._dispatch_prefill_runs_as_decode_np = getattr(batch_state, "prefill_runs_as_decode_np", None)
        if self._replay_keeps_rows is not None:
            if batch_state is None:
                self._balance_replay = None
            else:
                is_prefilling = apply_prefill_as_decode_mask(
                    batch_state.is_prefilling_np, self._dispatch_prefill_runs_as_decode_np
                )
                self._balance_replay = self._replay_split_mask(
                    batch_state.num_scheduled_tokens, is_prefilling, batch_state.idx_mapping_np
                )

    def _replay_split_mask(
        self, query_lens: np.ndarray, is_prefilling: np.ndarray, request_indices: np.ndarray
    ) -> np.ndarray | None:
        assert self._replay_keeps_rows is not None
        balance = is_prefilling & (query_lens > self._replay_window) & ~self._replay_keeps_rows[request_indices]
        return balance if balance.any() else None

    def _iter_replay_chunks(self, rank: int, query_len: int) -> Iterator[tuple[int, int]]:
        world = self.pcp_world_size
        prefix_len = query_len - self._replay_window
        prefix_width, prefix_extra = divmod(prefix_len, world)
        prefix_rows = prefix_width + int(rank < prefix_extra)
        # Place the first halves in rank order and the second halves in reverse.
        preceding_prefix_rows = rank * prefix_width + min(rank, prefix_extra)
        front_width, odd = divmod(prefix_width, 2)
        front_start = rank * front_width + min(rank, prefix_extra) * odd
        front_rows = prefix_rows // 2
        front_end = front_start + front_rows
        back_end = prefix_len - preceding_prefix_rows + front_start
        back_start = back_end - (prefix_rows - front_rows)

        tail_width, tail_extra = divmod(self._replay_window, world)
        # Put tail remainders on the highest ranks and prefix remainders on
        # the lowest to keep total widths within one row of each other.
        first_extra_rank = world - tail_extra
        tail_start = prefix_len + rank * tail_width + max(rank - first_extra_rank, 0)
        tail_end = tail_start + tail_width + int(rank >= first_extra_rank)
        if front_end == back_start:
            back_start = front_start
        elif front_rows:
            yield front_start, front_rows
        if back_end == tail_start:
            tail_start = back_start
        elif back_end > back_start:
            yield back_start, back_end - back_start
        yield tail_start, tail_end - tail_start

    def _iter_pcp_only_rank_chunks(
        self, rank: int, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray, balance: np.ndarray
    ) -> Iterator[tuple[int, int, int]]:
        chunks = super()._iter_rank_chunks(rank, num_scheduled_tokens, is_prefilling)
        last_balanced_req = -1
        for req, start, length in chunks:
            if not balance[req]:
                yield req, start, length
            elif req != last_balanced_req:
                # A replay candidate has more than world_size rows, so the
                # upstream front chunk exists on every rank.
                last_balanced_req = req
                for offset, count in self._iter_replay_chunks(rank, int(num_scheduled_tokens[req])):
                    yield req, offset, count

    # TODO: Move PCP+DCP short-prefill replication and tail balancing into upstream
    # vLLM's PCPManager. Remove both overrides once all supported versions include it.
    def replicated_requests(self, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray) -> np.ndarray:
        if self.dcp_world_size <= 1:
            return super().replicated_requests(num_scheduled_tokens, is_prefilling)

        pcp_size = self.pcp_world_size
        query_lens = np.asarray(num_scheduled_tokens, dtype=np.int64)
        # Below 3P tokens, only a length of 2P gives every rank a full head
        # chunk and at least one tail token.
        lacks_tail = (query_lens <= get_max_replicated_pcp_prefill(pcp_size)) & (query_lens != 2 * pcp_size)
        return ~np.asarray(is_prefilling, dtype=np.bool_) | lacks_tail

    def _iter_rank_chunks(
        self, rank: int, num_scheduled_tokens: np.ndarray, is_prefilling: np.ndarray
    ) -> Iterator[tuple[int, int, int]]:
        if self.dcp_world_size <= 1:
            balance = self._balance_replay
            if balance is None:
                yield from super()._iter_rank_chunks(rank, num_scheduled_tokens, is_prefilling)
            else:
                yield from self._iter_pcp_only_rank_chunks(rank, num_scheduled_tokens, is_prefilling, balance)
            return

        pcp_size = self.pcp_world_size
        num_chunks = 2 * pcp_size
        tail_index = pcp_size - 1 - rank
        replicated = self.replicated_requests(num_scheduled_tokens, is_prefilling)
        replicated_ordinal = 0
        for req_idx, num_tokens in enumerate(num_scheduled_tokens):
            query_len = int(num_tokens)
            if query_len == 0:
                continue
            if replicated[req_idx]:
                if not self.shard_decode_requests or replicated_ordinal % pcp_size == rank:
                    yield req_idx, 0, query_len
                replicated_ordinal += 1
                continue

            head_len = (query_len + num_chunks - 1) // num_chunks
            yield req_idx, rank * head_len, head_len
            if (num_chunks - 1) * head_len < query_len:
                # All fixed-width chunks exist. Keep the original DualChunkSwap layout.
                tail_offset = (pcp_size + tail_index) * head_len
                tail_len = min(head_len, query_len - tail_offset)
            else:
                # Balance only the tails. Each rank keeps a full head so sparse
                # attention charges the same two head-width chunks on every rank.
                heads_end = pcp_size * head_len
                tail_width, extra = divmod(query_len - heads_end, pcp_size)
                tail_offset = heads_end + tail_index * tail_width + min(tail_index, extra)
                tail_len = tail_width + int(tail_index < extra)
            yield req_idx, tail_offset, tail_len

    def _build_batch_layout(
        self,
        num_scheduled_tokens: np.ndarray,
        num_computed_tokens: np.ndarray,
        is_prefilling: np.ndarray,
        query_start_loc_np: np.ndarray,
        padded_num_tokens: int | None = None,
    ) -> tuple[list[list[RankSegment]], list[int]]:
        layout = super()._build_batch_layout(
            num_scheduled_tokens, num_computed_tokens, is_prefilling, query_start_loc_np, padded_num_tokens
        )
        self._rank_segments = layout[0] if self._balance_replay is not None else None
        return layout

    @property
    def max_num_local_reqs(self) -> int:
        """Request-row capacity already reserved by PCP partitioning."""
        assert self._input_buffers is not None
        return self._input_buffers.max_num_reqs

    @property
    def is_decode_sharded(self) -> bool:
        """Use the shared policy after the runner injects vllm_config."""
        return self.vllm_config.parallel_config.pcp_shard_decode_requests

    def get_num_tokens_for_dispatch(
        self,
        num_scheduled_tokens: np.ndarray,
        is_prefilling: np.ndarray,
    ) -> int:
        """Size dispatch from the same phase classification as partitioning."""
        effective_is_prefilling = apply_prefill_as_decode_mask(is_prefilling, self._dispatch_prefill_runs_as_decode_np)
        return super().get_num_tokens_for_dispatch(num_scheduled_tokens, effective_is_prefilling)

    @property
    def global_batch(self) -> AscendInputBatch:
        """Return the scheduled batch retained before PCP partitioning."""
        global_batch = self._global_batch
        if not isinstance(global_batch, AscendInputBatch):
            raise RuntimeError("PCP global batch is unavailable before partition_batch().")
        return global_batch

    @property
    def is_last_pp_rank(self) -> bool:
        """Whether this PCP manager belongs to the last PP stage."""
        return get_pp_group().is_last_rank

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
        if not self.is_decode_sharded or batch_desc.cg_mode != CUDAGraphMode.FULL:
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

    def partition_batch(
        self,
        input_batch: AscendInputBatch,
        batch_desc: BatchExecutionDescriptor,
    ) -> AscendInputBatch:
        """Partition the batch and update Ascend-specific local metadata."""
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
        if self._replay_keeps_rows is not None:
            self._balance_replay = self._replay_split_mask(
                input_batch.num_scheduled_tokens,
                effective_is_prefilling[: input_batch.num_reqs],
                input_batch.idx_mapping_np[: input_batch.num_reqs],
            )
        local_batch = super().partition_batch(partition_input, batch_desc)
        assert isinstance(local_batch, AscendInputBatch)
        self._global_batch = input_batch

        if prefill_runs_as_decode is not None:
            global_flags = {
                int(req_state): bool(flag)
                for req_state, flag in zip(
                    input_batch.idx_mapping_np[: input_batch.num_reqs],
                    prefill_runs_as_decode,
                )
            }
            local_flags = np.zeros(local_batch.num_reqs_after_padding, dtype=np.bool_)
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
            self._local_batch = local_batch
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
        local_batch.is_dummy = getattr(global_batch, "is_dummy", False)
        self._pad_hidden_restore_idx(global_batch)
        if not self.is_decode_sharded:
            local_batch = self._pad_replicated_decode_graph(global_batch, local_batch)
        elif padded_num_reqs is not None:
            self._pad_uniform_query_start_loc(global_batch, local_batch)

        actual_seq_lens_np = local_batch.num_computed_tokens_np + local_batch.num_scheduled_tokens
        if local_batch.num_tokens == 0:
            # An empty rank keeps one zero-token placeholder request whose
            # device sequence length upstream already sets to zero.
            actual_seq_lens_np[:] = 0
            local_batch.seq_lens_cpu_upper_bound.zero_()
        if local_batch.num_reqs_after_padding > local_batch.num_reqs:
            assert self._input_buffers is not None
            seq_lens_np = self._input_buffers.seq_lens_np
            seq_lens_np[: local_batch.num_reqs] = actual_seq_lens_np
            seq_lens_np[local_batch.num_reqs : local_batch.num_reqs_after_padding] = 0
            local_batch.seq_lens_np = seq_lens_np[: local_batch.num_reqs_after_padding]
        else:
            local_batch.seq_lens_np = actual_seq_lens_np
        # Preserve the global attention state for decode-only batches, including
        # empty ranks, before upstream clears local draft metadata.
        if not has_requests_to_run_as_prefill(global_batch):
            return local_batch

        local_batch.attn_state = build_attn_state(
            self.vllm_config,
            actual_seq_lens_np,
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
        async_copy_to_gpu(local_batch.query_start_loc_np, out=local_batch.query_start_loc)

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
        async_copy_to_gpu(
            graph_query_start_loc_np,
            out=input_buffers.query_start_loc[: graph_num_reqs + 1],
        )

        if local_batch.dcp_local_seq_lens is not None:
            input_buffers.dcp_local_seq_lens[actual_reqs:graph_num_reqs].zero_()
        dcp_local_seq_lens = (
            input_buffers.dcp_local_seq_lens[:graph_num_reqs] if local_batch.dcp_local_seq_lens is not None else None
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
            dcp_local_seq_lens=dcp_local_seq_lens,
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
        if not self.is_last_pp_rank:
            return hidden_states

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
            and self.is_decode_sharded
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
            if self.is_decode_sharded and remainder == 0:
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
            rank_segments=self._rank_segments,
        )
