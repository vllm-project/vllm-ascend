# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from bisect import bisect_right
from collections.abc import Hashable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from operator import itemgetter
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.distributed as dist
from vllm import envs
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.distributed import get_dp_group, get_pcp_group, get_tp_group
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.pcp_manager import PCPManager, RankSegment
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_forward_context import get_mc2_mask, get_mrv2_in_profile_run
from vllm_ascend.attention.context_parallel.dsa_cp import AscendDSAPCPMetadataBuilder
from vllm_ascend.attention.context_parallel.dsa_v41_cp import AscendDSAV41PCPMetadata
from vllm_ascend.attention.dsa_v41 import (
    AscendDSAV41Metadata,
    AscendDSAV41MetadataBuilder,
    AscendDSAV41SWAMetadataBuilder,
)
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata, apply_prefill_as_decode_mask
from vllm_ascend.core.kv_cache_interface import (
    get_kv_cache_compression_ratio,
    is_circular_kv_cache_spec,
)
from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa
from vllm_ascend.ops.triton.decoder_replay import build_replay_swa_slots, gather_replay_batch
from vllm_ascend.utils import shared_expert_dp_enabled, should_skip_allreduce_across_dp_group
from vllm_ascend.worker.device_metadata import DeviceMetadataTask
from vllm_ascend.worker.v2.attn_utils import build_attn_state
from vllm_ascend.worker.v2.input_batch import AscendInputBatch

from .decoder_replay_layers import AscendDecoderReplayLayers, ReplayExchangePlan

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext


_DP_FLAG_COMPACT = 1 << 0
_DP_FLAG_SKIP = 1 << 1
_DP_FLAG_DUMMY = 1 << 2


def _skip_tail_min_remaining(vllm_config: VllmConfig, window: int) -> int | None:
    """Return how many trailing prompt tokens stay outside far-chunk skipping.

    Aligns with upstream vLLM (#65524): chunks ending before the prompt's last
    ``min_remaining`` tokens can skip decoder layers globally across DP or
    compact to one fallback row while clamping subsequent chunks' SWA floor.
    """
    parallel = vllm_config.parallel_config
    if getattr(parallel, "prefill_context_parallel_size", 1) != 1:
        return None
    if getattr(parallel, "pipeline_parallel_size", 1) != 1:
        return None

    compilation = getattr(vllm_config, "compilation_config", None)
    cudagraph_mode = getattr(compilation, "cudagraph_mode", CUDAGraphMode.NONE)
    if cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
        return None

    max_graph_tokens = 0
    if cudagraph_mode != CUDAGraphMode.NONE:
        capture_size = getattr(compilation, "max_cudagraph_capture_size", None)
        if capture_size:
            max_graph_tokens = int(capture_size)
        else:
            capture_sizes = getattr(compilation, "cudagraph_capture_sizes", None) or ()
            max_graph_tokens = int(max(capture_sizes, default=0))
        if max_graph_tokens <= 0:
            return None

    scheduler = vllm_config.scheduler_config
    if getattr(scheduler, "policy", None) == "priority":
        return None
    model_config = getattr(vllm_config, "model_config", None)
    if max_graph_tokens > 0 and getattr(model_config, "supports_multimodal_inputs", False):
        # Under graph-mixed mode, a co-scheduled multimodal encoder chunk can
        # shorten a text chunk enough to hit a captured graph without floor metadata.
        return None

    spec = getattr(vllm_config, "speculative_config", None)
    draft_slots = 0
    dropped_drafts = 0
    if spec is not None:
        draft_slots = int(getattr(spec, "max_num_new_slots_for_drafting", 0) or 0)
        if getattr(spec, "enable_adaptive_verification", False):
            dropped_drafts = int(getattr(spec, "num_speculative_tokens", 0) or 0)

    max_batched = int(scheduler.max_num_batched_tokens)
    max_scheduled = int(getattr(scheduler, "max_num_scheduled_tokens", None) or max_batched)
    max_reqs = int(scheduler.max_num_seqs)
    min_cut_step = min(max_scheduled, max_batched - max_reqs * draft_slots) - max_reqs * dropped_drafts
    long_prefill_threshold = int(getattr(scheduler, "long_prefill_token_threshold", 0) or 0)
    if long_prefill_threshold > 0:
        min_cut_step = min(min_cut_step, long_prefill_threshold)
    if min_cut_step <= max_graph_tokens + window:
        return None
    return max_graph_tokens + 2 * window


@dataclass(frozen=True)
class DecoderReplayInputs:
    batch: AscendInputBatch
    block_tables: tuple[torch.Tensor, ...]
    slot_mappings: torch.Tensor
    attn_groups: list[list[AttentionGroup]]
    encoder_replay_start: torch.Tensor
    pcp_context: "AscendPCPAttentionContext | None" = None
    metadata_producer_stream: torch.npu.Stream | None = None
    pcp_manager: PCPManager | None = None
    global_replay_start: torch.Tensor | None = None


@dataclass
class PCPReplayLayout:
    kept: np.ndarray
    offsets: np.ndarray  # request boundaries in the compact global batch
    tail_starts: np.ndarray  # corresponding starts in the original global batch
    segments: list[list[RankSegment]]  # target segments, in compact global coordinates
    width: int  # padded execution width per PCP rank
    original_segments: list[list[RankSegment]]
    prefill: np.ndarray
    keeps_source_owners: bool = False

    @classmethod
    def build(
        cls, manager: PCPManager, query_offsets: np.ndarray, kept: np.ndarray, prefill: np.ndarray, tp_size: int
    ) -> "PCPReplayLayout":
        offsets = np.insert(np.cumsum(kept, dtype=np.int32), 0, 0)
        segments = [manager._get_rank_segments(p, kept, prefill, offsets) for p in range(manager.pcp_world_size)]
        width = max(sum(s.num_tokens for s in local) for local in segments)
        lengths = np.diff(query_offsets)
        original = [
            manager._get_rank_segments(p, lengths, prefill, query_offsets) for p in range(manager.pcp_world_size)
        ]
        return cls(kept, offsets, query_offsets[1:] - kept, segments, round_up(width, tp_size), original, prefill)

    def retain_source_owners(self, source_width: int) -> None:
        """Keep each suffix on its original PCP rank when repartitioning would widen a lane."""
        segments = []
        for source in self.original_segments:
            local = []
            width = 0
            for segment in source:
                req = segment.global_batch_req_idx
                tail = int(self.tail_starts[req])
                start = max(segment.global_batch_slice.start, tail)
                length = segment.global_batch_slice.stop - start
                if length > 0:
                    dst = int(self.offsets[req]) + start - tail
                    local.append(RankSegment(req, slice(dst, dst + length), slice(width, width + length)))
                    width += length
            segments.append(local)
        self.segments = segments
        self.width = source_width
        self.keeps_source_owners = True

    def global_rows(self) -> np.ndarray:
        return np.concatenate(
            [np.arange(start, start + n, dtype=np.int64) for start, n in zip(self.tail_starts, self.kept)]
        )

    def gathered_layout(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compact global row for each PCP lane, its canonical writer, and the inverse gather."""
        gather: npt.NDArray[np.int64] = np.zeros(len(self.segments) * self.width, dtype=np.int64)
        writers = np.zeros_like(gather, dtype=np.bool_)
        restore: npt.NDArray[np.int64] = np.empty(int(self.offsets[-1]), dtype=np.int64)
        for rank, segments in reversed(list(enumerate(self.segments))):
            for segment in segments:
                local = segment.rank_local_batch_slice
                start = rank * self.width + local.start
                end = rank * self.width + local.stop
                gather[start:end] = np.arange(segment.global_batch_slice.start, segment.global_batch_slice.stop)
                # Iterating backwards leaves rank zero as canonical for replicated decode.
                restore[segment.global_batch_slice] = np.arange(start, end)
        writers[restore] = True
        return gather, writers, restore


def build_replay_exchange_plans(
    query_offsets: np.ndarray,
    compact_offsets: np.ndarray,
    original_tokens: int,
    replay_tokens: int,
    shards: int,
    rank: int,
    rows: torch.Tensor,
    tp_group: dist.ProcessGroup | None,
    layout: PCPReplayLayout | None = None,
    pcp_group: dist.ProcessGroup | None = None,
) -> tuple[ReplayExchangePlan, ...]:
    """Intersect source and target token intervals. Route each span via (target PCP, source TP)."""
    source_width, target_width = cdiv(original_tokens, shards), replay_tokens // shards
    pcp_size = len(layout.segments) if layout else 1
    pcp_rank, lane = divmod(rank, shards)
    two_hops = pcp_size > 1 and shards > 1

    def shard_spans(offsets, segments, shift, width):
        if segments is None:
            intervals = (slice(start, end) for start, end in zip(offsets, offsets[1:]))
            segments = [[RankSegment(i, span, span) for i, span in enumerate(intervals) if span.start < span.stop]]
        for pcp, local_segments in enumerate(segments):
            for seg in local_segments:
                req = seg.global_batch_req_idx
                if layout and not layout.prefill[req] and pcp != pcp_rank:
                    continue  # Replicated decode keeps its copy on the same PCP.
                local = seg.rank_local_batch_slice
                start = seg.global_batch_slice.start + int(shift[req])
                for shard in range(local.start // width, cdiv(local.stop, width)):
                    origin = start - local.start + shard * width
                    yield req, pcp, shard, max(start, origin), min(start + seg.num_tokens, origin + width), origin

    # Express both layouts in the original batch's token coordinates.
    dropped = query_offsets[1:] - compact_offsets[1:]
    targets: list[list[tuple[int, int, int, int, int]]] = [[] for _ in compact_offsets[1:]]
    for req, pcp, shard, lo, hi, origin in shard_spans(
        compact_offsets, layout.segments if layout else None, dropped, target_width
    ):
        targets[req].append((lo, hi, pcp, shard, origin))
    for spans in targets:
        spans.sort()  # Target intervals for one request are disjoint in token order.

    send: list[list[range]] = [[] for _ in range(pcp_size if layout else shards)]
    recv: list[list[range]] = [[] for _ in range(shards if shards > 1 else pcp_size)]
    mid_send: list[list[range]] = [[] for _ in range(shards)]
    mid_recv_counts = [0] * pcp_size
    mid_width = 0
    # PCP-major source order matches the first all-to-all's receive order. Each
    # intermediate can assign its offsets even for rows it neither owns nor keeps.
    for req, src_p, src_s, start, end, src_origin in shard_spans(
        query_offsets, layout.original_segments if layout else None, np.zeros_like(dropped), source_width
    ):
        spans = targets[req]
        first_target = bisect_right(spans, start, key=itemgetter(1))
        for i in range(first_target, len(spans)):
            dst_start, dst_end, dst_p, dst_s, dst_origin = spans[i]
            if dst_start >= end:
                break
            lo, hi = max(start, dst_start), min(end, dst_end)
            if (src_p, src_s) == (pcp_rank, lane):
                send[dst_p if layout else dst_s].append(range(lo - src_origin, hi - src_origin))
            if two_hops and (dst_p, src_s) == (pcp_rank, lane):
                length = hi - lo
                mid_send[dst_s].append(range(mid_width, mid_width + length))
                mid_recv_counts[src_p] += length
                mid_width += length
            if (dst_p, dst_s) == (pcp_rank, lane):
                recv[src_s if shards > 1 else src_p].append(range(lo - dst_origin, hi - dst_origin))

    send_counts = [sum(map(len, spans)) for spans in send]
    recv_counts = [sum(map(len, spans)) for spans in recv]
    if layout is None:
        # Pure SP preserves token order. Reuse the gather kernel's device rows
        # (including adaptive verification) without expanding token indices on CPU.
        kept = np.diff(compact_offsets)
        first = int(np.clip(rank * source_width - (query_offsets[1:] - kept), 0, kept).sum())
        send_rows = rows[first : first + sum(send_counts)]
        if rank and send_rows.numel():
            send_rows = send_rows - rank * source_width
        recv_rows: torch.Tensor | slice = slice(0, sum(recv_counts))
        group = tp_group if shards > 1 and compact_offsets[-1] else None
    else:
        # Upload all local indices together. PCP receives into a contiguous
        # intermediate when a TP hop follows.
        parts: list[npt.NDArray[np.int64]] = [
            np.arange(r.start, r.stop, dtype=np.int64)
            for peers in (send, mid_send, recv)
            for spans in peers
            for r in spans
        ]
        indices = async_tensor_h2d(np.concatenate(parts) if parts else np.empty(0, dtype=np.int64), device=rows.device)
        send_rows, mid_rows, recv_rows = indices.split((sum(send_counts), mid_width, sum(recv_counts)))
        group = None if layout.keeps_source_owners else pcp_group
        if two_hops:
            mid_send_counts = [sum(map(len, spans)) for spans in mid_send]
            pcp_plan = ReplayExchangePlan(
                send_rows,
                slice(0, mid_width),
                send_counts,
                mid_recv_counts,
                source_width,
                mid_width,
                group,
                pcp_size,
            )
            tp_plan = ReplayExchangePlan(
                mid_rows, recv_rows, mid_send_counts, recv_counts, mid_width, target_width, tp_group, pcp_size
            )
            return pcp_plan, tp_plan

    return (
        ReplayExchangePlan(send_rows, recv_rows, send_counts, recv_counts, source_width, target_width, group, pcp_size),
    )


@dataclass(frozen=True)
class _DecoderReplayPlan:
    # Retained query token counts for each request on this rank.
    kept_lens: np.ndarray
    # Execution length, including padding rather than only valid tokens.
    num_tokens: int
    # PCP ranks may need a compact layout even when they retain no valid tokens.
    requires_compaction: bool
    pcp_layout: PCPReplayLayout | None = None
    # Whether every active request ends before the prompt's trailing replay window.
    skip_all_local: bool = False
    # Per-request SWA floor derived from upstream's stateless prompt-tail boundary.
    decoder_replay_floor: np.ndarray | None = None


@dataclass(frozen=True)
class _PCPTailCaches:
    group_ids: set[int]
    query_owners: dict[tuple[str, int], AscendDSAV41MetadataBuilder]
    swa_indices: list[int]
    swa_specs: torch.Tensor
    rope_names: tuple[str, ...]


class DecoderReplayState:
    def __init__(self, config: VllmConfig, layers: AscendDecoderReplayLayers, device: torch.device) -> None:
        self.config = config
        self.layers = layers
        num_reqs = config.scheduler_config.max_num_seqs
        local_reqs = num_reqs * (2 if getattr(config.parallel_config, "prefill_context_parallel_size", 1) > 1 else 1)
        capacity = round_up(config.scheduler_config.max_num_batched_tokens, config.parallel_config.tensor_parallel_size)
        self.keeps_rows = np.zeros(num_reqs, dtype=np.bool_)
        self.has_mm_req = np.zeros(num_reqs, dtype=np.bool_)
        self.rows = torch.zeros(capacity, dtype=torch.int64, device=device)
        self.positions = torch.zeros_like(self.rows)
        self.padding = torch.ones(capacity, dtype=torch.bool, device=device)
        self._mc2_mask_backup = torch.empty_like(self.padding)
        self.offsets = torch.zeros(local_reqs + 1, dtype=torch.int32, device=device)
        self.dropped_before = CpuGpuBuffer(local_reqs + 1, dtype=torch.int32, device=device, pin_memory=False)
        self.replay_start = torch.zeros(local_reqs, dtype=torch.int32, device=device)
        self._decoder_replay_floor = CpuGpuBuffer(local_reqs, dtype=torch.int32, device=device, pin_memory=False)
        self.slots: torch.Tensor | None = None
        self.pcp_tail: _PCPTailCaches | None = None
        self.builders: list[tuple[int, list[str], AscendDSAV41MetadataBuilder]] = []
        self.first_swa_builder: tuple[int, list[str], AscendDSAV41MetadataBuilder] | None = None
        self.metadata: dict[str, AscendDSAV41Metadata] = {}
        self._has_floor_metadata = False
        self.metadata_ready: torch.npu.Event | None = None
        self.num_tokens = 0
        self.num_actual_tokens = 0
        self.dp_tokens: torch.Tensor | None = None
        self.replay_pcp_context: AscendPCPAttentionContext | None = None
        self.original_padding: torch.Tensor | None = None
        self.pcp_padding: torch.Tensor | None = None

    def _build_pcp_plan(self, inputs: DecoderReplayInputs) -> _DecoderReplayPlan | None:
        context = inputs.pcp_context
        if context is None or inputs.batch.is_dummy:
            return None
        batch = inputs.batch
        global_batch = context.global_batch
        num_global_reqs = global_batch.num_reqs
        source_offsets = global_batch.query_start_loc_np[: num_global_reqs + 1]
        global_lens = np.diff(source_offsets)
        prefill = apply_prefill_as_decode_mask(global_batch.is_prefilling_np, global_batch.prefill_runs_as_decode_np)[
            :num_global_reqs
        ]
        trim = prefill & ~self.keeps_rows[global_batch.idx_mapping_np[:num_global_reqs]]
        global_kept = np.where(trim, np.minimum(global_lens, self.layers.window), global_lens)
        trimmed = global_kept < global_lens
        if not trimmed.any():
            return None
        assert inputs.pcp_manager is not None
        shards = self.config.parallel_config.tensor_parallel_size if self.layers.sequence_parallel else 1
        layout = PCPReplayLayout.build(inputs.pcp_manager, source_offsets, global_kept, prefill, shards)
        source_width = round_up(batch.num_tokens_after_padding, shards)
        if layout.width >= source_width:
            if not (trimmed & (global_batch.seq_lens_np[:num_global_reqs] > global_lens)).any():
                return None
            # A prefix hit needs the compact cache floor even without a width saving.
            # Sharded decode can make the rebalanced prefill exceed the original MoE budget.
            if layout.width > source_width:
                layout.retain_source_owners(source_width)
        local = layout.segments[inputs.pcp_manager.pcp_rank]
        local_lens = np.array([seg.num_tokens for seg in local], dtype=np.int32)
        return _DecoderReplayPlan(local_lens, layout.width, True, layout)

    def _initialize(self, inputs: DecoderReplayInputs) -> None:
        self.slots = torch.empty(
            (inputs.slot_mappings.shape[0], self.rows.numel()), dtype=torch.int64, device=self.rows.device
        )
        swa_builder_indices = []
        swa_specs = []
        tail_names = self.layers.pcp_tail_cache_names
        with set_current_vllm_config(self.config):
            for group_id, groups in enumerate(inputs.attn_groups):
                for group in groups:
                    if is_circular_kv_cache_spec(group.kv_cache_spec):
                        continue
                    builder_cls = group.backend.get_builder_cls()
                    if not issubclass(builder_cls, AscendDSAV41MetadataBuilder):
                        continue
                    names = group.layer_names
                    if tail_names is not None:
                        names = [name for name in names if name in tail_names]
                        if not names:
                            continue
                    builder = builder_cls(group.kv_cache_spec, names, self.config, self.rows.device)
                    builder.prepare_source_rope()
                    self.builders.append((group_id, names, builder))
                    if (
                        tail_names is not None
                        and isinstance(builder, AscendDSAV41SWAMetadataBuilder)
                        and builder._supports_device_ops
                    ):
                        swa_builder_indices.append(len(self.builders) - 1)
                        swa_specs.append((group_id, builder.kv_cache_spec.num_states))
                    if self.layers.first_swa_prefix in names:
                        assert self.first_swa_builder is None
                        first_swa_builder = builder_cls(group.kv_cache_spec, names, self.config, self.rows.device)
                        first_swa_builder.prepare_source_rope()
                        self.first_swa_builder = (group_id, names, first_swa_builder)
        if self.layers.first_swa_prefix is not None:
            assert self.first_swa_builder is not None, (
                f"No decoder replay metadata builder owns {self.layers.first_swa_prefix}"
            )
        if swa_specs:
            specs = torch.tensor(swa_specs, dtype=torch.int32, device=self.rows.device)
            query_owners: dict[tuple[str, int], AscendDSAV41MetadataBuilder] = {}
            for _, _, builder in self.builders:
                key = builder._cache_kind, get_kv_cache_compression_ratio(builder.kv_cache_spec)
                query_owners.setdefault(key, builder)
            self.pcp_tail = _PCPTailCaches(
                group_ids={group_id for group_id, _, _ in self.builders},
                query_owners=query_owners,
                swa_indices=swa_builder_indices,
                swa_specs=specs,
                rope_names=tuple(name for idx in swa_builder_indices for name in self.builders[idx][1]),
            )
            build_replay_swa_slots(self.slots[:, :1], specs, warmup=True)
        self._gather(inputs, warmup=True)

    def _gather(
        self,
        inputs: DecoderReplayInputs,
        *,
        decoder_replay_floor: np.ndarray | None = None,
        warmup: bool = False,
    ) -> None:
        batch = inputs.batch
        assert self.slots is not None
        source_slots = inputs.slot_mappings
        if inputs.pcp_context is not None:
            pcp_group = get_pcp_group()
            source_slots = source_slots.chunk(pcp_group.world_size, dim=1)[pcp_group.rank_in_group]
        encoder_replay_start = inputs.encoder_replay_start
        if decoder_replay_floor is not None:
            num_reqs = batch.num_reqs
            self._decoder_replay_floor.np[:num_reqs] = decoder_replay_floor
            self._decoder_replay_floor.copy_to_gpu(num_reqs)
            encoder_replay_start = torch.maximum(
                encoder_replay_start[:num_reqs],
                self._decoder_replay_floor.gpu[:num_reqs],
            )
        gather_replay_batch(
            batch.query_start_loc[: batch.num_reqs + 1],
            self.dropped_before.gpu[: batch.num_reqs + 1],
            batch.seq_lens,
            encoder_replay_start,
            batch.positions,
            source_slots,
            self.rows,
            self.offsets,
            self.positions,
            self.slots,
            self.replay_start,
            self.num_tokens,
            self.layers.window,
            warmup=warmup,
        )

    def prepare(self, inputs: DecoderReplayInputs, mode: CUDAGraphMode, *, for_capture: bool = False) -> None:
        # Reuse scratch buffers only after the previous metadata producer has finished.
        self.wait_for_metadata()
        self.layers.rows = None
        self.layers.skip_decoder = False
        self.layers.num_actual_rows = 0
        self.layers.context_factory = None
        self.layers.num_padded_rows = None
        self.layers.exchange_plans = ()
        self.layers.sp_replay_positions = None
        self.layers.sp_replay_input_ids = None
        self.original_padding = None
        self.replay_pcp_context = None
        self.dp_tokens = None
        self.metadata = {}
        self._has_floor_metadata = False
        self.pcp_padding = None

        # Initialize before early exits: capture and profile may also need warmup.
        if self.slots is None:
            self._initialize(inputs)
        if for_capture or mode != CUDAGraphMode.NONE or get_mrv2_in_profile_run():
            return

        # Compaction requires coordinated execution lengths across DP replicas.
        parallel = self.config.parallel_config
        if parallel.data_parallel_size > 1 and (
            should_skip_allreduce_across_dp_group(self.config) or should_skip_dp_coordination()
        ):
            return

        plan = self._build_replay_plan(inputs)
        self.num_tokens = plan.num_tokens
        self.num_actual_tokens = 0 if inputs.batch.is_dummy else int(plan.kept_lens.sum())

        any_replica_compacts, skip_all_global = self._coordinate_replay_across_dp(plan, is_dummy=inputs.batch.is_dummy)
        if skip_all_global:
            self.layers.skip_decoder = True
            return
        if not any_replica_compacts and plan.decoder_replay_floor is None:
            return

        if self.layers.sequence_parallel:
            self.original_padding = inputs.batch.is_padding
        if plan.requires_compaction:
            self._prepare_compact_replay(inputs, plan)
            self.layers.num_actual_rows = self.num_actual_tokens
        elif plan.decoder_replay_floor is not None:
            self._prepare_floor_replay(inputs, plan)
        self.layers.context_factory = self.forward_context

    def _kv_connector_allows_tail_skip(self) -> bool:
        transfer = getattr(self.config, "kv_transfer_config", None)
        if transfer is None:
            return True
        if not getattr(transfer, "is_kv_producer", False) or getattr(transfer, "is_kv_consumer", False):
            return False
        if not has_kv_transfer_group():
            return False
        connector = get_kv_transfer_group()
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker

        return (
            type(connector) is MooncakePullConnector
            and type(getattr(connector, "connector_worker", None)) is MooncakePullConnectorWorker
        )

    def _get_skip_tail_min_remaining(self) -> int | None:
        min_remaining = _skip_tail_min_remaining(self.config, self.layers.window)
        if min_remaining is None or not self._kv_connector_allows_tail_skip():
            return None
        return min_remaining

    def _pad_compact_num_tokens(self, num_tokens: int) -> int:
        tp_size = getattr(self.config.parallel_config, "tensor_parallel_size", 1)
        if tp_size <= 1:
            return num_tokens
        if self.layers.sequence_parallel:
            return round_up(num_tokens, tp_size)
        try:
            needs_tp_pad = shared_expert_dp_enabled()
        except RuntimeError:
            needs_tp_pad = False
        if not needs_tp_pad:
            needs_tp_pad = bool(getattr(self.config.parallel_config, "use_sequence_parallel_moe", False))
        return round_up(num_tokens, tp_size) if needs_tp_pad else num_tokens

    def _build_replay_plan(self, inputs: DecoderReplayInputs) -> _DecoderReplayPlan:
        batch = inputs.batch
        num_reqs = batch.num_reqs
        query_lens = np.diff(batch.query_start_loc_np[: num_reqs + 1])
        pcp_plan = self._build_pcp_plan(inputs)
        if pcp_plan is not None:
            return pcp_plan

        # Trim only prefills that do not need full outputs. Map batch indices to request slots.
        request_indices = batch.idx_mapping_np[:num_reqs]
        trim_requests = batch.is_prefilling_np[:num_reqs] & ~self.keeps_rows[request_indices]
        if batch.is_dummy or inputs.pcp_context is not None:
            # Without a PCP replay plan, do not independently trim each rank's local tail.
            trim_requests = np.zeros(num_reqs, dtype=np.bool_)
        window = self.layers.window
        kept_lens = np.where(trim_requests, np.minimum(query_lens, window), query_lens)
        skip_all_local = False
        decoder_replay_floor: np.ndarray | None = None

        skip_min_remaining = self._get_skip_tail_min_remaining() if inputs.pcp_context is None else None
        prefill_len_np = getattr(batch, "prefill_len_np", None)
        if num_reqs > 0 and not batch.is_dummy and prefill_len_np is not None and skip_min_remaining is not None:
            # Align with upstream's stateless prompt-tail boundary:
            # far chunks (seq_len <= tail_start) keep 1 fallback row and vote for
            # DP-wide zero-row skip; straddling or floored tail chunks clamp
            # decoder replay_start while keeping the cut layer unclamped.
            seq_lens = batch.seq_lens_np[:num_reqs]
            base_floor = np.where(trim_requests & (query_lens > window), seq_lens - window, 0)
            tail_eligible = trim_requests & ~self.has_mm_req[request_indices]
            tail_start = prefill_len_np[:num_reqs] - skip_min_remaining
            kv_floor = np.where(
                tail_eligible,
                np.maximum(np.minimum(np.maximum(base_floor, tail_start), seq_lens - 1), 0),
                base_floor,
            )
            kept_lens = np.where(tail_eligible, np.minimum(seq_lens - kv_floor, query_lens), kept_lens)
            computed = batch.num_computed_prefill_tokens_np[:num_reqs]
            floored = tail_eligible & (kv_floor > np.maximum(computed - window + 1, 0))
            needs_extra_floor = floored & (kv_floor > base_floor)
            if bool(needs_extra_floor.any()):
                decoder_replay_floor = np.where(needs_extra_floor, kv_floor, 0).astype(np.int32)
            skip_all_local = bool((tail_eligible & (seq_lens <= tail_start)).all())

        requires_compaction = bool((kept_lens < query_lens).any())
        num_tokens = batch.num_tokens_after_padding
        if requires_compaction:
            replay_tokens = self._pad_compact_num_tokens(int(kept_lens.sum()))
            # A tail floor can exclude skipped KV even when TP rounding saves no rows.
            if replay_tokens < num_tokens or decoder_replay_floor is not None:
                num_tokens = replay_tokens
            else:
                # No TP shard shrinks. A compact DP peer still needs our full valid count.
                kept_lens = query_lens
                requires_compaction = False

        return _DecoderReplayPlan(
            kept_lens=kept_lens,
            num_tokens=num_tokens,
            requires_compaction=requires_compaction,
            skip_all_local=skip_all_local,
            decoder_replay_floor=decoder_replay_floor,
        )

    def _coordinate_replay_across_dp(self, plan: _DecoderReplayPlan, *, is_dummy: bool) -> tuple[bool, bool]:
        dp_size = self.config.parallel_config.data_parallel_size
        if dp_size == 1:
            return plan.requires_compaction, plan.skip_all_local

        dp_group = get_dp_group()
        # Each rank writes its own column; reduction shares all replicas' values.
        # Row 0 packs bit flags (compact / skip / dummy); row 1 records padded lengths.
        flags = (
            (_DP_FLAG_COMPACT if plan.requires_compaction else 0)
            | (_DP_FLAG_SKIP if plan.skip_all_local else 0)
            | (_DP_FLAG_DUMMY if is_dummy else 0)
        )
        replica_info = torch.zeros((2, dp_size), dtype=torch.int32)
        replica_info[:, dp_group.rank_in_group] = torch.tensor([flags, plan.num_tokens], dtype=torch.int32)
        dist.all_reduce(replica_info, group=dp_group.cpu_group)
        self.dp_tokens = replica_info[1]
        any_compacts = bool((replica_info[0] & _DP_FLAG_COMPACT).any())
        skip_all_global = bool(
            (replica_info[0] & (_DP_FLAG_SKIP | _DP_FLAG_DUMMY)).all() and (replica_info[0] & _DP_FLAG_SKIP).any()
        )
        return any_compacts, skip_all_global

    def _prepare_compact_replay(self, inputs: DecoderReplayInputs, plan: _DecoderReplayPlan) -> None:
        layout = plan.pcp_layout
        source_batch = inputs.batch
        # The planner derives each TP source shard's width from this PCP-local padded width.
        original_width = source_batch.num_tokens_after_padding
        pcp_rank, pcp_group = 0, None
        gathered_slots = None
        if layout is None:
            source_offsets = source_batch.query_start_loc_np[: source_batch.num_reqs + 1]
            compact_offsets = np.zeros(source_offsets.size, dtype=np.int32)
            np.cumsum(plan.kept_lens, out=compact_offsets[1:])
            self.dropped_before.np[: source_offsets.size] = source_offsets - compact_offsets
            self.dropped_before.copy_to_gpu(source_offsets.size)
            # Use device query boundaries so adaptive verification keeps its admitted drafts.
            if plan.decoder_replay_floor is not None:
                self._gather(inputs, decoder_replay_floor=plan.decoder_replay_floor)
            else:
                self._gather(inputs)
            metadata_offsets = compact_offsets
            rows = self.rows[: plan.num_tokens]
        else:
            context = inputs.pcp_context
            assert context is not None
            pcp = get_pcp_group()
            pcp_rank, pcp_group = pcp.rank_in_group, pcp.device_group
            source_batch = context.global_batch
            source_offsets = source_batch.query_start_loc_np[: source_batch.num_reqs + 1]
            compact_offsets = layout.offsets
            inputs, gathered_slots = self._prepare_pcp_batch(inputs, context, layout, pcp_rank, plan.kept_lens)
            # PCP exchanges global batch rows, while attention uses local query segments.
            metadata_offsets = inputs.batch.query_start_loc_np
            rows = self.rows[: self.num_actual_tokens]

        tp_size, tp_rank, tp_group = 1, 0, None
        if self.layers.sequence_parallel:
            tp = get_tp_group()
            tp_size, tp_rank, tp_group = tp.world_size, tp.rank_in_group, tp.device_group
        if layout is not None or self.layers.sequence_parallel:
            self.layers.exchange_plans = build_replay_exchange_plans(
                source_offsets,
                compact_offsets,
                original_width,
                plan.num_tokens,
                tp_size,
                pcp_rank * tp_size + tp_rank,
                self.rows,
                tp_group,
                layout=layout,
                pcp_group=pcp_group,
            )
            exchange = self.layers.exchange_plans[-1]
            self.layers.sp_replay_positions = self.positions[: plan.num_tokens]
            # The source batch already has the full IDs for this decoder shard.
            start = tp_rank * exchange.target_width
            replay_ids = source_batch.input_ids.new_zeros(exchange.target_width)
            received = sum(exchange.recv_counts)
            if received:
                torch.index_select(
                    source_batch.input_ids,
                    0,
                    rows[start : start + received],
                    out=replay_ids[:received],
                )
            self.layers.sp_replay_input_ids = replay_ids
        self._submit_compact_metadata(inputs, metadata_offsets, gathered_slots=gathered_slots)
        self.layers.rows = rows
        if layout is not None:
            self.layers.num_padded_rows = plan.num_tokens

    def _prepare_pcp_batch(
        self,
        inputs: DecoderReplayInputs,
        context: "AscendPCPAttentionContext",
        layout: PCPReplayLayout,
        pcp_rank: int,
        local_lengths: np.ndarray,
    ) -> tuple[DecoderReplayInputs, torch.Tensor | None]:
        assert inputs.global_replay_start is not None
        batch = context.global_batch
        n = batch.num_reqs
        device = self.rows.device

        # Share one pinned upload for the three int64 maps. The views live
        # through the decoder forward in its PCP context.
        gather, writers, restore = layout.gathered_layout()
        global_row_ids = layout.global_rows()
        maps = async_tensor_h2d(np.concatenate((global_row_ids, gather, restore)), device=device)
        global_rows, gather_idx, restore_idx = maps.split((len(global_row_ids), len(gather), len(restore)))
        write_mask = async_tensor_h2d(writers, device=device)
        local_slice = slice(pcp_rank * layout.width, (pcp_rank + 1) * layout.width)
        valid = self.num_actual_tokens
        local_idx = gather_idx[local_slice][:valid]
        self.original_padding = batch.is_padding
        computed = batch.seq_lens_np[:n] - layout.kept
        lengths, reqs, seq_lens_np, lookback, offsets = self._pcp_local_queries(
            batch, computed, layout, pcp_rank, local_lengths
        )
        nr = len(lengths)
        req_idx = async_tensor_h2d(reqs, device=device)
        query = self.offsets[: nr + 1]
        async_tensor_h2d(offsets, out=query)
        lookback_gpu = async_tensor_h2d(lookback, device=device)
        groups = tuple(
            i for i in range(len(context.global_block_tables)) if self.pcp_tail is None or i in self.pcp_tail.group_ids
        )

        global_slots = context.global_slot_mappings.index_select(1, global_rows)
        rows = self.rows[:valid]
        self.positions[: layout.width].zero_()
        if valid:
            torch.index_select(global_rows, 0, local_idx, out=rows)
            torch.index_select(batch.positions, 0, rows, out=self.positions[:valid])
            seq_lens = (self.positions.index_select(0, query[1:].long() - 1) + 1).int()
        else:
            seq_lens = query.new_zeros(nr)
        history_floor = seq_lens - query.diff() - lookback_gpu
        floor = inputs.global_replay_start.index_select(0, req_idx)
        self.replay_start[:nr].copy_(torch.maximum(floor, history_floor).clamp_min_(0))
        tables = list(context.global_block_tables)
        for group in groups:
            tables[group] = tables[group].index_select(0, req_idx)
        gathered_slots = None
        if self.pcp_tail is None:
            gathered_slots = global_slots.index_select(1, gather_idx).masked_fill_(~write_mask, -1)
        # mypy skips the vLLM dataclass fields inherited by AscendInputBatch.
        compact_batch = replace(  # type: ignore[call-arg]
            batch,
            num_reqs_after_padding=n,
            num_tokens=len(global_rows),
            num_tokens_after_padding=len(global_rows),
            num_scheduled_tokens=layout.kept,
            is_prefilling_np=layout.prefill,
            prefill_runs_as_decode_np=None,
            query_start_loc_np=layout.offsets,
            query_start_loc=async_tensor_h2d(layout.offsets, device=device),
            num_computed_tokens_np=computed,
            input_ids=batch.input_ids.index_select(0, global_rows),
            positions=batch.positions.index_select(0, global_rows),
            max_query_len=int(layout.kept.max()),
            attn_state=build_attn_state(self.config, batch.seq_lens_np[:n], n, layout.kept, layout.kept),
        )
        local_batch = replace(  # type: ignore[call-arg]
            compact_batch,
            num_reqs=nr,
            num_reqs_after_padding=nr,
            num_tokens=valid,
            num_tokens_after_padding=layout.width,
            num_scheduled_tokens=lengths,
            query_start_loc_np=offsets,
            query_start_loc=query,
            seq_lens=seq_lens,
            seq_lens_np=seq_lens_np,
            is_prefilling_np=layout.prefill[reqs],
            max_query_len=int(lengths.max()),
            attn_state=build_attn_state(self.config, seq_lens_np, nr, lengths, lengths),
        )
        self.replay_pcp_context = replace(
            context,
            global_batch=compact_batch,
            segments_by_rank=layout.segments,
            global_slot_mappings=global_slots,
            hidden_restore_idx=restore_idx,
            padded_gather_idx=gather_idx,
            gathered_kv_write_mask=write_mask,
            local_num_tokens=layout.width,
            local_token_indices=local_idx,
            local_to_global_req_indices=tuple(reqs.tolist()),
            local_request_state_indices=batch.idx_mapping.index_select(0, req_idx),
        )
        local_inputs = replace(inputs, batch=local_batch, block_tables=tuple(tables))
        if not self.config.parallel_config.enable_expert_parallel:
            counts = np.array([sum(s.num_tokens for s in segments) for segments in layout.segments])
            padding = np.arange(layout.width) >= counts[:, None]
            self.pcp_padding = async_tensor_h2d(padding.ravel(), device=device)
        return local_inputs, gathered_slots

    def _pcp_local_queries(
        self,
        batch: AscendInputBatch,
        computed: np.ndarray,
        layout: PCPReplayLayout,
        pcp_rank: int,
        lengths: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        # One attention request per segment. Empty lanes still participate in global writes.
        segments = layout.segments[pcp_rank]
        # The execution plan already counted local rows per segment. Empty PCP
        # lanes keep a zero-length request so their global SWA writes participate.
        if not segments:
            lengths = np.zeros(1, dtype=np.int32)
        nr = len(lengths)
        reqs: npt.NDArray[np.int64] = np.zeros(nr, dtype=np.int64)
        seq_lens_np: npt.NDArray[np.int32] = np.zeros(nr, dtype=np.int32)
        lookback: npt.NDArray[np.int32] = np.zeros(nr, dtype=np.int32)
        for i, segment in enumerate(segments):
            r = segment.global_batch_req_idx
            reqs[i] = r
            start = segment.global_batch_slice.start - layout.offsets[r]
            seq_lens_np[i] = computed[r] + start + lengths[i]
            trimmed = layout.tail_starts[r] > batch.query_start_loc_np[r]
            lookback[i] = start if trimmed else self.layers.window - 1
        offsets = np.insert(np.cumsum(lengths, dtype=np.int32), 0, 0)
        return lengths, reqs, seq_lens_np, lookback, offsets

    def _prepare_floor_replay(self, inputs: DecoderReplayInputs, plan: _DecoderReplayPlan) -> None:
        batch = inputs.batch
        num_reqs = batch.num_reqs
        assert plan.decoder_replay_floor is not None
        self._decoder_replay_floor.np[:num_reqs] = plan.decoder_replay_floor
        self._decoder_replay_floor.copy_to_gpu(num_reqs)
        self.replay_start[:num_reqs].copy_(
            torch.maximum(inputs.encoder_replay_start[:num_reqs], self._decoder_replay_floor.gpu[:num_reqs])
        )
        offsets = batch.query_start_loc_np[: num_reqs + 1]
        self._has_floor_metadata = True
        self._submit_compact_metadata(inputs, offsets)

    def _submit_compact_metadata(
        self,
        inputs: DecoderReplayInputs,
        offsets: np.ndarray,
        *,
        gathered_slots: torch.Tensor | None = None,
    ) -> None:
        producer = inputs.metadata_producer_stream
        if producer is None:
            self.metadata = self._build_metadata(inputs, offsets, gathered_slots=gathered_slots)
            return
        tasks: list[DeviceMetadataTask] = []
        if self.replay_pcp_context is not None and self.pcp_tail is not None:
            builders = list(self.pcp_tail.query_owners.values())
        else:
            builders = [builder for _, _, builder in self.builders]
        if self.first_swa_builder is not None:
            builders.append(self.first_swa_builder[2])
        with ExitStack() as stack:
            for builder in builders:
                stack.enter_context(builder.defer_device_metadata())
            try:
                self.metadata = self._build_metadata(inputs, offsets, tasks=tasks, gathered_slots=gathered_slots)
            except BaseException:
                for builder in builders:
                    builder.take_device_metadata_tasks()
                raise
        if tasks:
            main = torch.npu.current_stream()
            # Target planners are already on this stream. The wait orders
            # compact input tensors, and stream order serializes AICPU scratch.
            producer.wait_stream(main)
            try:
                with torch.npu.stream(producer):
                    for task in tasks:
                        task.run()
                self.metadata_ready = producer.record_event()
            except BaseException:
                main.wait_stream(producer)
                raise

    def wait_for_metadata(self) -> None:
        if self.metadata_ready is not None:
            torch.npu.current_stream().wait_event(self.metadata_ready)
            self.metadata_ready = None

    def _build_metadata(
        self,
        inputs: DecoderReplayInputs,
        offsets: np.ndarray,
        *,
        tasks: list[DeviceMetadataTask] | None = None,
        gathered_slots: torch.Tensor | None = None,
    ) -> dict[str, AscendDSAV41Metadata]:
        batch = inputs.batch
        num_reqs = batch.num_reqs
        if self._has_floor_metadata:
            positions = batch.positions[: self.num_tokens]
            slot_mappings = inputs.slot_mappings[:, : self.num_tokens]
            query_start_loc = batch.query_start_loc[: num_reqs + 1]
        else:
            assert self.slots is not None
            positions = self.positions[: self.num_tokens]
            slot_mappings = self.slots[:, : self.num_tokens] if gathered_slots is None else gathered_slots
            query_start_loc = self.offsets[: num_reqs + 1]
        batch_shared: dict[str, Any] = {}
        group_shared: dict[int, dict[str, Any]] = {}
        metadata: dict[str, AscendDSAV41Metadata] = {}
        query_start_loc_cpu = torch.from_numpy(offsets)
        seq_lens_cpu = torch.from_numpy(batch.seq_lens_np[:num_reqs])
        prefill_runs_as_decode = getattr(batch, "prefill_runs_as_decode_np", None)
        is_prefilling_np = apply_prefill_as_decode_mask(
            batch.is_prefilling_np[:num_reqs],
            prefill_runs_as_decode[:num_reqs] if prefill_runs_as_decode is not None else None,
        )
        is_prefilling = torch.from_numpy(is_prefilling_np)
        # Adaptive verification can admit more drafts for a decode request
        # than the host's compact offsets show, up to its scheduled count.
        max_decode_query_len = int(batch.num_scheduled_tokens[:num_reqs].max(where=~is_prefilling_np, initial=0))
        max_query_len = max(int(np.diff(offsets).max(initial=0)), max_decode_query_len, batch.max_query_len or 0)

        def common_for(group_id):
            return AscendCommonAttentionMetadata(
                query_start_loc=query_start_loc,
                query_start_loc_cpu=query_start_loc_cpu,
                seq_lens=batch.seq_lens[:num_reqs],
                seq_lens_cpu=seq_lens_cpu,
                num_reqs=num_reqs,
                num_actual_tokens=self.num_actual_tokens,
                num_input_tokens=self.num_tokens,
                max_query_len=max_query_len,
                max_seq_len=self.config.model_config.max_model_len,
                block_table_tensor=inputs.block_tables[group_id][:num_reqs],
                slot_mapping=slot_mappings[group_id],
                positions=positions,
                attn_state=batch.attn_state,
                is_prefilling=is_prefilling,
                replay_start=self.replay_start[:num_reqs],
                pcp_context=self.replay_pcp_context,
                pcp_cache_group_idx=group_id if self.replay_pcp_context is not None else None,
            )

        if self.replay_pcp_context is not None and self.pcp_tail is not None:
            swa_idx = self.pcp_tail.swa_indices[0]
            return self._build_pcp_tail_metadata(inputs, common_for(self.builders[swa_idx][0]), tasks)
        rope = get_cos_and_sin_dsa(positions, use_cache=False)
        for group_id, layer_names, builder in self.builders:
            common = common_for(group_id)
            value = builder.build(
                0,
                common,
                num_actual_reqs=num_reqs,
                common_v41_batch_metadata=batch_shared,
                common_v41_metadata=group_shared.setdefault(group_id, {}),
                rope_views=rope,
                # PCP replay starts after the last KV source layer.
                build_compressor_metadata=self.replay_pcp_context is None,
                smla_plan_ratios=self.layers.smla_compress_ratios,
            )
            build_tasks = builder.take_device_metadata_tasks()
            if tasks is None:
                for task in build_tasks:
                    task.run()
            else:
                tasks.extend(build_tasks)
            for name in layer_names:
                metadata[name] = value
            if self.first_swa_builder is not None:
                first_group_id, _, first_builder = self.first_swa_builder
                first_swa_prefix = self.layers.first_swa_prefix
                if group_id == first_group_id and first_swa_prefix in layer_names:
                    first_common = replace(
                        common,
                        replay_start=inputs.encoder_replay_start[:num_reqs],
                    )
                    first_value = first_builder.build(
                        0,
                        first_common,
                        num_actual_reqs=num_reqs,
                        common_v41_batch_metadata={},
                        common_v41_metadata={},
                        rope_views=rope,
                        smla_plan_ratios=self.layers.first_swa_plan_ratios,
                    )
                    build_tasks = first_builder.take_device_metadata_tasks()
                    if tasks is None:
                        for task in build_tasks:
                            task.run()
                    else:
                        tasks.extend(build_tasks)
                    assert first_swa_prefix is not None
                    metadata[first_swa_prefix] = first_value
        return metadata

    def _build_pcp_tail_metadata(
        self, inputs: DecoderReplayInputs, common: AscendCommonAttentionMetadata, tasks: list[DeviceMetadataTask] | None
    ) -> dict[str, AscendDSAV41Metadata]:
        """One local query layout and one canonical SWA write layout after the final KV writer."""
        context = self.replay_pcp_context
        assert context is not None and self.pcp_tail is not None
        indices, specs = self.pcp_tail.swa_indices, self.pcp_tail.swa_specs
        swa_group, _, swa = self.builders[indices[0]]
        global_common = AscendDSAPCPMetadataBuilder._build_global_common_attn_metadata(context, swa_group, common)

        def batch_view(view: AscendCommonAttentionMetadata, batch: AscendInputBatch) -> AscendDSAV41Metadata:
            n = view.num_reqs
            valid = view.num_actual_tokens
            flags = batch.is_prefilling_np[:n]
            prefills = int(flags.sum()) if valid else 0
            prefill_tokens = int(batch.num_scheduled_tokens[:n].sum(where=flags))
            return AscendDSAV41Metadata(
                block_table=view.block_table_tensor,
                slot_mapping=swa._slot_mapping_2d[:0],
                compress_ratio=1,
                storage_block_size=swa.kv_cache_spec.num_states,
                logical_block_size=swa.kv_cache_spec.block_size,
                is_compressor_state=False,
                cache_kind="swa",
                query_start_loc=view.query_start_loc,
                query_start_loc_cpu=view.query_start_loc_cpu,
                seq_lens=view.seq_lens,
                seq_lens_cpu=view.seq_lens_cpu,
                cache_seq_lens=view.seq_lens,
                positions=view.positions,
                num_actual_tokens=valid,
                num_input_tokens=view.num_input_tokens,
                num_reqs=n,
                num_actual_reqs=n if valid else 0,
                num_decodes=n - prefills if valid else 0,
                num_decode_tokens=valid - prefill_tokens,
                num_prefills=prefills,
                num_prefill_tokens=prefill_tokens,
                max_query_len=view.max_query_len,
                max_seq_len=view.max_seq_len,
                max_cache_seq_len=int(batch.seq_lens_np[:n].max(initial=0)),
                is_prefilling=view.is_prefilling,
                attn_state=view.attn_state,
            )

        local = batch_view(common, inputs.batch)
        canonical = batch_view(global_common, context.global_batch)

        coords, flat, planes = self._build_pcp_query_planes(
            common, local, context.global_slot_mappings, swa, specs, tasks
        )
        writes = {idx: (coords[i], flat[i]) for i, idx in enumerate(indices)}

        metadata = {}
        for idx, (group_id, names, builder) in enumerate(self.builders):
            spec = builder.kv_cache_spec
            kind, ratio = builder._cache_kind, get_kv_cache_compression_ratio(spec)
            physical = dict(logical_block_size=spec.block_size, storage_block_size=spec.num_states)
            global_plane = None
            if kind == "swa":
                slots, flat_slots = writes[idx]
                global_plane = replace(
                    canonical,
                    block_table=context.global_block_tables[group_id],
                    slot_mapping=slots,
                    flat_slot_mapping=flat_slots,
                    **physical,
                )
            query = replace(planes[kind, ratio], block_table=inputs.block_tables[group_id], **physical)
            value = AscendDSAV41PCPMetadata.from_local_metadata(
                query, global_plane, common.num_input_tokens, context.hidden_restore_idx, None
            )
            metadata.update(dict.fromkeys(names, value))
        return metadata

    def _build_pcp_query_planes(self, common, local, global_slots, swa, specs, tasks):
        assert self.pcp_tail is not None
        # PCP replay sets these ratios when it registers the tail caches.
        smla_ratios = cast(tuple[int, ...], self.layers.smla_compress_ratios)
        coords, flat = build_replay_swa_slots(global_slots, specs)
        shared: dict[Hashable, Any] = {}
        for owner in self.pcp_tail.query_owners.values():
            owner.common_v41_batch_metadata = shared
            owner.common_v41_smla_metadata = shared
        if local.num_actual_tokens:
            local.cos, local.sin = get_cos_and_sin_dsa(
                common.positions, use_cache=False, layer_names=self.pcp_tail.rope_names
            )
            max_ori = swa._prepare_query_inputs(common, local)
        # Only a KV source writes long/index slots. Replay starts after that source.
        planes = {}
        for key, owner in self.pcp_tail.query_owners.items():
            kind, ratio = key
            plane = replace(local, cache_kind=kind, compress_ratio=ratio)
            if kind != "swa":
                # The replay floor controls the original SWA plane. Long/index
                # planners retain the original compressed-cache coordinates.
                plane.ori_topk_length = plane.ori_sparse_indices = None
                owner._prepare_cache_lengths(common, plane)
            if local.num_actual_tokens:
                if kind == "swa" and (owner._uses_a5_packed_cache or 0 in smla_ratios):
                    owner._build_smla_metadata(common, plane, max_ori, smla_plan_ratios=smla_ratios)
                elif kind == "long_kv" and not owner._uses_a5_packed_cache:
                    owner._build_smla_metadata(common, plane, max_ori)
                elif kind == "index_k" and ratio in self.layers.indexer_compress_ratios:
                    owner._build_qli_metadata(common, plane)
            if tasks is not None:
                tasks.extend(owner.take_device_metadata_tasks())
            planes[key] = plane
        return coords, flat, planes

    @contextmanager
    def forward_context(self) -> Iterator[None]:
        self.wait_for_metadata()
        outer = get_forward_context()
        rows = self.layers.rows
        compact = rows is not None
        padding = (
            self.original_padding if self.layers.sequence_parallel or self.replay_pcp_context else outer.is_padding
        )
        # The model shards this mask only when MoE consumes it. With padding
        # skipping disabled, the outer mask still has the original full layout.
        sharded_padding = self.layers.sequence_parallel and envs.VLLM_MOE_SKIP_PADDING
        if compact or padding is None:
            replay_padding = self.padding[: self.num_tokens]
            replay_padding.fill_(True)
            if padding is None:
                replay_padding[: self.num_actual_tokens].fill_(False)
            elif rows is not None and self.num_actual_tokens:
                replay_padding[: self.num_actual_tokens].copy_(padding.index_select(0, rows[: self.num_actual_tokens]))
            padding = replay_padding
        # MC2 consumes this rank's rows before SP. Without EP, MoE routes
        # PCP-gathered rows and needs a separate rank-major padding mask.
        mc2_padding = padding
        if self.pcp_padding is not None:
            padding = self.pcp_padding
        elif sharded_padding:
            if compact:
                tp = get_tp_group()
                padding = padding.chunk(tp.world_size)[tp.rank_in_group]
            else:
                padding = outer.is_padding
        attn_metadata: Any
        if compact:
            attn_metadata = self.metadata
        elif self._has_floor_metadata:
            outer_metadata = outer.attn_metadata if isinstance(outer.attn_metadata, dict) else {}
            attn_metadata = {**outer_metadata, **self.metadata}
        else:
            attn_metadata = outer.attn_metadata
        with ExitStack() as stack:
            reserved_mask = get_mc2_mask()
            if reserved_mask is not None:
                # The platform writes this TP-aligned prefix before installing the inner context.
                max_tokens = self.num_tokens if self.dp_tokens is None else int(self.dp_tokens.max().item())
                width = round_up(max_tokens, self.config.parallel_config.tensor_parallel_size)
                active_mask = reserved_mask[:width]
                saved_mask = self._mc2_mask_backup[: active_mask.numel()]
                saved_mask.copy_(active_mask)
                stack.callback(active_mask.copy_, saved_mask)
            stack.enter_context(
                set_forward_context(
                    attn_metadata,
                    self.config,
                    num_tokens=self.num_tokens,
                    num_tokens_across_dp=self.dp_tokens,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    slot_mapping=None if compact else outer.slot_mapping,
                    is_padding=padding,
                )
            )
            context = get_forward_context()
            # The replay tail continues the outer forward's MoE dispatch order.
            context.moe_layer_index = outer.moe_layer_index
            replay_mask = context.additional_kwargs.get("mc2_mask")
            if replay_mask is not None:
                replay_mask[self.num_actual_tokens :].fill_(False)
                # Preserve masked rows in untrimmed batches as well as the
                # new suffix padding. MC2 masks use the pre-SP layout.
                assert mc2_padding is not None
                if not compact and mc2_padding.numel() > self.num_tokens:
                    mc2_padding = mc2_padding.view(-1, self.num_tokens)[get_pcp_group().rank_in_group]
                replay_mask[: self.num_tokens].logical_and_(~mc2_padding)
            yield
