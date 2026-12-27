# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.distributed as dist
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.distributed import get_dp_group, get_pcp_group, get_tp_group, tensor_model_parallel_all_gather
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.forward_context import get_forward_context, is_forward_context_available, set_forward_context
from vllm.logger import logger
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_forward_context import get_mc2_mask, get_mrv2_in_profile_run
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Metadata, AscendDSAV41MetadataBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata, apply_prefill_as_decode_mask
from vllm_ascend.core.kv_cache_interface import is_circular_kv_cache_spec
from vllm_ascend.ops.rope_dsv4 import get_cos_and_sin_dsa
from vllm_ascend.ops.triton.decoder_replay import gather_replay_batch
from vllm_ascend.utils import shared_expert_dp_enabled, should_skip_allreduce_across_dp_group
from vllm_ascend.worker.device_metadata import DeviceMetadataTask
from vllm_ascend.worker.v2.input_batch import AscendInputBatch

from .decoder_replay_aclgraph import replay_bucket
from .decoder_replay_layers import AscendDecoderReplayLayers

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


def replay_tp_pad(vllm_config) -> int:
    """Factor the replay batch width is padded by for TP-aligned MoE.

    Shared expert DP and sequence-parallel MoE split a batch's tokens across
    the TP ranks, so the replay execution width must be a multiple of the TP
    size. The replay graph buckets have to respect the same alignment.
    """
    parallel = vllm_config.parallel_config
    tp_size = getattr(parallel, "tensor_parallel_size", 1)
    if tp_size <= 1:
        return 1
    try:
        needs_tp_pad = shared_expert_dp_enabled()
    except RuntimeError:
        needs_tp_pad = False
    if not needs_tp_pad:
        needs_tp_pad = bool(getattr(parallel, "use_sequence_parallel_moe", False))
    return tp_size if needs_tp_pad else 1


@dataclass(frozen=True)
class DecoderReplayInputs:
    batch: AscendInputBatch
    block_tables: tuple[torch.Tensor, ...]
    slot_mappings: torch.Tensor
    attn_groups: list[list[AttentionGroup]]
    encoder_replay_start: torch.Tensor
    pcp_context: "AscendPCPAttentionContext | None" = None
    metadata_producer_stream: torch.npu.Stream | None = None


@dataclass(frozen=True)
class _DecoderReplayPlan:
    # Retained query token counts for each request on this rank.
    kept_lens: np.ndarray
    # PCP replay may replace encoder_replay_start.
    replay_inputs: DecoderReplayInputs
    # Execution length, including padding rather than only valid tokens.
    num_tokens: int
    # PCP ranks may need a compact layout even when they retain no valid tokens.
    requires_compaction: bool
    # Whether PCP replay is active, not merely whether a PCP context exists.
    uses_pcp_replay: bool
    # Whether every active request ends before the prompt's trailing replay window.
    skip_all_local: bool = False
    # Per-request SWA floor derived from upstream's stateless prompt-tail boundary.
    decoder_replay_floor: np.ndarray | None = None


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
        self.offsets = torch.zeros(local_reqs + 1, dtype=torch.int32, device=device)
        self.dropped_before = CpuGpuBuffer(local_reqs + 1, dtype=torch.int32, device=device, pin_memory=False)
        self.replay_start = torch.zeros(local_reqs, dtype=torch.int32, device=device)
        self._pcp_replay_start = CpuGpuBuffer(local_reqs, dtype=torch.int32, device=device, pin_memory=False)
        self._decoder_replay_floor = CpuGpuBuffer(local_reqs, dtype=torch.int32, device=device, pin_memory=False)
        self.slots: torch.Tensor | None = None
        self.builders: list[tuple[int, list[str], AscendDSAV41MetadataBuilder]] = []
        self.first_swa_builder: tuple[int, list[str], AscendDSAV41MetadataBuilder] | None = None
        self.metadata: dict[str, AscendDSAV41Metadata] = {}
        self._has_floor_metadata = False
        self.metadata_ready: torch.npu.Event | None = None
        self.num_tokens = 0
        self.num_actual_tokens = 0
        self.dp_tokens: torch.Tensor | None = None
        self.replay_pcp_context: AscendPCPAttentionContext | None = None
        # Replay graphs (captured by the model state); None runs eagerly.
        self.graphs: Any = None
        # Hit-rate telemetry for the replay graphs, see _record_replay_graph.
        self.replay_stats = {"break_hit": 0, "eager_hit": 0, "fallback": 0, "disabled": 0}
        self.replay_steps = 0

    def _pcp_kept_lengths(self, inputs: DecoderReplayInputs) -> tuple[np.ndarray, int, torch.Tensor] | None:
        context = inputs.pcp_context
        if context is None or inputs.batch.is_dummy:
            return None
        batch = inputs.batch
        global_batch = context.global_batch
        num_global_reqs = global_batch.num_reqs
        global_lens = np.diff(global_batch.query_start_loc_np[: num_global_reqs + 1])
        trim = (
            global_batch.is_prefilling_np[:num_global_reqs]
            & ~self.keeps_rows[global_batch.idx_mapping_np[:num_global_reqs]]
        )
        global_kept = np.where(trim, np.minimum(global_lens, self.layers.window), global_lens)
        trimmed = global_kept < global_lens
        if not trimmed.any():
            return None
        global_kept_count = int(global_kept.sum())
        # A prefix hit re-indexes the replay window across ranks, so the PCP
        # branch must compact even when the global window is wider than one
        # rank's shard. Without cached context, keep ordinary replay when the
        # global window is at least as wide as the nominal shard. Both counts
        # come from the global batch, so every PCP rank takes the same branch.
        has_cached_context = bool((trimmed & (global_batch.seq_lens_np[:num_global_reqs] > global_lens)).any())
        global_extent = int(global_batch.query_start_loc_np[num_global_reqs])
        pcp_size = max(getattr(self.config.parallel_config, "prefill_context_parallel_size", 1), 1)
        rank_shard = -(-global_extent // pcp_size)
        if global_kept_count >= rank_shard and not has_cached_context:
            return None

        starts = np.zeros(self.keeps_rows.size, dtype=np.int32)
        starts[global_batch.idx_mapping_np[:num_global_reqs]] = np.where(
            global_kept < global_lens,
            global_batch.seq_lens_np[:num_global_reqs] - self.layers.window,
            0,
        )
        local_starts = starts[batch.idx_mapping_np[: batch.num_reqs]]
        local_lens = np.diff(batch.query_start_loc_np[: batch.num_reqs + 1])
        kept_lens = np.clip(batch.seq_lens_np[: batch.num_reqs] - local_starts, 0, local_lens)
        self._pcp_replay_start.np[: batch.num_reqs] = local_starts
        self._pcp_replay_start.copy_to_gpu(batch.num_reqs)
        replay_start = torch.maximum(
            inputs.encoder_replay_start[: batch.num_reqs],
            self._pcp_replay_start.gpu[: batch.num_reqs],
        )
        # The partitioner lays out one equally padded slot shard per PCP rank,
        # including empty ranks. Derive the collective width from this shared
        # layout to keep replay within the original per-rank MegaMoe budget.
        original_rank_width = inputs.slot_mappings.shape[1] // pcp_size
        replay_num_tokens = min(global_kept_count, original_rank_width)
        assert kept_lens.sum() <= replay_num_tokens, "PCP replay retains more rows than its padded width"
        return kept_lens, replay_num_tokens, replay_start

    def _build_replay_pcp_context(
        self, inputs: DecoderReplayInputs, global_kept_lens: np.ndarray
    ) -> "AscendPCPAttentionContext":
        context = inputs.pcp_context
        assert context is not None and context.local_token_indices is not None
        global_batch = context.global_batch
        num_reqs = global_batch.num_reqs
        global_offsets = np.zeros(num_reqs + 1, dtype=np.int32)
        np.cumsum(global_kept_lens, out=global_offsets[1:])
        source_rows = np.concatenate(
            [
                np.arange(
                    global_batch.query_start_loc_np[req + 1] - kept,
                    global_batch.query_start_loc_np[req + 1],
                    dtype=np.int64,
                )
                for req, kept in enumerate(global_kept_lens)
            ]
        )
        global_rows = async_tensor_h2d(source_rows, device=self.rows.device)
        local_rows = context.local_token_indices.index_select(0, self.rows[: self.num_actual_tokens])
        padded_rows = torch.full(
            (self.num_tokens,), global_batch.num_tokens, dtype=torch.int64, device=self.rows.device
        )
        padded_rows[: self.num_actual_tokens].copy_(local_rows)
        gathered_rows = get_pcp_group().all_gather(padded_rows.contiguous(), dim=0)
        order = torch.argsort(gathered_rows)
        restore_idx = order[torch.searchsorted(gathered_rows[order], global_rows)]
        # replace keeps the runtime subclass, while mypy needs the base dataclass
        # to resolve its inherited fields.
        compact_batch = cast(
            AscendInputBatch,
            replace(
                cast(InputBatch, global_batch),
                num_tokens=int(global_kept_lens.sum()),
                num_tokens_after_padding=int(global_kept_lens.sum()),
                num_scheduled_tokens=global_kept_lens,
                num_computed_tokens_np=global_batch.seq_lens_np[:num_reqs] - global_kept_lens,
                query_start_loc_np=global_offsets,
                query_start_loc=async_tensor_h2d(global_offsets, device=self.rows.device),
                input_ids=global_batch.input_ids.index_select(0, global_rows),
                positions=global_batch.positions.index_select(0, global_rows),
                max_query_len=int(global_kept_lens.max(initial=0)),
            ),
        )
        return replace(
            context,
            global_batch=compact_batch,
            segments_by_rank=None,  # The original slices no longer index the compact batch.
            # KPool pads each rank's keys to this width before all-gather.
            local_num_tokens=self.num_tokens,
            global_slot_mappings=context.global_slot_mappings.index_select(1, global_rows),
            # One index per retained global row restores the gathered keys.
            hidden_restore_idx=restore_idx,
            padded_gather_idx=None,
            gathered_kv_write_mask=None,
        )

    def _initialize(self, inputs: DecoderReplayInputs) -> None:
        self.slots = torch.empty(
            (inputs.slot_mappings.shape[0], self.rows.numel()), dtype=torch.int64, device=self.rows.device
        )
        with set_current_vllm_config(self.config):
            for group_id, groups in enumerate(inputs.attn_groups):
                for group in groups:
                    if is_circular_kv_cache_spec(group.kv_cache_spec):
                        continue
                    builder_cls = group.backend.get_builder_cls()
                    if issubclass(builder_cls, AscendDSAV41MetadataBuilder):
                        builder = builder_cls(group.kv_cache_spec, group.layer_names, self.config, self.rows.device)
                        builder.prepare_source_rope()
                        self.builders.append((group_id, group.layer_names, builder))
                        if self.layers.first_swa_prefix in group.layer_names:
                            assert self.first_swa_builder is None
                            first_swa_builder = builder_cls(
                                group.kv_cache_spec, group.layer_names, self.config, self.rows.device
                            )
                            first_swa_builder.prepare_source_rope()
                            self.first_swa_builder = (group_id, group.layer_names, first_swa_builder)
        if self.layers.first_swa_prefix is not None:
            assert self.first_swa_builder is not None, (
                f"No decoder replay metadata builder owns {self.layers.first_swa_prefix}"
            )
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
        # Default to the original batch so no replay state leaks across steps.
        self.layers.rows = None
        self.layers.skip_decoder = False
        self.layers.context_factory = None
        self.layers.num_padded_rows = None
        self.layers.run_graph = None
        self.replay_pcp_context = None
        self.dp_tokens = None
        self.metadata = {}
        self._has_floor_metadata = False

        # Initialize before early exits: capture and profile may also need warmup.
        if self.slots is None:
            self._initialize(inputs)
        # A PIECEWISE graph of the decoder replay layers breaks out to the replay
        # batch when it is wide enough, and the break runs the layers eagerly at
        # the compacted width. Such a graph needs the compacted batch prepared
        # here, exactly as an eager step does; other graph modes keep the whole
        # batch and must not prepare one.
        breaks_out = (
            mode == CUDAGraphMode.PIECEWISE
            and self.layers.trim_threshold is not None
            and inputs.batch.num_tokens_after_padding >= self.layers.trim_threshold
        )
        if for_capture or (mode != CUDAGraphMode.NONE and not breaks_out) or get_mrv2_in_profile_run():
            return

        # Compaction requires coordinated execution lengths across DP replicas.
        parallel = self.config.parallel_config
        if parallel.data_parallel_size > 1 and (
            should_skip_allreduce_across_dp_group(self.config) or should_skip_dp_coordination()
        ):
            return

        plan = self._build_replay_plan(inputs)
        self.num_actual_tokens = int(plan.kept_lens.sum())
        self.num_tokens = plan.num_tokens

        # Dummy batches have no valid tokens but may still need collective padding.
        if inputs.batch.is_dummy:
            self.num_actual_tokens = 0

        # Coordinate compaction and full-skip across DP replicas.
        any_replica_compacts, skip_all_global = self._coordinate_replay_across_dp(plan)
        if skip_all_global:
            self.layers.skip_decoder = True
            return
        if plan.requires_compaction:
            # PCP retains its existing order because compaction performs device collectives.
            if plan.uses_pcp_replay and inputs.metadata_producer_stream is not None:
                torch.npu.current_stream().wait_stream(inputs.metadata_producer_stream)
            # A captured graph of the stripped batch runs at its bucket's width;
            # widen the replay metadata so the graph reads its padded inputs.
            bucket = None
            # PCP keeps its own eager replay order. A missing manager means
            # replay graphs were disabled or never captured. Neither case
            # attempts a graph replay, so it must not be counted as a bucket
            # miss.
            graph_eligible = self.graphs is not None and not plan.uses_pcp_replay
            if graph_eligible:
                # The graph bucket must cover the TP-padded execution width,
                # not just the kept rows, so the MoE split stays aligned.
                bucket = replay_bucket(self.graphs.sizes, self.num_tokens)
                if bucket is not None:
                    self.num_tokens = bucket
                    self.layers.num_padded_rows = bucket
                    self.layers.run_graph = self.graphs.run
            self._record_replay_graph(mode, bucket, graph_eligible=graph_eligible)
            self._prepare_compact_replay(inputs, plan)
            return
        if plan.decoder_replay_floor is not None:
            self._prepare_floor_replay(inputs, plan)
            return
        if not any_replica_compacts:
            if inputs.batch.is_dummy or not breaks_out or self.graphs is None:
                return
            # The graph breaks out at its captured width even when nothing is
            # trimmed. Run the whole batch through the captured replay graph
            # instead of falling back to an eager tail. Batches that cannot be
            # trimmed (e.g. prompt logprobs or full auxiliary outputs keep every
            # row) can be wider than every replay bucket; growing the inner
            # graphs to the outer capture width is a memory trade-off, so those
            # widths are an explicit eager fallback counted in the stats.
            # TODO: allow larger replay buckets for these untrimmable batches once
            # the graph-memory trade-off is measured.
            replay_width = self._pad_compact_num_tokens(self.num_actual_tokens)
            bucket = replay_bucket(self.graphs.sizes, replay_width)
            self._record_replay_graph(mode, bucket)
            if bucket is None:
                return
            self.num_tokens = bucket
            self.layers.num_padded_rows = bucket
            self.layers.run_graph = self.graphs.run
            self._prepare_compact_replay(inputs, plan)
            return

        # A peer compacted its batch; only update the cross-DP token counts locally.
        # Keep rows unset to reuse attention metadata, including dummy PCP contexts
        # that need not provide token ownership indices.
        self.layers.context_factory = self.forward_context

    def _record_replay_graph(self, mode: CUDAGraphMode, bucket: int | None, *, graph_eligible: bool = True) -> None:
        """Count which replay path a prepared batch takes.

        A graph hit is a PIECEWISE break when the forward runs in a PIECEWISE
        graph, and an eager hit when it does not (a step beyond the capture
        range). `bucket is None` means no captured width held the batch, so the
        replay layers fall back to eager execution. `graph_eligible=False` marks
        steps that never attempted replay graph execution (replay graphs
        disabled or PCP replay); those are counted as `disabled`, not
        `fallback`.
        """
        if not graph_eligible:
            self.replay_stats["disabled"] += 1
        elif bucket is None:
            self.replay_stats["fallback"] += 1
        elif mode == CUDAGraphMode.PIECEWISE:
            self.replay_stats["break_hit"] += 1
        else:
            self.replay_stats["eager_hit"] += 1
        self.replay_steps += 1
        if self.replay_steps % 1000 == 0:
            logger.info("Decoder replay graph steps=%d hits=%s", self.replay_steps, self.replay_stats)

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
        tp_pad = replay_tp_pad(self.config)
        return round_up(num_tokens, tp_pad) if tp_pad > 1 else num_tokens

    def prepare_capture(self, inputs: DecoderReplayInputs, bucket: int) -> None:
        """Prepare the replay batch a capture graph is recorded for.

        `inputs` is a dummy batch of `bucket` tokens; the graph reads its inputs
        from the bucket's static buffers, so the metadata is built at that width.
        """
        self.layers.rows = None
        self.layers.skip_decoder = False
        self.layers.context_factory = None
        self.layers.num_padded_rows = None
        self.layers.run_graph = None
        self.replay_pcp_context = None
        self.dp_tokens = None
        self.metadata = {}
        self._has_floor_metadata = False
        if self.slots is None:
            self._initialize(inputs)
        plan = self._build_replay_plan(inputs)
        self.num_actual_tokens = int(plan.kept_lens.sum())
        self.num_tokens = bucket
        batch = inputs.batch
        num_reqs = batch.num_reqs
        offsets = np.zeros(num_reqs + 1, dtype=np.int32)
        np.cumsum(plan.kept_lens, out=offsets[1:])
        self.dropped_before.np[: num_reqs + 1] = batch.query_start_loc_np[: num_reqs + 1] - offsets
        self.dropped_before.copy_to_gpu(num_reqs + 1)
        self._gather(inputs)
        self.metadata = self._build_metadata(inputs, offsets)
        self.layers.rows = self.rows[: self.num_actual_tokens]
        self.layers.num_actual_rows = self.num_actual_tokens
        self.layers.num_padded_rows = bucket
        self.layers.context_factory = partial(self.forward_context, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)

    def _build_replay_plan(self, inputs: DecoderReplayInputs) -> _DecoderReplayPlan:
        batch = inputs.batch
        num_reqs = batch.num_reqs
        query_lens = np.diff(batch.query_start_loc_np[: num_reqs + 1])
        pcp_replay = self._pcp_kept_lengths(inputs)
        if pcp_replay is not None:
            kept_lens, replay_num_tokens, replay_start = pcp_replay
            # PCP retains owners of the global tail window; empty ranks still participate.
            return _DecoderReplayPlan(
                kept_lens=kept_lens,
                replay_inputs=replace(inputs, encoder_replay_start=replay_start),
                num_tokens=replay_num_tokens,
                requires_compaction=True,
                uses_pcp_replay=True,
            )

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
        if not requires_compaction:
            # Preserve collective width, including padding on empty PCP ranks,
            # idle DP replicas, and floor-only uncompacted batches.
            num_tokens = batch.num_tokens_after_padding
        else:
            num_tokens = self._pad_compact_num_tokens(int(kept_lens.sum()))

        return _DecoderReplayPlan(
            kept_lens=kept_lens,
            replay_inputs=inputs,
            num_tokens=num_tokens,
            requires_compaction=requires_compaction,
            uses_pcp_replay=False,
            skip_all_local=skip_all_local,
            decoder_replay_floor=decoder_replay_floor,
        )

    def _coordinate_replay_across_dp(self, plan: _DecoderReplayPlan) -> tuple[bool, bool]:
        dp_size = self.config.parallel_config.data_parallel_size
        if dp_size == 1:
            return plan.requires_compaction, plan.skip_all_local

        dp_group = get_dp_group()
        # Each rank writes its own column; reduction shares all replicas' values.
        # Row 0 packs bit flags (compact / skip / dummy); row 1 records padded lengths.
        flags = (
            (_DP_FLAG_COMPACT if plan.requires_compaction else 0)
            | (_DP_FLAG_SKIP if plan.skip_all_local else 0)
            | (_DP_FLAG_DUMMY if plan.replay_inputs.batch.is_dummy else 0)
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
        batch = inputs.batch
        num_reqs = batch.num_reqs
        # Convert retained lengths to query boundaries: [1, 6, 2] becomes [0, 1, 7, 9].
        offsets = np.zeros(num_reqs + 1, dtype=np.int32)
        np.cumsum(plan.kept_lens, out=offsets[1:])
        # Cumulative dropped rows at each request boundary describe the new layout to the kernel.
        dropped = batch.query_start_loc_np[: num_reqs + 1] - offsets
        self.dropped_before.np[: num_reqs + 1] = dropped
        self.dropped_before.copy_to_gpu(num_reqs + 1)

        # Prepare row indices, positions, slot mappings, and replay starts.
        # The layer adapter gathers hidden states and executes the decoder later.
        if plan.decoder_replay_floor is not None:
            self._gather(plan.replay_inputs, decoder_replay_floor=plan.decoder_replay_floor)
        else:
            self._gather(plan.replay_inputs)
        if plan.uses_pcp_replay:
            assert inputs.pcp_context is not None
            global_batch = inputs.pcp_context.global_batch
            num_global_reqs = global_batch.num_reqs
            global_lens = np.diff(global_batch.query_start_loc_np[: num_global_reqs + 1])
            global_request_indices = global_batch.idx_mapping_np[:num_global_reqs]
            global_trim = global_batch.is_prefilling_np[:num_global_reqs] & ~self.keeps_rows[global_request_indices]
            global_kept = np.where(global_trim, np.minimum(global_lens, self.layers.window), global_lens)
            # Update PCP's global batch and cross-rank restore indices to match the compact layout.
            self.replay_pcp_context = self._build_replay_pcp_context(inputs, global_kept)
            self.layers.num_padded_rows = plan.num_tokens

        producer = None if plan.uses_pcp_replay else inputs.metadata_producer_stream
        if producer is None:
            self.metadata = self._build_metadata(plan.replay_inputs, offsets)
        else:
            self._submit_compact_metadata(plan.replay_inputs, offsets, producer)
        # PCP selects valid rows and pads downstream; other paths may include padding row indices.
        if plan.uses_pcp_replay or self.layers.run_graph is not None:
            num_selected_rows = self.num_actual_tokens
        else:
            num_selected_rows = plan.num_tokens
        self.layers.rows = self.rows[:num_selected_rows]
        self.layers.num_actual_rows = self.num_actual_tokens
        if self.layers.run_graph is not None:
            # The graph replay is dispatched by its batch descriptor's token
            # count, so the replay context carries the bucket width and mode.
            self.layers.context_factory = partial(self.forward_context, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)
        else:
            self.layers.context_factory = self.forward_context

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
        producer = inputs.metadata_producer_stream
        if producer is None:
            self.metadata = self._build_metadata(plan.replay_inputs, offsets, compact=False)
        else:
            self._submit_compact_metadata(plan.replay_inputs, offsets, producer, compact=False)
        self._has_floor_metadata = True
        self.layers.context_factory = self.forward_context

    def _submit_compact_metadata(
        self,
        inputs: DecoderReplayInputs,
        offsets: np.ndarray,
        producer: torch.npu.Stream,
        *,
        compact: bool = True,
    ) -> None:
        tasks: list[DeviceMetadataTask] = []
        builders = [builder for _, _, builder in self.builders]
        if self.first_swa_builder is not None:
            builders.append(self.first_swa_builder[2])
        with ExitStack() as stack:
            for builder in builders:
                stack.enter_context(builder.defer_device_metadata())
            try:
                if compact:
                    self.metadata = self._build_metadata(inputs, offsets, tasks=tasks)
                else:
                    self.metadata = self._build_metadata(inputs, offsets, compact=False, tasks=tasks)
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
        compact: bool = True,
        tasks: list[DeviceMetadataTask] | None = None,
    ) -> dict[str, AscendDSAV41Metadata]:
        batch = inputs.batch
        num_reqs = batch.num_reqs
        if compact:
            assert self.slots is not None
            positions = self.positions[: self.num_tokens]
            slot_mappings = self.slots[:, : self.num_tokens]
            if self.replay_pcp_context is not None:
                slot_mappings = get_pcp_group().all_gather(self.slots[:, : self.num_tokens].contiguous(), dim=1)
            query_start_loc = self.offsets[: num_reqs + 1]
        else:
            positions = batch.positions[: self.num_tokens]
            slot_mappings = inputs.slot_mappings[:, : self.num_tokens]
            query_start_loc = batch.query_start_loc[: num_reqs + 1]
        rope = get_cos_and_sin_dsa(positions, use_cache=False)
        batch_shared: dict[str, Any] = {}
        group_shared: dict[int, dict[str, Any]] = {}
        metadata: dict[str, AscendDSAV41Metadata] = {}
        query_start_loc_cpu = torch.from_numpy(offsets)
        seq_lens_cpu = torch.from_numpy(batch.seq_lens_np[:num_reqs])
        prefill_runs_as_decode = getattr(batch, "prefill_runs_as_decode_np", None)
        is_prefilling = torch.from_numpy(
            apply_prefill_as_decode_mask(
                batch.is_prefilling_np[:num_reqs],
                prefill_runs_as_decode[:num_reqs] if prefill_runs_as_decode is not None else None,
            )
        )
        max_query_len = max(int(np.diff(offsets).max(initial=0)), batch.max_query_len or 0)
        for group_id, layer_names, builder in self.builders:
            common = AscendCommonAttentionMetadata(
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
            value = builder.build(
                0,
                common,
                num_actual_reqs=num_reqs,
                common_v41_batch_metadata=batch_shared,
                common_v41_metadata=group_shared.setdefault(group_id, {}),
                rope_views=rope,
                # PCP replay starts after the last KV source layer.
                build_compressor_metadata=self.replay_pcp_context is None,
                smla_plan_ratios=self.layers.smla_plan_ratios,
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

    @contextmanager
    def forward_context(self, cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE) -> Iterator[None]:
        self.wait_for_metadata()
        # Capture of the replay graph runs outside a model forward, so no outer
        # forward context needs to exist there.
        outer = get_forward_context() if is_forward_context_available() else None
        compact = self.layers.rows is not None
        padding = None if outer is None else outer.is_padding
        full_padding = padding
        if compact or padding is None:
            if padding is not None and self.layers.sequence_parallel:
                padding = tensor_model_parallel_all_gather(padding, dim=0)
            replay_padding = self.padding[: self.num_tokens]
            replay_padding.fill_(True)
            if padding is None:
                replay_padding[: self.num_actual_tokens].fill_(False)
            else:
                replay_padding[: self.num_actual_tokens].copy_(
                    padding.index_select(0, self.rows[: self.num_actual_tokens])
                )
            padding = replay_padding
            full_padding = replay_padding
            if self.layers.sequence_parallel:
                tp = get_tp_group()
                padding = padding.chunk(tp.world_size)[tp.rank_in_group]
        mask = get_mc2_mask()
        saved_mask = mask.clone() if mask is not None else None
        attn_metadata: Any
        if compact or outer is None:
            attn_metadata = self.metadata
        elif self._has_floor_metadata:
            outer_metadata = outer.attn_metadata if isinstance(outer.attn_metadata, dict) else {}
            attn_metadata = {**outer_metadata, **self.metadata}
        else:
            attn_metadata = outer.attn_metadata
        try:
            with set_forward_context(
                attn_metadata,
                self.config,
                num_tokens=self.num_tokens,
                num_tokens_across_dp=self.dp_tokens,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                slot_mapping=None if compact or outer is None else outer.slot_mapping,
                is_padding=padding,
            ):
                context = get_forward_context()
                # The replay tail continues the outer forward's MoE dispatch order.
                context.moe_layer_index = 0 if outer is None else outer.moe_layer_index
                replay_mask = context.additional_kwargs.get("mc2_mask")
                if replay_mask is not None:
                    replay_mask[self.num_actual_tokens :].fill_(False)
                    # Preserve masked rows in untrimmed batches as well as the
                    # new suffix padding. MC2 masks use the pre-SP layout.
                    if (
                        self.layers.sequence_parallel
                        and not compact
                        and outer is not None
                        and outer.is_padding is not None
                    ):
                        full_padding = tensor_model_parallel_all_gather(padding, dim=0)
                    assert full_padding is not None
                    replay_mask[: self.num_tokens].logical_and_(~full_padding)
                yield
        finally:
            if saved_mask is not None:
                mask.copy_(saved_mask)
