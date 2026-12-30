# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Schedule on-demand DCP prefill gathers for a replicated IndexCache.

All ranks have the same request order, published TopK and compact dictionary,
so each computes the same hit union and owner counts locally. A page needed by
any Full request travels once, before the Selected rows. Neither transfer
changes the compact table or the indices consumed by SFA.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_dcp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel import sfa_dcp_transfer as transfer
from vllm_ascend.attention.context_parallel.sfa_cp import (
    AscendSFADCPImpl,
    AscendSFADCPMetadata,
    AscendSFADCPMetadataBuilder,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata, is_replicated_draft_model_tag
from vllm_ascend.utils import (
    enable_sfa_dcp_replicated_indexer,
    enable_sfa_dcp_sharded_indexer,
    is_internal_npu_format,
    parse_layer_idx,
)

_SUPPORTED_DCP_SIZES = (2, 4, 8)
_MAX_TOPK = 4096
_MAX_FIELD_WIDTH = 1024
_INT32_MAX = torch.iinfo(torch.int32).max


def is_on_demand_config(config: VllmConfig) -> bool:
    """Check the model and parallel layout without probing a worker device."""
    parallel = config.parallel_config
    return (
        # All ranks must skip binding and voting together. Only the main KV
        # cache needs split floating-point planes, regardless of indexer dtype.
        config.cache_config.cache_dtype in ("auto", "float16", "bfloat16")
        and parallel.decode_context_parallel_size == parallel.tensor_parallel_size
        and parallel.decode_context_parallel_size in _SUPPORTED_DCP_SIZES
        and parallel.prefill_context_parallel_size == 1
        and enable_sfa_dcp_replicated_indexer(config)
        and not enable_sfa_dcp_sharded_indexer(config)
        and not any(
            str(getattr(hf, "model_type", "")).startswith("kimi")
            for hf in (config.model_config.hf_text_config, getattr(config.model_config, "hf_config", None))
        )
        and not is_replicated_draft_model_tag()
    )


def can_use_on_demand(builder: AscendSFADCPMetadataBuilder) -> bool:
    """Resolve the Triton protocol only after worker device selection."""
    device = builder.device
    if (
        device.type != "npu"
        or builder.dcp_size not in _SUPPORTED_DCP_SIZES
        or builder.dcp_size != builder.vllm_config.parallel_config.decode_context_parallel_size
        or builder.kernel_block_size != transfer.BLOCK_SIZE
        or builder.nope
        or not HAS_TRITON
    ):
        return False
    try:
        return torch.npu.get_device_name(device) in ("Ascend910_9382", "Ascend910_9391")
    except (AttributeError, RuntimeError, TypeError, ValueError):
        # A failed device query must still participate in the group vote.
        return False


def _current_stream(device: torch.device):
    return torch.npu.current_stream(device) if device.type == "npu" else None


def _in_graph() -> bool:
    return (
        is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    ) or torch.npu.is_current_stream_capturing()


@dataclass(slots=True)
class _IndexSource:
    """All producers overwriting the same model buffer share one generation."""

    buffer: torch.Tensor
    current: _Publication | None = None
    stream: Any = None
    supported_layout: bool = field(init=False)

    def __post_init__(self) -> None:
        # Logical ND and NCHW views both expose linear TopK rows to Triton.
        try:
            self.supported_layout = not is_internal_npu_format(self.buffer)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            self.supported_layout = False

    def publish(self, group: _IndexGroup, step: object, rows: int) -> _Publication:
        self.current = _Publication(group, step, rows)
        return self.current

    def use_on(self, stream, *, already_waiting_for=None) -> None:
        # Keep the last access across invalidation as an overwrite dependency.
        # Each stream transition orders the whole chain of preceding readers.
        if self.stream is not None and self.stream != stream and self.stream != already_waiting_for:
            stream.wait_stream(self.stream)
        self.stream = stream

    def invalidate(self) -> None:
        old, self.current = self.current, None
        if old is not None and old.prefetch is not None:
            target = old.prefetch()
            if target is not None and target.publication is old:
                target.invalidate()


@dataclass(slots=True)
class _IndexGroup:
    source: _IndexSource
    leader: AscendSFADCPImpl | None  # None only for a stage receiving PP TopK.
    builder: Any
    followers: list[AscendSFADCPImpl] = field(default_factory=list)

    def before_write(self) -> bool:
        """Order every overwrite after the previous readers, including Full."""
        capturing = _in_graph()
        if capturing:
            self.source.stream = None
        else:
            self.source.use_on(_current_stream(self.source.buffer.device))
        # Also retire stale addresses if the buffer was detached or rebound,
        # or if the subsequent copy fails.
        self.source.invalidate()
        return not capturing

    def publish(self, impl: AscendSFADCPImpl, topk_indices: torch.Tensor, metadata: AscendSFAMetadata | None) -> None:
        if (
            self.leader is not impl
            or not self.followers
            or not impl.runtime_has_indexer
            or impl.skip_topk
            or not impl.use_index_cache
            or not isinstance(metadata, AscendSFADCPMetadata)
            or metadata.on_demand is None
            or impl.topk_indices_buffer is not self.source.buffer
            or topk_indices.shape[0] < metadata.num_actual_tokens
            or topk_indices.shape[-1] != self.source.buffer.shape[-1]
        ):
            return
        step, layers = _step_for(impl, metadata)
        if step is None:
            return
        publication = self.source.publish(self, step, metadata.num_actual_tokens)
        follower = self.followers[0]
        target = layers.get(follower.layer_name) if layers is not None else None
        if not isinstance(target, AscendSFADCPMetadata) or target.on_demand is None:
            return
        if self.current_publication(follower, target) is None:
            return
        # The follower's layout identifies Full pages to exclude from the
        # union. Both KV transfers still wait for the follower's cache write.
        selection = target.on_demand
        selection.invalidate()
        stream = self.source.stream
        selection._use_layout(stream)
        publication.prefetch = weakref.ref(selection)
        selection._stage(publication, target, stream)

    def current_publication(self, impl: AscendSFADCPImpl, metadata: AscendSFADCPMetadata) -> _Publication | None:
        if (
            self.leader is impl
            or not impl.skip_topk
            or impl.runtime_has_indexer
            or impl._is_mtp_layer
            or impl.uses_packed_sfa_main_cache
            or impl.topk_indices_buffer is not self.source.buffer
            or not _valid_topk(self.source.buffer, metadata)
            or _in_graph()
        ):
            return None
        step, layers = _step_for(impl, metadata)
        if step is None:
            return None
        current = self.source.current
        if (
            self.leader is None
            and self.followers[0] is impl
            and layers is not None
            and layers.get(impl.layer_name) is metadata
            and (current is None or current.step is not step)
        ):
            # PP imports directly into this stage's IndexCache before the first
            # local layer executes. Only that layer can expose the new input.
            self.source.invalidate()
            current = self.source.publish(self, step, metadata.num_actual_tokens)
        if current is None or current.group is not self or current.step is not step:
            return None
        return current if current.rows == metadata.num_actual_tokens else None

    def use_for_full(self) -> None:
        if not _in_graph():
            self.source.use_on(_current_stream(self.source.buffer.device))


@dataclass(slots=True)
class _Publication:
    group: _IndexGroup
    step: object
    rows: int
    prefetch: weakref.ReferenceType[AscendSFADCPSelectedContext] | None = None


def _step_for(impl: AscendSFADCPImpl, metadata: AscendSFADCPMetadata) -> tuple[object | None, dict | None]:
    """Identify a single forward and microbatch without retaining its tensors on the model."""
    if metadata.on_demand is None:
        return None, None
    if not is_forward_context_available():
        return metadata.on_demand.step, None
    forward = get_forward_context()
    layers = forward.attn_metadata
    if isinstance(layers, list):
        matches = [batch for batch in layers if batch.get(impl.layer_name) is metadata]
        if len(matches) != 1:
            return None, None
        layers = matches[0]
    if not isinstance(layers, dict):
        return metadata.on_demand.step, None
    if impl.layer_name in layers and layers[impl.layer_name] is not metadata:
        return None, None
    steps = forward.additional_kwargs.setdefault("sfa_dcp_on_demand_steps", {})
    return steps.setdefault(id(layers), object()), layers


def _receives_pp_topk(config: VllmConfig, impl: AscendSFADCPImpl) -> bool:
    parallel = config.parallel_config
    if parallel.pipeline_parallel_size <= 1:
        return False
    # The model's PP transport installs the first layer's IndexCache as its
    # receive buffer before entering the forward. No other layer is a receiver.
    from vllm_ascend.distributed.pp_transport.pp_util import pp_stage_requires_topk_indices

    layer_name = impl.layer_name
    if not isinstance(layer_name, str) or not layer_name:
        return False
    start, _ = config.model_config.get_layers_start_end_indices(parallel)
    return parse_layer_idx(layer_name) == start and pp_stage_requires_topk_indices(config.model_config.hf_config, start)


def _bind_index_groups(config: VllmConfig) -> None:
    """Walk the local stage in model registration order, after all layers exist."""
    active: dict[int, _IndexGroup] = {}
    storage_owners: dict[tuple[torch.device, int], torch.Tensor] = {}
    for layer in config.compilation_config.static_forward_context.values():
        impl = getattr(layer, "impl", None)
        if not isinstance(impl, AscendSFADCPImpl) or impl._on_demand_candidate is not True or impl._is_mtp_layer:
            continue
        buffer = impl.topk_indices_buffer
        if buffer is None:
            if impl.skip_topk:
                raise ValueError(f"{impl.layer_name} requires a shared TopK buffer")
            continue
        # A view with a different offset can still overwrite another group's
        # published rows. Require a single Tensor identity per backing storage.
        storage = buffer.untyped_storage().data_ptr()
        if storage and storage_owners.setdefault((buffer.device, storage), buffer) is not buffer:
            raise ValueError(f"{impl.layer_name} uses a different TopK tensor sharing the same storage")
        # A worker can construct separate builders per cache group or microbatch.
        if impl._index_group is not None:
            active[id(buffer)] = impl._index_group
            continue
        # The upstream builder identifies the logical index source. Calling
        # register_layer would also allocate unused physical remapping buffers.
        builder = impl._index_group_builder
        if builder is not None and builder.logical_topk_indices is not buffer:
            raise ValueError(f"{impl.layer_name} does not use its index group's logical TopK buffer")
        group = active.get(id(buffer))
        if not impl.skip_topk:
            source = group.source if group is not None else _IndexSource(buffer)
            group = _IndexGroup(source, impl, builder)
        else:
            if group is None and _receives_pp_topk(config, impl):
                group = _IndexGroup(_IndexSource(buffer), None, builder)
            if group is None or group.builder is not builder:
                raise ValueError(f"{impl.layer_name} reuses TopK without an IndexCache publisher or PP input")
            if group.leader is not None and not (group.leader.runtime_has_indexer and group.leader.use_index_cache):
                raise ValueError(f"{impl.layer_name} reuses TopK but {group.leader.layer_name} does not publish it")
            group.followers.append(impl)
        active[id(buffer)] = group
        impl._index_group = group


def prepare_on_demand(builder: AscendSFADCPMetadataBuilder, layer_names: list[str]) -> bool:
    """Bind all model layers in order, then vote once for this cache group."""
    config = builder.vllm_config
    if not is_on_demand_config(config):
        return False
    _bind_index_groups(config)
    layers = config.compilation_config.static_forward_context
    groups = [
        group
        for name in layer_names
        if isinstance(impl := getattr(layers[name], "impl", None), AscendSFADCPImpl)
        and (group := impl._index_group) is not None
        and any(not follower.uses_packed_sfa_main_cache for follower in group.followers)
    ]
    # Even unsupported ranks must participate in the protocol vote.
    eligible = bool(groups) and all(group.source.supported_layout for group in groups)
    supported = eligible and can_use_on_demand(builder)
    enabled = torch.tensor([int(supported)], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(enabled, op=torch.distributed.ReduceOp.MIN, group=get_dcp_group().cpu_group)
    return bool(enabled[0])


def finalize_on_demand(
    builder: AscendSFADCPMetadataBuilder, metadata: AscendSFAMetadata, common: AscendCommonAttentionMetadata
) -> None:
    """Attach the protocol only to a completed ordinary DCP prefill build."""
    if isinstance(metadata, AscendSFADCPMetadata) and not _in_graph():
        assert builder._on_demand_config is not None
        metadata.on_demand = AscendSFADCPSelectedContext.create(
            metadata,
            common.query_start_loc_cpu,
            builder._on_demand_config,
            builder.cp_kv_cache_interleave_size,
            builder.dcp_size,
        )


def _query_bounds(
    cum_query_lens: torch.Tensor, seq_lens: torch.Tensor, num_actual_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map original TopK rows to requests and right-down causal lengths."""
    rows = torch.arange(num_actual_tokens, device=seq_lens.device, dtype=torch.int32)
    history = seq_lens - cum_query_lens
    if seq_lens.numel() == 1:
        requests = torch.zeros_like(rows)
        visible = (history + rows + 1).masked_fill_(rows >= cum_query_lens, 0)
    else:
        requests = torch.searchsorted(cum_query_lens.contiguous(), rows, right=True, out_int32=True)
        padding = requests >= seq_lens.numel()
        requests.clamp_(max=seq_lens.numel() - 1)
        visible = (history.index_select(0, requests) + rows + 1).masked_fill_(padding, 0)
    return requests, visible.int()


def _classify(
    starts: list[int], lengths: list[int], actual: int, config: AscendConfig
) -> tuple[tuple[tuple[int, int], ...], list[int]]:
    """Coalesce adjacent Selected intervals without changing their TopK coordinates."""
    selected: list[tuple[int, int]] = []
    full = []
    for request, length in enumerate(lengths):
        start, end = starts[request : request + 2]
        query = end - start
        if length <= 0 or (query > 0 and start >= actual):
            continue
        # The computed prefix includes earlier prefill chunks of this request.
        if (
            query > 0
            and length >= config.sfa_dcp_on_demand_min_seq_len
            and (length - query) / length >= config.sfa_dcp_on_demand_min_prefix_hit_rate
        ):
            if selected and selected[-1][1] == start:
                start, _ = selected.pop()
            selected.append((start, min(end, actual)))
        else:
            full.append(request)
    return tuple(selected), full


def _full_pages(
    table: torch.Tensor, lengths: torch.Tensor, requests: list[int], interleave: int, dcp_size: int
) -> torch.Tensor:
    # Use the same longest-owner rule and device lengths as the native
    # dictionary. Stale tail columns can contain live Selected page IDs.
    local = get_dcp_local_seq_lens(lengths, dcp_size, dcp_rank=0, cp_kv_cache_interleave_size=interleave)
    columns = torch.arange(table.shape[1], dtype=torch.int32, device=table.device)
    valid = columns < ((local + transfer.BLOCK_SIZE - 1) // transfer.BLOCK_SIZE)[:, None]
    ids = torch.cat([table[i] for i in requests])
    return ids[torch.cat([valid[i] for i in requests])].unique()


def _valid_topk(buffer: torch.Tensor, metadata: AscendSFADCPMetadata) -> bool:
    return (
        buffer.device == metadata.seq_lens.device
        and buffer.dtype == torch.int32
        and (buffer.ndim == 2 or (buffer.ndim == 3 and buffer.shape[1] == 1))
        and buffer.shape[0] >= metadata.num_input_tokens
        and 0 < buffer.shape[-1] <= _MAX_TOPK
    )


def _cache_fields(cache: tuple[torch.Tensor, ...], device: torch.device) -> tuple[torch.Tensor, ...] | None:
    # Only group-wide model and cache allocator contracts may affect the wire layout.
    fields = cache[:2]
    if len(fields) != 2 or fields[0].dtype not in (torch.bfloat16, torch.float16):
        return None
    if any(
        x.ndim != 4
        or not x.shape[0]
        or x.shape[:3] != (fields[0].shape[0], transfer.BLOCK_SIZE, 1)
        or not 0 < x.shape[-1] <= _MAX_FIELD_WIDTH
        or x.dtype != fields[0].dtype
        or x.device != device
        or x.stride(-1) != 1
        or is_internal_npu_format(x)
        for x in fields
    ):
        return None
    return fields


class AscendSFADCPSelectedContext:
    """One batch's route, one pending or ready address plan and at most one live transfer."""

    def __init__(
        self,
        ranges: tuple[tuple[int, int], ...],
        ids: torch.Tensor,
        table: torch.Tensor,
        full_plan: transfer.FullPlan | None,
        dcp_size: int,
    ) -> None:
        self.step = object()
        self.dcp_size = dcp_size
        self.ranges = ranges
        self.ids = ids
        self.table = table
        self.full_plan = full_plan
        self.stream = _current_stream(ids.device)
        self.bounds: tuple[torch.Tensor, torch.Tensor] | None = None
        self.plan: transfer.PendingPlan | transfer.KVPlan | None = None
        self.transfer: transfer.KVTransfer | None = None
        self.pool = transfer.WireBufferPool(dcp_size)
        self._host_counts: torch.Tensor | None = None
        self._event: Any = None
        self.publication: _Publication | None = None

    @classmethod
    def create(
        cls,
        metadata: AscendSFADCPMetadata,
        query_start_loc_cpu: torch.Tensor,
        config: AscendConfig,
        interleave: int,
        dcp_size: int,
    ) -> AscendSFADCPSelectedContext | None:
        """Return None for native Full, including batches with no private Selected pages."""
        context = metadata.dcp_context
        if (
            context is None
            or dcp_size not in _SUPPORTED_DCP_SIZES
            or metadata.block_size != transfer.BLOCK_SIZE
            or metadata.num_prefills == 0
            or metadata.num_decodes
            or metadata.num_decode_tokens
            or metadata.pcp_partitioned
            or metadata.pcp_has_global_prefill
            or metadata.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
            or not 0 < metadata.num_actual_tokens <= metadata.num_input_tokens
            or metadata.seq_lens_cpu is None
            or metadata.seq_lens_cpu.device.type != "cpu"
            or query_start_loc_cpu.device.type != "cpu"
        ):
            return None
        ids, table = context.kv_gather_block_ids, context.kv_gather_block_table
        n = context.block_table.shape[0]
        if (
            ids is None
            or table is None
            or not 0 < ids.numel() * dcp_size * transfer.BLOCK_SIZE <= _INT32_MAX
            or ids.dtype not in (torch.int32, torch.int64)
            or table.dtype != torch.int32
            or not table.shape[1]
            or table.shape[1] != context.block_table.shape[1] * dcp_size
            or table.shape[0] != n
            or query_start_loc_cpu.numel() < n + 1
            or metadata.seq_lens_cpu.numel() < n
            or metadata.cum_query_lens.numel() != n
            or metadata.seq_lens.numel() != n
        ):
            return None
        ranges, full = _classify(
            query_start_loc_cpu[: n + 1].tolist(),
            metadata.seq_lens_cpu[:n].tolist(),
            metadata.num_actual_tokens,
            config,
        )
        if not ranges:
            return None
        full_plan = None
        if full:
            full_ids = _full_pages(context.block_table, metadata.seq_lens, full, interleave, dcp_size)
            if full_ids.numel() == ids.numel():
                return None
            if full_ids.numel():
                full_plan = transfer.FullPlan(full_ids, torch.searchsorted(ids, full_ids))
        return cls(ranges, ids, table, full_plan, dcp_size)

    def _use_layout(self, stream) -> None:
        if stream != self.stream:
            stream.wait_stream(self.stream)
            for tensor in (self.ids, self.table, *(self.bounds or ())):
                tensor.record_stream(stream)
            full = self.full_plan
            if full is not None:
                for x in (full.ids, full.indices, full.slots, *(full.grouped or ())):
                    if x is not None:
                        x.record_stream(stream)
            # Slots are built and consumed on the layout stream.
            if isinstance(self.plan, transfer.KVPlan):
                self.plan.local.record_stream(stream)
                self.plan.dest.record_stream(stream)
                if self.plan.main_dest is not None:
                    self.plan.main_dest.record_stream(stream)
            self.stream = stream

    def _stage(self, publication: _Publication, metadata: AscendSFADCPMetadata, stream) -> None:
        """Mark the Selected union and enqueue one INT32 count per owner without reading KV."""
        from vllm_ascend.ops.triton.dcp.sfa_on_demand import mark_hits_into_scratch

        assert self.plan is None
        source = publication.group.source
        if self.bounds is None:
            self.bounds = _query_bounds(metadata.cum_query_lens, metadata.seq_lens, metadata.num_actual_tokens)
        requests, visible = self.bounds
        rows = self.ids.numel() * transfer.BLOCK_SIZE
        scratch = self.table.new_zeros((self.dcp_size * rows + 1,))
        mask = scratch[:-1].view(self.dcp_size, rows)
        for start, stop in self.ranges:
            # Keep all columns of every live row. In particular SFA may read
            # the paired lane of an odd causal prefix.
            topk = source.buffer[start:stop]
            if topk.stride(-1) != 1 or not topk.shape[-1] <= topk.stride(0) <= _INT32_MAX // 2:
                # contiguous() may preserve arbitrary strides on singleton dimensions.
                topk = topk.new_empty(topk.shape).copy_(topk)
            mark_hits_into_scratch(
                topk, requests[start:stop], visible[start:stop], self.table, transfer.BLOCK_SIZE, scratch
            )
        if self.full_plan is not None:
            # Exclude every Full page on all owners, including shared prefixes.
            mask.view(self.dcp_size, -1, transfer.BLOCK_SIZE).index_fill_(1, self.full_plan.indices, 0)
        self.publication = publication
        # Both markers preserve binary membership and Full exclusion only clears hits.
        self.plan = transfer.PendingPlan.start(mask, self._host_counts, self._event, stream)
        # Reuse the pinned buffer and event once this publication has been consumed or invalidated.
        self._host_counts = self.plan.host_counts
        self._event = self.plan.event

    def invalidate(self) -> None:
        """A new publication invalidates addresses even for an in-place update."""
        plan, self.plan = self.plan, None
        self.publication = None
        if isinstance(plan, transfer.PendingPlan):
            plan.wait()

    def abort(self) -> None:
        """Drain in-flight operations without returning borrowed storage."""
        active, self.transfer = self.transfer, None
        try:
            if active is not None:
                active.finish(_current_stream(active.device), restore=False)
        finally:
            self.pool.idle = None
            self._host_counts = self._event = None
            if self.publication is not None and self.publication.group.source.current is self.publication:
                self.publication.group.source.invalidate()
            self.invalidate()

    def on_cache_written(
        self,
        impl: AscendSFADCPImpl,
        kv_cache: tuple[torch.Tensor, ...],
        metadata: AscendSFADCPMetadata,
        *,
        before_query: bool = False,
    ) -> bool:
        """Return True when this follower handles its KV, otherwise use native Full."""
        if self.transfer is not None:
            # Pure Selected has already launched at the end of exec_kv.
            return True
        group = impl._index_group
        publication = group.current_publication(impl, metadata) if group is not None else None
        if publication is None or (fields := _cache_fields(kv_cache, publication.group.source.buffer.device)) is None:
            self.invalidate()
            return False
        if self.publication is not publication:
            self.invalidate()
        source = publication.group.source
        stream = _current_stream(source.buffer.device)
        source.use_on(stream, already_waiting_for=self.stream)
        self._use_layout(stream)
        stage_only = before_query and self.full_plan is not None
        try:
            if not stage_only:
                self.transfer = transfer.KVTransfer(fields, self.ids.numel(), self.pool, stream)
                if self.full_plan is not None:
                    # Launch before waiting for counts, even when the plan must
                    # be constructed here (e.g. a fused or shared KV write).
                    self.transfer.start_full(fields, self.full_plan, impl.dcp_group)
            if self.plan is None:
                self._stage(publication, metadata, stream)
            if stage_only:
                return True
            if isinstance(self.plan, transfer.PendingPlan):
                # Drop the mask and scan buffers before borrowing the Selected wire.
                self.plan = self.plan.finish(self.ids, impl.dcp_rank, stream)
            assert self.transfer is not None and self.plan is not None
            self.transfer.start_selected(fields, self.plan, impl.dcp_group)
            return True
        except BaseException:
            self.abort()
            raise

    def finish(self) -> tuple[torch.Tensor, ...]:
        active, self.transfer = self.transfer, None
        if active is None:
            raise RuntimeError("No outstanding on-demand SFA KV transfer")
        try:
            consumer = _current_stream(active.device)
            fields = active.finish(consumer)
            if consumer == active.stream:
                self.pool.release(active.send, active.recv, active.stream)
            else:
                # SFA also reads the compact table and TopK on the consumer stream.
                for x in (*fields, self.table):
                    x.record_stream(consumer)
                if self.publication is not None:
                    self.publication.group.source.use_on(consumer, already_waiting_for=active.stream)
            return fields
        except BaseException:
            self.abort()
            raise
