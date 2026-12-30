# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Gather the replicated IndexCache union into the ordinary DCP prefill layout.

All ranks have the same request order, published TopK and compact dictionary,
so each computes the same hit union and owner counts locally. A page needed by
any Full request travels once, before the Selected rows. Neither transfer
changes the compact table or the indices consumed by SFA.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_dcp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.sfa_cp import (
    AscendSFADCPImpl,
    AscendSFADCPMetadata,
    AscendSFADCPMetadataBuilder,
)
from vllm_ascend.attention.context_parallel.sfa_dcp_utils import as_byte_view
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata, is_replicated_draft_model_tag
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.utils import (
    enable_sfa_dcp_replicated_indexer,
    enable_sfa_dcp_sharded_indexer,
    is_internal_npu_format,
    parse_layer_idx,
)

_SUPPORTED_DCP_SIZES = (2, 4, 8)
_BLOCK = 128
_MAX_TOPK = 4096
_SCAN_TILE = 2048
_MAX_FIELD_WIDTH = 1024
_SPLIT_WIDTHS = (512, 64)
_MAIN_ROPE_RATIO = _SPLIT_WIDTHS[0] // _SPLIT_WIDTHS[1]
# Keep small Selected transfers on Triton and cap their BF16 RoPE copy at 64 MiB.
_MIN_SK_ROWS = 14 * 1024
_MAX_SK_ROWS = 64 * 1024
# A Full page has eight groups of 16 rows. Limit the DCP8 RoPE copy to 10 MiB.
_FULL_SK_GROUP = 16
_MAX_FULL_SK_PAGES = 80
_MIN_ALIGNED_ROWS = 16384
_MAX_POOL_BYTES = 1 << 30
_INT32_MAX = torch.iinfo(torch.int32).max


def is_on_demand_config(config: VllmConfig) -> bool:
    """Check the model and parallel layout without probing a worker device."""
    parallel = config.parallel_config
    return (
        parallel.decode_context_parallel_size == parallel.tensor_parallel_size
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
        or builder.kernel_block_size != _BLOCK
        or builder.nope
        or not HAS_TRITON
    ):
        return False
    try:
        return torch.npu.get_device_name(device) in ("Ascend910_9382", "Ascend910_9391")
    except (AttributeError, RuntimeError, TypeError, ValueError):
        # A failed device query must still participate in the group vote.
        return False


def _group_can_use_on_demand(builder: AscendSFADCPMetadataBuilder, has_followers: bool) -> bool:
    """Agree on the wire protocol once per builder, including unsupported ranks."""
    try:
        supported = has_followers and can_use_on_demand(builder)
    except RuntimeError:
        supported = False
    enabled = torch.tensor([int(supported)], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(enabled, op=torch.distributed.ReduceOp.MIN, group=get_dcp_group().cpu_group)
    return bool(enabled[0])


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
            or impl.enable_sparse_sfa_turboquant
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
        and any(not follower.enable_sparse_sfa_turboquant for follower in group.followers)
    ]
    eligible = bool(groups) and all(group.source.supported_layout for group in groups)
    return _group_can_use_on_demand(builder, eligible)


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
    valid = columns < ((local + _BLOCK - 1) // _BLOCK)[:, None]
    ids = torch.cat([table[i] for i in requests])
    return ids[torch.cat([valid[i] for i in requests])].unique()


def _full_slots(indices: torch.Tensor, pages: int, owners: int, group: int) -> torch.Tensor:
    # Each sender packs a subset, but the output retains the original owner pitch.
    ranks = torch.arange(owners, dtype=torch.int32, device=indices.device)
    addresses = ranks[:, None] * pages + indices.int()
    offsets = torch.arange(_BLOCK // group, dtype=torch.int32, device=indices.device)
    return (addresses.reshape(-1, 1) * (_BLOCK // group) + offsets).flatten()


def _pad_main(dest: torch.Tensor, owners: int) -> torch.Tensor:
    # Each owner's RoPE plane occupies R/8 Main rows (or row groups).
    # Skip those addresses so SK can consume the wire without repacking Main.
    rows = dest.numel() // owners
    padded = dest.new_full((owners, rows + rows // _MAIN_ROPE_RATIO), -1)
    padded[:, :rows].copy_(dest.view(owners, rows))
    return padded


@dataclass(slots=True)
class FullPlan:
    """Cache only the Full layouts used by this batch, independently of TopK publications."""

    indices: torch.Tensor
    slots: torch.Tensor | None = None
    grouped: tuple[torch.Tensor, torch.Tensor] | None = None


def _gather_rows(max_hits: int) -> int:
    if max_hits >= _MIN_ALIGNED_ROWS:
        # CountAndScan counts each row at most once. Rounding up cannot exceed
        # the owner's whole pages and adds at most 127 rows per sender.
        return cdiv(max_hits, _BLOCK) * _BLOCK
    # Even an empty union participates in the collective with -1 slots.
    return max(1, max_hits)


@dataclass(slots=True)
class KVPlan:
    """Only addresses survive across consecutive followers of one IndexCache."""

    local: torch.Tensor
    dest: torch.Tensor
    live: int
    main_dest: torch.Tensor | None = None


@dataclass(slots=True)
class PendingPlan:
    """Device work and the pinned count copy for one TopK generation."""

    mask: torch.Tensor
    tile_ends: torch.Tensor
    owner_totals: torch.Tensor
    host_counts: torch.Tensor
    event: Any
    stream: Any

    def wait(self) -> None:
        if self.event is not None:
            event, self.event = self.event, None
            event.synchronize()

    def finish(self, ids: torch.Tensor, rank: int, stream) -> KVPlan:
        from vllm_ascend.ops.triton.dcp.sfa_on_demand import build_slots

        self.wait()
        if stream != self.stream:
            # The count event covers the mask and tile ends. Retain their
            # storage until the consuming stream has finished building slots.
            self.mask.record_stream(stream)
            self.tile_ends.record_stream(stream)
        counts = self.host_counts.tolist()
        rows = _gather_rows(max(counts))
        local = self.mask.new_empty((rows,), dtype=torch.int64)
        dest = self.mask.new_empty((self.mask.shape[0] * rows,))
        build_slots(self.mask, self.tile_ends, ids, rank, local, dest)
        return KVPlan(local, dest, counts[rank])


class WireBufferPool:
    """One same-stream send/receive pair, owned by a single metadata step."""

    def __init__(self, dcp_size: int, max_bytes: int = _MAX_POOL_BYTES) -> None:
        self.dcp_size = dcp_size
        self.max_bytes = max_bytes
        self.idle: tuple[torch.Tensor, torch.Tensor, Any] | None = None

    def borrow(
        self, rows: int, width: int, dtype: torch.dtype, device: torch.device, stream
    ) -> tuple[torch.Tensor, torch.Tensor]:
        entry, self.idle = self.idle, None
        if entry is not None:
            send, recv, previous = entry
            if (
                previous == stream
                and send.device == device
                and send.dtype == dtype
                and send.shape[-1] == width
                and send.shape[0] >= rows
            ):
                return send, recv
            del send, recv, entry
        send = torch.empty((rows, 1, width), device=device, dtype=dtype)
        return send, send.new_empty((self.dcp_size * rows, 1, width))

    def release(self, send: torch.Tensor, recv: torch.Tensor, stream) -> None:
        # Keep the original allocations. A smaller intervening layer uses
        # prefix views only for its collective and must not shrink capacity.
        if send.nbytes + recv.nbytes <= self.max_bytes:
            self.idle = (send, recv, stream)


def _copy_rows(
    fields: tuple[torch.Tensor, ...],
    slots: torch.Tensor,
    wire: torch.Tensor,
    *,
    pack: bool,
    field_major: bool,
    owners: int,
    live: int | None = None,
) -> None:
    from vllm_ascend.ops.triton.dcp.sfa_on_demand import copy_kv

    copy_kv(fields, slots, wire, pack=pack, field_major=field_major, owners=owners, live=live)


def _get_scatter_sk(device: torch.device) -> Callable | None:
    # The builder already restricts on-demand transfers to A3. Use only a
    # registered SK kernel: generic scatter need not skip negative indices.
    if device.type != "npu" or not get_current_hardware_profile().supports(HardwareCapability.SCATTER_ND_CACHE_STORE):
        return None
    return getattr(torch.ops._C_ascend, "npu_scatter_nd_update_sk", None)


class KVTransfer:
    """A layer's HCCL buffers and handles, retained through the last consumer."""

    def __init__(self, fields: tuple[torch.Tensor, ...], local_pages: int, pool: WireBufferPool, stream) -> None:
        self.stream = stream
        self.pool = pool
        self.pages = pool.dcp_size * local_pages
        self.device = fields[0].device
        self.dtype = fields[0].dtype
        self.widths = tuple(x.shape[-1] for x in fields)
        self.field_major = self.widths == _SPLIT_WIDTHS
        self.full_send: torch.Tensor | None = None
        self.full_recv: torch.Tensor | None = None
        self.full_plan: FullPlan | None = None
        self._full_sk: Callable | None = None
        self.full_work: torch.distributed.Work | None = None
        self.work: torch.distributed.Work | None = None
        self.send: torch.Tensor
        self.recv: torch.Tensor
        self.plan: KVPlan
        self._sk: Callable | None = None

    def start_full(self, fields: tuple[torch.Tensor, ...], ids: torch.Tensor, plan: FullPlan, group) -> None:
        blocks = [as_byte_view(x).index_select(0, ids) for x in fields]
        if self.field_major:
            # Each owner sends all of its Main rows before its RoPE rows.
            # Gather in 2D so the receive buffer is ND even for NCHW caches.
            self.full_send = torch.cat([x.flatten() for x in blocks]).view(ids.numel(), -1)
        else:
            self.full_send = blocks[0].contiguous() if len(blocks) == 1 else torch.cat(blocks, dim=-1).contiguous()
        self.full_recv, self.full_work = all_gather_async(self.full_send, group)
        self._prepare_full(plan)

    def _split_sk(self) -> Callable | None:
        if self.pool.dcp_size == 8 and self.field_major and self.dtype == torch.bfloat16:
            return _get_scatter_sk(self.device)
        return None

    def _prepare_full(self, plan: FullPlan) -> None:
        self.full_plan = plan
        owners = self.pool.dcp_size
        pages = self.pages // owners
        if 0 < plan.indices.numel() <= _MAX_FULL_SK_PAGES:
            self._full_sk = self._split_sk()
        if self._full_sk is not None:
            if plan.grouped is None:
                # Whole pages always contain an integral number of Main and RoPE groups.
                dest = _full_slots(plan.indices, pages, owners, _FULL_SK_GROUP)
                plan.grouped = (dest, _pad_main(dest, owners))
        elif plan.slots is None:
            plan.slots = _full_slots(plan.indices, pages, owners, 1)

    def start_selected(self, fields: tuple[torch.Tensor, ...], plan: KVPlan, group) -> None:
        self.plan = plan
        fields = tuple(as_byte_view(x) for x in fields)
        rows = plan.local.numel()
        self.send, self.recv = self.pool.borrow(rows, sum(self.widths), fields[0].dtype, self.device, self.stream)
        wire = self.send[:rows]
        _copy_rows(fields, plan.local, wire, pack=True, field_major=self.field_major, owners=1, live=plan.live)
        _, self.work = all_gather_async(wire, group, output=self.recv[: plan.dest.numel()])
        self._prepare_sk()

    def _prepare_sk(self) -> None:
        """Pad the Selected destinations once per plan while HCCL gathers the wire."""
        rows = self.plan.local.numel()
        if not _MIN_SK_ROWS <= rows <= _MAX_SK_ROWS or rows % _MAIN_ROPE_RATIO:
            return
        self._sk = self._full_sk or self._split_sk()
        if self._sk is not None and self.plan.main_dest is None:
            self.plan.main_dest = _pad_main(self.plan.dest, self.pool.dcp_size)

    def finish(self, consumer, *, restore: bool = True) -> tuple[torch.Tensor, ...]:
        # Work.wait() orders its calling stream. Both scatters must run there
        # before the consumer reads the restored cache.
        if consumer == self.stream:
            return self._finish_on_launch_stream(restore)
        with torch.npu.stream(self.stream):
            fields = self._finish_on_launch_stream(restore)
        consumer.wait_stream(self.stream)
        return fields

    def _restore_full(self, fields: tuple[torch.Tensor, ...], plan: FullPlan, wire: torch.Tensor) -> None:
        assert self._full_sk is not None and plan.grouped is not None
        self._scatter_split(self._full_sk, fields, wire, *plan.grouped, _FULL_SK_GROUP)

    def _scatter(self, fields: tuple[torch.Tensor, ...], slots: torch.Tensor, wire: torch.Tensor) -> None:
        if self._sk is not None and slots is self.plan.dest:
            self._scatter_sk(fields, wire)
            return
        _copy_rows(fields, slots, wire, pack=False, field_major=self.field_major, owners=self.pool.dcp_size)

    def _scatter_sk(self, fields: tuple[torch.Tensor, ...], wire: torch.Tensor) -> None:
        assert self._sk is not None and self.plan.main_dest is not None
        self._scatter_split(self._sk, fields, wire, self.plan.dest, self.plan.main_dest, 1)

    def _scatter_split(
        self,
        op: Callable,
        fields: tuple[torch.Tensor, ...],
        wire: torch.Tensor,
        dest: torch.Tensor,
        main_dest: torch.Tensor,
        group: int,
    ) -> None:
        # Both plans emit unique in-range INT32 indices or -1. The arch22 HP
        # kernel skips negatives and widens each index before scaling by width.
        main, rope = self.widths[0] * group, self.widths[1] * group
        op(fields[0].view(-1, main), main_dest.view(-1, 1), wire.view(-1, main))
        split = dest.numel() // self.pool.dcp_size * main
        updates = wire.view(self.pool.dcp_size, -1)[:, split:].contiguous()
        op(fields[1].view(-1, rope), dest.view(-1, 1), updates.view(-1, rope))

    def _finish_on_launch_stream(self, restore: bool) -> tuple[torch.Tensor, ...]:
        try:
            if self.full_work is not None:
                self.full_work.wait()
            if not restore:
                return ()  # Drain on error, even if packing never started.
            # Allocate ND planes separately for the scatter. Packed
            # SFA can preprocess entire pages, including unselected rows.
            fields = tuple(
                self.recv.new_empty((self.pages * _BLOCK, width)).view(self.pages, _BLOCK, 1, width)
                for width in self.widths
            )
            if len(fields) == 1:
                fields[0].zero_()
            if self.full_recv is not None:
                assert self.full_plan is not None
                if self._full_sk is not None:
                    self._restore_full(fields, self.full_plan, self.full_recv)
                else:
                    assert self.full_plan.slots is not None
                    self._scatter(fields, self.full_plan.slots, self.full_recv.view(-1, 1, sum(self.widths)))
        finally:
            self.full_send = self.full_recv = None
            if self.work is not None:
                self.work.wait()
        self._scatter(fields, self.plan.dest, self.recv[: self.plan.dest.numel()])
        return tuple(x.view(self.dtype) for x in fields)


def _valid_topk(buffer: torch.Tensor, metadata: AscendSFADCPMetadata) -> bool:
    return (
        buffer.device == metadata.seq_lens.device
        and buffer.dtype == torch.int32
        and (buffer.ndim == 2 or (buffer.ndim == 3 and buffer.shape[1] == 1))
        and buffer.shape[0] >= metadata.num_input_tokens
        and 0 < buffer.shape[-1] <= _MAX_TOPK
    )


def _cache_fields(
    cache: tuple[torch.Tensor, ...], packed: bool, device: torch.device
) -> tuple[torch.Tensor, ...] | None:
    # Only group-wide model and cache allocator contracts may affect the wire layout.
    fields = cache[:1] if packed else cache[:2]
    if len(fields) != (1 if packed else 2):
        return None
    dtype = fields[0].dtype
    if packed:
        if dtype not in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2):
            return None
    elif dtype not in (torch.bfloat16, torch.float16):
        return None
    if any(
        x.ndim != 4
        or not x.shape[0]
        or x.shape[:3] != (fields[0].shape[0], _BLOCK, 1)
        or not 0 < x.shape[-1] <= _MAX_FIELD_WIDTH
        or x.dtype != dtype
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
        full_ids: torch.Tensor | None,
        dcp_size: int,
    ) -> None:
        self.step = object()
        self.dcp_size = dcp_size
        self.ranges = ranges
        self.ids = ids
        self.table = table
        self.full_ids = full_ids
        self.full_plan = FullPlan(torch.searchsorted(ids, full_ids)) if full_ids is not None else None
        self.stream = _current_stream(ids.device)
        self.bounds: tuple[torch.Tensor, torch.Tensor] | None = None
        self.pending: PendingPlan | None = None
        self.plan: KVPlan | None = None
        self.transfer: KVTransfer | None = None
        self.pool = WireBufferPool(dcp_size)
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
            or metadata.block_size != _BLOCK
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
            or not 0 < ids.numel() * dcp_size * _BLOCK <= _INT32_MAX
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
        full_ids = None
        if full:
            full_ids = _full_pages(context.block_table, metadata.seq_lens, full, interleave, dcp_size)
            if full_ids.numel() == ids.numel():
                return None
            if not full_ids.numel():
                full_ids = None
        return cls(ranges, ids, table, full_ids, dcp_size)

    def _use_layout(self, stream) -> None:
        if stream != self.stream:
            stream.wait_stream(self.stream)
            for x in (self.ids, self.table, self.full_ids, *(self.bounds or ())):
                if x is not None:
                    x.record_stream(stream)
            if self.full_plan is not None:
                self.full_plan.indices.record_stream(stream)
                if self.full_plan.slots is not None:
                    self.full_plan.slots.record_stream(stream)
                for x in self.full_plan.grouped or ():
                    x.record_stream(stream)
            # Slots are built and consumed on the layout stream.
            if self.plan is not None:
                self.plan.local.record_stream(stream)
                self.plan.dest.record_stream(stream)
                if self.plan.main_dest is not None:
                    self.plan.main_dest.record_stream(stream)
            self.stream = stream

    def _stage(self, publication: _Publication, metadata: AscendSFADCPMetadata, stream) -> None:
        """Mark the Selected union and enqueue one INT32 count per owner without reading KV."""
        from vllm_ascend.ops.triton.dcp.sfa_on_demand import count_and_scan, mark_hits_into_scratch

        assert self.pending is None and self.plan is None
        source = publication.group.source
        if self.bounds is None:
            self.bounds = _query_bounds(metadata.cum_query_lens, metadata.seq_lens, metadata.num_actual_tokens)
        requests, visible = self.bounds
        rows = self.ids.numel() * _BLOCK
        scratch = self.table.new_zeros((self.dcp_size * rows + 1,))
        mask = scratch[:-1].view(self.dcp_size, rows)
        for start, stop in self.ranges:
            # Keep all columns of every live row. In particular SFA may read
            # the paired lane of an odd causal prefix.
            topk = source.buffer[start:stop]
            if topk.stride(-1) != 1 or not topk.shape[-1] <= topk.stride(0) <= _INT32_MAX // 2:
                # contiguous() may preserve arbitrary strides on singleton dimensions.
                topk = topk.new_empty(topk.shape).copy_(topk)
            mark_hits_into_scratch(topk, requests[start:stop], visible[start:stop], self.table, _BLOCK, scratch)
        if self.full_plan is not None:
            # Exclude every Full page on all owners, including shared prefixes.
            mask.view(self.dcp_size, -1, _BLOCK).index_fill_(1, self.full_plan.indices, 0)
        self.publication = publication
        tile_ends = mask.new_empty((self.dcp_size, cdiv(rows, _SCAN_TILE)))
        owner_totals = mask.new_empty((self.dcp_size,))
        # Both markers preserve binary membership and Full exclusion only clears hits.
        count_and_scan(mask, tile_ends, owner_totals, binary=True)
        if self._host_counts is None:
            self._event = torch.npu.Event()
            self._host_counts = torch.empty(self.dcp_size, device="cpu", dtype=torch.int32, pin_memory=True)
        try:
            self._host_counts.copy_(owner_totals, non_blocking=True)
            self._event.record(stream)
        except BaseException:
            # Without a recorded event the copy may still own both buffers.
            stream.synchronize()
            raise
        self.pending = PendingPlan(mask, tile_ends, owner_totals, self._host_counts, self._event, stream)

    def invalidate(self) -> None:
        """A new publication invalidates addresses even for an in-place update."""
        pending, self.pending = self.pending, None
        self.plan = self.publication = None
        if pending is not None:
            pending.wait()

    def abort(self) -> None:
        """Drain in-flight operations without returning borrowed storage."""
        transfer, self.transfer = self.transfer, None
        try:
            if transfer is not None:
                transfer.finish(_current_stream(transfer.device), restore=False)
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
            # Split pure Selected has already launched at the end of exec_kv.
            return True
        group = impl._index_group
        publication = group.current_publication(impl, metadata) if group is not None else None
        if publication is None:
            self.invalidate()
            return False
        buffer = publication.group.source.buffer
        packed = impl.uses_packed_sfa_main_cache
        fields = _cache_fields(kv_cache, packed, buffer.device)
        if fields is None:
            self.invalidate()
            return False
        if self.publication is not publication:
            self.invalidate()
        stream = _current_stream(buffer.device)
        publication.group.source.use_on(stream, already_waiting_for=self.stream)
        self._use_layout(stream)
        stage_only = before_query and (packed or self.full_ids is not None)
        try:
            if not stage_only:
                self.transfer = KVTransfer(fields, self.ids.numel(), self.pool, stream)
                if self.full_ids is not None:
                    # Launch before waiting for counts, even when the plan must
                    # be constructed here (e.g. a fused or shared KV write).
                    assert self.full_plan is not None
                    self.transfer.start_full(fields, self.full_ids, self.full_plan, impl.dcp_group)
            if self.plan is None and self.pending is None:
                self._stage(publication, metadata, stream)
            if stage_only:
                return True
            if self.pending is not None:
                pending, self.pending = self.pending, None
                self.plan = pending.finish(self.ids, impl.dcp_rank, stream)
                del pending
            assert self.transfer is not None and self.plan is not None
            self.transfer.start_selected(fields, self.plan, impl.dcp_group)
            return True
        except BaseException:
            self.abort()
            raise

    def finish(self) -> tuple[torch.Tensor, ...]:
        transfer, self.transfer = self.transfer, None
        if transfer is None:
            raise RuntimeError("No outstanding on-demand SFA KV transfer")
        try:
            consumer = _current_stream(transfer.device)
            fields = transfer.finish(consumer)
            if consumer == transfer.stream:
                self.pool.release(transfer.send, transfer.recv, transfer.stream)
            else:
                # SFA also reads the compact table and TopK on the consumer stream.
                for x in (*fields, self.table):
                    x.record_stream(consumer)
                if self.publication is not None:
                    self.publication.group.source.use_on(consumer, already_waiting_for=transfer.stream)
            return fields
        except BaseException:
            self.abort()
            raise
