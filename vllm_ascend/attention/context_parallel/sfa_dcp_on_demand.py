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
import torch_npu
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_dcp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.ascend_config import AscendConfig, get_ascend_config
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.sfa_cp import (
    AscendSFADCPImpl,
    AscendSFADCPMetadata,
    AscendSFADCPMetadataBuilder,
)
from vllm_ascend.attention.context_parallel.sfa_dcp_utils import as_byte_view
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata, is_replicated_draft_model_tag
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    enable_custom_op,
    enable_sfa_dcp_replicated_indexer,
    enable_sfa_dcp_sharded_indexer,
    is_internal_npu_format,
    parse_layer_idx,
)

_SUPPORTED_DCP_SIZES = (2, 4, 8)
_BLOCK = 128
_MAX_TOPK = 4096
_MARK_COLUMNS = 6144
_SCAN_TILE = 2048
_MAX_FIELD_WIDTH = 1024
_SPLIT_WIDTHS = (512, 64)
_MIN_ALIGNED_ROWS = 16384
_MAX_POOL_BYTES = 1 << 30
_INT32_MAX = torch.iinfo(torch.int32).max


def is_on_demand_config(config: VllmConfig) -> bool:
    """Class selection can run before the worker has selected its device."""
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
    """Resolve the native protocol only after worker device selection."""
    device = builder.device
    if (
        device.type != "npu"
        or builder.dcp_size not in _SUPPORTED_DCP_SIZES
        or builder.dcp_size != builder.vllm_config.parallel_config.decode_context_parallel_size
        or builder.kernel_block_size != _BLOCK
        or builder.nope
        or not HAS_TRITON
        or not enable_custom_op()
    ):
        return False
    try:
        index = device.index if device.index is not None else torch.npu.current_device()
        supported = torch.ops._C_ascend.supports_sfa_dcp_on_demand(index, builder.dcp_size)
        return supported is True and all(
            hasattr(torch.ops._C_ascend, op)
            and torch._C._dispatch_has_kernel_for_dispatch_key(f"_C_ascend::{op}", "PrivateUse1")
            for op in (
                "sfa_dcp_mark_",
                "sfa_dcp_count_and_scan_",
                "sfa_dcp_slots_",
                "sfa_dcp_pack_",
                "sfa_dcp_scatter_",
            )
        )
    except (AttributeError, RuntimeError, TypeError):
        # A failed device or operator query must still participate in the group vote.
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


@dataclass
class AscendSFADCPSelectedMetadata(AscendSFADCPMetadata):
    on_demand: AscendSFADCPSelectedContext | None = None
    _step: object = field(default_factory=object, init=False, repr=False)


@dataclass(slots=True)
class _IndexSource:
    """All producers overwriting the same model buffer share one generation."""

    buffer: torch.Tensor
    current: _Publication | None = None
    stream: Any = None
    native_mark: bool | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        # A logical [T,K] view of NCHW storage is valid for Triton, but the
        # native mark binding only accepts ND. The wire protocol is identical.
        if self.buffer.device.type != "npu":
            self.native_mark = True
            return
        try:
            layout = int(torch_npu.get_npu_format(self.buffer))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return  # An unknown format votes against the protocol at builder initialization.
        if layout in (0, ACL_FORMAT_FRACTAL_ND):
            self.native_mark = layout == ACL_FORMAT_FRACTAL_ND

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
    leader: AscendSFADCPSelectedImpl | None  # None only for a stage receiving PP TopK.
    builder: Any
    followers: list[AscendSFADCPSelectedImpl] = field(default_factory=list)


@dataclass(slots=True)
class _Publication:
    group: _IndexGroup
    step: object
    rows: int
    prefetch: weakref.ReferenceType[AscendSFADCPSelectedContext] | None = None


def _step_for(
    impl: AscendSFADCPSelectedImpl, metadata: AscendSFADCPSelectedMetadata
) -> tuple[object | None, dict | None]:
    """Identify a single forward and microbatch without retaining its tensors on the model."""
    if not is_forward_context_available():
        return metadata._step, None
    forward = get_forward_context()
    layers = forward.attn_metadata
    if isinstance(layers, list):
        matches = [batch for batch in layers if batch.get(impl.layer_name) is metadata]
        if len(matches) != 1:
            return None, None
        layers = matches[0]
    if not isinstance(layers, dict):
        return metadata._step, None
    if impl.layer_name in layers and layers[impl.layer_name] is not metadata:
        return None, None
    steps = forward.additional_kwargs.setdefault("sfa_dcp_on_demand_steps", {})
    return steps.setdefault(id(layers), object()), layers


def _receives_pp_topk(config: VllmConfig, impl: AscendSFADCPSelectedImpl) -> bool:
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
        if not isinstance(impl, AscendSFADCPSelectedImpl) or impl._is_mtp_layer:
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


class AscendSFADCPSelectedMetadataBuilder(AscendSFADCPMetadataBuilder):
    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        metadata_cls: type[AscendSFAMetadata] | None = None,
        supports_dcp_with_varlen: bool = True,
    ) -> None:
        super().__init__(
            kv_cache_spec,
            layer_names,
            vllm_config,
            device,
            metadata_cls or AscendSFADCPSelectedMetadata,
            supports_dcp_with_varlen,
        )
        _bind_index_groups(vllm_config)
        layers = vllm_config.compilation_config.static_forward_context
        groups = [
            group
            for name in layer_names
            if isinstance(impl := getattr(layers[name], "impl", None), AscendSFADCPSelectedImpl)
            and (group := impl._index_group) is not None
            and any(not follower.enable_sparse_sfa_turboquant for follower in group.followers)
        ]
        eligible = bool(groups) and all(group.source.native_mark is not None for group in groups)
        self._on_demand_config: AscendConfig | None = (
            get_ascend_config() if _group_can_use_on_demand(self, eligible) else None
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs,
    ) -> AscendSFAMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
        if (
            self._on_demand_config is not None
            and isinstance(metadata, AscendSFADCPSelectedMetadata)
            and not _in_graph()
        ):
            metadata.on_demand = AscendSFADCPSelectedContext.create(
                metadata,
                common_attn_metadata.query_start_loc_cpu,
                self._on_demand_config,
                self.cp_kv_cache_interleave_size,
                self.dcp_size,
            )
        return metadata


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


def _full_slots(indices: torch.Tensor, pages: int, dcp_size: int) -> torch.Tensor:
    # Full senders use their subset's pitch. Restore the original dictionary
    # pitch before Selected scatter so SFA still sees its ordinary page table.
    owners = torch.arange(dcp_size, dtype=torch.int32, device=indices.device)
    addresses = owners[:, None] * pages + indices.int()
    offsets = torch.arange(_BLOCK, dtype=torch.int32, device=indices.device)
    return (addresses.reshape(-1, 1) * _BLOCK + offsets).flatten()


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
        torch.ops._C_ascend.sfa_dcp_slots_(self.mask, self.tile_ends, ids, rank, local, dest)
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


def _can_pack_native(fields: tuple[torch.Tensor, ...]) -> bool:
    # Local alignment only selects the copy implementation, never wire order.
    return all(
        field.stride(1) == field.shape[-1]
        and field.stride(0) >= _BLOCK * field.shape[-1]
        and field.stride(0) % 16 == 0
        and field.data_ptr() % 32 == 0
        and (field.is_contiguous() or int(torch_npu.get_npu_format(field)) == ACL_FORMAT_FRACTAL_ND)
        for field in fields
    )


def _copy_rows(
    fields: tuple[torch.Tensor, ...],
    slots: torch.Tensor,
    wire: torch.Tensor,
    *,
    pack: bool,
    field_major: bool,
    owners: int,
) -> None:
    from vllm_ascend.ops.triton.dcp.sfa_on_demand import copy_kv

    copy_kv(fields, slots, wire, pack=pack, field_major=field_major, owners=owners)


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
        self.full_slots: torch.Tensor | None = None
        self.full_work: torch.distributed.Work | None = None
        self.work: torch.distributed.Work | None = None
        self.send: torch.Tensor
        self.recv: torch.Tensor
        self.plan: KVPlan

    def start_full(self, fields: tuple[torch.Tensor, ...], ids: torch.Tensor, slots: torch.Tensor, group) -> None:
        blocks = [as_byte_view(x).index_select(0, ids) for x in fields]
        self.full_slots = slots
        if self.field_major:
            # Native scatter reads all of each owner's main rows before its RoPE rows.
            # Gather in 2D so the receive buffer is ND even for NCHW caches.
            self.full_send = torch.cat([x.flatten() for x in blocks]).view(ids.numel(), -1)
        else:
            self.full_send = blocks[0].contiguous() if len(blocks) == 1 else torch.cat(blocks, dim=-1).contiguous()
        self.full_recv, self.full_work = all_gather_async(self.full_send, group)

    def start_selected(self, fields: tuple[torch.Tensor, ...], plan: KVPlan, group) -> None:
        self.plan = plan
        fields = tuple(as_byte_view(x) for x in fields)
        rows = plan.local.numel()
        self.send, self.recv = self.pool.borrow(rows, sum(self.widths), fields[0].dtype, self.device, self.stream)
        wire = self.send[:rows]
        if self.field_major and _can_pack_native(fields):
            torch.ops._C_ascend.sfa_dcp_pack_(*fields, plan.local, plan.live, wire)
        else:
            _copy_rows(fields, plan.local, wire, pack=True, field_major=self.field_major, owners=1)
        _, self.work = all_gather_async(wire, group, output=self.recv[: plan.dest.numel()])

    def finish(self, consumer, *, restore: bool = True) -> tuple[torch.Tensor, ...]:
        # Work.wait() orders its calling stream. Both scatters must run there
        # before the consumer reads the restored cache.
        if consumer == self.stream:
            return self._finish_on_launch_stream(restore)
        with torch.npu.stream(self.stream):
            fields = self._finish_on_launch_stream(restore)
        consumer.wait_stream(self.stream)
        return fields

    def _scatter(self, fields: tuple[torch.Tensor, ...], slots: torch.Tensor, wire: torch.Tensor) -> None:
        if self.field_major:
            torch.ops._C_ascend.sfa_dcp_scatter_(wire, slots, *fields, self.pool.dcp_size)
        else:
            _copy_rows(fields, slots, wire, pack=False, field_major=False, owners=self.pool.dcp_size)

    def _finish_on_launch_stream(self, restore: bool) -> tuple[torch.Tensor, ...]:
        try:
            if self.full_work is not None:
                self.full_work.wait()
            if not restore:
                return ()  # Drain on error, even if packing never started.
            # Allocate ND planes separately for the native scatter. Packed
            # SFA can preprocess entire pages, including unselected rows.
            fields = tuple(
                self.recv.new_empty((self.pages * _BLOCK, width)).view(self.pages, _BLOCK, 1, width)
                for width in self.widths
            )
            if len(fields) == 1:
                fields[0].zero_()
            if self.full_recv is not None:
                assert self.full_slots is not None
                self._scatter(fields, self.full_slots, self.full_recv.view(-1, 1, sum(self.widths)))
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
    # Only check group-wide model and cache allocator contracts here. Local alignment belongs in _can_pack_native.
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
        self.dcp_size = dcp_size
        self.ranges = ranges
        self.ids = ids
        self.table = table
        self.full_ids = full_ids
        self.full_indices = torch.searchsorted(ids, full_ids) if full_ids is not None else None
        self.full_slots = (
            _full_slots(self.full_indices, ids.numel(), dcp_size) if self.full_indices is not None else None
        )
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
            for x in (self.ids, self.table, self.full_ids, self.full_indices, self.full_slots, *(self.bounds or ())):
                if x is not None:
                    x.record_stream(stream)
            # Slots are built and consumed on the layout stream.
            if self.plan is not None:
                self.plan.local.record_stream(stream)
                self.plan.dest.record_stream(stream)
            self.stream = stream

    def _stage(self, publication: _Publication, metadata: AscendSFADCPSelectedMetadata, stream) -> None:
        """Mark the Selected union and enqueue one INT32 count per owner without reading KV."""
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
            args = (topk, requests[start:stop], visible[start:stop], self.table)
            if source.native_mark and self.table.shape[1] <= _MARK_COLUMNS:
                torch.ops._C_ascend.sfa_dcp_mark_(*args, scratch)
            else:
                from vllm_ascend.ops.triton.dcp.sfa_on_demand import mark_hits_into_scratch

                mark_hits_into_scratch(*args, _BLOCK, scratch)
        if self.full_indices is not None:
            # Exclude every Full page on all owners, including shared prefixes.
            mask.view(self.dcp_size, -1, _BLOCK).index_fill_(1, self.full_indices, 0)
        self.publication = publication
        tile_ends = mask.new_empty((self.dcp_size, cdiv(rows, _SCAN_TILE)))
        owner_totals = mask.new_empty((self.dcp_size,))
        torch.ops._C_ascend.sfa_dcp_count_and_scan_(mask, tile_ends, owner_totals)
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
        impl: AscendSFADCPSelectedImpl,
        kv_cache: tuple[torch.Tensor, ...],
        metadata: AscendSFADCPSelectedMetadata,
        *,
        before_query: bool = False,
    ) -> bool:
        """Return True when this follower handles its KV, otherwise use native Full."""
        if self.transfer is not None:
            # Split pure Selected has already launched at the end of exec_kv.
            return True
        publication = impl._current_publication(metadata)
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
                    assert self.full_slots is not None
                    self.transfer.start_full(fields, self.full_ids, self.full_slots, impl.dcp_group)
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


class AscendSFADCPSelectedImpl(AscendSFADCPImpl):
    """Specialize only the KV gather. DCP still owns cache writes, attention and projection."""

    _index_group_builder: Any = None
    _index_group: _IndexGroup | None = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._index_group_builder = kwargs.get("index_group_builder")

    def _current_publication(self, metadata: AscendSFADCPSelectedMetadata) -> _Publication | None:
        group = self._index_group
        if (
            group is None
            or group.leader is self
            or not self.skip_topk
            or self.runtime_has_indexer
            or self._is_mtp_layer
            or self.enable_sparse_sfa_turboquant
            or self.topk_indices_buffer is not group.source.buffer
            or not _valid_topk(group.source.buffer, metadata)
            or _in_graph()
        ):
            return None
        step, layers = _step_for(self, metadata)
        if step is None:
            return None
        current = group.source.current
        if (
            group.leader is None
            and group.followers[0] is self
            and layers is not None
            and layers.get(self.layer_name) is metadata
            and (current is None or current.step is not step)
        ):
            # PP imports directly into this stage's IndexCache before the first
            # local layer executes. Only that layer can expose the new input.
            group.source.invalidate()
            current = group.source.publish(group, step, metadata.num_actual_tokens)
        if current is None or current.group is not group or current.step is not step:
            return None
        return current if current.rows == metadata.num_actual_tokens else None

    def _update_indexcache_topk_indices(
        self, topk_indices: torch.Tensor, attn_metadata: AscendSFAMetadata | None = None
    ) -> None:
        group = self._index_group
        capturing = group is not None and _in_graph()
        if group is not None:
            if capturing:
                group.source.stream = None
            else:
                # Even a leader without followers overwrites the shared buffer.
                group.source.use_on(_current_stream(group.source.buffer.device))
            group.source.invalidate()
        super()._update_indexcache_topk_indices(topk_indices, attn_metadata)
        if (
            group is None
            or group.leader is not self
            or not group.followers
            or not self.runtime_has_indexer
            or self.skip_topk
            or not self.use_index_cache
            or not isinstance(attn_metadata, AscendSFADCPSelectedMetadata)
            or attn_metadata.on_demand is None
            or self.topk_indices_buffer is not group.source.buffer
            or topk_indices.shape[0] < attn_metadata.num_actual_tokens
            or topk_indices.shape[-1] != group.source.buffer.shape[-1]
            or capturing
        ):
            return
        step, layers = _step_for(self, attn_metadata)
        if step is None:
            return
        publication = group.source.publish(group, step, attn_metadata.num_actual_tokens)
        follower = group.followers[0]
        target = layers.get(follower.layer_name) if layers is not None else None
        if not isinstance(target, AscendSFADCPSelectedMetadata) or target.on_demand is None:
            return
        if follower._current_publication(target) is None:
            return
        # The follower's layout already identifies Full pages to exclude from
        # the union. Both KV transfers still wait for the follower's cache write.
        selection = target.on_demand
        selection.invalidate()
        stream = group.source.stream
        selection._use_layout(stream)
        publication.prefetch = weakref.ref(selection)
        selection._stage(publication, target, stream)

    def exec_kv(
        self,
        kv_no_split: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        kv_cache: tuple,
        slots: torch.Tensor,
        attn_metadata: AscendSFAMetadata,
        *,
        defer_wait: bool = False,
    ) -> tuple | Callable[[], tuple]:
        result = super().exec_kv(kv_no_split, cos, sin, kv_cache, slots, attn_metadata, defer_wait=defer_wait)
        if self.skip_topk and not defer_wait and isinstance(attn_metadata, AscendSFADCPSelectedMetadata):
            if attn_metadata.on_demand is not None:
                # Split caches are already committed. Packed caches can only
                # overlap address planning with the query projection here.
                attn_metadata.on_demand.on_cache_written(self, kv_cache, attn_metadata, before_query=True)
        return result

    def _on_kv_cache_written(self, kv_cache: tuple[torch.Tensor, ...], attn_metadata: AscendSFAMetadata) -> None:
        if isinstance(attn_metadata, AscendSFADCPSelectedMetadata) and attn_metadata.on_demand is not None:
            if attn_metadata.on_demand.on_cache_written(self, kv_cache, attn_metadata):
                return
        super()._on_kv_cache_written(kv_cache, attn_metadata)

    def _finish_dcp_kv_gather(self, kv_cache, attn_metadata: AscendSFADCPMetadata) -> tuple[torch.Tensor, ...]:
        if isinstance(attn_metadata, AscendSFADCPSelectedMetadata) and attn_metadata.on_demand is not None:
            selection = attn_metadata.on_demand
            if selection.transfer is not None:
                return selection.finish()
            if attn_metadata.dcp_context is not None and attn_metadata.dcp_context.gather_context is None:
                selection.invalidate()
        # A Full prefill follower still consumes the shared TopK in native SFA.
        if self.skip_topk and self._index_group is not None:
            source = self._index_group.source
            if not _in_graph():
                source.use_on(_current_stream(source.buffer.device))
        return super()._finish_dcp_kv_gather(kv_cache, attn_metadata)

    def forward(
        self,
        layer_name,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendSFAMetadata,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        try:
            return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)
        except BaseException:
            try:
                if self._index_group is not None:
                    self._index_group.source.invalidate()
            finally:
                if isinstance(attn_metadata, AscendSFADCPSelectedMetadata):
                    context = attn_metadata.dcp_context
                    try:
                        if attn_metadata.on_demand is not None:
                            attn_metadata.on_demand.abort()
                    finally:
                        if context is not None and context.gather_context is not None:
                            gather, context.gather_context = context.gather_context, None
                            gather.wait()
            raise
