# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Role-tiered HiSparse data plane on Ascend.

Core's runtime keeps one slot map, one LRU and one resolver output per index
group, and resolves the group once per step on its leader. This module gives
the layers of one index group that read through one device group a
``ResidencyClass`` of their own, so a role-tiered layout (leaders and
followers in separate device groups) resolves each class once per step, can
resolve the follower classes on the copy stream under the leader's compute,
and can stage the misses of leader-only classes instead of keeping their LRU.

Everything is reached through Core's extension points: the sparse-MLA index
group builder creates the runtimes, the HiSparse backend assigns the classes
before Core binds the caches, and Core's binding and buffer initialization
run unchanged on top.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from vllm.forward_context import in_piecewise_cudagraph
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d, kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backends.mla.index_group import (
    HiSparseMLAIndexGroup,
    SparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
)
from vllm.v1.hisparse.backend import get_hisparse_backend
from vllm.v1.hisparse.runtime import (
    HiSparseCacheHandle,
    HiSparseIndexGroup,
    HiSparseRuntime,
    HiSparseSlotInvalidator,
    PagedCacheView,
    ResolvedHiSparseConfig,
    _check_residency_shared_memory,
    _create_copy_stream,
    _create_shared_topk_state,
    _get_max_swap_rows,
    _SharedTopKState,
    _ubatch_key,
)
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.hisparse.tiered.spec import (
    HISPARSE_DEVICE_SUFFIX,
    HISPARSE_HOT_SUFFIX,
    HISPARSE_LEADER_CLASS,
    HiSparseResidencyClass,
    hisparse_residency_class,
)
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager as HiSparseDeviceManager
else:
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager

from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass
class ResidencyClass:
    """Replacement state of the layers of one index group that read through
    one device group: they resolve the same top-k against the same tables,
    so one slot map, one LRU and one resolver output serve them all.

    The device group, and with it the hot block table, may be shared with
    other index groups' classes: the role-tiered layout fills leader blocks
    with leaders of several index groups. The slot map is not shared: a hot
    slot filled for one layer holds nothing for a layer with another top-k.
    """

    name: HiSparseResidencyClass
    device_global_indices: torch.Tensor
    lru_slots: torch.Tensor
    shared_topk: _SharedTopKState
    swap_stats: torch.Tensor
    swap_stats_host: torch.Tensor
    stats_row_bytes: int = 0
    representative: AscendHiSparseRuntime | None = None
    members: list[AscendHiSparseRuntime] = field(default_factory=list)
    # Rows the resolver last filled; a multi-step forward resolves a new
    # row window per step, so only the same window counts as resolved.
    resolved_rows: slice | None = None

    def is_resolved_for(self, rows: slice) -> bool:
        return self.resolved_rows == rows


@dataclass(frozen=True)
class _ResolveInputs:
    """The forward's decode rows, shared by every class a leader resolves."""

    req_id_per_token: torch.Tensor
    block_table: torch.Tensor
    logical_topk_indices: torch.Tensor
    block_size: int
    num_valid_rows: torch.Tensor
    shared_rows: slice


class AscendHiSparseIndexGroup(HiSparseIndexGroup):
    """GPU index-resolution state shared by one leader and its followers.

    Layers keep their replacement state in residency classes, one per
    (device group, index group), assigned before the caches are bound.
    """

    def __init__(
        self,
        device: torch.device,
        max_num_reqs: int,
        hot_buffer_stride: int,
        max_swap_rows: int,
        top_k: int,
        copy_stream: torch.Stream | None = None,
        logical_topk_ready: torch.Event | None = None,
    ) -> None:
        # Core's constructor allocates one flat set of tables per group;
        # the classes below hold them instead.
        self.device = device
        self.max_num_reqs = max_num_reqs
        self.hot_buffer_stride = hot_buffer_stride
        self.max_swap_rows = max_swap_rows
        self.top_k = top_k
        # NPU arange does not support int16 output, so generate int32 then cast.
        self.lru_init = torch.arange(hot_buffer_stride, dtype=torch.int32, device=device).to(torch.int16)
        self.stats_dtype = get_hisparse_backend().stats_dtype
        self.copy_stream = copy_stream if copy_stream is not None else _create_copy_stream(device)
        self.logical_topk_ready = logical_topk_ready
        # The forward's top-k, copied into storage this group owns before any
        # resolver reads it. The indexer's output is a compute-stream temporary
        # that later compute kernels may recycle while a copy-stream resolver
        # of another class still reads it; a captured graph owns its pool, where
        # record_stream cannot keep the temporary alive.
        self.topk_rows = torch.empty((max_swap_rows, top_k), dtype=torch.int32, device=device)
        # The indexer output the copy stream last staged, kept alive until the
        # next forward begins (see ``AscendHiSparseRuntime._stage_topk``).
        self.live_topk: torch.Tensor | None = None
        self.followers: list[HiSparseRuntime] = []
        self._default_class: ResidencyClass | None = None

    def _create_class(self, name: HiSparseResidencyClass) -> ResidencyClass:
        return ResidencyClass(
            name=name,
            device_global_indices=torch.full(
                (self.max_num_reqs, self.hot_buffer_stride),
                -1,
                dtype=torch.int32,
                device=self.device,
            ),
            lru_slots=self.lru_init.repeat(self.max_num_reqs, 1).contiguous(),
            shared_topk=_create_shared_topk_state(self.device, self.max_swap_rows, self.top_k),
            swap_stats=torch.zeros(2, dtype=self.stats_dtype, device=self.device),
            # Pinned for the device's DMA of the stats back; a CPU device has
            # none and a host without an accelerator has no pinned allocator.
            swap_stats_host=torch.empty(
                2,
                dtype=self.stats_dtype,
                device="cpu",
                pin_memory=self.device.type != "cpu",
            ),
        )

    def default_class(self) -> ResidencyClass:
        """The class of layers not bound to a device group, as when a runtime
        is constructed directly: the index group's own, holding all of its
        layers. Cache binding moves layers into per-group classes."""
        cls = self._default_class
        if cls is None:
            cls = self._default_class = self._create_class(HISPARSE_LEADER_CLASS)
        return cls

    def layers(self) -> list[HiSparseRuntime]:
        return [self.leader, *self.followers]

    def residency_classes(self) -> list[ResidencyClass]:
        """The distinct classes the group's layers read through, in layer
        order. Layers split over several device groups have one each."""
        classes: dict[int, ResidencyClass] = {}
        for runtime in self.layers():
            if isinstance(runtime, AscendHiSparseRuntime):
                classes.setdefault(id(runtime.residency_class), runtime.residency_class)
        return list(classes.values())

    def begin_forward(self) -> None:
        for cls in self.residency_classes():
            cls.resolved_rows = None
        self.live_topk = None

    # A layout without followers has a single class per group, and the
    # leader's pass is the one every layer of the group reads; these
    # accessors keep that state reachable as Core's group exposes it.
    @property
    def leader_class(self) -> ResidencyClass:
        leader = self.leader
        assert isinstance(leader, AscendHiSparseRuntime)
        return leader.residency_class

    @property
    def device_global_indices(self) -> torch.Tensor:
        return self.leader_class.device_global_indices

    @property
    def lru_slots(self) -> torch.Tensor:
        return self.leader_class.lru_slots

    @property
    def shared_topk(self) -> _SharedTopKState:
        return self.leader_class.shared_topk

    @property
    def swap_stats(self) -> torch.Tensor:
        return self.leader_class.swap_stats


class AscendHiSparseRuntime(HiSparseRuntime):
    """Per-cache host/hot data plane reading through a residency class."""

    # Core's attribute, bound on first use; typed here for the methods below.

    def __init__(
        self,
        config: ResolvedHiSparseConfig,
        max_num_reqs: int,
        row_width: int,
        kv_dtype: torch.dtype,
        device: torch.device | str,
        max_swap_rows: int | None = None,
        index_group: AscendHiSparseIndexGroup | None = None,
        copy_stream: torch.Stream | None = None,
        logical_topk_ready: torch.Event | None = None,
        rows_per_unit: int = 1,
    ) -> None:
        self.backend = get_hisparse_backend()
        self.backend.check_available()
        self.max_num_reqs = max_num_reqs
        self.row_width = row_width
        self.rows_per_unit = rows_per_unit
        self.kv_dtype = kv_dtype
        self.device = torch.device(device)
        config = config.in_units(rows_per_unit)
        # Logical slots per request. Physical rows come from its ephemeral HMA
        # block table and need not be contiguous in the shared slab.
        self.hot_buffer_stride = config.device_buffer_size
        self.max_union_rows = config.max_union_rows
        if self.device.type == "cuda":
            _check_residency_shared_memory(self.device, config)

        row_bytes = row_width * kv_dtype.itemsize
        if row_bytes % 16 != 0:
            raise ValueError(f"HiSparse requires 16-byte aligned KV rows, got {row_bytes}B.")

        self.is_group_leader = index_group is None
        if index_group is None:
            index_group = AscendHiSparseIndexGroup(
                self.device,
                max_num_reqs,
                self.hot_buffer_stride,
                max_swap_rows or max_num_reqs,
                config.top_k,
                copy_stream,
                logical_topk_ready,
            )
            index_group.leader = self
        else:
            index_group.followers.append(self)
        self.index_group = index_group
        self.row_bytes = row_bytes
        # Per-forward step state, keyed by DBO microbatch as in Core.
        self._swap_step: defaultdict[int | None, int] = defaultdict(int)
        self._swap_staged: defaultdict[int | None, bool] = defaultdict(bool)
        self._layer_ready_events: defaultdict[int | None, torch.Event] = defaultdict(torch.Event)
        self.handle: AscendHiSparseCacheHandle | None = None
        # Set before the caches are bound for a cross-layer KV-sharing reader:
        # it resolves its own top-k through its target's class.
        self.kv_sharing_reader = False

        # Until the cache is bound to a device group, the layer reads through
        # its index group's own class; binding moves it into the class of its
        # device group.
        self.residency_class: ResidencyClass = index_group.default_class()
        self.residency_class.members.append(self)
        self.residency_class.stats_row_bytes += rows_per_unit * row_bytes
        if self.residency_class.representative is None:
            self.residency_class.representative = self

        self.eager_host_mirror = config.eager_host_mirror
        self._reset_binding_state()

    @property
    def residency_class_name(self) -> HiSparseResidencyClass:
        return self.residency_class.name

    def create_residency_class(self, name: HiSparseResidencyClass) -> ResidencyClass:
        """Class for this bound layer's index group in its device group."""
        return self._ascend_group()._create_class(name)

    def assign_residency_class(self, cls: ResidencyClass) -> None:
        """Make this layer read through ``cls``.

        A class holds the layers of one index group in one device group, plus
        any KV-sharing reader of one of those layers: a reader owns no cache
        and resolves its own top-k through its target's tables. Other members
        bound to a different index group or device group mean the layout and
        the attention-side index groups disagree.
        """
        current = self.residency_class
        if current is cls:
            return
        for member in cls.members:
            if member.kv_sharing_reader or member.device_group_index < 0:
                continue
            if member.device_group_index != self.device_group_index or (
                member.index_group is not self.index_group and not self.kv_sharing_reader
            ):
                raise RuntimeError(
                    "HiSparse residency class spans two device groups or "
                    "index groups: the layout and the attention index groups "
                    "disagree on which layers share a block table or a top-k."
                )
        current.members.remove(self)
        current.stats_row_bytes -= self.row_bytes
        if current is self._ascend_group()._default_class and not current.members:
            # Every layer moved into a bound class; drop the placeholder state
            # instead of carrying it for the server's lifetime.
            self._ascend_group()._default_class = None
        self.residency_class = cls
        cls.members.append(self)
        cls.stats_row_bytes += self.row_bytes
        cls.representative = cls.members[0]

    def bind_hot_cache(
        self,
        raw_tensor: torch.Tensor,
        *,
        byte_offset: int,
        block_stride: int,
        num_blocks: int,
        block_size: int,
        block_table: torch.Tensor,
        owner: HiSparseRuntime | None = None,
    ) -> None:
        """Bind this runtime's strided view into the shared GPU HMA slab.

        A cross-layer KV-sharing layer binds its target's hot rows and passes
        the target as `owner`. Readers are bound to their target's device
        group, so they already share its residency class (slot map, LRU and
        stats); the owner is only asserted to agree.
        """
        if owner is not None:
            assert self.is_group_leader and not self.index_group.followers
            assert self.residency_class is getattr(owner, "residency_class", None)
        self.hot = PagedCacheView.bind(
            raw_tensor,
            dtype=self.kv_dtype,
            row_width=self.row_width,
            byte_offset=byte_offset,
            block_stride=block_stride,
            num_blocks=num_blocks,
            block_size=block_size,
        )
        self.hot_backing = raw_tensor
        self.hot_block_table = block_table

    def reset_hot_state(self) -> None:
        """Drop all hot-buffer bookkeeping (hits become misses)."""
        group = self.index_group
        compute_stream = torch.accelerator.current_stream()
        compute_stream.wait_stream(group.copy_stream)
        for cls in residency_classes_of((self,)):
            cls.device_global_indices.fill_(-1)
            cls.lru_slots.copy_(group.lru_init.expand_as(cls.lru_slots))
            cls.swap_stats.zero_()
            cls.resolved_rows = None
        group.copy_stream.wait_stream(compute_stream)

    def invalidate_sorted_slots(
        self,
        sorted_slots: torch.Tensor,
        state_indices: torch.Tensor,
    ) -> None:
        """Drop hot copies using shared, preprocessed invalidation inputs."""
        for cls in residency_classes_of((self,)):
            device_global_indices = cls.device_global_indices
            active_indices = device_global_indices.index_select(0, state_indices)
            positions = torch.searchsorted(sorted_slots, active_indices)
            positions.clamp_(max=sorted_slots.numel() - 1)
            active_indices.masked_fill_(
                sorted_slots[positions] == active_indices,
                -1,
            )
            device_global_indices.index_copy_(0, state_indices, active_indices)

    def begin_forward(self) -> None:
        super().begin_forward()
        self._ascend_group().begin_forward()

    def _ascend_group(self) -> AscendHiSparseIndexGroup:
        assert isinstance(self.index_group, AscendHiSparseIndexGroup)
        return self.index_group

    @property
    def max_swap_rows(self) -> int:
        return self._ascend_group().max_swap_rows

    def _launch_residency_kernel(
        self,
        *,
        cls: ResidencyClass,
        device_handle: HiSparseCacheHandle | None = None,
        req_id_per_token: torch.Tensor,
        num_valid_rows: torch.Tensor,
        block_table: torch.Tensor,
        topk_indices: torch.Tensor,
        block_size: int,
        return_valid_counts: bool = False,
        shared_rows: slice,
        attention_indices_out: torch.Tensor | None = None,
        valid_counts_out: torch.Tensor | None = None,
    ) -> None:
        """Resolve logical top-k positions and compact rows requiring swaps."""
        num_tokens = topk_indices.shape[0]
        hot = self.hot
        host_cache = self.host_cache
        assert hot.block_size == block_size
        request_state_indices = self.request_state_indices
        assert request_state_indices is not None
        shared = cls.shared_topk

        device_topk_rows = shared.device_topk_rows[shared_rows]
        valid_topk_counts = None
        if return_valid_counts:
            valid_topk_counts = shared.valid_topk_counts[shared_rows] if valid_counts_out is None else valid_counts_out
        physical_topk_indices = (
            shared.physical_topk_indices[shared_rows] if attention_indices_out is None else attention_indices_out
        )
        swap_host_physical_rows = shared.swap_host_physical_rows[shared_rows]
        swap_device_physical_rows = shared.swap_device_physical_rows[shared_rows]
        swap_counts = shared.swap_counts[shared_rows]

        # Rows past num_valid_rows and rows without request state come out as
        # -1 so the attention kernel masks them.
        self.cache_ops.hisparse_resolve_residency(
            host_cache,
            hot.cache,
            self.hot_block_table,
            topk_indices,
            device_topk_rows,
            cls.device_global_indices,
            cls.lru_slots,
            request_state_indices,
            self.hot_buffer_stride,
            self.max_union_rows,
            cls.swap_stats,
            physical_topk_indices,
            hot.attention_block_stride,
            req_id_per_token[:num_tokens].contiguous(),
            block_table,
            block_size,
            valid_topk_counts,
            swap_host_physical_rows,
            swap_device_physical_rows,
            swap_counts,
            device_handle.block_table if device_handle is not None else None,
            device_handle.view.block_size if device_handle is not None and device_handle.view is not None else 0,
            num_valid_rows,
        )

    def _swap_rows(self, cls: ResidencyClass, shared_rows: slice) -> None:
        """Gather the host rows ``cls`` resolved into this layer's hot view."""
        hot = self.hot
        shared = cls.shared_topk
        self.cache_ops.hisparse_gather_compact(
            self.host_cache,
            hot.cache,
            shared.swap_host_physical_rows[shared_rows],
            shared.swap_device_physical_rows[shared_rows],
            shared.swap_counts[shared_rows],
        )

    def _resolve_class(
        self,
        cls: ResidencyClass,
        inputs: _ResolveInputs,
        *,
        topk_indices: torch.Tensor,
        device_handle: HiSparseCacheHandle,
        stream: torch.Stream,
        return_valid_counts: bool = False,
        attention_indices_out: torch.Tensor | None = None,
        valid_counts_out: torch.Tensor | None = None,
    ) -> None:
        """Resolve ``cls`` once on ``stream`` against this runtime's tables.

        Runs on the class representative: its device_handle and hot block
        tables are the ones every member reads through. A resolver on the
        compute stream reads the indexer's top-k output directly; one on the
        copy stream reads the group's staged copy of it.
        """
        with stream:
            self._launch_residency_kernel(
                cls=cls,
                device_handle=device_handle,
                req_id_per_token=inputs.req_id_per_token,
                num_valid_rows=inputs.num_valid_rows,
                block_table=inputs.block_table,
                topk_indices=topk_indices,
                block_size=inputs.block_size,
                return_valid_counts=return_valid_counts,
                shared_rows=inputs.shared_rows,
                attention_indices_out=attention_indices_out,
                valid_counts_out=valid_counts_out,
            )
        cls.resolved_rows = inputs.shared_rows

    def _gather_class(
        self,
        cls: ResidencyClass,
        inputs: _ResolveInputs,
        members: Sequence[AscendHiSparseRuntime],
        stream: torch.Stream,
    ) -> None:
        """Gather ``cls``'s miss rows into each member's hot view on ``stream``
        and mark those layers' rows ready."""
        with stream:
            for runtime in members:
                runtime._swap_rows(cls, inputs.shared_rows)
                runtime._mark_staged(stream)

    def follower_classes(self) -> list[ResidencyClass]:
        """The residency classes other than this layer's that the index
        group's followers read through: one in the role-tiered layout, none
        where every layer shares the leader's class."""
        classes: dict[int, ResidencyClass] = {}
        for follower in self.index_group.followers:
            if isinstance(follower, AscendHiSparseRuntime) and follower.residency_class is not self.residency_class:
                classes.setdefault(id(follower.residency_class), follower.residency_class)
        return list(classes.values())

    def _stage_topk(self, inputs: _ResolveInputs) -> torch.Tensor:
        """Copy the forward's top-k into the group's storage on the copy
        stream and return that copy.

        The copy stream then holds the top-k independently of the compute
        stream; `_overlap_followers` adds what it waits for before the
        follower classes' work runs under the leader's attention and MoE.
        """
        group = self._ascend_group()
        compute_stream = torch.accelerator.current_stream()
        if group.logical_topk_ready is not None and not in_piecewise_cudagraph():
            group.copy_stream.wait_event(group.logical_topk_ready)
        else:
            group.copy_stream.wait_stream(compute_stream)
        topk = inputs.logical_topk_indices
        staged = group.topk_rows[inputs.shared_rows]
        with group.copy_stream:
            staged.copy_(topk)
        # Nothing on the compute stream waits for this copy; keep the
        # allocator from handing the indexer's output to a compute-stream
        # allocation before the copy stream has read it. A captured graph owns
        # its pool and ignores record_stream, so the group holds the output
        # until the next forward: nothing captured meanwhile can reuse it.
        if not self.backend.is_current_stream_capturing():
            topk.record_stream(group.copy_stream)
        group.live_topk = topk
        return staged

    def _resolve_follower_classes(
        self,
        follower_classes: Sequence[ResidencyClass],
        inputs: _ResolveInputs,
        *,
        topk_indices: torch.Tensor,
        stream: torch.Stream,
        return_valid_counts: bool,
    ) -> None:
        """Resolve the classes the group's followers read through on ``stream``.

        Runs on the class representative: its device and hot block tables are
        the ones every member reads through. A resolver on the compute stream
        reads the indexer's top-k output directly; one on the copy stream
        reads the group's staged copy of it.
        """
        for follower_class in follower_classes:
            if follower_class.is_resolved_for(inputs.shared_rows):
                continue
            representative = follower_class.representative
            assert representative is not None and representative.handle is not None
            representative._resolve_class(
                follower_class,
                inputs,
                topk_indices=topk_indices,
                device_handle=representative.handle,
                stream=stream,
                return_valid_counts=return_valid_counts,
            )

    def _overlap_followers(
        self,
        follower_classes: Sequence[ResidencyClass],
        inputs: _ResolveInputs,
        staged_topk: torch.Tensor,
        return_valid_counts: bool,
    ) -> None:
        """Resolve and gather the follower classes on the copy stream.

        The copy stream has the staged top-k and waits for the leader's own
        resolver and gather, so this work runs under the leader's attention
        and MoE. Each follower layer then waits for its own class before its
        attention.

        Waiting for the leader is not about the top-k: the resolver takes
        every vector core while it runs, so a follower resolver started next
        to the leader's resolver holds back the few small kernels the leader's
        op queues behind it. They take a few microseconds; the leader's
        attention and MoE still cover the follower resolves.
        """
        group = self.index_group
        group.copy_stream.wait_stream(torch.accelerator.current_stream())
        self._resolve_follower_classes(
            follower_classes,
            inputs,
            topk_indices=staged_topk,
            stream=group.copy_stream,
            return_valid_counts=return_valid_counts,
        )
        for follower_class in follower_classes:
            representative = follower_class.representative
            assert representative is not None
            representative._gather_class(follower_class, inputs, follower_class.members, group.copy_stream)

    def resolve_residency(
        self,
        *,
        device_handle: HiSparseCacheHandle,
        req_id_per_token: torch.Tensor,
        block_table: torch.Tensor,
        logical_topk_indices: torch.Tensor,
        block_size: int,
        num_valid_rows: torch.Tensor,
        return_valid_counts: bool = False,
        attention_indices_out: torch.Tensor | None = None,
        valid_counts_out: torch.Tensor | None = None,
    ) -> Any:
        """Resolve each residency class once per step and ensure this layer's
        rows are available.

        The leader layer resolves its class and, for a decode batch, also the
        classes of its followers. With the overlap on, it first stages the
        top-k on the copy stream; the follower classes resolve and gather
        there while the leader's resolver, attention and MoE run on the
        compute stream, and each follower waits for its class before its
        attention. Otherwise every resolver runs on the compute stream and
        only the copies overlap. Other batches resolve each class at its
        first layer and gather layer by layer.

        A layer that resolves a class fills every member's hot view: the
        class's slot map serves them all, so a later member hitting a slot
        must find its own layer's rows there.
        """
        num_tokens = logical_topk_indices.shape[0]
        shared_rows = self._step_rows(num_tokens, device_handle.forward.token_offset)
        cls = self.residency_class
        group = self.index_group
        hot = self.hot
        assert hot.block_size == block_size
        assert hot.attention_block_stride == group.leader.hot.attention_block_stride

        inputs = _ResolveInputs(
            req_id_per_token=req_id_per_token,
            block_table=block_table,
            logical_topk_indices=logical_topk_indices,
            block_size=block_size,
            num_valid_rows=num_valid_rows,
            shared_rows=shared_rows,
        )
        compute_stream = torch.accelerator.current_stream()
        if self.is_group_leader:
            follower_classes = self.follower_classes() if device_handle.forward.prefetch_decode_group else []
            # The follower classes resolve on the group's copy stream under
            # this layer's attention and MoE.
            staged_topk = self._stage_topk(inputs) if follower_classes else None
            resolved_here = not cls.is_resolved_for(shared_rows)
            if resolved_here:
                # The resolver's device-hit exit serves a fully resident class
                # in ~12 us per group. An ACL graph replays this launch, and
                # the all-on-device answer changes from step to step, so no
                # step-dependent mapping is recorded here.
                self._resolve_class(
                    cls,
                    inputs,
                    topk_indices=inputs.logical_topk_indices,
                    device_handle=device_handle,
                    stream=compute_stream,
                    return_valid_counts=return_valid_counts,
                    attention_indices_out=attention_indices_out,
                    valid_counts_out=valid_counts_out,
                )
            if follower_classes:
                # The leader's own gather stays on the compute stream: its
                # attention would otherwise wait for the follower resolves.
                if resolved_here:
                    self._gather_class(cls, inputs, cls.members, compute_stream)
                assert staged_topk is not None
                self._overlap_followers(follower_classes, inputs, staged_topk, return_valid_counts)
            elif resolved_here or not self._swap_staged[_ubatch_key()]:
                # The resolver ran on the compute stream; the copies overlap
                # the attention that follows.
                group.copy_stream.wait_stream(compute_stream)
                self._gather_class(cls, inputs, cls.members, group.copy_stream)
        elif not cls.is_resolved_for(shared_rows):
            # A class member that has to resolve its own class (a mixed batch
            # without the group prefetch) resolves it for every member.
            representative = cls.representative or self
            representative._resolve_class(
                cls,
                inputs,
                topk_indices=inputs.logical_topk_indices,
                device_handle=representative.handle or device_handle,
                stream=compute_stream,
                return_valid_counts=return_valid_counts,
                attention_indices_out=attention_indices_out,
                valid_counts_out=valid_counts_out,
            )
            group.copy_stream.wait_stream(compute_stream)
            self._gather_class(cls, inputs, [self], group.copy_stream)
        elif not self._swap_staged[_ubatch_key()]:
            group.copy_stream.wait_stream(compute_stream)
            self._gather_class(cls, inputs, [self], group.copy_stream)
        self.wait_for_staged_swap()

        physical_topk_indices = cls.shared_topk.physical_topk_indices[shared_rows]
        if return_valid_counts:
            return physical_topk_indices, cls.shared_topk.valid_topk_counts[shared_rows]
        return physical_topk_indices


class AscendHiSparseSlotInvalidator(HiSparseSlotInvalidator):
    """Drop hot copies of rewritten host slots for many index groups at once,
    from the slot map of every residency class."""

    def __call__(
        self,
        leaders: list[HiSparseRuntime],
        written_slots: torch.Tensor,
        req_id_per_token: torch.Tensor,
    ) -> None:
        num_tokens = min(written_slots.numel(), req_id_per_token.numel())
        if num_tokens == 0 or not leaders:
            return
        # Every class owns a slot map; recycled host slots must be dropped
        # from all of them, once each.
        tables = [cls.device_global_indices for cls in residency_classes_of(leaders)]
        key = tuple(table.data_ptr() for table in tables)
        group_table = self._group_tables.get(key)
        if group_table is None:
            if any(table.shape != tables[0].shape for table in tables):
                raise ValueError("HiSparse index groups must share one hot layout.")
            group_table = async_tensor_h2d(list(key), self.request_state_indices.device, torch.int64)
            self._group_tables[key] = group_table
        num_state_rows, hot_buffer_stride = tables[0].shape
        leaders[0].cache_ops.hisparse_invalidate_written_slots(
            group_table,
            self.request_state_indices,
            req_id_per_token[:num_tokens],
            written_slots[:num_tokens],
            num_state_rows,
            hot_buffer_stride,
        )


class AscendHiSparseCacheHandle(HiSparseCacheHandle):
    """Attention-facing handle whose runtime can reach it back."""

    def __init__(self, runtime: AscendHiSparseRuntime) -> None:
        super().__init__(runtime)
        runtime.handle = self


class AscendHiSparseMLAIndexGroup(HiSparseMLAIndexGroup):
    """Sparse index group whose layers get the role-tiered runtime."""

    prefill_stream: torch.Stream | None

    def register_layer(
        self,
        vllm_config: VllmConfig | None = None,
        *,
        row_width: int | None = None,
        kv_cache_dtype: str | None = None,
    ) -> int:
        assert vllm_config is not None
        assert row_width is not None
        assert kv_cache_dtype is not None
        # Core's HiSparse group would create Core's runtime here.
        layer_index = SparseMLAIndexGroup.register_layer(self)
        if self.prefill_stream is None:
            self.prefill_stream = torch.Stream(device=self.logical_topk_indices.device)
        if kv_cache_dtype == "fp8_ds_mla":
            kv_dtype = torch.uint8
        else:
            kv_dtype = kv_cache_dtype_str_to_dtype(kv_cache_dtype, vllm_config.model_config)
        cache = create_hisparse_cache_handle(
            vllm_config,
            self.logical_topk_indices.shape[1],
            is_index_group_leader=layer_index == 0,
            row_width=row_width,
            kv_dtype=kv_dtype,
            index_group=self,
        )
        assert cache is not None
        self.caches.append(cache)
        cache.index_group_caches = self.caches
        self.prefill_ready_events.append(torch.Event())
        return layer_index


class AscendSparseMLAIndexGroupBuilder(SparseMLAIndexGroupBuilder):
    """Assign sparse MLA layers to their index-producing layer, with the
    Ascend HiSparse group when HiSparse is enabled."""

    current_group: SparseMLAIndexGroup | None

    def register_layer(
        self,
        is_index_producing_layer: bool,
        vllm_config: VllmConfig | None = None,
        *,
        row_width: int | None = None,
        kv_cache_dtype: str | None = None,
    ) -> tuple[SparseMLAIndexGroup, int]:
        if is_index_producing_layer or self.current_group is None:
            group_cls: type[SparseMLAIndexGroup] = (
                AscendHiSparseMLAIndexGroup
                if vllm_config is not None and vllm_config.attention_config.hisparse_config is not None
                else SparseMLAIndexGroup
            )
            workspace_rows = self.max_decode_rows
            physical_topk_indices = torch.empty(
                (workspace_rows + 1, self.logical_topk_indices.shape[1]),
                dtype=self.logical_topk_indices.dtype,
                device=self.logical_topk_indices.device,
            )
            self.current_group = group_cls(
                logical_topk_indices=self.logical_topk_indices,
                physical_topk_indices=physical_topk_indices,
                valid_topk_counts=torch.empty(
                    workspace_rows + 1,
                    dtype=torch.int32,
                    device=self.logical_topk_indices.device,
                ),
                side_stream=torch.Stream(device=self.logical_topk_indices.device),
                logical_topk_ready=torch.Event(),
                physical_topk_ready=torch.Event(),
                has_indexer=is_index_producing_layer,
            )
        group = self.current_group
        group_index = group.register_layer(vllm_config, row_width=row_width, kv_cache_dtype=kv_cache_dtype)
        return group, group_index


def create_hisparse_cache_handle(
    vllm_config: VllmConfig,
    model_top_k: int,
    *,
    is_index_group_leader: bool,
    row_width: int,
    kv_dtype: torch.dtype,
    index_group: HiSparseMLAIndexGroup | None = None,
    device: torch.device | str | None = None,
) -> HiSparseCacheHandle | None:
    """Core's ``create_hisparse_cache_handle`` with the Ascend runtime."""
    config = ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k)
    if config is None:
        return None

    max_num_reqs = vllm_config.scheduler_config.max_num_seqs
    max_swap_rows = _get_max_swap_rows(vllm_config)
    if device is None:
        device = torch.device(current_platform.device_type, torch.accelerator.current_device_index())

    hisparse_group = None if is_index_group_leader or index_group is None else index_group.hisparse_group
    runtime = AscendHiSparseRuntime(
        config=config,
        max_num_reqs=max_num_reqs,
        max_swap_rows=max_swap_rows,
        row_width=row_width,
        kv_dtype=kv_dtype,
        device=device,
        index_group=hisparse_group,
        copy_stream=index_group.side_stream if index_group is not None else None,
        logical_topk_ready=(
            index_group.logical_topk_ready if index_group is not None and index_group.has_indexer else None
        ),
    )
    if is_index_group_leader and index_group is not None:
        index_group.hisparse_group = runtime.index_group
    logger.info_once(
        "Enabled experimental HiSparse HMA hot cache: top_k=%d, device_buffer_size=%d, max_num_seqs=%d.",
        config.top_k,
        config.device_buffer_size,
        max_num_reqs,
    )
    return AscendHiSparseCacheHandle(runtime)


def _get_hisparse_cache(forward_context: dict[str, Any], layer_name: str) -> HiSparseCacheHandle:
    attention_layer = forward_context[layer_name]
    hisparse_cache = attention_layer.hisparse_cache
    assert hisparse_cache is not None
    return hisparse_cache


def assign_residency_classes(kv_cache_config: KVCacheConfig, forward_context: dict[str, Any]) -> None:
    """Give every HiSparse layer the residency class its device group lays
    out, before Core binds the caches.

    The layers of one index group in one device group share one class; the
    packer may mix index groups within a block. A KV-sharing reader tracks
    rows in its target's class while resolving its own top-k. Core's layout
    has leaders only; every class is then the group's single class and
    layers on Core's runtime keep it. The role-tiered layout tags its page
    specs with classes, and every HiSparse layer must then be on the Ascend
    runtime: a model that builds its index group with Core's builder would
    resolve both classes through one slot map.
    """
    from vllm.v1.hisparse.binding import get_kv_sharing_readers

    kv_sharing_readers = get_kv_sharing_readers(forward_context)
    runtimes: list[AscendHiSparseRuntime] = []
    for group in kv_cache_config.kv_cache_groups:
        if not issubclass(group.manager_cls, HiSparseDeviceManager):
            continue
        residency_class = hisparse_residency_class(group)
        tiered_layout = any(hasattr(spec, "residency_class") for spec in group.kv_cache_specs.values())
        group_classes: dict[AscendHiSparseIndexGroup, ResidencyClass] = {}
        for cache_name in group.layer_names:
            layer_name = cache_name[: -len(HISPARSE_DEVICE_SUFFIX)]
            runtime = _find_ascend_runtime(forward_context, layer_name)
            if runtime is None:
                if tiered_layout:
                    raise RuntimeError(
                        f"{layer_name} is on Core's HiSparse runtime, but the role-tiered layout needs the Ascend"
                        " one: the model must build its index group with AscendSparseMLAIndexGroupBuilder."
                    )
                continue
            runtimes.append(runtime)
            index_group = runtime.index_group
            if index_group not in group_classes:
                group_classes[index_group] = runtime.create_residency_class(residency_class)
            cls = group_classes[index_group]
            # The layer first, so it is the class's representative; the
            # readers then join the class they resolve through.
            runtime.assign_residency_class(cls)
            for reader in kv_sharing_readers[layer_name]:
                reader_runtime = _ascend_runtime(reader.runtime, layer_name)
                if reader_runtime is None:
                    continue
                reader_runtime.kv_sharing_reader = True
                reader_runtime.assign_residency_class(cls)
    for group in kv_cache_config.kv_cache_groups:
        if not issubclass(group.manager_cls, HiSparseHotManager):
            continue
        for cache_name in group.layer_names:
            layer_name = cache_name[: -len(HISPARSE_HOT_SUFFIX)]
            runtime = _find_ascend_runtime(forward_context, layer_name)
            if runtime is not None and runtime.residency_class_name != hisparse_residency_class(group):
                raise RuntimeError(f"HiSparse device and hot groups disagree on the residency class of {layer_name}.")


def residency_classes_of(runtimes: Sequence[HiSparseRuntime]) -> list[ResidencyClass]:
    """The distinct residency classes of these runtimes' groups. A group's
    layers may live in several classes (leaders and followers, or layers
    packed into different blocks); each class is visited once. A group Core
    built has none."""
    classes: dict[int, ResidencyClass] = {}
    for runtime in runtimes:
        for cls in getattr(runtime.index_group, "residency_classes", lambda: ())():
            classes.setdefault(id(cls), cls)
    return list(classes.values())


def _find_ascend_runtime(forward_context: dict[str, Any], layer_name: str) -> AscendHiSparseRuntime | None:
    """The Ascend runtime of a HiSparse layer present in the forward context."""
    layer = forward_context.get(layer_name)
    cache = getattr(layer, "hisparse_cache", None)
    return None if cache is None else _ascend_runtime(cache.runtime, layer_name)


def _ascend_runtime(runtime: HiSparseRuntime, layer_name: str) -> AscendHiSparseRuntime | None:
    if not isinstance(runtime, AscendHiSparseRuntime):
        logger.debug_once("HiSparse layer %s was not built with the Ascend runtime; it keeps Core's class.", layer_name)
        return None
    return runtime


__all__ = [
    "AscendHiSparseCacheHandle",
    "AscendHiSparseIndexGroup",
    "AscendHiSparseMLAIndexGroup",
    "AscendHiSparseRuntime",
    "AscendHiSparseSlotInvalidator",
    "AscendSparseMLAIndexGroupBuilder",
    "ResidencyClass",
    "assign_residency_classes",
    "create_hisparse_cache_handle",
    "residency_classes_of",
]
