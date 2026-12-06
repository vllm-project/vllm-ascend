import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.compilation import breakable_cudagraph
from vllm.logger import logger
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.worker.utils import AttentionGroup, KVBlockZeroer

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.compilation.acl_graph import (
    get_draft_graph_params,
    get_graph_params,
    weak_ref_workspaces,
)
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.core.kv_cache_compat import get_group_layout
from vllm_ascend.core.kv_cache_interface import is_circular_kv_cache_spec
from vllm_ascend.utils import super_kernel_scope, weak_ref_tensor, weak_ref_tensors
from vllm_ascend.worker.v2.attn_utils import ring_state_update_skipped


class AscendV2KVBlockZeroer(KVBlockZeroer):
    """Zero V2 caches whose forward-context binding is a tensor tuple/list.

    Upstream's V2 zeroer only walks ``torch.Tensor`` bindings. Ascend attention
    caches can expose ``(key_cache, value_cache)`` (and component-major MLA)
    as multiple logical views. Build one upstream zeroer per component; this
    also keeps views sharing one backing storage from being skipped.
    """

    def __init__(
        self,
        device: torch.device,
        attn_groups_iter: Iterable[AttentionGroup],
        kernel_block_sizes: list[int],
        static_forward_context: dict[str, Any],
        num_blocks: int,
        runner_only_attn_layers: set[str] | None = None,
        cache_dtype: str | None = None,
        excluded_cache_components: set[tuple[str, int]] | None = None,
    ) -> None:
        # The upstream constructor changed between v0.28 and main. Set the two
        # fields consumed by this subclass directly, then delegate each logical
        # component to the version-specific upstream constructor below.
        self.device = device
        self._meta = None
        runner_only_attn_layers = runner_only_attn_layers or set()
        excluded_cache_components = excluded_cache_components or set()
        groups = list(attn_groups_iter)
        # The 4th component of an mxfp8 tuple is the static checkpoint V
        # scale: clearing a recycled block must preserve it.
        layer_caches: dict[str, Any] = {}
        for group in groups:
            for layer_name in group.layer_names:
                if layer_name in runner_only_attn_layers:
                    continue
                kv_cache = static_forward_context[layer_name].kv_cache
                if cache_dtype == "mxfp8" and isinstance(kv_cache, tuple) and len(kv_cache) == 4:
                    kv_cache = kv_cache[:3]
                layer_caches[layer_name] = kv_cache
        component_count = 1
        for kv_cache in layer_caches.values():
            if isinstance(kv_cache, (tuple, list)):
                component_count = max(component_count, len(kv_cache))

        self._zeroers: list[KVBlockZeroer] = []
        for component_id in range(component_count):
            component_groups: list[AttentionGroup] = []
            component_context: dict[str, Any] = {}
            for group in groups:
                layer_names: list[str] = []
                for layer_name in group.layer_names:
                    if layer_name in runner_only_attn_layers:
                        continue
                    # Offload TopK views are query-row scratch, not paged KV.
                    if (layer_name, component_id) in excluded_cache_components:
                        continue
                    kv_cache = layer_caches[layer_name]
                    component = None
                    if isinstance(kv_cache, torch.Tensor) and component_id == 0:
                        component = kv_cache
                    elif isinstance(kv_cache, (tuple, list)) and component_id < len(kv_cache):
                        component = kv_cache[component_id]
                    # Ascend Block Zeroer unpacks tuple/list KV caches; skip empty views to avoid zero-sized launches.
                    if isinstance(component, torch.Tensor) and component.numel() > 0:
                        layer_names.append(layer_name)
                        component_context[layer_name] = SimpleNamespace(kv_cache=component)
                if layer_names:
                    component_groups.append(replace(group, layer_names=layer_names))

            if not component_groups:
                continue
            self._zeroers.append(
                KVBlockZeroer(
                    device,
                    attn_groups_iter=component_groups,
                    kernel_block_sizes=kernel_block_sizes,
                    static_forward_context=component_context,
                    num_blocks=num_blocks,
                    runner_only_attn_layers=runner_only_attn_layers,
                )
            )

    def zero_block_ids(self, block_ids: list[int]) -> None:
        for zeroer in self._zeroers:
            zeroer.zero_block_ids(block_ids)

    def warmup(self, num_kv_blocks: int) -> None:
        for zeroer in self._zeroers:
            zeroer.warmup(num_kv_blocks)


# TODO(vllm-project/vllm-ascend#24634): Remove this entry and the surrounding
# C8 V-scale refill/zeroer workarounds once quant_flash_attn supports passing
# static per-channel layer.v_cache_scale directly instead of reading it from
# paged 6-D kv_cache[3] blocks.
@dataclass(slots=True)
class C8VScaleCacheEntry:
    """Per-layer C8_MXFP static V-scale source, paged cache view, and host copy."""

    value_scale: torch.Tensor
    value_scale_cache: torch.Tensor
    kernel_blocks_per_page: int
    value_scale_cpu: torch.Tensor


class C8KVBlockZeroer:
    """Zero recycled blocks via a delegate, then restore static C8 V scales.

    A decorator around any KVBlockZeroer (or None): the delegate clears the
    dynamic components, this class restores the checkpoint V-scale constants
    that hybrid page reuse may have overwritten. Composition instead of
    inheritance keeps the delegate swappable (re-wrapped on reinitialization,
    unwrapped on shutdown) and optional (restore-only when no zeroer exists).
    """

    def __init__(self, delegate: Any, entries: list[C8VScaleCacheEntry], fill: Callable) -> None:
        self.delegate = delegate
        self.entries = entries
        self.fill = fill

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)

    def warmup(self, num_kv_blocks: int) -> None:
        # The upstream warmup path forwards to the delegate when present.
        warmup = getattr(self.delegate, "warmup", None)
        if warmup is not None:
            warmup(num_kv_blocks)

    def zero_block_ids(self, block_ids: list[int]) -> None:
        if not block_ids:
            return
        # Validate the whole batch before any device write.
        for entry in self.entries:
            num_blocks = entry.value_scale_cache.shape[0] // entry.kernel_blocks_per_page
            for block_id in block_ids:
                if block_id < 0 or block_id >= num_blocks:
                    raise IndexError(f"C8 physical block ID out of range: {block_id}")
        if self.delegate is not None:
            self.delegate.zero_block_ids(block_ids)
        for entry in self.entries:
            ratio = entry.kernel_blocks_per_page
            for block_id in block_ids:
                start = block_id * ratio
                self.fill(entry.value_scale, entry.value_scale_cache[start : start + ratio])


if TYPE_CHECKING:
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@contextmanager
def torch_cuda_wrapper():
    try:
        torch.cuda.Event = torch.npu.Event
        torch.cuda.Stream = torch.npu.Stream
        torch.cuda.stream = torch.npu.stream
        torch.cuda.default_stream = torch.npu.default_stream
        torch.cuda.current_stream = torch.npu.current_stream
        torch.cuda.graph_pool_handle = torch.npu.graph_pool_handle
        torch.cuda.CUDAGraph = UpdatableGraph
        torch.cuda.graph = torch_npu_graph_wrapper
        torch.cuda.synchronize = torch.npu.synchronize
        torch.cuda.set_stream = torch.npu.set_stream
        torch.cuda.current_device = torch.npu.current_device
        torch.cuda.mem_get_info = torch.npu.mem_get_info
        # GPU V2 prefetch/offload calls this CUDA API during load_model.
        torch.cuda.is_current_stream_capturing = torch.npu.is_current_stream_capturing
        breakable_cudagraph.weak_ref_tensor = weak_ref_tensor
        breakable_cudagraph.weak_ref_tensors = weak_ref_tensors
        logger.info_once("Wrapping torch.cuda with torch.npu.")
        yield
    finally:
        pass


@contextmanager
def communicator_switch():
    import vllm.distributed.device_communicators.cuda_communicator

    from vllm_ascend.distributed.device_communicators.npu_communicator import NPUCommunicator

    CudaCommunicator = vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator
    vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator = NPUCommunicator
    logger.debug("Switched CudaCommunicator -> NPUCommunicator for graph capture.")

    try:
        yield
    finally:
        vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator = CudaCommunicator
        logger.debug("Restored CudaCommunicator after graph capture.")


@contextmanager
def torch_npu_graph_wrapper(*args, **kwargs):
    # MRV2-specific cleanup hook: intentionally reuse the graph context
    # manager's exit to weak-ref graph workspaces after each capture,
    # without adding another upstream monkey patch.
    enable_super_kernel = get_ascend_config().ascend_compilation_config.enable_super_kernel
    graph = args[0] if args else (kwargs.get("cuda_graph") or kwargs.get("graph"))
    try:
        with torch.npu.graph(*args, **kwargs), super_kernel_scope("full_model", enable_super_kernel):
            yield
        if enable_super_kernel and graph is not None:
            graph.super_kernel_optimize(
                optimize_options={
                    "dcci_after_kernel_end": [".*"],
                },
            )
            logger.info_once("Super kernel optimization is enabled for ACL graph capture.")
    finally:
        weak_ref_workspaces(get_graph_params())
        weak_ref_workspaces(get_draft_graph_params())


def prepare_v41_source_rope(runner: "NPUModelRunner") -> None:
    """Prepare V4.1 RoPE and stable PCP buffer owners before capture."""
    # Lazy imports avoid the model/cache registration cycle.
    from vllm_ascend.attention.context_parallel.dsa_v41_cp import AscendDSAV41PCPMetadataBuilder
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder

    pcp_builders = []
    for groups in runner.attn_groups:
        for attn_group in groups:
            for builder in attn_group.metadata_builders:
                if isinstance(builder, AscendDSAV41MetadataBuilder):
                    builder.prepare_source_rope()
                if isinstance(builder, AscendDSAV41PCPMetadataBuilder):
                    pcp_builders.append(builder)
    AscendDSAV41PCPMetadataBuilder.prepare_shared_buffers(pcp_builders)


def prepare_v41_dummy_ring_state(runner: "NPUModelRunner", num_reqs: int) -> None:
    """Assign live ring pages to dummy requests for V4.1 graph runs."""
    if ring_state_update_skipped():
        return
    for gid, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        if not is_circular_kv_cache_spec(get_group_layout(group)):
            continue
        if num_reqs >= runner.kv_cache_config.num_blocks:
            raise ValueError("Insufficient ring pages for dummy graph requests")
        forward_context = runner.compilation_config.static_forward_context
        block_table = runner.block_tables.input_block_tables[gid]
        block_table[:num_reqs, 0] = torch.arange(
            1,
            num_reqs + 1,
            dtype=block_table.dtype,
            device=block_table.device,
        )
        for name in group.layer_names:
            forward_context[name].kv_cache[0][1 : num_reqs + 1].zero_()


def _numpy_dtype(dtype: torch.dtype) -> np.dtype[Any]:
    """Map supported H2D staging torch dtypes to NumPy dtypes."""
    if dtype == torch.int32:
        return np.dtype(np.int32)
    if dtype == torch.int64:
        return np.dtype(np.int64)
    if dtype == torch.uint8:
        return np.dtype(np.uint8)
    if dtype == torch.bool:
        return np.dtype(np.bool_)
    if dtype == torch.float32:
        return np.dtype(np.float32)
    if dtype == torch.float16:
        return np.dtype(np.float16)
    raise ValueError(f"Unsupported H2D staging dtype: {dtype}")


@dataclass
class _H2DStagingSlot:
    host_slab: torch.Tensor
    host_np: np.ndarray
    device_slab: torch.Tensor
    dma_done_event: Any
    consumer_done_event: Any
    dma_done_pending: bool = False
    consumer_done_pending: bool = False
    needs_compute_stream_wait: bool = True
    used_on_h2d: bool = False

    @property
    def capacity(self) -> int:
        return int(self.host_slab.numel())


class AsyncH2DBatchStager:
    """Multi-buffered coalesced async H2D staging on a dedicated NPU copy stream.

    Packs multiple small host metadata arrays into one 256-byte-aligned pinned
    staging slab, transfers them in one async H2D DMA on ``h2d_stream`` to
    overlap with prior compute-stream execution, and coordinates cross-stream
    ordering exclusively through device-side events on the hot path.
    """

    ALIGNMENT = 256
    DEFAULT_SLAB_BYTES = 16384

    def __init__(
        self,
        device: torch.device,
        max_concurrency: int = 2,
        initial_capacity_bytes: int = DEFAULT_SLAB_BYTES,
    ) -> None:
        if not isinstance(max_concurrency, int) or isinstance(max_concurrency, bool) or max_concurrency < 1:
            raise ValueError(f"max_concurrency must be a positive int, got {max_concurrency!r}")
        if (
            not isinstance(initial_capacity_bytes, int)
            or isinstance(initial_capacity_bytes, bool)
            or initial_capacity_bytes < self.ALIGNMENT
        ):
            raise ValueError(
                f"initial_capacity_bytes must be an int >= {self.ALIGNMENT}, got {initial_capacity_bytes!r}"
            )
        # Lazy import breaks the worker.v2.utils <-> patch.worker import cycle
        # when callers import worker.v2.utils before patch.worker initializes.
        from vllm_ascend.patch.worker import patch_uva

        self._patch_uva = patch_uva
        self.device = device
        self.max_concurrency = max(2, max_concurrency)
        self._initial_capacity_bytes = initial_capacity_bytes
        self._pin_memory = is_pin_memory_available()
        self.h2d_stream = torch.npu.Stream(device=device)
        self._slots: list[_H2DStagingSlot] = [
            self._alloc_slot(initial_capacity_bytes) for _ in range(self.max_concurrency)
        ]
        # Pre-allocate a reusable consumer-event ring so active steps never
        # pay per-step aclrtCreateEvent allocation overhead on the hot path.
        self._consumer_event_ring: list[Any] = [torch.npu.Event() for _ in range(self.max_concurrency + 2)]
        self._consumer_event_recorded: list[bool] = [False] * len(self._consumer_event_ring)
        self._next_consumer_event = 0
        self._next_slot = 0
        self._step_active = False
        self._step_slots: list[int] = []
        self._step_uva_buffers: list[Any] = []
        self._step_uva_buffer_ids: set[int] = set()
        self._step_waited_events: set[int] = set()
        self._uva_batch_defer_stack: list[bool] = []
        self._batch_pending_uva_buffers: list[Any] = []
        self._tracked_uva_buffers: weakref.WeakSet[Any] = weakref.WeakSet()
        self._last_step_consumer_event: Any | None = None
        self._external_consumer_event: Any | None = None
        self._external_epoch = 0

    def is_active(self) -> bool:
        """Return True when this stager is bound to the current step context."""
        return self._patch_uva.get_active_h2d_stager() is self

    def _record_consumer_event(self, stream: Any) -> Any:
        idx = self._next_consumer_event
        self._next_consumer_event = (idx + 1) % len(self._consumer_event_ring)
        event = self._consumer_event_ring[idx]
        event.record(stream)
        self._consumer_event_recorded[idx] = True
        return event

    def _wait_h2d_on_event(self, event: Any) -> None:
        event_id = id(event)
        if event_id not in self._step_waited_events:
            self.h2d_stream.wait_event(event)
            self._step_waited_events.add(event_id)

    def _alloc_slot(self, capacity: int) -> _H2DStagingSlot:
        host_slab = torch.empty(capacity, dtype=torch.uint8, device="cpu", pin_memory=self._pin_memory)
        device_slab = torch.empty(capacity, dtype=torch.uint8, device=self.device)
        return _H2DStagingSlot(
            host_slab=host_slab,
            host_np=host_slab.numpy(),
            device_slab=device_slab,
            dma_done_event=torch.npu.Event(),
            consumer_done_event=torch.npu.Event(),
        )

    def _grow_slot(self, slot: _H2DStagingSlot, required_bytes: int) -> None:
        if slot.dma_done_pending:
            slot.dma_done_event.synchronize()
            slot.dma_done_pending = False
        if slot.consumer_done_pending:
            slot.consumer_done_event.synchronize()
            slot.consumer_done_pending = False
        if slot.used_on_h2d:
            slot.device_slab.record_stream(self.h2d_stream)
            slot.used_on_h2d = False
        new_capacity = max(self.ALIGNMENT, 1 << (required_bytes - 1).bit_length())
        new_host_slab = torch.empty(new_capacity, dtype=torch.uint8, device="cpu", pin_memory=self._pin_memory)
        new_device_slab = torch.empty(new_capacity, dtype=torch.uint8, device=self.device)
        slot.host_slab = new_host_slab
        slot.host_np = new_host_slab.numpy()
        slot.device_slab = new_device_slab
        slot.needs_compute_stream_wait = True

    def _acquire_slot(self, required_bytes: int) -> tuple[int, _H2DStagingSlot]:
        """Acquire a slot not live in the current step, expanding the pool on overflow."""
        num_slots = len(self._slots)
        for offset in range(num_slots):
            idx = (self._next_slot + offset) % num_slots
            if idx not in self._step_slots:
                self._next_slot = (idx + 1) % num_slots
                return idx, self._slots[idx]
        # Never overwrite an in-use slot from the same active step; grow the ring.
        new_cap = max(self._initial_capacity_bytes, self.ALIGNMENT, 1 << (required_bytes - 1).bit_length())
        new_slot = self._alloc_slot(new_cap)
        idx = len(self._slots)
        self._slots.append(new_slot)
        self._next_slot = 0
        return idx, new_slot

    @contextmanager
    def step_scope(self) -> Iterator[None]:
        """Activate this stager for one non-dummy, non-capture model step."""
        if self._step_active or self._step_slots or self._step_uva_buffers:
            self.retire_active_step()
        self._step_active = True
        token = self._patch_uva.set_active_h2d_stager(self)
        try:
            yield
        finally:
            self._patch_uva.reset_active_h2d_stager(token)

    @contextmanager
    def batch_uva_flushes(self) -> Iterator[None]:
        """Coalesce DMA event recording and compute_stream waits across UVA flushes."""
        self._uva_batch_defer_stack.append(True)
        try:
            yield
        finally:
            try:
                self.flush_batched_uva()
            finally:
                self._uva_batch_defer_stack.pop()

    def flush_batched_uva(
        self,
        *,
        compute_stream: Any | None = None,
        end_defer: bool = False,
    ) -> None:
        """Record one DMA event and one compute_stream wait for deferred UVA flushes."""
        if end_defer and self._uva_batch_defer_stack:
            self._uva_batch_defer_stack[-1] = False
        pending = self._batch_pending_uva_buffers
        if not pending:
            return
        last_buf = pending[-1]
        dma_event = getattr(last_buf, "_owned_dma_event", None)
        if dma_event is None:
            dma_event = torch.npu.Event()
            last_buf._owned_dma_event = dma_event
        dma_event.record(self.h2d_stream)
        for buf in pending:
            buf._dma_done_event = dma_event
            buf._dma_done_pending = True
            buf._dma_deferred = False
        pending.clear()
        if compute_stream is None:
            compute_stream = torch.npu.current_stream()
        compute_stream.wait_event(dma_event)

    def on_pool_slot_rotate_away(self, buf: Any) -> None:
        """Update a rotating-out pool slot's fence if later steps could have read it."""
        if id(buf) in self._step_uva_buffer_ids:
            return
        if self._last_step_consumer_event is not None:
            buf._consumer_done_event = self._last_step_consumer_event
        elif self._external_epoch > getattr(buf, "_last_external_epoch", 0):
            buf._needs_compute_stream_wait = True

    def mark_external_compute_step(self, *, capturing: bool = False, record_event: bool = True) -> None:
        """Fence subsequent async H2D writes after a non-ZOS/dummy/capture compute step."""
        self._step_waited_events.clear()
        if capturing or not record_event:
            if capturing or self._tracked_uva_buffers:
                self._external_epoch += 1
                self._external_consumer_event = None
                self._last_step_consumer_event = None
            return
        self._external_epoch += 1
        ext_event = self._record_consumer_event(torch.npu.current_stream())
        self._external_consumer_event = ext_event
        self._last_step_consumer_event = ext_event

    def stage_arrays(
        self,
        arrays: Sequence[np.ndarray],
        dtypes: Sequence[torch.dtype],
    ) -> list[torch.Tensor]:
        """Pack host arrays into one aligned DMA on ``h2d_stream`` and return device views."""
        if len(arrays) != len(dtypes):
            raise ValueError(f"arrays/dtypes length mismatch: {len(arrays)} vs {len(dtypes)}")
        if not arrays:
            return []

        contiguous: list[np.ndarray] = []
        offsets: list[int] = []
        byte_sizes: list[int] = []
        total_bytes = 0
        for arr, dtype in zip(arrays, dtypes):
            c_arr = np.ascontiguousarray(arr, dtype=_numpy_dtype(dtype))
            contiguous.append(c_arr)
            nbytes = int(c_arr.nbytes)
            byte_sizes.append(nbytes)
            if nbytes == 0:
                offsets.append(0)
                continue
            offsets.append(total_bytes)
            total_bytes = ((total_bytes + nbytes + self.ALIGNMENT - 1) // self.ALIGNMENT) * self.ALIGNMENT

        if total_bytes == 0:
            return [
                torch.empty(c_arr.shape, dtype=dtype, device=self.device) for c_arr, dtype in zip(contiguous, dtypes)
            ]

        slot_idx, slot = self._acquire_slot(total_bytes)

        # Wait only for the prior DMA reading this host slab (not prior compute).
        if slot.dma_done_pending:
            slot.dma_done_event.synchronize()
            slot.dma_done_pending = False
        if total_bytes > slot.capacity:
            self._grow_slot(slot, total_bytes)

        for c_arr, offset, nbytes in zip(contiguous, offsets, byte_sizes):
            if nbytes:
                slot.host_np[offset : offset + nbytes] = c_arr.view(np.uint8).reshape(-1)

        compute_stream = torch.npu.current_stream()
        # Newly allocated/grown device slabs come from compute_stream's caching
        # allocator; fence once on first use, then use device events in steady state.
        if slot.needs_compute_stream_wait:
            self.h2d_stream.wait_stream(compute_stream)
            slot.needs_compute_stream_wait = False
        elif slot.consumer_done_pending:
            self._wait_h2d_on_event(slot.consumer_done_event)

        with torch.npu.stream(self.h2d_stream):
            slot.device_slab[:total_bytes].copy_(slot.host_slab[:total_bytes], non_blocking=True)
            slot.dma_done_event.record(self.h2d_stream)
        slot.used_on_h2d = True
        slot.dma_done_pending = True

        compute_stream.wait_event(slot.dma_done_event)
        self._step_slots.append(slot_idx)

        outputs: list[torch.Tensor] = []
        for c_arr, dtype, offset, nbytes in zip(contiguous, dtypes, offsets, byte_sizes):
            if nbytes == 0:
                outputs.append(torch.empty(c_arr.shape, dtype=dtype, device=self.device))
            else:
                outputs.append(slot.device_slab[offset : offset + nbytes].view(dtype).view(c_arr.shape))
        return outputs

    def sync_uva_buffer(self, buf: Any, prefix_end: int, dirty_rows: list[int]) -> None:
        """Offload a non-UVA ``UvaBufferWrapper`` flush onto ``h2d_stream``."""
        if not prefix_end and not dirty_rows:
            return
        if getattr(buf, "_pending_dma_src", None) is not None and getattr(buf, "_dma_done_pending", False):
            buf._wait_for_pending_dma()
        compute_stream = torch.npu.current_stream()

        buf_id = id(buf)
        in_pool = getattr(buf, "_in_pool", False)
        needs_compute_wait = getattr(buf, "_needs_compute_stream_wait", False)
        buf_ext_epoch = getattr(buf, "_last_external_epoch", 0)
        if buf_id in self._step_uva_buffer_ids or not in_pool or needs_compute_wait:
            self.h2d_stream.wait_stream(compute_stream)
            buf._needs_compute_stream_wait = False
            buf._last_external_epoch = self._external_epoch
        else:
            if buf_ext_epoch < self._external_epoch:
                if self._external_consumer_event is not None:
                    self._wait_h2d_on_event(self._external_consumer_event)
                else:
                    self.h2d_stream.wait_stream(compute_stream)
                buf._last_external_epoch = self._external_epoch
            consumer_event = getattr(buf, "_consumer_done_event", None)
            if consumer_event is not None and consumer_event is not self._external_consumer_event:
                self._wait_h2d_on_event(consumer_event)

        int64_storage = self._patch_uva._int64_storage
        defer = bool(self._uva_batch_defer_stack) and self._uva_batch_defer_stack[-1]
        is_sparse = bool(dirty_rows) and (dirty_rows[-1] - dirty_rows[0] != len(dirty_rows) - 1)
        will_defer = defer and not is_sparse and buf_id not in self._step_uva_buffer_ids

        dma_event: Any | None = None
        if not will_defer and not self._batch_pending_uva_buffers:
            dma_event = getattr(buf, "_owned_dma_event", None)
            if dma_event is None:
                dma_event = torch.npu.Event()
                buf._owned_dma_event = dma_event

        sparse_copied: torch.Tensor | None = None
        sparse_src: torch.Tensor | None = None
        with torch.npu.stream(self.h2d_stream):
            if not in_pool:
                buf._uva.record_stream(self.h2d_stream)
            if prefix_end:
                int64_storage(buf._uva[:prefix_end]).copy_(int64_storage(buf._cpu[:prefix_end]), non_blocking=True)
            if dirty_rows:
                n_dirty = len(dirty_rows)
                start_row = dirty_rows[0]
                if not is_sparse:
                    int64_storage(buf._uva[start_row : start_row + n_dirty]).copy_(
                        int64_storage(buf._cpu[start_row : start_row + n_dirty]), non_blocking=True
                    )
                else:
                    sparse_src = buf._cpu[dirty_rows].pin_memory()
                    sparse_copied = int64_storage(sparse_src).to(device=buf._uva.device, non_blocking=True)
                    sparse_copied.record_stream(compute_stream)
            if dma_event is not None:
                dma_event.record(self.h2d_stream)
        buf._h2d_stream = self.h2d_stream
        buf._pending_dma_src = sparse_src
        buf._dma_done_pending = True

        if will_defer:
            buf._dma_deferred = True
            self._batch_pending_uva_buffers.append(buf)
        elif dma_event is not None:
            buf._dma_deferred = False
            buf._dma_done_event = dma_event
            compute_stream.wait_event(dma_event)
        else:
            buf._dma_deferred = True
            self._batch_pending_uva_buffers.append(buf)
            self.flush_batched_uva(compute_stream=compute_stream)

        if sparse_copied is not None:
            # Keep h2d_stream DMA-only by scattering indexed rows on compute_stream.
            int64_storage(buf._uva)[dirty_rows] = sparse_copied

        self._tracked_uva_buffers.add(buf)
        if buf_id not in self._step_uva_buffer_ids:
            self._step_uva_buffer_ids.add(buf_id)
            self._step_uva_buffers.append(buf)

    def retire_active_step(self) -> None:
        """Record compute-stream consumer fences for all buffers used by the active step."""
        if self._batch_pending_uva_buffers:
            self.flush_batched_uva()
        if not self._step_active and not self._step_slots and not self._step_uva_buffers:
            return
        self._step_waited_events.clear()
        if not self._step_slots and not self._step_uva_buffers:
            # Idle / FULL-decode step performed no async H2D staging or UVA
            # offload; retire at zero event cost and advance untracked epoch
            # so previously tracked pool slots fall back to a safe fence.
            self._step_active = False
            if self._tracked_uva_buffers:
                self._external_epoch += 1
                self._external_consumer_event = None
                self._last_step_consumer_event = None
            return
        compute_stream = torch.npu.current_stream()
        for slot_idx in self._step_slots:
            slot = self._slots[slot_idx]
            slot.consumer_done_event.record(compute_stream)
            slot.consumer_done_pending = True
        if self._step_uva_buffers or self._tracked_uva_buffers:
            step_consumer_event = self._record_consumer_event(compute_stream)
            self._last_step_consumer_event = step_consumer_event
            for buf in self._step_uva_buffers:
                buf._consumer_done_event = step_consumer_event
        self._step_active = False
        self._step_slots.clear()
        self._step_uva_buffers.clear()
        self._step_uva_buffer_ids.clear()

    def close(self) -> None:
        """Retire pending DMAs and consumer fences before releasing staged buffers."""
        if self._batch_pending_uva_buffers:
            self.flush_batched_uva()
        for slot in self._slots:
            if slot.dma_done_pending:
                slot.dma_done_event.synchronize()
                slot.dma_done_pending = False
            if slot.consumer_done_pending:
                slot.consumer_done_event.synchronize()
                slot.consumer_done_pending = False
            if slot.used_on_h2d:
                slot.device_slab.record_stream(self.h2d_stream)
                slot.used_on_h2d = False
        for idx, event in enumerate(self._consumer_event_ring):
            if self._consumer_event_recorded[idx]:
                event.synchronize()
                self._consumer_event_recorded[idx] = False
        for buf in list(self._tracked_uva_buffers):
            wait_dma = getattr(buf, "_wait_for_pending_dma", None)
            if wait_dma is not None:
                wait_dma()
            if not getattr(buf, "_use_real_uva", False):
                uva = getattr(buf, "_uva", None)
                if uva is not None:
                    uva.record_stream(self.h2d_stream)
        self._step_active = False
        self._step_slots.clear()
        self._step_uva_buffers.clear()
        self._step_uva_buffer_ids.clear()
        self._step_waited_events.clear()
        self._uva_batch_defer_stack.clear()
        self._batch_pending_uva_buffers.clear()
        self._tracked_uva_buffers.clear()
        self._last_step_consumer_event = None
        self._external_consumer_event = None
        self._slots.clear()
        self._consumer_event_ring.clear()
        self._consumer_event_recorded.clear()
