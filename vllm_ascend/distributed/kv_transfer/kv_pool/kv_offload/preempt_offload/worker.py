# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side handler for Ascend PreemptOffloadConnector."""

import ctypes
import math
import sys
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, ClassVar

import torch
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    MambaSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.metadata import (
    MambaConvLoadMeta,
    PreemptOffloadMetadata,
    PreemptOffloadWorkerMetadata,
)
from vllm_ascend.utils import get_kv_cache_tensor_layers, vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


@dataclass(frozen=True)
class MambaConvCacheBinding:
    """One physical Conv-state tensor requiring resume-time correction."""

    state_shape: tuple[int, int]
    state_dtype: torch.dtype


@dataclass(frozen=True)
class _AclHostRuntime:
    """Thin wrapper around CANN's exact-size host allocation entry points."""

    malloc_host: Callable[[int], int]
    free_host: Callable[[int], int]

    _lock: ClassVar[Lock] = Lock()
    _instance: ClassVar["_AclHostRuntime | None"] = None
    _loaded: ClassVar[bool] = False


def _get_acl_host_runtime() -> _AclHostRuntime | None:
    """Lazily resolve aclrtMallocHost / aclrtFreeHost from libascendcl.so."""
    with _AclHostRuntime._lock:
        if _AclHostRuntime._loaded:
            return _AclHostRuntime._instance
        _AclHostRuntime._loaded = True
        try:
            lib = ctypes.CDLL("libascendcl.so")
            c_malloc = lib.aclrtMallocHost
            c_malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            c_malloc.restype = ctypes.c_int
            c_free = lib.aclrtFreeHost
            c_free.argtypes = [ctypes.c_void_p]
            c_free.restype = ctypes.c_int
        except (OSError, AttributeError):
            logger.debug(
                "libascendcl.so aclrtMallocHost/aclrtFreeHost unavailable; "
                "PreemptOffload will fall back to PyTorch pin_memory",
                exc_info=True,
            )
            _AclHostRuntime._instance = None
            return None

        def _malloc_host(num_bytes: int) -> int:
            ptr = ctypes.c_void_p()
            rc = int(c_malloc(ctypes.byref(ptr), ctypes.c_size_t(num_bytes)))
            if rc != 0 or not ptr.value:
                raise RuntimeError(f"aclrtMallocHost(size={num_bytes}) failed with error code {rc}")
            return int(ptr.value)

        def _free_host(addr: int) -> int:
            return int(c_free(ctypes.c_void_p(addr)))

        _AclHostRuntime._instance = _AclHostRuntime(malloc_host=_malloc_host, free_host=_free_host)
        return _AclHostRuntime._instance


def _free_exact_pinned_ptr(
    addr: int,
    free_host: Callable[[int], int],
    _is_finalizing: Callable[[], bool] | None = sys.is_finalizing,
    _logger=logger,
) -> None:
    """Release one exact-size ACL pinned host allocation safely."""
    try:
        rc = int(free_host(addr))
    except Exception:
        if (_is_finalizing is None or not _is_finalizing()) and _logger is not None:
            _logger.warning("aclrtFreeHost(0x%x) raised during release", addr, exc_info=True)
        return
    if rc != 0 and (_is_finalizing is None or not _is_finalizing()) and _logger is not None:
        _logger.warning("aclrtFreeHost(0x%x) failed with error code %d", addr, rc)


class _ExactPinnedHostBuffer:
    """Own one exact-size aclrtMallocHost allocation backing a CPU tensor."""

    def __init__(
        self,
        runtime: _AclHostRuntime,
        num_bytes: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ):
        if num_bytes <= 0:
            raise ValueError(f"Exact pinned host buffer must be non-empty, got {num_bytes}")
        self._free_host = runtime.free_host
        self.nbytes = int(num_bytes)
        self._buffer = None
        self._finalizer: weakref.finalize | None = None
        self._released = False
        self._addr = int(runtime.malloc_host(num_bytes))
        if self._addr == 0:
            raise RuntimeError(f"aclrtMallocHost(size={num_bytes}) returned a NULL pointer")
        self._finalizer = weakref.finalize(self, _free_exact_pinned_ptr, self._addr, self._free_host)
        self.tensor: torch.Tensor | None = None
        try:
            self._buffer = (ctypes.c_char * num_bytes).from_address(self._addr)
            tensor = torch.frombuffer(self._buffer, dtype=dtype).view(shape)
            # Keep the backing buffer alive as long as the tensor is alive.
            tensor._backing_buffer = self  # type: ignore[attr-defined]
            # Keep the previous torch.zeros() initialization semantics.
            tensor.zero_()
            self.tensor = tensor
        except Exception:
            try:
                self.release()
            except Exception:
                logger.warning(
                    "Failed to release an exact pinned host buffer during construction rollback; "
                    "ownership preserved for finalizer retry.",
                    exc_info=True,
                )
            raise

    def release(self) -> bool:
        """Free the ACL host buffer once, raising if aclrtFreeHost fails.

        Repeated calls after a successful release are no-ops. On failure the
        allocation address and ownership references are kept intact so the
        caller can retry instead of dropping a live pinned allocation.
        """
        if self._released:
            return False
        try:
            rc = int(self._free_host(self._addr))
        except Exception as exc:
            raise RuntimeError(f"aclrtFreeHost(0x{self._addr:x}) raised during release") from exc
        if rc != 0:
            raise RuntimeError(f"aclrtFreeHost(0x{self._addr:x}) failed with error code {rc}")
        self._released = True
        finalizer = self._finalizer
        if finalizer is not None and finalizer.alive:
            finalizer.detach()
        self._finalizer = None
        self.tensor = None
        self._buffer = None
        self._addr = 0
        return True


class PreemptOffloadWorker:
    """Worker-side handler for recompute CPU/NPU KV cache transfers."""

    num_gpu_blocks: int
    block_size_scale: dict[str, int]

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig | None",
        cpu_capacity_bytes: int | None,
        offload_host_memory_ratio: float = 1,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.cpu_capacity_bytes = cpu_capacity_bytes
        self.offload_host_memory_ratio = offload_host_memory_ratio
        self.num_spec_tokens = (
            vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        )

        self.gpu_kv_caches: dict[str, torch.Tensor] | None = None
        self.cpu_kv_caches: dict[str, torch.Tensor] | None = None
        self._host_buffers: list[_ExactPinnedHostBuffer] = []
        self._shutdown = False
        self.device: torch.device | None = None
        self.num_cpu_blocks: int = 0
        self.mamba_conv_cache_bindings: dict[str, MambaConvCacheBinding] = {}

        self.load_stream: torch.npu.Stream | None = None
        self.store_stream: torch.npu.Stream | None = None

        self._load_events: list[tuple[int, torch.npu.Event]] = []
        self._load_hwm: int = -1

        self._connector_metadata: PreemptOffloadMetadata | None = None
        self._pending_load_event_indices: set[int] = set()
        self._submitted_load_event_indices: set[int] = set()
        self._submitted_store_event_indices: set[int] = set()
        self._completed_store_events: dict[int, int] = {}
        self._load_stream_waited = False

    def register_kv_caches(
        self,
        kv_caches: dict[
            str,
            torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
        ],
    ) -> None:
        """Register KV caches and initialize CPU/NPU transfer resources."""
        if not kv_caches:
            logger.warning("No KV caches to offload.")
            return

        any_tensor = next(iter(kv_caches.values()))
        if isinstance(any_tensor, (tuple, list)):
            any_tensor = any_tensor[0]
        self.device = any_tensor.device

        assert self.kv_cache_config is not None
        self.num_gpu_blocks = self.kv_cache_config.num_blocks
        self.block_size_scale = {}

        scheduler_gpu_kv_cache_tensors = []
        for t in self.kv_cache_config.kv_cache_tensors:
            if get_kv_cache_tensor_layers(t):
                scheduler_gpu_kv_cache_tensors.append(t)
        scheduler_gpu_total_bytes = sum(t.size for t in scheduler_gpu_kv_cache_tensors)
        if self.cpu_capacity_bytes is None:
            scheduler_num_cpu_blocks = max(1, int(self.offload_host_memory_ratio * self.num_gpu_blocks))
        else:
            scheduler_num_cpu_blocks = max(
                1,
                self.num_gpu_blocks * self.cpu_capacity_bytes // scheduler_gpu_total_bytes,
            )

        mamba_layers: dict[str, MambaSpec] = {}
        for group in self.kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                layer_spec = get_group_layout(group)
                if isinstance(layer_spec, UniformTypeKVCacheSpecs):
                    layer_spec = layer_spec.kv_cache_specs[layer_name]
                if isinstance(layer_spec, MambaSpec):
                    mamba_layers[layer_name] = layer_spec

        unique_gpu_caches: dict[str, torch.Tensor] = {}
        cache_name_by_ptr: dict[int, str] = {}
        mamba_cache_name_by_view: dict[tuple[int, torch.Size, tuple[int, ...], torch.dtype, bool], str] = {}
        cache_name_max_size: dict[int, int] = {}
        for layer_name, layer_tensor in kv_caches.items():
            states = list(enumerate(layer_tensor)) if isinstance(layer_tensor, (tuple, list)) else [(0, layer_tensor)]
            for state_idx, single_tensor in states:
                logical_name = f"{layer_name}.{state_idx}" if isinstance(layer_tensor, (tuple, list)) else layer_name
                if single_tensor.numel() == 0:
                    continue
                mamba_spec = mamba_layers.get(layer_name)
                ptr = single_tensor.data_ptr()
                layer_tensor_scale = single_tensor.shape[0] // self.num_gpu_blocks
                # One tensor row is a kernel block; scale counts rows per logical block.
                layer_tensor_size = single_tensor.element_size() * single_tensor[0].numel() * layer_tensor_scale
                if mamba_spec is not None:
                    # Deduplicate identical Mamba states without merging them
                    # with attention views or mixing Conv and recurrent states.
                    view_key = (
                        ptr,
                        single_tensor.shape,
                        single_tensor.stride(),
                        single_tensor.dtype,
                        self._is_conv_state(mamba_spec, state_idx),
                    )
                    cache_name = mamba_cache_name_by_view.get(view_key)
                    if cache_name is None:
                        cache_name = logical_name
                        mamba_cache_name_by_view[view_key] = cache_name
                        unique_gpu_caches[cache_name] = single_tensor.view(single_tensor.shape[0], -1)
                        self.block_size_scale[cache_name] = layer_tensor_scale
                else:
                    cache_name = cache_name_by_ptr.get(ptr)
                    if cache_name is None:
                        cache_name = logical_name
                        cache_name_by_ptr[ptr] = cache_name
                    if ptr not in cache_name_max_size or layer_tensor_size > cache_name_max_size[ptr]:
                        unique_gpu_caches[cache_name] = single_tensor.view(single_tensor.shape[0], -1)
                        self.block_size_scale[cache_name] = layer_tensor_scale
                        cache_name_max_size[ptr] = layer_tensor_size

                if mamba_spec is None or not self._is_conv_state(mamba_spec, state_idx):
                    continue

                state_shape = tuple(single_tensor.shape[1:])
                expected_shape = tuple(mamba_spec.shapes[state_idx])
                if len(state_shape) != 2 or state_shape != expected_shape:
                    raise RuntimeError(
                        "Unexpected Ascend Mamba Conv cache shape: "
                        f"layer={layer_name}, actual={state_shape}, "
                        f"expected={expected_shape}."
                    )
                if self.block_size_scale[cache_name] != 1:
                    raise RuntimeError(
                        "Mamba Conv cache must have one physical row per cache block: "
                        f"tensor={cache_name}, scale={self.block_size_scale[cache_name]}."
                    )

                binding = MambaConvCacheBinding(
                    state_shape=(state_shape[0], state_shape[1]),
                    state_dtype=single_tensor.dtype,
                )
                existing = self.mamba_conv_cache_bindings.get(cache_name)
                if existing is None:
                    self.mamba_conv_cache_bindings[cache_name] = binding
                elif existing != binding:
                    raise RuntimeError(
                        "Aliased Mamba Conv views must have identical shape and dtype: "
                        f"tensor={cache_name}, first={existing}, alias={binding}."
                    )

        per_tensor_bytes_per_block = [tensor.shape[-1] * tensor.element_size() for tensor in unique_gpu_caches.values()]
        total_bytes_per_block = sum(per_tensor_bytes_per_block)
        if self.cpu_capacity_bytes is None:
            self.num_cpu_blocks = scheduler_num_cpu_blocks
        else:
            self.num_cpu_blocks = max(1, self.cpu_capacity_bytes // total_bytes_per_block)
        if self.num_cpu_blocks != scheduler_num_cpu_blocks:
            self.num_cpu_blocks = scheduler_num_cpu_blocks
            logger.warning(
                "PreemptOffloadScheduler has different num_blocks: %d,"
                "worker-side num_block is set to %d to align with scheduler.",
                scheduler_num_cpu_blocks,
                scheduler_num_cpu_blocks,
            )

        old_buffers = getattr(self, "_host_buffers", None) or []
        self._host_buffers = []
        self.cpu_kv_caches = None
        self.gpu_kv_caches = None
        if old_buffers:
            _, _, failed_buffers = self._release_host_buffers(old_buffers)
            if failed_buffers:
                self._host_buffers = failed_buffers
                raise RuntimeError(
                    f"Failed to release {len(failed_buffers)}/{len(old_buffers)} previous PreemptOffload "
                    "exact pinned host buffers; keeping ownership and aborting re-registration."
                )
        self.gpu_kv_caches = unique_gpu_caches
        self.cpu_kv_caches = self._allocate_cpu_kv_caches(unique_gpu_caches)

        self.load_stream = torch.npu.Stream()
        self.store_stream = torch.npu.Stream()

        logger.info(
            "PreemptOffloadWorker scaffold registered %d unique KV tensors "
            "(%d Mamba Conv tensors), allocating %d CPU blocks (%.2f GB).",
            len(unique_gpu_caches),
            len(self.mamba_conv_cache_bindings),
            self.num_cpu_blocks,
            (self.num_cpu_blocks * total_bytes_per_block) / (1024**3),
        )

    def _allocate_cpu_kv_caches(
        self,
        unique_gpu_caches: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        cpu_shapes = {
            name: (self.num_cpu_blocks * self.block_size_scale[name],) + gpu_tensor.shape[1:]
            for name, gpu_tensor in unique_gpu_caches.items()
        }
        runtime = _get_acl_host_runtime()
        if runtime is not None:
            host_buffers: list[_ExactPinnedHostBuffer] = []
            cpu_kv_caches: dict[str, torch.Tensor] = {}
            try:
                for name, gpu_tensor in unique_gpu_caches.items():
                    cpu_shape = cpu_shapes[name]
                    num_bytes = math.prod(cpu_shape) * gpu_tensor.element_size()
                    host_buffer = _ExactPinnedHostBuffer(runtime, num_bytes, cpu_shape, gpu_tensor.dtype)
                    host_buffers.append(host_buffer)
                    assert host_buffer.tensor is not None
                    cpu_kv_caches[name] = host_buffer.tensor
                self._host_buffers = host_buffers
                logger.info(
                    "Allocated %d exact-size pinned host buffers (%.2f GB) for PreemptOffload CPU KV caches.",
                    len(host_buffers),
                    sum(buffer.nbytes for buffer in host_buffers) / (1024**3),
                )
                return cpu_kv_caches
            except Exception:
                logger.warning(
                    "Exact aclrtMallocHost allocation failed for PreemptOffload CPU KV caches; "
                    "releasing %d partial allocation(s) and falling back to torch pin_memory.",
                    len(host_buffers),
                    exc_info=True,
                )
                _, _, failed_buffers = self._release_host_buffers(host_buffers)
                host_buffers.clear()
                cpu_kv_caches.clear()
                if failed_buffers:
                    self._host_buffers = failed_buffers
                    logger.warning(
                        "Retained %d partial exact pinned host buffer(s) after aclrtFreeHost failure; "
                        "ownership preserved for retry.",
                        len(failed_buffers),
                    )
        else:
            logger.warning(
                "aclrtMallocHost/aclrtFreeHost unavailable; "
                "falling back to torch.zeros(..., pin_memory=True) for PreemptOffload CPU KV caches."
            )
        return self._allocate_torch_cpu_kv_caches(unique_gpu_caches, cpu_shapes)

    @staticmethod
    def _allocate_torch_cpu_kv_caches(
        unique_gpu_caches: dict[str, torch.Tensor],
        cpu_shapes: dict[str, tuple[int, ...]],
    ) -> dict[str, torch.Tensor]:
        return {
            name: torch.zeros(
                cpu_shapes[name],
                dtype=gpu_tensor.dtype,
                pin_memory=True,
                device="cpu",
            )
            for name, gpu_tensor in unique_gpu_caches.items()
        }

    @staticmethod
    def _is_conv_state(spec: MambaSpec, state_idx: int) -> bool:
        if spec.mamba_type == MambaAttentionBackendEnum.LINEAR:
            return False
        if spec.mamba_type == MambaAttentionBackendEnum.SHORT_CONV:
            return True
        if (vllm_version_is("0.34.0") and spec.mamba_type == MambaAttentionBackendEnum.MAMBA1) or spec.mamba_type in (
            MambaAttentionBackendEnum.MAMBA2,
            MambaAttentionBackendEnum.GDN_ATTN,
        ):
            return state_idx == 0
        raise ValueError(f"Preempt offload cannot determine Mamba state semantics for backend {spec.mamba_type}.")

    def bind_connector_metadata(self, metadata: PreemptOffloadMetadata) -> None:
        self._connector_metadata = metadata
        self._load_stream_waited = False
        if metadata.preempt_load_event >= 0:
            self._pending_load_event_indices.add(metadata.preempt_load_event)

    def clear_connector_metadata(self) -> None:
        """Clear metadata after the model runner finishes the current step."""
        if self._connector_metadata is not None:
            self._submitted_store_event_indices.discard(self._connector_metadata.preempt_store_event)
        self._connector_metadata = None

    def handle_preemptions(
        self,
        kv_connector_metadata: PreemptOffloadMetadata,
    ) -> None:
        """Save preempted blocks before input preparation can overwrite them."""
        if kv_connector_metadata.need_flush:
            self._flush_and_sync_all()

        store_event = kv_connector_metadata.preempt_store_event
        if store_event in self._submitted_store_event_indices:
            return

        # The scheduler may immediately reuse preempted block IDs in this same
        # step. This blocking D2H must therefore run before _update_states()
        # processes new_block_ids_to_zero and before model forward writes KV.
        self._submit_transfer(
            kv_connector_metadata.preempt_store_gpu_blocks,
            kv_connector_metadata.preempt_store_cpu_blocks,
            store_event,
            is_store=True,
            sync=True,
        )
        if store_event >= 0:
            self._submitted_store_event_indices.add(store_event)

    def start_load_kv(self) -> None:
        """Submit pre-forward recompute H2D transfers."""
        metadata = self._connector_metadata
        if metadata is None:
            return

        self._submit_transfer(
            metadata.preempt_load_cpu_blocks,
            metadata.preempt_load_gpu_blocks,
            metadata.preempt_load_event,
            is_store=False,
            sync=True,
            mamba_conv_loads=metadata.preempt_load_mamba_conv,
        )

    def wait_for_layer_load(self) -> None:
        """Make the current forward stream wait for the recompute H2D copy."""
        if self._load_stream_waited or self.load_stream is None:
            return
        metadata = self._connector_metadata
        if metadata is None or metadata.preempt_load_event < 0:
            return
        torch.npu.current_stream().wait_stream(self.load_stream)
        self._load_stream_waited = True

    def _flush_and_sync_all(self) -> None:
        """Synchronize all in-flight transfer events."""
        for event_idx, event in self._load_events:
            event.synchronize()
            self._load_hwm = event_idx
        self._load_events.clear()
        self._submitted_load_event_indices.clear()

    def _poll_load_events(self) -> int:
        """Return the highest completed H2D event index."""
        events = self._load_events
        hwm = self._load_hwm

        while events:
            event_idx, event = events[0]
            if not event.query():
                break
            hwm = event_idx
            events.pop(0)

        self._load_hwm = hwm
        return hwm

    def _submit_transfer(
        self,
        src_block_ids: list[int],
        dst_block_ids: list[int],
        event_idx: int,
        is_store: bool,
        sync: bool = False,
        mamba_conv_loads: list[MambaConvLoadMeta] | None = None,
    ) -> None:
        """Submit a CPU<->NPU block copy and record a completion event."""
        if event_idx < 0:
            return
        if not is_store and event_idx in self._submitted_load_event_indices:
            return
        if not is_store:
            self._submitted_load_event_indices.add(event_idx)

        if not src_block_ids and not mamba_conv_loads:
            if is_store:
                self._completed_store_events[event_idx] = 1
            else:
                self._load_hwm = max(self._load_hwm, event_idx)
            return

        assert len(src_block_ids) == len(dst_block_ids)
        assert self.gpu_kv_caches is not None
        assert self.cpu_kv_caches is not None

        stream = self.store_stream if is_store else self.load_stream
        assert stream is not None
        torch.npu.synchronize()

        with torch.npu.stream(stream):
            for src_block_id, dst_block_id in zip(src_block_ids, dst_block_ids):
                for name, gpu_tensor in self.gpu_kv_caches.items():
                    cpu_tensor = self.cpu_kv_caches[name]
                    tensor_block_size_scale = self.block_size_scale[name]
                    if is_store:
                        # TODO: Replace this D2H torch copy with the NPU copy
                        # backend dedicated kernel.
                        if tensor_block_size_scale > 1:
                            cpu_tensor[
                                dst_block_id * tensor_block_size_scale : (dst_block_id + 1) * tensor_block_size_scale
                            ].copy_(
                                gpu_tensor[
                                    src_block_id * tensor_block_size_scale : (src_block_id + 1)
                                    * tensor_block_size_scale
                                ],
                                non_blocking=True,
                            )
                        else:
                            cpu_tensor[dst_block_id].copy_(
                                gpu_tensor[src_block_id],
                                non_blocking=True,
                            )
                    else:
                        # TODO: Replace this H2D torch copy with the NPU copy
                        # backend dedicated kernel.
                        if tensor_block_size_scale > 1:
                            gpu_tensor[
                                dst_block_id * tensor_block_size_scale : (dst_block_id + 1) * tensor_block_size_scale
                            ].copy_(
                                cpu_tensor[
                                    src_block_id * tensor_block_size_scale : (src_block_id + 1)
                                    * tensor_block_size_scale
                                ],
                                non_blocking=True,
                            )
                        else:
                            gpu_tensor[dst_block_id].copy_(
                                cpu_tensor[src_block_id],
                                non_blocking=True,
                            )
            if not is_store:
                self._copy_mamba_conv_loads(mamba_conv_loads or [])
            event = torch.npu.Event()
            event.record(stream)

        if sync:
            event.synchronize()
            if is_store:
                self._completed_store_events[event_idx] = 1
            else:
                self._load_hwm = max(self._load_hwm, event_idx)
            return

        assert not is_store
        self._load_events.append((event_idx, event))

    def _copy_mamba_conv_loads(
        self,
        loads: list[MambaConvLoadMeta],
    ) -> None:
        """Correct Conv state without changing the normal SSM block restore."""
        assert self.gpu_kv_caches is not None
        assert self.cpu_kv_caches is not None

        if loads and not self.mamba_conv_cache_bindings:
            raise RuntimeError("No registered Mamba Conv cache tensors for preempt H2D.")

        for load in loads:
            for name, binding in self.mamba_conv_cache_bindings.items():
                gpu_state = (
                    self.gpu_kv_caches[name][load.gpu_block_id].view(binding.state_dtype).view(binding.state_shape)
                )
                cpu_state = (
                    self.cpu_kv_caches[name][load.cpu_block_id].view(binding.state_dtype).view(binding.state_shape)
                )

                conv_width = binding.state_shape[0]
                # The first ``conv_width - num_spec_tokens`` rows are the
                # causal-conv history consumed as the next initial state. The
                # remaining rows are speculative working slots. Restoring
                # those slots is both unnecessary and incorrect: with async
                # scheduling they can still contain rejected candidates from
                # the offloaded iteration.
                num_dst_tokens = conv_width - self.num_spec_tokens
                if load.source_offset < 0 or num_dst_tokens <= 0 or load.source_offset + num_dst_tokens > conv_width:
                    raise RuntimeError(
                        "Invalid Mamba Conv restore range: "
                        f"tensor={name}, source_offset={load.source_offset}, "
                        f"width={conv_width}."
                    )
                gpu_state[:num_dst_tokens].copy_(
                    cpu_state[load.source_offset : load.source_offset + num_dst_tokens],
                    non_blocking=True,
                )

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        """Poll recompute transfers and report completed request restores."""
        metadata = self._connector_metadata
        if metadata is None:
            return None, None

        finished_recving: set[str] = set()
        if self._pending_load_event_indices:
            load_hwm = self._poll_load_events()
            completed_loads = [event_idx for event_idx in self._pending_load_event_indices if event_idx <= load_hwm]
            for event_idx in completed_loads:
                self._pending_load_event_indices.discard(event_idx)
                self._submitted_load_event_indices.discard(event_idx)
                finished_recving.update(metadata.preempt_load_event_to_reqs.get(event_idx, []))

        return None, finished_recving or None

    def build_connector_worker_meta(self) -> PreemptOffloadWorkerMetadata | None:
        """Return completed store events since the previous call.

        The scheduler aggregates this metadata across workers/ranks. A store
        event becomes available to recompute requests only after all expected
        workers have reported completion.
        """
        if not self._completed_store_events:
            return None
        meta = PreemptOffloadWorkerMetadata(
            completed_store_events=self._completed_store_events,
        )
        self._completed_store_events = {}
        return meta

    @staticmethod
    def _release_host_buffers(
        host_buffers: list[_ExactPinnedHostBuffer],
    ) -> tuple[int, int, list[_ExactPinnedHostBuffer]]:
        """Release buffers, returning success counts and buffers still owned."""
        released = 0
        released_bytes = 0
        failed: list[_ExactPinnedHostBuffer] = []
        for buffer in reversed(host_buffers):
            try:
                if buffer.release():
                    released += 1
                    released_bytes += buffer.nbytes
            except Exception:
                logger.warning(
                    "Failed to release an exact pinned host buffer; preserving ownership for retry.",
                    exc_info=True,
                )
                failed.append(buffer)
        return released, released_bytes, list(reversed(failed))

    def shutdown(self) -> None:
        """Wait for in-flight transfers and release pinned CPU KV buffers.

        Safe to call repeatedly or after partial initialization. Buffers whose
        aclrtFreeHost call fails are retained for a later retry or finalizer.
        """
        if not getattr(self, "_shutdown", False):
            self._shutdown = True

            for _event_idx, event in list(getattr(self, "_load_events", None) or ()):
                try:
                    event.synchronize()
                except Exception:
                    logger.warning("Failed to synchronize PreemptOffload load event during shutdown.", exc_info=True)
            load_stream = getattr(self, "load_stream", None)
            store_stream = getattr(self, "store_stream", None)
            cpu_kv_caches = getattr(self, "cpu_kv_caches", None)
            if load_stream is not None or store_stream is not None or cpu_kv_caches:
                npu = getattr(torch, "npu", None)
                if npu is not None:
                    try:
                        npu.synchronize()
                    except Exception:
                        logger.warning("torch.npu.synchronize() failed during PreemptOffload shutdown.", exc_info=True)

            for attr in (
                "_load_events",
                "_pending_load_event_indices",
                "_submitted_load_event_indices",
                "_submitted_store_event_indices",
                "_completed_store_events",
            ):
                value = getattr(self, attr, None)
                if value is not None:
                    value.clear()
            self._load_hwm = -1
            self._connector_metadata = None
            self._load_stream_waited = False
            self.load_stream = None
            self.store_stream = None
            self.cpu_kv_caches = None
            self.gpu_kv_caches = None
            bindings = getattr(self, "mamba_conv_cache_bindings", None)
            if bindings is not None:
                bindings.clear()

        host_buffers = getattr(self, "_host_buffers", None) or []
        if not host_buffers:
            return
        self._host_buffers = []
        released, released_bytes, failed_buffers = self._release_host_buffers(host_buffers)
        if failed_buffers:
            self._host_buffers = failed_buffers
        logger.info(
            "PreemptOffloadWorker shutdown released %d/%d exact pinned host buffers (%.2f GB).",
            released,
            len(host_buffers),
            released_bytes / (1024**3),
        )
        if failed_buffers:
            logger.warning(
                "PreemptOffloadWorker shutdown retained %d/%d exact pinned host buffers after aclrtFreeHost failure.",
                len(failed_buffers),
                len(host_buffers),
            )
