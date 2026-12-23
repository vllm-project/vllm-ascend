# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side handler for Ascend PreemptOffloadConnector."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.utils.platform_utils import is_pin_memory_available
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


# Direction codes shared with csrc/torch_binding.cpp::swap_blocks_batch.
DIRECTION_H2D = 0
DIRECTION_D2H = 1


@dataclass(frozen=True)
class MambaConvCacheBinding:
    """One physical Conv-state tensor requiring resume-time correction."""

    state_shape: tuple[int, int]
    state_dtype: torch.dtype


@dataclass(frozen=True)
class _BatchCopyCacheMeta:
    """Precomputed byte-addressing layout for batched NPU DMA transfers."""

    gpu_base_ptr: int
    cpu_base_ptr: int
    gpu_row_stride_bytes: int
    cpu_row_stride_bytes: int
    row_bytes: int
    block_size_scale: int
    # True when every kernel row inside a logical block is contiguous on both
    # NPU and CPU, allowing logical-block and adjacent-run coalescing. False for
    # strided per-component views (e.g. packed [K|V] pages) that must be copied
    # per kernel row to avoid clobbering interleaved sibling components.
    rows_contiguous: bool


def _new_descriptor_buffers(
    num_copy_ops: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pin_memory = is_pin_memory_available()
    return (
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
    )


def _coalesce_block_runs(
    src_block_ids: np.ndarray,
    dst_block_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge consecutive (src_id, dst_id) pairs that advance together by 1."""
    if src_block_ids.size <= 1:
        return src_block_ids, dst_block_ids, np.ones(src_block_ids.size, dtype=np.int64)
    breaks = np.flatnonzero((np.diff(src_block_ids) != 1) | (np.diff(dst_block_ids) != 1)) + 1
    starts = np.empty(breaks.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = breaks
    ends = np.empty(breaks.size + 1, dtype=np.int64)
    ends[:-1] = breaks
    ends[-1] = src_block_ids.size
    return src_block_ids[starts], dst_block_ids[starts], ends - starts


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
        self.device: torch.device | None = None
        self.num_cpu_blocks: int = 0
        self.mamba_conv_cache_bindings: dict[str, MambaConvCacheBinding] = {}

        self.load_stream: torch.npu.Stream | None = None
        self.store_stream: torch.npu.Stream | None = None

        self._load_events: list[tuple[int, torch.npu.Event]] = []
        self._load_hwm: int = -1
        self._batch_copy_metas: list[_BatchCopyCacheMeta] | None = None
        self._fallback_copy_caches: list[str] = []
        self._descriptor_buffer_pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._in_flight_descriptor_buffers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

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

        if self.cpu_capacity_bytes is None:
            scheduler_num_cpu_blocks = max(1, int(self.offload_host_memory_ratio * self.num_gpu_blocks))
        elif vllm_version_is("0.35.0"):
            scheduler_gpu_total_bytes = sum(
                t.size for t in self.kv_cache_config.kv_cache_tensors if get_kv_cache_tensor_layers(t)
            )
            scheduler_num_cpu_blocks = max(
                1, self.num_gpu_blocks * self.cpu_capacity_bytes // scheduler_gpu_total_bytes
            )
        else:
            from vllm.v1.simple_kv_offload.sizing import num_offload_blocks

            scheduler_num_cpu_blocks = num_offload_blocks(self.kv_cache_config, self.cpu_capacity_bytes)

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
            logger.warning(
                "PreemptOffloadWorker computed %d CPU blocks, adjusting to %d to align with the scheduler.",
                self.num_cpu_blocks,
                scheduler_num_cpu_blocks,
            )
            self.num_cpu_blocks = scheduler_num_cpu_blocks

        self.gpu_kv_caches = unique_gpu_caches
        self.cpu_kv_caches = {}
        for name, gpu_tensor in unique_gpu_caches.items():
            tensor_block_size_scale = self.block_size_scale[name]
            cpu_shape = (self.num_cpu_blocks * tensor_block_size_scale,) + gpu_tensor.shape[1:]
            self.cpu_kv_caches[name] = torch.zeros(
                cpu_shape,
                dtype=gpu_tensor.dtype,
                pin_memory=True,
                device="cpu",
            )

        self.load_stream = torch.npu.Stream()
        self.store_stream = torch.npu.Stream()
        self._init_batch_copy_metadata()

        logger.info(
            "PreemptOffloadWorker scaffold registered %d unique KV tensors "
            "(%d Mamba Conv tensors), allocating %d CPU blocks (%.2f GB).",
            len(unique_gpu_caches),
            len(self.mamba_conv_cache_bindings),
            self.num_cpu_blocks,
            (self.num_cpu_blocks * total_bytes_per_block) / (1024**3),
        )

    @staticmethod
    def _is_conv_state(spec: MambaSpec, state_idx: int) -> bool:
        if spec.mamba_type == MambaAttentionBackendEnum.LINEAR:
            return False
        if spec.mamba_type == MambaAttentionBackendEnum.SHORT_CONV:
            return True
        if spec.mamba_type in (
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

    def _init_batch_copy_metadata(self) -> None:
        """Precompute byte-level DMA descriptors for registered KV caches."""
        if self.gpu_kv_caches is None or self.cpu_kv_caches is None:
            self._batch_copy_metas = None
            self._fallback_copy_caches = []
            return

        metas: list[_BatchCopyCacheMeta] = []
        fallback: list[str] = []
        for name, gpu_tensor in self.gpu_kv_caches.items():
            cpu_tensor = self.cpu_kv_caches[name]
            scale = self.block_size_scale[name]
            if (
                gpu_tensor.ndim != 2
                or cpu_tensor.ndim != 2
                or (gpu_tensor.shape[1] > 1 and gpu_tensor.stride(1) != 1)
                or (cpu_tensor.shape[1] > 1 and cpu_tensor.stride(1) != 1)
                or gpu_tensor.element_size() != cpu_tensor.element_size()
                or gpu_tensor.shape[1] != cpu_tensor.shape[1]
            ):
                fallback.append(name)
                continue

            element_size = gpu_tensor.element_size()
            row_bytes = gpu_tensor.shape[1] * element_size
            gpu_row_stride_bytes = gpu_tensor.stride(0) * element_size
            cpu_row_stride_bytes = cpu_tensor.stride(0) * element_size
            if row_bytes <= 0 or gpu_row_stride_bytes < row_bytes or cpu_row_stride_bytes < row_bytes:
                fallback.append(name)
                continue

            metas.append(
                _BatchCopyCacheMeta(
                    gpu_base_ptr=gpu_tensor.data_ptr(),
                    cpu_base_ptr=cpu_tensor.data_ptr(),
                    gpu_row_stride_bytes=gpu_row_stride_bytes,
                    cpu_row_stride_bytes=cpu_row_stride_bytes,
                    row_bytes=row_bytes,
                    block_size_scale=scale,
                    rows_contiguous=(gpu_row_stride_bytes == row_bytes and cpu_row_stride_bytes == row_bytes),
                )
            )
        self._batch_copy_metas = metas
        self._fallback_copy_caches = fallback

    def _can_use_batch_dma(self) -> bool:
        if self.device is None or self.device.type != "npu":
            return False
        ascend_ops = getattr(torch.ops, "_C_ascend", None)
        return ascend_ops is not None and hasattr(ascend_ops, "swap_blocks_batch")

    def _release_descriptor_buffers(self, event_idx: int) -> None:
        in_flight = getattr(self, "_in_flight_descriptor_buffers", None)
        if not in_flight:
            return
        buffers = in_flight.pop(event_idx, None)
        if buffers is not None:
            self._descriptor_buffer_pool.append(buffers)

    def _build_batch_descriptors(
        self,
        src_block_ids: list[int],
        dst_block_ids: list[int],
        is_store: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Build coalesced (src_ptrs, dst_ptrs, sizes) arrays for swap_blocks_batch."""
        assert self._batch_copy_metas is not None
        src_arr = np.asarray(src_block_ids, dtype=np.int64)
        dst_arr = np.asarray(dst_block_ids, dtype=np.int64)
        gpu_blocks = src_arr if is_store else dst_arr
        cpu_blocks = dst_arr if is_store else src_arr

        run_gpu: np.ndarray | None = None
        run_cpu: np.ndarray | None = None
        run_counts: np.ndarray | None = None
        total_ops = 0
        for meta in self._batch_copy_metas:
            if meta.rows_contiguous:
                if run_gpu is None:
                    run_gpu, run_cpu, run_counts = _coalesce_block_runs(gpu_blocks, cpu_blocks)
                total_ops += run_gpu.size
            else:
                total_ops += gpu_blocks.size * meta.block_size_scale

        pool = self._descriptor_buffer_pool
        batch_src, batch_dst, batch_sizes = pool.pop() if pool else _new_descriptor_buffers(total_ops)
        if batch_src.numel() < total_ops:
            batch_src, batch_dst, batch_sizes = _new_descriptor_buffers(total_ops)

        src_out = batch_src[:total_ops].numpy()
        dst_out = batch_dst[:total_ops].numpy()
        sizes_out = batch_sizes[:total_ops].numpy()
        gpu_out, cpu_out = (src_out, dst_out) if is_store else (dst_out, src_out)

        offset = 0
        for meta in self._batch_copy_metas:
            if meta.rows_contiguous:
                assert run_gpu is not None and run_cpu is not None and run_counts is not None
                count = run_gpu.size
                end = offset + count
                logical_block_bytes = meta.block_size_scale * meta.row_bytes
                gpu_out[offset:end] = meta.gpu_base_ptr + run_gpu * logical_block_bytes
                cpu_out[offset:end] = meta.cpu_base_ptr + run_cpu * logical_block_bytes
                sizes_out[offset:end] = run_counts * logical_block_bytes
                offset = end
            elif meta.block_size_scale == 1:
                count = gpu_blocks.size
                end = offset + count
                gpu_out[offset:end] = meta.gpu_base_ptr + gpu_blocks * meta.gpu_row_stride_bytes
                cpu_out[offset:end] = meta.cpu_base_ptr + cpu_blocks * meta.cpu_row_stride_bytes
                sizes_out[offset:end] = meta.row_bytes
                offset = end
            else:
                scale = meta.block_size_scale
                count = gpu_blocks.size * scale
                end = offset + count
                row_offsets = np.arange(scale, dtype=np.int64)
                gpu_rows = (gpu_blocks[:, None] * scale + row_offsets[None, :]).ravel()
                cpu_rows = (cpu_blocks[:, None] * scale + row_offsets[None, :]).ravel()
                gpu_out[offset:end] = meta.gpu_base_ptr + gpu_rows * meta.gpu_row_stride_bytes
                cpu_out[offset:end] = meta.cpu_base_ptr + cpu_rows * meta.cpu_row_stride_bytes
                sizes_out[offset:end] = meta.row_bytes
                offset = end

        assert offset == total_ops
        return batch_src, batch_dst, batch_sizes, total_ops

    def _copy_blocks_torch(
        self,
        src_block_ids: list[int],
        dst_block_ids: list[int],
        is_store: bool,
        cache_names: Iterable[str],
    ) -> None:
        """Fallback per-block torch copy for CPU tests or non-contiguous rows."""
        assert self.gpu_kv_caches is not None
        assert self.cpu_kv_caches is not None
        names = tuple(cache_names)
        for src_block_id, dst_block_id in zip(src_block_ids, dst_block_ids):
            for name in names:
                gpu_tensor = self.gpu_kv_caches[name]
                cpu_tensor = self.cpu_kv_caches[name]
                tensor_block_size_scale = self.block_size_scale[name]
                if is_store:
                    if tensor_block_size_scale > 1:
                        cpu_tensor[
                            dst_block_id * tensor_block_size_scale : (dst_block_id + 1) * tensor_block_size_scale
                        ].copy_(
                            gpu_tensor[
                                src_block_id * tensor_block_size_scale : (src_block_id + 1) * tensor_block_size_scale
                            ],
                            non_blocking=True,
                        )
                    else:
                        cpu_tensor[dst_block_id].copy_(
                            gpu_tensor[src_block_id],
                            non_blocking=True,
                        )
                else:
                    if tensor_block_size_scale > 1:
                        gpu_tensor[
                            dst_block_id * tensor_block_size_scale : (dst_block_id + 1) * tensor_block_size_scale
                        ].copy_(
                            cpu_tensor[
                                src_block_id * tensor_block_size_scale : (src_block_id + 1) * tensor_block_size_scale
                            ],
                            non_blocking=True,
                        )
                    else:
                        gpu_tensor[dst_block_id].copy_(
                            cpu_tensor[src_block_id],
                            non_blocking=True,
                        )

    def _flush_and_sync_all(self) -> None:
        """Synchronize all in-flight transfer events."""
        for event_idx, event in self._load_events:
            event.synchronize()
            self._load_hwm = event_idx
            self._release_descriptor_buffers(event_idx)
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
            self._release_descriptor_buffers(event_idx)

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
        # Order DMA after prior model-stream KV writes / block zeroing without
        # stalling unrelated streams via a device-wide synchronize().
        stream.wait_stream(torch.npu.current_stream())

        desc_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        use_batch_dma = bool(src_block_ids) and self._can_use_batch_dma()
        if use_batch_dma:
            if getattr(self, "_batch_copy_metas", None) is None:
                if not hasattr(self, "_descriptor_buffer_pool"):
                    self._descriptor_buffer_pool = []
                if not hasattr(self, "_in_flight_descriptor_buffers"):
                    self._in_flight_descriptor_buffers = {}
                self._init_batch_copy_metadata()
            if self._batch_copy_metas:
                batch_src, batch_dst, batch_sizes, num_copy_ops = self._build_batch_descriptors(
                    src_block_ids, dst_block_ids, is_store
                )
                desc_buffers = (batch_src, batch_dst, batch_sizes)
                direction = DIRECTION_D2H if is_store else DIRECTION_H2D
            else:
                use_batch_dma = False

        with torch.npu.stream(stream):
            if src_block_ids:
                if use_batch_dma:
                    assert desc_buffers is not None
                    if num_copy_ops > 0:
                        torch.ops._C_ascend.swap_blocks_batch(
                            desc_buffers[0][:num_copy_ops],
                            desc_buffers[1][:num_copy_ops],
                            desc_buffers[2][:num_copy_ops],
                            direction,
                        )
                    if self._fallback_copy_caches:
                        self._copy_blocks_torch(src_block_ids, dst_block_ids, is_store, self._fallback_copy_caches)
                else:
                    self._copy_blocks_torch(src_block_ids, dst_block_ids, is_store, self.gpu_kv_caches.keys())
            if not is_store:
                self._copy_mamba_conv_loads(mamba_conv_loads or [])
            event = torch.npu.Event()
            event.record(stream)

        if sync:
            event.synchronize()
            if desc_buffers is not None:
                self._descriptor_buffer_pool.append(desc_buffers)
            if is_store:
                self._completed_store_events[event_idx] = 1
            else:
                self._load_hwm = max(self._load_hwm, event_idx)
            return

        assert not is_store
        if desc_buffers is not None:
            self._in_flight_descriptor_buffers[event_idx] = desc_buffers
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
