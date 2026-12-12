# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side handler for Ascend PreemptOffloadConnector."""

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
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

# Direction codes shared with csrc/torch_binding.cpp::swap_blocks_batch.
_DIRECTION_H2D = 0
_DIRECTION_D2H = 1


def _get_swap_blocks_batch_op() -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], Any] | None:
    """Resolve torch.ops._C_ascend.swap_blocks_batch if available."""
    c_ascend = getattr(torch.ops, "_C_ascend", None)
    if c_ascend is None:
        return None
    return getattr(c_ascend, "swap_blocks_batch", None)


def _has_contiguous_row_payload(tensor: torch.Tensor) -> bool:
    """Check whether each physical row tensor[i] occupies contiguous storage."""
    if tensor.ndim < 1:
        return False
    expected_stride = 1
    for size, stride in zip(reversed(tensor.shape[1:]), reversed(tensor.stride()[1:])):
        if size > 1 and stride != expected_stride:
            return False
        expected_stride *= size
    return True


def _coalesce_block_pairs(
    src_block_ids: list[int],
    dst_block_ids: list[int],
) -> list[tuple[int, int, int]]:
    """Merge consecutive (src, dst) logical block pairs in original order into runs."""
    if not src_block_ids:
        return []
    runs: list[tuple[int, int, int]] = []
    run_src = src_block_ids[0]
    run_dst = dst_block_ids[0]
    run_len = 1
    for src_id, dst_id in zip(src_block_ids[1:], dst_block_ids[1:]):
        if src_id == run_src + run_len and dst_id == run_dst + run_len:
            run_len += 1
        else:
            runs.append((run_src, run_dst, run_len))
            run_src = src_id
            run_dst = dst_id
            run_len = 1
    runs.append((run_src, run_dst, run_len))
    return runs


@dataclass(frozen=True)
class _BatchCopyTensorSpec:
    """Validated byte geometry for batched NPU<->CPU DMA on one cache tensor."""

    gpu_base_ptr: int
    cpu_base_ptr: int
    gpu_row_stride_bytes: int
    cpu_row_stride_bytes: int
    row_bytes: int
    block_size_scale: int
    can_coalesce: bool


def _resolve_batch_copy_spec(
    gpu_tensor: torch.Tensor,
    cpu_tensor: torch.Tensor,
    block_size_scale: int,
) -> _BatchCopyTensorSpec | None:
    """Return batch DMA byte geometry or None if the tensor must use torch copy_."""
    if (
        gpu_tensor.device.type != "npu"
        or cpu_tensor.device.type != "cpu"
        or gpu_tensor.dtype != cpu_tensor.dtype
        or gpu_tensor.ndim < 1
        or gpu_tensor.shape[1:] != cpu_tensor.shape[1:]
        or block_size_scale <= 0
    ):
        return None
    element_size = gpu_tensor.element_size()
    row_bytes = math.prod(gpu_tensor.shape[1:]) * element_size
    if row_bytes <= 0:
        return None
    if not (_has_contiguous_row_payload(gpu_tensor) and _has_contiguous_row_payload(cpu_tensor)):
        return None
    gpu_row_stride_bytes = gpu_tensor.stride(0) * element_size
    cpu_row_stride_bytes = cpu_tensor.stride(0) * element_size
    if gpu_row_stride_bytes < row_bytes or cpu_row_stride_bytes < row_bytes:
        return None
    can_coalesce = gpu_row_stride_bytes == row_bytes and cpu_row_stride_bytes == row_bytes
    return _BatchCopyTensorSpec(
        gpu_base_ptr=gpu_tensor.data_ptr(),
        cpu_base_ptr=cpu_tensor.data_ptr(),
        gpu_row_stride_bytes=gpu_row_stride_bytes,
        cpu_row_stride_bytes=cpu_row_stride_bytes,
        row_bytes=row_bytes,
        block_size_scale=block_size_scale,
        can_coalesce=can_coalesce,
    )


def _new_batch_descriptor_buffers(
    num_copy_ops: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # swap_blocks_batch reads descriptor arrays strictly on host CPU;
    # avoid per-transfer pinned-host allocation/free driver overhead.
    return (
        torch.empty(num_copy_ops, dtype=torch.int64),
        torch.empty(num_copy_ops, dtype=torch.int64),
        torch.empty(num_copy_ops, dtype=torch.int64),
    )


def _merge_adjacent_batch_specs(
    specs: list[_BatchCopyTensorSpec],
) -> list[_BatchCopyTensorSpec]:
    """Merge interleaved views that tile contiguous byte spans on both GPU and CPU.

    For example, interleaved Full-Attention K/V views ``(row=R, stride=2R)`` whose
    GPU and CPU backings are both adjacent merge into one ``(row=2R, stride=2R)``
    spec with ``can_coalesce=True``, collapsing ``2 * blocks * scale`` tiny DMA
    entries into ``num_runs`` large contiguous transfers.
    """
    if len(specs) <= 1:
        return specs
    ordered = sorted(
        specs,
        key=lambda s: (
            s.block_size_scale,
            s.gpu_row_stride_bytes,
            s.cpu_row_stride_bytes,
            s.gpu_base_ptr,
        ),
    )
    merged: list[_BatchCopyTensorSpec] = []
    cur = ordered[0]
    for nxt in ordered[1:]:
        combined_row = cur.row_bytes + nxt.row_bytes
        if (
            nxt.block_size_scale == cur.block_size_scale
            and nxt.gpu_row_stride_bytes == cur.gpu_row_stride_bytes
            and nxt.cpu_row_stride_bytes == cur.cpu_row_stride_bytes
            and nxt.gpu_base_ptr == cur.gpu_base_ptr + cur.row_bytes
            and nxt.cpu_base_ptr == cur.cpu_base_ptr + cur.row_bytes
            and combined_row <= cur.gpu_row_stride_bytes
            and combined_row <= cur.cpu_row_stride_bytes
        ):
            cur = _BatchCopyTensorSpec(
                gpu_base_ptr=cur.gpu_base_ptr,
                cpu_base_ptr=cur.cpu_base_ptr,
                gpu_row_stride_bytes=cur.gpu_row_stride_bytes,
                cpu_row_stride_bytes=cur.cpu_row_stride_bytes,
                row_bytes=combined_row,
                block_size_scale=cur.block_size_scale,
                can_coalesce=(combined_row == cur.gpu_row_stride_bytes and combined_row == cur.cpu_row_stride_bytes),
            )
        else:
            merged.append(cur)
            cur = nxt
    merged.append(cur)
    return merged


def _find_interleaved_gpu_pairs(
    unique_gpu_caches: dict[str, torch.Tensor],
    block_size_scale: dict[str, int],
    excluded_names: set[str],
) -> list[tuple[str, str]]:
    """Find disjoint (first, second) pairs of interleaved views tiling a 2*row stride."""
    grouped: dict[tuple[int, int, int, torch.Size, torch.dtype], list[tuple[int, str, int]]] = {}
    for name, tensor in unique_gpu_caches.items():
        if name in excluded_names or tensor.ndim < 1 or not _has_contiguous_row_payload(tensor):
            continue
        elem_size = tensor.element_size()
        row_bytes = math.prod(tensor.shape[1:]) * elem_size
        stride_bytes = tensor.stride(0) * elem_size
        if row_bytes <= 0 or stride_bytes != 2 * row_bytes:
            continue
        key = (
            tensor.untyped_storage().data_ptr(),
            block_size_scale[name],
            stride_bytes,
            tensor.shape,
            tensor.dtype,
        )
        grouped.setdefault(key, []).append((tensor.data_ptr(), name, row_bytes))

    pairs: list[tuple[str, str]] = []
    for entries in grouped.values():
        if len(entries) < 2:
            continue
        entries.sort(key=lambda item: item[0])
        i = 0
        while i + 1 < len(entries):
            ptr_a, name_a, row_a = entries[i]
            ptr_b, name_b, _row_b = entries[i + 1]
            if ptr_b == ptr_a + row_a:
                pairs.append((name_a, name_b))
                i += 2
            else:
                i += 1
    return pairs


def _build_batch_descriptors(
    specs: list[_BatchCopyTensorSpec],
    src_block_ids: list[int],
    dst_block_ids: list[int],
    runs: list[tuple[int, int, int]],
    is_store: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Pack all eligible tensor transfers into one swap_blocks_batch descriptor set."""
    num_blocks = len(src_block_ids)
    num_runs = len(runs)
    total_ops = sum(num_runs if spec.can_coalesce else num_blocks * spec.block_size_scale for spec in specs)
    batch_src, batch_dst, batch_sizes = _new_batch_descriptor_buffers(total_ops)
    src_arr = batch_src.numpy()
    dst_arr = batch_dst.numpy()
    size_arr = batch_sizes.numpy()

    runs_arr = np.asarray(runs, dtype=np.int64).reshape(-1, 3)
    run_src_arr = runs_arr[:, 0]
    run_dst_arr = runs_arr[:, 1]
    run_len_arr = runs_arr[:, 2]
    pair_src_arr: np.ndarray | None = None
    pair_dst_arr: np.ndarray | None = None

    offset = 0
    total_bytes = 0
    for spec in specs:
        src_base = spec.gpu_base_ptr if is_store else spec.cpu_base_ptr
        dst_base = spec.cpu_base_ptr if is_store else spec.gpu_base_ptr
        src_row_stride = spec.gpu_row_stride_bytes if is_store else spec.cpu_row_stride_bytes
        dst_row_stride = spec.cpu_row_stride_bytes if is_store else spec.gpu_row_stride_bytes
        scale = spec.block_size_scale
        if spec.can_coalesce:
            end = offset + num_runs
            logical_bytes = scale * spec.row_bytes
            src_arr[offset:end] = src_base + run_src_arr * logical_bytes
            dst_arr[offset:end] = dst_base + run_dst_arr * logical_bytes
            sizes = run_len_arr * logical_bytes
            size_arr[offset:end] = sizes
            total_bytes += int(sizes.sum())
            offset = end
        else:
            if pair_src_arr is None:
                pair_src_arr = np.asarray(src_block_ids, dtype=np.int64)
            if pair_dst_arr is None:
                pair_dst_arr = np.asarray(dst_block_ids, dtype=np.int64)
            if scale == 1:
                end = offset + num_blocks
                src_arr[offset:end] = src_base + pair_src_arr * src_row_stride
                dst_arr[offset:end] = dst_base + pair_dst_arr * dst_row_stride
                size_arr[offset:end] = spec.row_bytes
                total_bytes += num_blocks * spec.row_bytes
                offset = end
            else:
                sub = np.arange(scale, dtype=np.int64)
                src_rows = (pair_src_arr[:, None] * scale + sub[None, :]).reshape(-1)
                dst_rows = (pair_dst_arr[:, None] * scale + sub[None, :]).reshape(-1)
                count = src_rows.size
                end = offset + count
                src_arr[offset:end] = src_base + src_rows * src_row_stride
                dst_arr[offset:end] = dst_base + dst_rows * dst_row_stride
                size_arr[offset:end] = spec.row_bytes
                total_bytes += count * spec.row_bytes
                offset = end

    assert offset == total_ops
    return batch_src, batch_dst, batch_sizes, total_bytes


@dataclass(frozen=True)
class MambaConvCacheBinding:
    """One physical Conv-state tensor requiring resume-time correction."""

    state_shape: tuple[int, int]
    state_dtype: torch.dtype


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
        self._load_event_buffers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._cached_batch_plan: (
            tuple[
                tuple[int, int, bool],
                list[_BatchCopyTensorSpec],
                list[tuple[torch.Tensor, torch.Tensor, int]],
            ]
            | None
        ) = None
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

        self.gpu_kv_caches = unique_gpu_caches
        self.cpu_kv_caches = {}
        self._cached_batch_plan = None
        interleaved_pairs = _find_interleaved_gpu_pairs(
            unique_gpu_caches,
            self.block_size_scale,
            set(self.mamba_conv_cache_bindings),
        )
        paired_names: set[str] = set()
        for first_name, second_name in interleaved_pairs:
            gpu_tensor = unique_gpu_caches[first_name]
            tensor_block_size_scale = self.block_size_scale[first_name]
            pair_cpu_shape = (self.num_cpu_blocks * tensor_block_size_scale, 2) + gpu_tensor.shape[1:]
            pair_cpu = torch.zeros(
                pair_cpu_shape,
                dtype=gpu_tensor.dtype,
                pin_memory=True,
                device="cpu",
            )
            self.cpu_kv_caches[first_name] = pair_cpu[:, 0]
            self.cpu_kv_caches[second_name] = pair_cpu[:, 1]
            paired_names.add(first_name)
            paired_names.add(second_name)

        for name, gpu_tensor in unique_gpu_caches.items():
            if name in paired_names:
                continue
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
        if hasattr(self, "_load_event_buffers"):
            self._load_event_buffers.clear()
        self._submitted_load_event_indices.clear()

    def _poll_load_events(self) -> int:
        """Return the highest completed H2D event index."""
        events = self._load_events
        hwm = self._load_hwm
        buffers = getattr(self, "_load_event_buffers", None)

        while events:
            event_idx, event = events[0]
            if not event.query():
                break
            hwm = event_idx
            events.pop(0)
            if buffers is not None:
                buffers.pop(event_idx, None)

        self._load_hwm = hwm
        return hwm

    def _copy_single_tensor_fallback(
        self,
        gpu_tensor: torch.Tensor,
        cpu_tensor: torch.Tensor,
        tensor_block_size_scale: int,
        src_block_ids: list[int],
        dst_block_ids: list[int],
        is_store: bool,
    ) -> None:
        """Fallback elementwise torch copy for non-batched or non-NPU tensors."""
        for src_block_id, dst_block_id in zip(src_block_ids, dst_block_ids):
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
                    cpu_tensor[dst_block_id].copy_(gpu_tensor[src_block_id], non_blocking=True)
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
                    gpu_tensor[dst_block_id].copy_(cpu_tensor[src_block_id], non_blocking=True)

    def _get_batch_copy_plan(
        self,
        has_batch_op: bool,
    ) -> tuple[list[_BatchCopyTensorSpec], list[tuple[torch.Tensor, torch.Tensor, int]]]:
        """Resolve and cache merged batch DMA specs for the registered KV caches."""
        assert self.gpu_kv_caches is not None
        assert self.cpu_kv_caches is not None
        cache_key = (id(self.gpu_kv_caches), id(self.cpu_kv_caches), has_batch_op)
        cached = getattr(self, "_cached_batch_plan", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1], cached[2]

        batch_specs: list[_BatchCopyTensorSpec] = []
        fallback_tensors: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        for name, gpu_tensor in self.gpu_kv_caches.items():
            cpu_tensor = self.cpu_kv_caches[name]
            scale = self.block_size_scale[name]
            spec = _resolve_batch_copy_spec(gpu_tensor, cpu_tensor, scale) if has_batch_op else None
            if spec is not None:
                batch_specs.append(spec)
            else:
                fallback_tensors.append((gpu_tensor, cpu_tensor, scale))
        if batch_specs:
            batch_specs = _merge_adjacent_batch_specs(batch_specs)
        self._cached_batch_plan = (cache_key, batch_specs, fallback_tensors)
        return batch_specs, fallback_tensors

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

        debug_enabled = sync and logger.isEnabledFor(logging.DEBUG)
        t_start = time.perf_counter() if debug_enabled else 0.0
        batch_op = _get_swap_blocks_batch_op() if src_block_ids else None
        batch_specs: list[_BatchCopyTensorSpec] = []
        fallback_tensors: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        if src_block_ids:
            batch_specs, fallback_tensors = self._get_batch_copy_plan(batch_op is not None)

        batch_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        batch_total_bytes = 0
        if batch_specs and batch_op is not None:
            runs = _coalesce_block_pairs(src_block_ids, dst_block_ids)
            batch_src, batch_dst, batch_sizes, batch_total_bytes = _build_batch_descriptors(
                batch_specs,
                src_block_ids,
                dst_block_ids,
                runs,
                is_store=is_store,
            )
            batch_buffers = (batch_src, batch_dst, batch_sizes)

        with torch.npu.stream(stream):
            if batch_buffers is not None and batch_op is not None:
                batch_op(
                    batch_buffers[0],
                    batch_buffers[1],
                    batch_buffers[2],
                    _DIRECTION_D2H if is_store else _DIRECTION_H2D,
                )
            for gpu_tensor, cpu_tensor, scale in fallback_tensors:
                self._copy_single_tensor_fallback(
                    gpu_tensor,
                    cpu_tensor,
                    scale,
                    src_block_ids,
                    dst_block_ids,
                    is_store=is_store,
                )
            if not is_store:
                self._copy_mamba_conv_loads(mamba_conv_loads or [])
            event = torch.npu.Event()
            event.record(stream)

        if sync:
            event.synchronize()
            if batch_buffers is not None and debug_enabled:
                elapsed_ms = (time.perf_counter() - t_start) * 1e3
                logger.debug(
                    "PreemptOffload batch %s event=%d blocks=%d ops=%d bytes=%d elapsed=%.3f ms",
                    "D2H" if is_store else "H2D",
                    event_idx,
                    len(src_block_ids),
                    batch_buffers[0].numel(),
                    batch_total_bytes,
                    elapsed_ms,
                )
            if is_store:
                self._completed_store_events[event_idx] = 1
            else:
                self._load_hwm = max(self._load_hwm, event_idx)
            return

        assert not is_store
        if batch_buffers is not None:
            buffers = getattr(self, "_load_event_buffers", None)
            if buffers is None:
                buffers = {}
                self._load_event_buffers = buffers
            buffers[event_idx] = batch_buffers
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
