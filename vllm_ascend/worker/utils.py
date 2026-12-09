# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Shared Ascend worker KV cache allocation, runtime views, and block utilities."""

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import torch
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
    get_layers_from_vllm_config,
)
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import logger
from vllm.model_executor.layers.attention.attention import Attention  # noqa: F401
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker.gpu.attn_utils import get_shared_kv_cache_layers
from vllm.v1.worker.utils import (
    AttentionGroup,
    prepare_kernel_block_sizes,
    select_common_block_size,
)

from vllm_ascend.ascend_config import KVPPConfig, get_ascend_config
from vllm_ascend.attention.attention_c8_mxfp import mxfp_cache_views_for_spec
from vllm_ascend.attention.utils import (
    requires_contiguous_pa_kv_cache,
    supports_strided_mla_cache,
    use_component_major_mla_pd_layout,
)
from vllm_ascend.core.kv_cache_compat import (
    EncoderOnlyAttentionSpec,
    FullAttentionSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_config_builder import (
    allocate_shared_attention_kv_cache,  # noqa: F401
    can_share_full_and_sliding_kv_cache,  # noqa: F401
    requires_model_hybrid_backing,
    try_allocate_shared_attention_kv_cache,
    uses_gated_unified_kv_cache,
    uses_unconditional_unified_kv_cache,
)
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    get_kv_cache_compression_ratio,
    requires_padded_page_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    allocate_cache_backing,
    get_layerwise_reuse_layout,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    allocate_kv_cache_tensors_for_sparse_kv_offload,
    reshape_kv_cache_tensors_for_sparse_kv_offload,
)
from vllm_ascend.models.glm5next.cache_views import (
    allocate_glm5next_kpool_tail_tensor,
    reshape_glm5next_kv_cache_layer,
)
from vllm_ascend.models.qwen4_exp.cache_config import (
    allocate_qwen4_kv_cache,
    build_qwen4_kv_cache_layout,
    reshape_qwen4_kv_cache_layer,
)
from vllm_ascend.models.step5.cache_config import (
    allocate_step_kv_cache_tensor,
    is_step_model_config,
    reshape_step5_aux_kv_cache,
)
from vllm_ascend.quantization.utils import enable_fa_quant
from vllm_ascend.utils import (
    calc_split_factor,
    enable_sfa,
    get_kv_cache_tensor_layers,
    is_c8_mxfp_kv_quant,
    is_hidden_state_cache_spec,
    kv_cache_spec_uses_packed_sfa_main_cache,
    vllm_version_is,
)
from vllm_ascend.worker.kvpp_cache import allocate_kvpp_cache


def copy_kv_cache_blocks_inplace(
    kv_caches: Iterable[torch.Tensor | Sequence[torch.Tensor | None] | None],
    num_blocks: int,
    kv_cache_block_copies: Sequence[KVCacheBlockCopy],
) -> None:
    """Copy logical cache blocks across Ascend's segmented or page-strided views."""
    if not kv_cache_block_copies:
        return

    source_ids = {copy.src_block_id for copy in kv_cache_block_copies}
    destination_ids = {copy.dst_block_id for copy in kv_cache_block_copies}
    independent_copies = source_ids.isdisjoint(destination_ids) and all(
        0 <= block_id < num_blocks for block_id in source_ids | destination_ids
    )
    cache_tensors: list[torch.Tensor] = []
    seen_tensors: set[tuple[torch.device, int, tuple[int, ...], tuple[int, ...], int]] = set()
    for entry in kv_caches:
        if entry is None:
            continue
        tensors = (
            (entry.unbind(0) if entry.ndim == 5 and entry.shape[0] == 2 else (entry,))
            if isinstance(entry, torch.Tensor)
            else entry
        )
        for tensor in tensors:
            if tensor is None:
                continue
            key = (tensor.device, tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.element_size())
            if key not in seen_tensors:
                seen_tensors.add(key)
                cache_tensors.append(tensor)

    if not cache_tensors:
        return

    contiguous_regions = [
        (
            i,
            tensor.untyped_storage().data_ptr(),
            tensor.data_ptr(),
            tensor.data_ptr() + tensor.numel() * tensor.element_size(),
        )
        for i, tensor in enumerate(cache_tensors)
        if tensor.is_contiguous()
    ]
    selected = []
    for i, tensor in enumerate(cache_tensors):
        storage = tensor.untyped_storage().data_ptr()
        start = tensor.data_ptr()
        span = (1 + sum((s - 1) * st for s, st in zip(tensor.shape, tensor.stride()))) * tensor.element_size()
        end = start + span
        if not any(
            storage == p_storage and p_start <= start and end <= p_end and (p_end - p_start > span or p_idx < i)
            for p_idx, p_storage, p_start, p_end in contiguous_regions
            if p_idx != i
        ):
            selected.append(tensor)

    device = selected[0].device
    for tensor in selected:
        assert tensor.device == device and tensor.shape[0] % num_blocks == 0
        if tensor.dtype == torch.float8_e4m3fn:
            tensor = tensor.view(torch.int8)
        kernel_blocks_per_block = tensor.shape[0] // num_blocks
        blocks = torch.as_strided(
            tensor,
            size=(num_blocks, kernel_blocks_per_block, *tensor.shape[1:]),
            stride=(tensor.stride(0) * kernel_blocks_per_block, tensor.stride(0), *tensor.stride()[1:]),
            storage_offset=tensor.storage_offset(),
        )
        if independent_copies:
            page_span = 1 + sum((s - 1) * st for s, st in zip(blocks.shape[1:], blocks.stride()[1:]))
            if page_span <= blocks.stride(0):
                for copy in kv_cache_block_copies:
                    blocks[copy.dst_block_id].copy_(blocks[copy.src_block_id])
                continue
        source_blocks = torch.stack([blocks[copy.src_block_id] for copy in kv_cache_block_copies])
        for index, copy in enumerate(kv_cache_block_copies):
            blocks[copy.dst_block_id].copy_(source_blocks[index])


def _group_tensor_strides(
    kv_cache_config: KVCacheConfig,
    layer_names: Sequence[str],
) -> list[tuple[int, int]]:
    return [
        (tensor.layer_stride, tensor.block_stride)
        for tensor in kv_cache_config.kv_cache_tensors
        if not set(tensor.layers).isdisjoint(layer_names)
    ]


def prepare_ascend_kernel_block_sizes(
    kv_cache_config: KVCacheConfig,
    attn_groups: list[list[AttentionGroup]],
) -> list[int]:
    """Upstream ``prepare_kernel_block_sizes`` with an alias-aware packing check."""
    per_attention_groups = {
        group_id
        for group_id, groups in enumerate(attn_groups)
        if any(getattr(group.backend, "selects_kernel_blocks_per_attention_group", False) for group in groups)
    }
    shared_block_sizes = iter(
        prepare_kernel_block_sizes(
            replace(
                kv_cache_config,
                kv_cache_groups=[
                    group
                    for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
                    if group_id not in per_attention_groups
                ],
            ),
            [groups for group_id, groups in enumerate(attn_groups) if group_id not in per_attention_groups],
        )
    )
    kernel_block_sizes = []
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        if vllm_version_is("0.34.0"):
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = next(iter(spec.kv_cache_specs.values()))
            if isinstance(spec, EncoderOnlyAttentionSpec):
                continue
            manager_block_size = group.kv_cache_spec.block_size
        else:
            spec = next(iter(group.kv_cache_specs.values()), None)
            manager_block_size = group.block_size
        if group_id in per_attention_groups:
            kernel_block_sizes.append(manager_block_size)
            continue
        kernel_block_size = next(shared_block_sizes)
        strides = _group_tensor_strides(kv_cache_config, group.layer_names)
        block_outermost_packed = any(0 < layer_stride < block_stride for layer_stride, block_stride in strides)
        aliases_layers = any(layer_stride == 0 and block_stride > 0 for layer_stride, block_stride in strides)
        if (
            isinstance(spec, AttentionSpec)
            and spec.has_layer_views
            and aliases_layers
            and not block_outermost_packed
            and kernel_block_size == manager_block_size
            and group_id < len(attn_groups)
            and attn_groups[group_id]
        ):
            kernel_block_size = select_common_block_size(
                manager_block_size,
                [attn_group.backend for attn_group in attn_groups[group_id]],
                [attn_group.kv_cache_spec for attn_group in attn_groups[group_id]],
            )
        kernel_block_sizes.append(kernel_block_size)
    return kernel_block_sizes


def get_single_raw_mla_backing(raw_cache: object) -> torch.Tensor | None:
    """Extract one raw MLA backing from either a bare Tensor or 1-tuple."""
    if isinstance(raw_cache, torch.Tensor):
        return raw_cache
    if isinstance(raw_cache, tuple) and len(raw_cache) == 1 and isinstance(raw_cache[0], torch.Tensor):
        return raw_cache[0]
    return None


def row_major_strides(shape: Sequence[int]) -> tuple[int, ...]:
    """Return row-major strides for a shape without allocating tensor storage."""
    return tuple(math.prod(shape[d + 1 :]) for d in range(len(shape)))


def make_page_strided_cache_view(
    raw_tensor: torch.Tensor,
    shape: Sequence[int],
    dtype: torch.dtype,
    page_size_bytes: int,
    offset_bytes: int = 0,
) -> torch.Tensor:
    """Create a first-axis page-strided view over a raw cache allocation."""
    dtype_size = get_dtype_size(dtype)
    strides = row_major_strides(tuple(shape))
    storage_offset_bytes = raw_tensor.storage_offset() * raw_tensor.element_size() + offset_bytes
    assert storage_offset_bytes % dtype_size == 0
    return torch.as_strided(
        raw_tensor.view(dtype),
        size=tuple(shape),
        stride=(page_size_bytes // dtype_size, *strides[1:]),
        storage_offset=storage_offset_bytes // dtype_size,
    )


@contextmanager
def disable_compilation(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily disable compilation for all nested compiled modules."""
    previous_states = [
        (module, module.do_not_compile) for module in model.modules() if hasattr(module, "do_not_compile")
    ]
    try:
        for module, _ in previous_states:
            module.do_not_compile = True
        yield
    finally:
        for module, previous in reversed(previous_states):
            module.do_not_compile = previous


def _get_layer_kv_cache_specs(kv_cache_config: KVCacheConfig) -> dict[str, KVCacheSpec]:
    return {
        name: spec for group in kv_cache_config.kv_cache_groups for name, spec in get_group_layer_layouts(group).items()
    }


def _get_attention_kv_cache_dims(
    layer_name: str,
    kv_cache_spec: AttentionSpec,
) -> tuple[int, int]:
    if isinstance(kv_cache_spec, AscendMLAAttentionSpec):
        attn_layers = get_layers_from_vllm_config(get_current_vllm_config(), AttentionLayerBase, [layer_name])
        attn_layer = attn_layers[layer_name]
        if not isinstance(attn_layer, MLAAttention):
            raise TypeError(f"Expected an MLAAttention layer for {layer_name}, got {type(attn_layer).__name__}.")
        return attn_layer.kv_lora_rank, attn_layer.qk_rope_head_dim
    return kv_cache_spec.head_size, getattr(kv_cache_spec, "head_size_v", kv_cache_spec.head_size)


def _reshape_combined_mla_kv_cache(
    raw_cache: torch.Tensor,
    k_shape: tuple[int, ...],
    v_shape: tuple[int, ...],
    dtype: torch.dtype,
    page_stride_bytes: int,
    num_blocks_per_kv_block: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Place both MLA components in each page's kernel slots, preserving shared-pool page addresses."""
    if len(k_shape) != 4 or len(v_shape) != 4 or k_shape[:3] != v_shape[:3]:
        raise ValueError("Combined MLA cache components must have matching block/token/head dimensions.")
    dtype_size = get_dtype_size(dtype)
    if num_blocks_per_kv_block < 1:
        raise ValueError("Combined MLA cache requires a positive kernel-block ratio.")
    if page_stride_bytes <= 0 or page_stride_bytes % (num_blocks_per_kv_block * dtype_size):
        raise ValueError("Combined MLA pages must split into dtype-aligned kernel slots.")
    slot_stride_bytes = page_stride_bytes // num_blocks_per_kv_block
    k_block_bytes = math.prod(k_shape[1:]) * dtype_size
    v_block_bytes = math.prod(v_shape[1:]) * dtype_size
    if k_block_bytes + v_block_bytes > slot_stride_bytes:
        raise ValueError("Combined MLA kernel slot is smaller than its K/V components.")
    if k_shape[0] * slot_stride_bytes > raw_cache.numel() * raw_cache.element_size():
        raise ValueError("Combined MLA kernel slots exceed the layer's raw cache slice.")
    storage_offset_bytes = raw_cache.storage_offset() * raw_cache.element_size()
    if storage_offset_bytes % dtype_size:
        raise ValueError("Combined MLA raw cache offset must be dtype-aligned.")
    typed_cache = raw_cache.view(dtype)
    return tuple(  # type: ignore[return-value]
        torch.as_strided(
            typed_cache,
            size=shape,
            stride=(slot_stride_bytes // dtype_size, *(math.prod(shape[d + 1 :]) for d in range(1, len(shape)))),
            storage_offset=(storage_offset_bytes + offset_bytes) // dtype_size,
        )
        for shape, offset_bytes in ((k_shape, 0), (v_shape, k_block_bytes))
    )


def _reshape_combined_attention_kv_cache(
    raw_cache: torch.Tensor,
    kv_cache_shape: tuple[int, ...],
    dtype: torch.dtype,
    page_stride_bytes: int,
    num_blocks_per_kv_block: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create block-strided K/V views over padded physical pages."""
    if len(kv_cache_shape) != 5 or kv_cache_shape[0] != 2:
        raise ValueError("Combined Attention cache must have shape [K/V, blocks, block_size, heads, dim].")
    dtype_size = get_dtype_size(dtype)
    if page_stride_bytes % dtype_size:
        raise ValueError("Physical Attention page is not aligned to its dtype.")
    hidden_size = math.prod(kv_cache_shape[2:])
    if num_blocks_per_kv_block < 1:
        raise ValueError("The number of kernel blocks per KV block must be positive.")
    if page_stride_bytes % (num_blocks_per_kv_block * dtype_size):
        raise ValueError("Padded combined Attention pages must split into dtype-aligned kernel blocks.")
    kernel_stride_bytes = page_stride_bytes // num_blocks_per_kv_block
    if kernel_stride_bytes < 2 * hidden_size * dtype_size:
        raise ValueError("Physical Attention page is too small for its kernel blocks.")
    combined_cache = torch.as_strided(
        raw_cache.view(dtype),
        size=kv_cache_shape,
        stride=(hidden_size, kernel_stride_bytes // dtype_size, *row_major_strides(kv_cache_shape)[2:]),
    )
    return combined_cache[0], combined_cache[1]


def _align_memory(tensor: torch.Tensor, alignment: int) -> torch.Tensor:
    data_ptr = tensor.data_ptr()
    aligned_addr = (data_ptr + alignment - 1) // alignment * alignment
    return tensor[int((aligned_addr - data_ptr) // tensor.element_size()) :]


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _allocate_int8_cache_tensor(numel: int, alignment: int, device: torch.device) -> torch.Tensor:
    if numel <= 0:
        raise ValueError(f"Invalid cache tensor size: {numel}")
    if get_current_vllm_config().kv_transfer_config is None:
        return torch.zeros(numel, dtype=torch.int8, device=device)
    return _align_memory(torch.zeros(numel + alignment, dtype=torch.int8, device=device), alignment)[:numel]


def _uses_single_raw_mla_cache(vllm_config: VllmConfig, layer_name: str, kv_cache_spec: KVCacheSpec) -> bool:
    if (
        not isinstance(kv_cache_spec, AscendMLAAttentionSpec)
        or not kv_cache_spec.supports_single_raw_backing
        or not use_component_major_mla_pd_layout(vllm_config)
    ):
        return False
    attn_module = get_layers_from_vllm_config(vllm_config, AttentionLayerBase, [layer_name]).get(layer_name)
    if not isinstance(attn_module, MLAAttention) or getattr(attn_module, "indexer", None) is not None:
        return False
    impl = getattr(attn_module, "impl", None)
    if getattr(impl, "use_pcp", False) or getattr(impl, "is_pcp_decode_sharded", False):
        return False
    if getattr(impl, "use_flashmla", False):
        return True
    return not enable_sfa(vllm_config) and supports_strided_mla_cache(vllm_config, attn_module, kv_cache_spec)


def _allocate_kv_cache(
    kv_cache_config: KVCacheConfig,
    shared_layers: dict[str, str],
    device: torch.device,
) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
    """Allocate raw KV cache tensors or K/V pairs indexed by layer name."""
    vllm_config = get_current_vllm_config()
    layer_kv_cache_spec = _get_layer_kv_cache_specs(kv_cache_config)
    if KVPPConfig.from_vllm_config(vllm_config).size > 1:
        caches = allocate_kvpp_cache(vllm_config, kv_cache_config, device)
        return {
            name: parts
            if isinstance(layer_kv_cache_spec[name], AscendSFAIndexerCacheSpec) or len(parts) > 1
            else parts[0]
            for name, parts in caches.items()
        }

    alignment = KV_CACHE_BUFFER_ALIGNMENT

    def allocate_fn(size: int) -> torch.Tensor:
        return _allocate_int8_cache_tensor(size, alignment, device)

    def split_kv_sizes(
        name: str, spec: AttentionSpec, total_bytes: int, *, use_fa_quant: bool = True
    ) -> tuple[int, int]:
        k_dim, v_dim = _get_attention_kv_cache_dims(name, spec)
        k_factor, v_factor = (
            vllm_config.quant_config.get_kv_quant_split_factor(name, [k_dim, v_dim])
            if use_fa_quant and enable_fa_quant(vllm_config)
            else calc_split_factor([k_dim, v_dim])
        )
        return int(total_bytes // k_factor), int(total_bytes // v_factor)

    if (reuse_layout := get_layerwise_reuse_layout(kv_cache_config)) is not None:
        return allocate_cache_backing(kv_cache_config, layer_kv_cache_spec, allocate_fn, reuse_layout.cache_view_sizes)

    if (
        shared_allocated := try_allocate_shared_attention_kv_cache(
            vllm_config, kv_cache_config, layer_kv_cache_spec, allocate_fn, sfa_enabled=enable_sfa(vllm_config)
        )
    ) is not None:
        return shared_allocated

    kv_cache_raw_tensors: dict[str, Any] = {}
    if requires_padded_page_layout(layer_kv_cache_spec.values()) and any(
        d.layer_stride == 0 for d in kv_cache_config.kv_cache_tensors
    ):
        slot_layers: set[str] = set()
        for descriptor in kv_cache_config.kv_cache_tensors:
            names = get_kv_cache_tensor_layers(descriptor)
            if (
                not names
                or descriptor.offset != 0
                or descriptor.layer_stride != 0
                or descriptor.block_stride <= 0
                or descriptor.size != kv_cache_config.num_blocks * descriptor.block_stride
                or any(layer_kv_cache_spec[name].page_size_bytes != descriptor.block_stride for name in names)
            ):
                raise ValueError("Invalid padded shared-slot KV cache descriptor geometry.")
            slot_layers.update(names)
        if layer_kv_cache_spec.keys() != (slot_layers | shared_layers.keys()):
            raise ValueError("Padded shared-slot KV cache descriptors must cover every cache spec.")
        for descriptor in kv_cache_config.kv_cache_tensors:
            backing = allocate_fn(descriptor.size)
            for name in get_kv_cache_tensor_layers(descriptor):
                kv_cache_raw_tensors[name] = backing
        return kv_cache_raw_tensors

    if (qwen4_allocated := allocate_qwen4_kv_cache(kv_cache_config, allocate_fn)) is not None:
        return qwen4_allocated

    use_hybrid_layout = any(isinstance(s, MambaSpec) for s in layer_kv_cache_spec.values()) and any(
        isinstance(s, AttentionSpec) for s in layer_kv_cache_spec.values()
    )
    hybrid_backing = (
        allocate_fn(kv_cache_config.kv_cache_tensors[0].size)
        if use_hybrid_layout or requires_model_hybrid_backing(vllm_config)
        else None
    )
    step_backings: dict[int, torch.Tensor] | None = {} if is_step_model_config(vllm_config) else None
    attn_layers: dict[str, AttentionLayerBase] | None = None

    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        shared_names = get_kv_cache_tensor_layers(kv_cache_tensor)
        if not shared_names:
            continue
        if (
            kpool_tail := allocate_glm5next_kpool_tail_tensor(
                kv_cache_tensor, shared_names, layer_kv_cache_spec, allocate_fn
            )
        ) is not None:
            kv_cache_raw_tensors.update(kpool_tail)
            continue

        example_layer_name = shared_names[0]
        example_spec = layer_kv_cache_spec[example_layer_name]
        has_hidden_state = any(is_hidden_state_cache_spec(layer_kv_cache_spec[ln]) for ln in shared_names)

        if not has_hidden_state and step_backings is not None:
            kv_cache_raw_tensors.update(
                allocate_step_kv_cache_tensor(
                    kv_cache_tensor, shared_names, layer_kv_cache_spec, kv_cache_config, step_backings, allocate_fn
                )
            )
            continue

        if has_hidden_state or hybrid_backing is not None:
            for layer_idx, layer_name in enumerate(shared_names):
                layer_spec = layer_kv_cache_spec[layer_name]
                layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                if is_hidden_state_cache_spec(layer_spec) or hybrid_backing is None:
                    kv_cache_raw_tensors[layer_name] = allocate_fn(layer_size)
                else:
                    start = kv_cache_tensor.offset + layer_idx * kv_cache_tensor.layer_stride
                    end = start + layer_size
                    if has_hidden_state and end > hybrid_backing.numel():
                        raise ValueError(f"Hybrid KV cache view for {layer_name} exceeds the backing allocation.")
                    kv_cache_raw_tensors[layer_name] = hybrid_backing[start:end]
            continue

        if any(isinstance(layer_kv_cache_spec[name], MambaSpec) for name in shared_names) or use_hybrid_layout:
            tensor = allocate_fn(kv_cache_tensor.size)
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = tensor
            continue
        assert isinstance(example_spec, AttentionSpec)

        if isinstance(example_spec, AscendSFAIndexerCacheSpec):
            base_elems = (
                kv_cache_config.num_blocks
                * example_spec.sfa_dcp_replicated_indexer_size
                * example_spec.block_size
                * example_spec.num_kv_heads
            )
            k_tensor_size = base_elems * example_spec.head_size * get_dtype_size(example_spec.dtype)
            if example_spec.scale_dim:
                scale_elem = get_dtype_size(example_spec.scale_dtype)
                scale_tensor_size = base_elems * example_spec.scale_dim * scale_elem
                scale_offset = _align_up(k_tensor_size, scale_elem)
                for layer_name_inner in shared_names:
                    raw = allocate_fn(scale_offset + scale_tensor_size)
                    kv_cache_raw_tensors[layer_name_inner] = (
                        raw[:k_tensor_size],
                        raw[scale_offset : scale_offset + scale_tensor_size],
                    )
            else:
                for layer_name_inner in shared_names:
                    kv_cache_raw_tensors[layer_name_inner] = (allocate_fn(k_tensor_size),)
            continue

        if all(
            _uses_single_raw_mla_cache(vllm_config, layer_name, layer_kv_cache_spec[layer_name])
            for layer_name in shared_names
        ):
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = (
                    allocate_fn(kv_cache_config.num_blocks * layer_kv_cache_spec[layer_name].page_size_bytes),
                )
            continue

        kv_cache_tensor_size = kv_cache_config.num_blocks * example_spec.page_size_bytes
        if getattr(example_spec, "store_on_host", False):
            for layer_name in shared_names:
                layer_spec = layer_kv_cache_spec[layer_name]
                if not getattr(layer_spec, "store_on_host", False):
                    raise ValueError("Sparse KV offload cannot share a cache allocation with device-resident layers")
                k_size, v_size = split_kv_sizes(
                    layer_name,
                    layer_spec,
                    kv_cache_config.num_blocks * layer_spec.page_size_bytes,
                    use_fa_quant=False,
                )
                kv_cache_raw_tensors[layer_name] = allocate_kv_cache_tensors_for_sparse_kv_offload(
                    k_size,
                    v_size,
                    alignment,
                    get_tensor_model_parallel_rank(),
                    get_ascend_config().sparse_kv_offload_config.keep_device_kv_cache,
                    lambda size, align: _allocate_int8_cache_tensor(size, align, device),
                )
        elif enable_sfa(vllm_config) and kv_cache_spec_uses_packed_sfa_main_cache(example_spec):
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = allocate_fn(kv_cache_tensor_size)
        elif type(example_spec) is FullAttentionSpec and not enable_sfa(vllm_config):
            use_dcp = getattr(getattr(vllm_config, "parallel_config", None), "decode_context_parallel_size", 1) > 1
            for layer_name in shared_names:
                layer_spec = layer_kv_cache_spec[layer_name]
                layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
                if type(layer_spec) is not FullAttentionSpec or is_c8_mxfp_kv_quant(vllm_config):
                    kv_cache_raw_tensors[layer_name] = allocate_fn(layer_size)
                    continue
                if attn_layers is None:
                    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
                layer = attn_layers.get(layer_name)
                backend = layer.get_attn_backend() if layer is not None else None
                if (
                    (backend is None or not backend.is_sparse())
                    and not use_dcp
                    and not requires_contiguous_pa_kv_cache(layer, vllm_config, layer_spec)
                ):
                    kv_cache_raw_tensors[layer_name] = allocate_fn(layer_size)
                    continue
                if layer_spec.page_size_bytes != layer_spec.real_page_size_bytes:
                    raise ValueError(
                        f"Sparse Attention backend for {layer_name} requires "
                        "unpadded FullAttention pages for contiguous K/V cache."
                    )
                k_size, v_size = split_kv_sizes(layer_name, layer_spec, layer_size)
                kv_cache_raw_tensors[layer_name] = (allocate_fn(k_size), allocate_fn(v_size))
        else:
            k_size, v_size = split_kv_sizes(example_layer_name, example_spec, kv_cache_tensor_size)
            for layer_name in shared_names:
                kv_cache_raw_tensors[layer_name] = (allocate_fn(k_size), allocate_fn(v_size))

    layer_names = {layer_name for group in kv_cache_config.kv_cache_groups for layer_name in group.layer_names}
    assert layer_names == (kv_cache_raw_tensors.keys() | shared_layers.keys()), (
        "Some layers are not correctly initialized"
    )
    return kv_cache_raw_tensors


def _get_cache_attention_groups(
    kv_cache_config: KVCacheConfig,
    attn_layers: Mapping[str, AttentionLayerBase],
    shared_layers: Mapping[str, str],
    kernel_block_sizes: Sequence[int] = (),
) -> list[AttentionGroup]:
    """Resolve each cache owner's backend and spec without changing placement."""
    attn_groups: list[AttentionGroup] = []
    for group_id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
        group_map: dict[tuple[str, KVCacheSpec, int], AttentionGroup] = {}
        group_order: list[tuple[str, KVCacheSpec, int]] = []
        for layer_name, layer_spec in get_group_layer_layouts(kv_cache_group, excluded_layers=shared_layers).items():
            if isinstance(layer_spec, EncoderOnlyAttentionSpec):
                continue
            layer = attn_layers[layer_name]
            backend = layer.get_attn_backend()
            key = (backend.full_cls_name(), layer_spec, getattr(layer, "num_heads", 0))
            if key not in group_map:
                attn_group = AttentionGroup(
                    backend=backend,
                    layer_names=[layer_name],
                    kv_cache_spec=layer_spec,
                    kv_cache_group_id=group_id,
                )
                if (
                    isinstance(layer_spec, AttentionSpec)
                    and layer_spec.has_layer_views
                    and group_id < len(kernel_block_sizes)
                ):
                    try:
                        kernel_block_size = select_common_block_size(
                            kernel_block_sizes[group_id],
                            [backend],
                            [layer_spec],
                            **({} if vllm_version_is("0.34.0") else {"layer_names": [[layer_name]]}),
                        )
                    except ValueError:
                        kernel_block_size = kernel_block_sizes[group_id]
                    if kernel_block_size != layer_spec.block_size:
                        attn_group.kernel_block_size = kernel_block_size
                group_map[key] = attn_group
                group_order.append(key)
            else:
                group_map[key].layer_names.append(layer_name)
        attn_groups.extend(group_map[key] for key in group_order)
    return attn_groups


def create_cache_component_views(
    raw_tensor: torch.Tensor,
    cache_shapes: Sequence[tuple[int, ...]],
    cache_dtypes: Sequence[torch.dtype],
    block_stride: int,
) -> list[torch.Tensor]:
    """Create dense page-internal components with a fixed physical page stride."""
    base = raw_tensor.storage_offset() * raw_tensor.element_size()
    offset = base
    views = []
    for shape, dtype in zip(cache_shapes, cache_dtypes):
        itemsize = get_dtype_size(dtype)
        if offset % itemsize or block_stride % itemsize:
            raise ValueError(f"Cache component placement is not aligned to {dtype}.")
        component_bytes = math.prod(shape[1:]) * itemsize
        if offset - base + (shape[0] - 1) * block_stride + component_bytes > raw_tensor.nbytes:
            raise ValueError("Cache view exceeds the backing allocation")
        views.append(
            torch.as_strided(
                raw_tensor.view(dtype),
                shape,
                (block_stride // itemsize, *row_major_strides(shape)[1:]),
                storage_offset=offset // itemsize,
            )
        )
        offset += component_bytes
    return views


def create_contiguous_cache_component_views(
    raw_tensor: torch.Tensor,
    cache_shapes: Sequence[tuple[int, ...]],
    cache_dtypes: Sequence[torch.dtype],
) -> list[torch.Tensor]:
    """Create contiguous component planes sequentially across a layer's byte slice."""
    base = raw_tensor.storage_offset() * raw_tensor.element_size()
    offset = 0
    views = []
    for shape, dtype in zip(cache_shapes, cache_dtypes, strict=True):
        itemsize = get_dtype_size(dtype)
        if (base + offset) % itemsize:
            raise ValueError(f"Cache component placement is not aligned to {dtype}.")
        size = math.prod(shape) * itemsize
        if offset + size > raw_tensor.nbytes:
            raise ValueError("Cache view exceeds the backing allocation")
        views.append(raw_tensor.narrow(0, offset, size).view(dtype).view(shape))
        offset += size
    return views


def _runtime_cache_groups(
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int],
) -> Iterable[tuple[AttentionGroup, int]]:
    for group in attn_groups:
        if group.kv_cache_group_id < len(kernel_block_sizes):
            yield group, group.kernel_block_size or kernel_block_sizes[group.kv_cache_group_id]


def create_kv_cache_runtime_views(
    kv_cache_config: KVCacheConfig,
    backing: torch.Tensor,
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int],
    shared_layers: Mapping[str, str],
    layout: Any = None,
) -> dict[str, Any]:
    """Delegate component views to backends using the descriptor placements."""
    placements = {
        name: (descriptor, layer_index)
        for descriptor in kv_cache_config.kv_cache_tensors
        for layer_index, name in enumerate(descriptor.layers)
    }
    caches: dict[str, Any] = {}
    for group, kernel_block_size in _runtime_cache_groups(attn_groups, kernel_block_sizes):
        spec = group.kv_cache_spec
        backend = getattr(group, "backend", None)
        uses_contiguous = getattr(backend, "uses_contiguous_cache_components", False)
        uses_hnd_fn = getattr(backend, "uses_hnd_runtime_views", None)
        uses_hnd = bool(uses_hnd_fn(layout)) if callable(uses_hnd_fn) else False
        wrap_views = getattr(backend, "wrap_kv_cache_views", None)
        for name in group.layer_names:
            descriptor, layer_index = placements[name]
            num_blocks = kv_cache_config.num_blocks_of(descriptor)
            if num_blocks <= 0:
                raise ValueError(f"KV cache placement for {name} requires a positive block count.")
            start = descriptor.offset + layer_index * descriptor.layer_stride
            span = (num_blocks - 1) * descriptor.block_stride + spec.page_size_bytes
            if start < 0 or descriptor.block_stride < spec.page_size_bytes or start + span > backing.nbytes:
                raise ValueError(f"KV cache placement for {name} exceeds its backing allocation.")
            raw = backing[start : start + span]
            if isinstance(spec, MambaSpec):
                components = create_cache_component_views(
                    raw, [(num_blocks, *shape) for shape in spec.shapes], list(spec.dtypes), descriptor.block_stride
                )
                caches[name] = wrap_views(components) if wrap_views is not None else components
                continue
            shapes = backend.get_runtime_shapes(spec, num_blocks, layout, kernel_block_size=kernel_block_size)
            dtypes = (spec.dtype, spec.scale_dtype) if getattr(spec, "scale_dim", 0) else (spec.dtype,) * len(shapes)
            cache_shapes = [
                (blocks, heads, tokens, *inner, content_bytes // get_dtype_size(dtype))
                if uses_hnd
                else (blocks, tokens, heads, *inner, content_bytes // get_dtype_size(dtype))
                for (blocks, heads, tokens, *inner, content_bytes), dtype in zip(shapes, dtypes, strict=True)
            ]
            if uses_contiguous:
                if descriptor.block_stride != spec.page_size_bytes:
                    raise ValueError(
                        f"Contiguous cache components for {name} require dense layer blocks "
                        f"(block_stride={descriptor.block_stride}, page_size_bytes={spec.page_size_bytes})."
                    )
                components = create_contiguous_cache_component_views(raw, cache_shapes, dtypes)
            else:
                pages_per_block, rem_blocks = divmod(shapes[0][0], num_blocks)
                if rem_blocks != 0 or descriptor.block_stride % pages_per_block != 0:
                    raise ValueError(f"Invalid kernel page ratio for {name}.")
                if pages_per_block > 1 and descriptor.block_stride != spec.page_size_bytes:
                    raise ValueError(
                        f"Multi-page blocks for {name} require unpadded block_stride "
                        f"(block_stride={descriptor.block_stride}, page_size_bytes={spec.page_size_bytes})."
                    )
                components = create_cache_component_views(
                    raw, cache_shapes, dtypes, descriptor.block_stride // pages_per_block
                )
            caches[name] = wrap_views(components) if wrap_views is not None else components
    for name, target in shared_layers.items():
        caches[name] = caches[target]
    return caches


def _resolve_cache_attention_groups(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    kernel_block_sizes: Sequence[int],
) -> tuple[dict[str, AttentionLayerBase], dict[str, str], list[AttentionGroup]]:
    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
    compilation_config = getattr(vllm_config, "compilation_config", None)
    shared_layers = (
        get_shared_kv_cache_layers(vllm_config)
        if getattr(compilation_config, "static_forward_context", None) is not None
        else {
            layer_name: target_layer
            for layer_name, layer in attn_layers.items()
            if (target_layer := getattr(layer, "kv_sharing_target_layer_name", None))
        }
    )
    return (
        attn_layers,
        shared_layers,
        _get_cache_attention_groups(kv_cache_config, attn_layers, shared_layers, kernel_block_sizes),
    )


def unified_allocate_kv_cache(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: Any,
    kernel_block_sizes: list[int],
    *,
    attn_groups: Sequence[AttentionGroup] | None = None,
    shared_layers: Mapping[str, str] | None = None,
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Materialize the shared pool described by upstream byte placements."""
    if not kv_cache_config.kv_cache_tensors:
        return {}
    sizes = {descriptor.size for descriptor in kv_cache_config.kv_cache_tensors}
    if len(sizes) != 1:
        raise ValueError("Unified KV cache descriptors must share one backing allocation.")
    if attn_groups is None or shared_layers is None:
        _, resolved_shared, resolved_groups = _resolve_cache_attention_groups(
            get_current_vllm_config(), kv_cache_config, kernel_block_sizes
        )
        shared_layers = resolved_shared if shared_layers is None else shared_layers
        attn_groups = resolved_groups if attn_groups is None else attn_groups
    backing_size = sizes.pop()
    logger.info("Allocating unified KV cache: %d bytes", backing_size)
    buf = (
        allocate(backing_size)
        if allocate is not None
        else _allocate_int8_cache_tensor(backing_size, KV_CACHE_BUFFER_ALIGNMENT, device)
    )
    return create_kv_cache_runtime_views(kv_cache_config, buf, attn_groups, kernel_block_sizes, shared_layers, layout)


def _can_use_unified_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    attn_layers: Mapping[str, AttentionLayerBase],
    attn_groups: Sequence[AttentionGroup],
    kernel_block_sizes: Sequence[int],
    layout: Any = None,
) -> bool:
    """Whether all runtime cache groups satisfy unified-pool operator and view invariants."""
    if (
        KVPPConfig.from_vllm_config(vllm_config).size > 1
        or get_layerwise_reuse_layout(kv_cache_config) is not None
        or is_c8_mxfp_kv_quant(vllm_config)
        or enable_fa_quant(vllm_config)
        or any(getattr(g.kv_cache_spec, "store_on_host", False) for g in attn_groups)
    ):
        return False
    enable_c8_quant = bool(getattr(getattr(vllm_config, "quant_config", None), "enable_c8_quant", False))
    strides = {name: d.block_stride for d in kv_cache_config.kv_cache_tensors for name in d.layers}
    for group, _ in _runtime_cache_groups(attn_groups, kernel_block_sizes):
        spec = group.kv_cache_spec
        if isinstance(spec, MambaSpec):
            if any(strides.get(name, 0) < spec.page_size_bytes for name in group.layer_names):
                return False
            continue
        backend = getattr(group, "backend", None)
        supports = getattr(backend, "supports_unified_runtime_views", None)
        if not (bool(supports()) if callable(supports) else callable(getattr(backend, "get_runtime_shapes", None))):
            return False
        for name in group.layer_names:
            impl = getattr(attn_layers.get(name), "impl", None)
            if any(getattr(impl, attr, False) for attr in ("use_flashmla", "enable_kv_nz", "fa_quant_layer")):
                return False
        uses_hnd_fn = getattr(backend, "uses_hnd_runtime_views", None)
        if callable(uses_hnd_fn) and uses_hnd_fn(layout):
            if enable_c8_quant or (
                type(spec) is FullAttentionSpec
                and any(
                    requires_contiguous_pa_kv_cache(attn_layers.get(name), vllm_config, spec)
                    for name in group.layer_names
                )
            ):
                return False
        if getattr(backend, "uses_contiguous_cache_components", False) and (
            getattr(spec, "page_size_padded", None) is not None
            or any(strides.get(name) != spec.page_size_bytes for name in group.layer_names)
        ):
            return False
    return True


def allocate_kv_cache_main(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: Any,
    kernel_block_sizes: list[int],
    *,
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Allocate Ascend KV cache through vLLM main's #51718 entry point."""
    vllm_config = get_current_vllm_config()
    if uses_unconditional_unified_kv_cache(vllm_config):
        return unified_allocate_kv_cache(kv_cache_config, device, layout, kernel_block_sizes, allocate=allocate)

    attn_layers, shared_layers, attn_groups = _resolve_cache_attention_groups(
        vllm_config, kv_cache_config, kernel_block_sizes
    )
    can_use_unified = lambda: _can_use_unified_kv_cache(
        vllm_config, kv_cache_config, attn_layers, attn_groups, kernel_block_sizes, layout=layout
    )
    if uses_gated_unified_kv_cache(
        vllm_config, kv_cache_config, can_use_unified=can_use_unified, sfa_enabled=lambda: enable_sfa(vllm_config)
    ) or (allocate is not None and can_use_unified()):
        return unified_allocate_kv_cache(
            kv_cache_config,
            device,
            layout,
            kernel_block_sizes,
            attn_groups=attn_groups,
            shared_layers=shared_layers,
            allocate=allocate,
        )
    if allocate is not None:
        raise NotImplementedError(
            "Custom KV cache allocator requires a unified single-backing KV cache layout on Ascend."
        )

    raw_tensors = _allocate_kv_cache(kv_cache_config, shared_layers=shared_layers, device=device)
    if len(kv_cache_config.kv_cache_groups) == 1 and get_layerwise_reuse_layout(kv_cache_config) is not None:
        for group in attn_groups:
            prepare_view = getattr(group.backend, "prepare_layerwise_cache_view", None)
            if prepare_view is not None:
                for layer_name in group.layer_names:
                    raw_cache = raw_tensors[layer_name]
                    if isinstance(raw_cache, torch.Tensor):
                        raw_tensors[layer_name] = prepare_view(raw_cache, group.kv_cache_spec, attn_layers[layer_name])
    return _reshape_kv_cache_v2(
        attn_groups=attn_groups,
        kv_cache_raw_tensors=raw_tensors,
        cache_dtype=vllm_config.cache_config.cache_dtype,
        kernel_block_sizes=kernel_block_sizes,
        shared_kv_cache_layers=shared_layers,
        kv_cache_config=kv_cache_config,
    )


def _reshape_mamba_kv_cache(raw_cache: torch.Tensor, kv_cache_spec: MambaSpec) -> list[torch.Tensor]:
    """Create logical state views over padded physical hybrid pages."""
    physical_page_size = kv_cache_spec.page_size_padded or kv_cache_spec.page_size_bytes
    if raw_cache.numel() % physical_page_size:
        raise ValueError("Mamba cache allocation is not a whole number of physical pages.")
    num_blocks = raw_cache.numel() // physical_page_size
    return create_cache_component_views(
        raw_cache,
        [(num_blocks, *shape) for shape in kv_cache_spec.shapes],
        list(kv_cache_spec.dtypes),
        physical_page_size,
    )


def _reshape_kv_cache_v2(
    attn_groups: Sequence[AttentionGroup],
    kv_cache_raw_tensors: dict[str, Any],
    cache_dtype: str,
    kernel_block_sizes: list[int],
    shared_kv_cache_layers: dict[str, str],
    kv_cache_config: "KVCacheConfig | None" = None,
) -> dict[str, Any]:
    if kv_cache_config is None:
        raise ValueError("Reshape KV cache requires KVCacheConfig.")

    vllm_config = get_current_vllm_config()
    layer_kv_cache_spec = _get_layer_kv_cache_specs(kv_cache_config)
    kv_caches: dict[str, Any] = {}
    qwen4_layout = build_qwen4_kv_cache_layout(kv_cache_config.kv_cache_groups, kv_cache_config.num_blocks)
    has_layerwise_reuse = get_layerwise_reuse_layout(kv_cache_config) is not None
    for group, selected_kernel_block_size in _runtime_cache_groups(attn_groups, kernel_block_sizes):
        group_spec = group.kv_cache_spec
        kernel_block_size = selected_kernel_block_size
        if isinstance(group_spec, AttentionSpec) and group_spec.num_states != group_spec.block_size:
            kernel_block_size = (
                group_spec.get_num_kernel_states(selected_kernel_block_size)
                if getattr(group_spec, "indexes_kv_by_block_stride", False)
                else group_spec.num_states
            )

        for layer_name in group.layer_names:
            if layer_name in shared_kv_cache_layers:
                continue
            kv_cache_spec = layer_kv_cache_spec[layer_name]
            raw_cache = kv_cache_raw_tensors[layer_name]

            if type(kv_cache_spec) is FullAttentionSpec and is_c8_mxfp_kv_quant(vllm_config):
                if not isinstance(raw_cache, torch.Tensor):
                    raise ValueError("C8_MXFP requires one combined raw allocation per layer.")
                kv_caches[layer_name] = mxfp_cache_views_for_spec(raw_cache, kv_cache_spec, kernel_block_size)
                continue

            if (
                qwen4_view := reshape_qwen4_kv_cache_layer(
                    qwen4_layout,
                    layer_name,
                    raw_cache,
                    selected_kernel_block_size,
                    kernel_block_size,
                    has_layerwise_reuse=has_layerwise_reuse,
                )
            ) is not None:
                kv_caches[layer_name] = qwen4_view
                continue

            if isinstance(group_spec, AscendSFAIndexerCacheSpec):
                raw_parts = raw_cache if isinstance(raw_cache, tuple) else (raw_cache,)
                num_blocks, remainder = divmod(sum(p.numel() for p in raw_parts), group_spec.page_size_bytes)
                assert remainder == 0 and num_blocks >= kv_cache_config.num_blocks
                assert group_spec.block_size % kernel_block_size == 0

                parts_per_block = group_spec.sfa_dcp_replicated_indexer_size * (
                    group_spec.block_size // kernel_block_size
                )
                shape_args = (num_blocks * parts_per_block, kernel_block_size, group_spec.num_kv_heads)
                shapes = [group.backend.get_kv_cache_shape(*shape_args, group_spec.head_size)]
                dtypes = [group_spec.dtype]
                if group_spec.scale_dim:
                    scale_shape = group.backend.get_kv_cache_shape(*shape_args, group_spec.scale_dim)
                    if group_spec.cache_sparse_li_c4:
                        scale_shape = (*scale_shape[:-1], group_spec.scale_dim // 2, 2)
                    shapes.append(scale_shape)
                    dtypes.append(group_spec.scale_dtype)

                if isinstance(raw_cache, torch.Tensor) and group_spec.scale_dim:
                    page_bytes = group_spec.page_size_bytes // parts_per_block
                    kv_caches[layer_name] = tuple(create_cache_component_views(raw_cache, shapes, dtypes, page_bytes))
                else:
                    kv_caches[layer_name] = tuple(
                        part.view(dtype).view(shape)
                        for part, dtype, shape in zip(raw_parts, dtypes, shapes, strict=True)
                    )
                continue

            if getattr(kv_cache_spec, "store_on_host", False):
                kv_caches[layer_name] = reshape_kv_cache_tensors_for_sparse_kv_offload(
                    raw_cache,
                    kv_cache_spec,
                    group.backend,
                    get_tensor_model_parallel_rank(),
                    vllm_config,
                    get_ascend_config().sparse_kv_offload_config,
                )
                continue

            if is_hidden_state_cache_spec(kv_cache_spec):
                if not isinstance(raw_cache, torch.Tensor):
                    raise ValueError(f"Hidden-state cache for {layer_name} must use one raw tensor.")
                if raw_cache.numel() % kv_cache_spec.page_size_bytes:
                    raise ValueError(f"KV cache for {layer_name} is not a whole number of pages.")
                num_blocks = raw_cache.numel() // kv_cache_spec.page_size_bytes
                if num_blocks < kv_cache_config.num_blocks:
                    raise ValueError(f"Hidden-state cache for {layer_name} has fewer blocks than KVCacheManager.")
                kv_caches[layer_name] = make_page_strided_cache_view(
                    raw_cache,
                    (
                        num_blocks,
                        kv_cache_spec.num_heads,
                        kv_cache_spec.num_states,
                        kv_cache_spec.state_content_size_bytes // get_dtype_size(kv_cache_spec.dtype),
                    ),
                    kv_cache_spec.dtype,
                    kv_cache_spec.page_size_bytes,
                )
                continue

            if (
                glm5_view := reshape_glm5next_kv_cache_layer(
                    layer_name,
                    kv_cache_spec,
                    raw_cache,
                    attn_backend=getattr(group, "backend", None),
                    num_blocks=kv_cache_config.num_blocks,
                    kernel_block_size=kernel_block_size,
                )
            ) is not None:
                kv_caches[layer_name] = glm5_view
                continue

            if isinstance(kv_cache_spec, MambaSpec):
                if not isinstance(raw_cache, torch.Tensor):
                    raise ValueError(f"Mamba cache for {layer_name} must use one raw tensor.")
                mamba_cache = _reshape_mamba_kv_cache(raw_cache, kv_cache_spec)
                if mamba_cache[0].shape[0] < kv_cache_config.num_blocks:
                    raise ValueError(f"Mamba cache for {layer_name} has fewer blocks than KVCacheManager.")
                kv_caches[layer_name] = mamba_cache
                continue

            single_raw_mla_cache = get_single_raw_mla_backing(raw_cache)
            if single_raw_mla_cache is not None and _uses_single_raw_mla_cache(vllm_config, layer_name, kv_cache_spec):
                kernel_blocks_per_manager = kv_cache_spec.block_size // kernel_block_size
                slot_bytes = kv_cache_spec.page_size_bytes // kernel_blocks_per_manager
                component_shape = (
                    kv_cache_config.num_blocks * kernel_blocks_per_manager,
                    kernel_block_size,
                    kv_cache_spec.num_kv_heads,
                )
                nope_dim, rope_dim = _get_attention_kv_cache_dims(layer_name, kv_cache_spec)
                if vllm_config.compilation_config.static_forward_context[layer_name].impl.use_flashmla:
                    kv_caches[layer_name] = make_page_strided_cache_view(
                        single_raw_mla_cache,
                        (*component_shape, nope_dim + rope_dim),
                        kv_cache_spec.dtype,
                        slot_bytes,
                    )
                else:
                    kv_caches[layer_name] = _reshape_combined_mla_kv_cache(
                        single_raw_mla_cache,
                        (*component_shape, nope_dim),
                        (*component_shape, rope_dim),
                        kv_cache_spec.dtype,
                        kv_cache_spec.page_size_bytes,
                        kernel_blocks_per_manager,
                    )
                continue

            if (
                step5_view := reshape_step5_aux_kv_cache(
                    layer_name, kv_cache_spec, raw_cache, kv_cache_config.num_blocks
                )
            ) is not None:
                kv_caches[layer_name] = step5_view
                continue

            if not isinstance(kv_cache_spec, AttentionSpec):
                raise TypeError(f"Unsupported KV cache spec: {type(kv_cache_spec).__name__}.")

            if isinstance(raw_cache, tuple):
                total_bytes = raw_cache[0].numel() + raw_cache[1].numel()
                page_stride_bytes = kv_cache_spec.page_size_bytes
            else:
                total_bytes = raw_cache.numel()
                page_stride_bytes = kv_cache_spec.page_size_padded or kv_cache_spec.page_size_bytes

            if total_bytes % page_stride_bytes:
                raise ValueError(f"KV cache for {layer_name} is not a whole number of pages.")
            num_blocks = total_bytes // page_stride_bytes
            num_blocks_per_kv_block = kv_cache_spec.num_states // kernel_block_size
            kv_cache_shape = group.backend.get_kv_cache_shape(
                num_blocks * num_blocks_per_kv_block,
                kernel_block_size,
                kv_cache_spec.num_kv_heads,
                kv_cache_spec.head_size,
                (getattr(kv_cache_spec, "cache_dtype_str", None) or "auto")
                if getattr(kv_cache_spec, "is_draft", False)
                else cache_dtype,
            )
            if isinstance(kv_cache_spec, (AscendMLAAttentionSpec, MLAAttentionSpec)) and (
                get_kv_cache_compression_ratio(kv_cache_spec) > 1
            ):
                if (raw_single := get_single_raw_mla_backing(raw_cache)) is None:
                    raise ValueError(f"Compressed indexer cache for {layer_name} must be a single tensor.")
                shape = tuple(kv_cache_shape)
                strides = row_major_strides(shape)
                typed_slot = raw_single.view(kv_cache_spec.dtype)
                if strides[0] * shape[0] != typed_slot.numel():
                    raise ValueError(
                        f"Compressed indexer cache for {layer_name} does not exactly fill the small slot: "
                        f"packed={strides[0] * shape[0]} elements, slot={typed_slot.numel()}."
                    )
                kv_caches[layer_name] = (torch.as_strided(typed_slot, size=shape, stride=strides),)
                continue

            if enable_sfa(vllm_config) and kv_cache_spec_uses_packed_sfa_main_cache(kv_cache_spec):
                k_shape: tuple[int, ...] = (*kv_cache_shape[:3], kv_cache_spec.head_size)
                kv_caches[layer_name] = (raw_cache.view(kv_cache_spec.dtype).view(k_shape),)
                continue

            if isinstance(kv_cache_spec, (AscendMLAAttentionSpec, MLAAttentionSpec)):
                k_dim, v_dim = _get_attention_kv_cache_dims(layer_name, kv_cache_spec)
                k_shape = (*kv_cache_shape[:3], k_dim)
                v_shape: tuple[int, ...] = (*kv_cache_shape[:3], v_dim)
            else:
                k_shape = kv_cache_shape[1:]
                v_shape = (*kv_cache_shape[1:-1], getattr(kv_cache_spec, "head_size_v", kv_cache_spec.head_size))

            k_dtype = v_dtype = kv_cache_spec.dtype
            if (
                isinstance(kv_cache_spec, AscendMLAAttentionSpec)
                and not enable_sfa(vllm_config)
                and enable_fa_quant(vllm_config)
            ):
                k_dtype, v_dtype = vllm_config.quant_config.get_kv_quant_dtype(
                    layer_name, kv_cache_spec.dtype, vllm_config.model_config
                )

            if isinstance(raw_cache, tuple):
                kv_caches[layer_name] = (
                    raw_cache[0].view(k_dtype).view(k_shape),
                    raw_cache[1].view(v_dtype).view(v_shape),
                )
            else:
                if k_dtype != v_dtype:
                    raise ValueError("Combined hybrid K/V cache requires matching K/V dtypes.")
                kv_caches[layer_name] = (
                    _reshape_combined_mla_kv_cache(
                        raw_cache, k_shape, v_shape, k_dtype, page_stride_bytes, num_blocks_per_kv_block
                    )
                    if isinstance(kv_cache_spec, (AscendMLAAttentionSpec, MLAAttentionSpec))
                    else _reshape_combined_attention_kv_cache(
                        raw_cache, kv_cache_shape, k_dtype, page_stride_bytes, num_blocks_per_kv_block
                    )
                )

    for layer_name, target_layer_name in shared_kv_cache_layers.items():
        kv_caches[layer_name] = kv_caches[target_layer_name]
    return kv_caches
