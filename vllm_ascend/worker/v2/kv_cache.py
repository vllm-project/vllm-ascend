# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/attn_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#


import math
from collections.abc import Collection, Iterable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import (
    VllmConfig,
    get_current_vllm_config,
    get_layers_from_vllm_config,
)
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import AttentionGroup, customize_layer_config

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.attention_int8_gqa import AscendQFAInt8CacheSpec, qfa_int8_cache_spec
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    SlidingWindowSpec,
    bridge_attention_layout,
)
from vllm_ascend.attention.kv_cache_interface import (
    AscendCacheComponents,
    AscendMLAAttentionSpec,
    AscendPackedAttentionSpec,
    AscendSFAIndexerCacheSpec,
    create_cache_component_views,
    get_shared_backing_layers,
    is_dense_kv_spec,
    split_cache_pages,
)
from vllm_ascend.attention.utils import (
    requires_contiguous_pa_kv_cache,
    supports_strided_mla_cache,
    use_component_major_mla_pd_layout,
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
from vllm_ascend.distributed.kv_transfer.utils.utils import align_memory
from vllm_ascend.models.qwen4_exp.cache_config import Qwen4KVCacheLayout, build_qwen4_kv_cache_layout
from vllm_ascend.quantization.utils import enable_fa_quant
from vllm_ascend.utils import (
    calc_split_factor,
    enable_sfa,
    is_hidden_state_cache_spec,
    is_qfa_int8_kv_quant,
    kv_cache_spec_uses_packed_sfa_main_cache,
    vllm_version_is,
)
from vllm_ascend.worker.kv_cache_placement import get_kvpp_allocation_plan

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

# Scoped to the current NPU runner's initialization, including nested calls.
INITIALIZING_RUNNER: ContextVar["NPUModelRunner | None"] = ContextVar("ascend_kv_runner", default=None)


@contextmanager
def kv_cache_runner(runner: "NPUModelRunner"):
    """Limit the Core allocation and connector adapters to this runner initialization."""
    token = INITIALIZING_RUNNER.set(runner)
    try:
        yield
    finally:
        INITIALIZING_RUNNER.reset(token)


def adapt_kv_cache_layer_configs(
    vllm_config: VllmConfig, configs: dict[str, KVCacheLayerConfig]
) -> dict[str, KVCacheLayerConfig]:
    """Attach Ascend storage layouts to Core's collected and customized layer configs."""
    for name, config in configs.items():
        spec = config.spec
        if type(spec) not in (AttentionSpec, FullAttentionSpec, SlidingWindowSpec) and not isinstance(
            spec, AscendPackedAttentionSpec
        ):
            continue
        layer = vllm_config.compilation_config.static_forward_context[name]
        if (
            config.is_draft
            and issubclass(config.manager_cls, SlidingWindowManager)
            and isinstance(layer, Attention)
            and spec.page_size_padded is not None
            and spec.page_size_padded < spec.real_page_size_bytes
        ):
            # v0.35 can give a draft the target's undersized page. Recompute
            # the kernel block size without changing the target configuration.
            draft_config = copy(vllm_config)
            draft_config.cache_config = copy(vllm_config.cache_config)
            draft_config.cache_config.skip_page_size_padded = None
            draft = layer.get_kv_cache_config(draft_config)
            assert draft is not None
            draft = customize_layer_config(layer.get_attn_backend(), draft, name)
            config = replace(draft, is_draft=True, spec=replace(draft.spec, dcp_sharded=spec.dcp_sharded))
            spec = config.spec

        full_spec_cls = type(spec) if isinstance(spec, AscendPackedAttentionSpec) else FullAttentionSpec
        if (
            type(spec) is AttentionSpec
            and config.manager_cls is FullAttentionManager
            and spec.dtype == torch.int8
            and is_qfa_int8_kv_quant(vllm_config)
        ):
            config = replace(config, spec=qfa_int8_cache_spec(spec))
            full_spec_cls = AscendQFAInt8CacheSpec
        layout = bridge_attention_layout(config, full_spec_cls)
        if type(layout) is FullAttentionSpec and requires_contiguous_pa_kv_cache(layer, vllm_config, layout):
            layout = replace(layout, contiguous_cache_components=True)
        if layout is not configs[name].spec:
            configs[name] = replace(config, spec=layout)
    return configs


def _get_layer_kv_cache_specs(
    kv_cache_config: KVCacheConfig,
    shared_layers: Collection[str] = (),
) -> dict[str, KVCacheSpec]:
    return {
        name: spec
        for group in kv_cache_config.kv_cache_groups
        for name, spec in group.kv_cache_specs.items()
        if name not in shared_layers
    }


def _get_attention_kv_cache_dims(
    layer_name: str,
    kv_cache_spec: AttentionSpec,
) -> tuple[int, int]:
    if isinstance(kv_cache_spec, AscendMLAAttentionSpec):
        if kv_cache_spec.kv_lora_rank is not None and kv_cache_spec.qk_rope_head_dim is not None:
            return kv_cache_spec.kv_lora_rank, kv_cache_spec.qk_rope_head_dim
        attn_layers = get_layers_from_vllm_config(get_current_vllm_config(), AttentionLayerBase, [layer_name])
        attn_layer = attn_layers[layer_name]
        if not isinstance(attn_layer, MLAAttention):
            raise TypeError(f"Expected an MLAAttention layer for {layer_name}, got {type(attn_layer).__name__}.")
        return attn_layer.kv_lora_rank, attn_layer.qk_rope_head_dim

    return kv_cache_spec.head_size, kv_cache_spec.head_size_v


def _resolve_mla_storage_spec(
    spec: AscendMLAAttentionSpec, layer_name: str, *, separate: bool
) -> AscendMLAAttentionSpec:
    incomplete = spec.kv_lora_rank is None or spec.qk_rope_head_dim is None
    if incomplete:
        latent, rope = _get_attention_kv_cache_dims(layer_name, spec)
        spec = replace(spec, kv_lora_rank=latent, qk_rope_head_dim=rope)
    if separate:
        # PCP and some connectors require independent planes even for FlashMLA.
        if spec.mla_cache_layout != "component_major":
            spec = replace(spec, mla_cache_layout="component_major")
    elif incomplete and spec.mla_cache_layout is None:
        config = get_current_vllm_config()
        if _uses_single_raw_mla_cache(config, layer_name, spec):
            impl = config.compilation_config.static_forward_context[layer_name].impl
            spec = replace(spec, mla_cache_layout="token_interleaved" if impl.use_flashmla else "component_major")
    return spec


def _allocate_int8_cache_tensor(
    numel: int,
    alignment: int,
    device: torch.device,
) -> torch.Tensor:
    """Allocate an int8 raw cache tensor.

    When KV transfer is enabled, the returned tensor's data_ptr is aligned
    to `alignment`. This keeps the original Mooncake/ADXL alignment behavior.
    """
    if numel <= 0:
        raise ValueError(f"Invalid cache tensor size: {numel}")

    vllm_config = get_current_vllm_config()
    if vllm_config.kv_transfer_config is None:
        return torch.zeros(numel, dtype=torch.int8, device=device)

    raw_tensor = torch.zeros(
        numel + alignment,
        dtype=torch.int8,
        device=device,
    )
    return align_memory(raw_tensor, alignment)[:numel]


def _uses_single_raw_mla_cache(
    vllm_config: VllmConfig,
    layer_name: str,
    kv_cache_spec: KVCacheSpec,
) -> bool:
    """Whether an MLA layer uses the Ascend single raw backing protocol."""
    if not isinstance(kv_cache_spec, AscendMLAAttentionSpec) or not kv_cache_spec.supports_single_raw_backing:
        return False
    if kv_cache_spec.mla_cache_layout is None and kv_cache_spec.kv_lora_rank is not None and enable_sfa(vllm_config):
        return False
    if not use_component_major_mla_pd_layout(vllm_config):
        return False

    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase, [layer_name])
    attn_module = attn_layers.get(layer_name)
    if not isinstance(attn_module, MLAAttention) or getattr(attn_module, "indexer", None) is not None:
        return False
    impl = getattr(attn_module, "impl", None)
    if getattr(impl, "use_pcp", False) or getattr(impl, "is_pcp_decode_sharded", False):
        # PCP gathers and sharded-decode writes still use the legacy
        # preprocessing contract. Keep their allocation compatible with it.
        return False
    if getattr(impl, "use_flashmla", False):
        # The external reader retains its fused-cache contract, including
        # DCP. Native FIA continues to follow the dependency's exclusions.
        return True
    return not enable_sfa(vllm_config) and supports_strided_mla_cache(vllm_config, attn_module, kv_cache_spec)


def can_share_full_and_sliding_kv_cache(vllm_config: VllmConfig, specs: Iterable[KVCacheSpec]) -> bool:
    """Keep Gemma 4's budget and the V2 runner on the same dense layout.

    Equal physical pages let full and sliding-window groups overlay the same
    pool even when their head dimensions and tokens per block differ. Keep
    specialized/quantized caches and distributed transfer on their existing
    allocation paths. Limit this regression fix to Gemma 4 so other models
    retain their existing allocation behavior.
    """
    model_config = getattr(vllm_config, "model_config", None)
    text_config = getattr(model_config, "hf_text_config", None)
    if getattr(text_config, "model_type", None) != "gemma4_text":
        return False
    if vllm_config.cache_config.cache_dtype not in ("auto", "float16", "bfloat16"):
        return False
    specs = tuple(specs)
    if {type(spec) for spec in specs} != {FullAttentionSpec, SlidingWindowSpec}:
        return False
    if vllm_config.kv_transfer_config is not None:
        return False
    parallel_config = vllm_config.parallel_config
    if parallel_config.decode_context_parallel_size != 1 or parallel_config.prefill_context_parallel_size != 1:
        return False
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if not (layout.is_layer_compact and layout.is_block_compact):
        return False
    return len({spec.page_size_bytes for spec in specs}) == 1 and all(
        spec.dtype in (torch.float16, torch.bfloat16)
        and spec.kv_quant_mode == KVQuantMode.NONE
        and spec.head_size == spec.head_size_v
        and spec.page_size_bytes == spec.real_page_size_bytes
        and spec.tokens_per_state == 1
        and spec.num_head_slots is None
        and spec.state_content_bytes is None
        for spec in specs
    )


def _allocate_kv_cache(
    kv_cache_config: KVCacheConfig,
    shared_layers: dict[str, str],
    device: torch.device,
    *,
    qwen4_cache_layout: Qwen4KVCacheLayout | None = None,
) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
    """Allocate raw layer buffers for layouts outside Core's single-pool path.

    Transfer buffers use 2 MiB alignment. Shared descriptors preserve their
    planned offsets, while live hidden-state dumps need private storage.
    """
    vllm_config = get_current_vllm_config()
    kv_cache_raw_tensors: dict[str, Any] = {}

    def allocate(size: int, alignment: int = KV_CACHE_BUFFER_ALIGNMENT) -> torch.Tensor:
        return _allocate_int8_cache_tensor(size, alignment, device)

    layer_kv_cache_spec = _get_layer_kv_cache_specs(kv_cache_config, shared_layers)
    reuse_layout = get_layerwise_reuse_layout(kv_cache_config)
    if reuse_layout is not None:
        if any(not getattr(spec, "supports_layerwise_reuse", True) for spec in layer_kv_cache_spec.values()):
            raise ValueError("The requested cache layout does not support layerwise cache reuse.")
        return allocate_cache_backing(
            kv_cache_config,
            layer_kv_cache_spec,
            allocate,
            reuse_layout.cache_view_sizes,
        )

    if qwen4_cache_layout is not None:
        return qwen4_cache_layout.allocate_backing(allocate)

    attn_layers: dict[str, AttentionLayerBase] | None = None
    model = getattr(vllm_config, "model_config", None)
    is_step_model = getattr(getattr(model, "hf_text_config", None), "model_type", None) in STEP_SHARED_CACHE_MODELS
    # K3.1 PP ranks can contain only recurrent or draft owners.
    paired = getattr(getattr(model, "hf_config", None), "model_type", None) == "kimi_k31"
    hybrid = any(isinstance(s, MambaSpec) for s in layer_kv_cache_spec.values()) and any(
        isinstance(s, AttentionSpec) for s in layer_kv_cache_spec.values()
    )
    backings: dict[tuple[bool, int], torch.Tensor] = {}
    aliases = get_shared_backing_layers(kv_cache_config.kv_cache_groups)
    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        shared_names = kv_cache_tensor.layers
        if not shared_names or shared_names[0] in aliases:
            continue

        has_hidden = any(is_hidden_state_cache_spec(layer_kv_cache_spec[name]) for name in shared_names)
        use_step_pool = is_step_model and not has_hidden
        if hybrid or paired or use_step_pool or has_hidden:
            # Legacy Step plans can describe several independent pool sizes.
            size = kv_cache_tensor.size if use_step_pool else kv_cache_config.kv_cache_tensors[0].size
            pool = (use_step_pool, size)
            for index, name in enumerate(shared_names):
                spec = layer_kv_cache_spec[name]
                layer_size = kv_cache_config.num_blocks * spec.page_size_bytes
                if has_hidden and (not (hybrid or paired) or is_hidden_state_cache_spec(spec)):
                    kv_cache_raw_tensors[name] = allocate(layer_size)
                    continue
                if pool not in backings:
                    backings[pool] = allocate(size)
                backing = backings[pool]
                if use_step_pool and (
                    kv_cache_tensor.layer_stride != layer_size or kv_cache_tensor.block_stride != spec.page_size_bytes
                ):
                    raise ValueError(f"Step KV cache requires contiguous per-layer views for {name}.")
                start = kv_cache_tensor.offset + index * kv_cache_tensor.layer_stride
                end = start + layer_size
                if start < 0 or end > backing.numel():
                    raise ValueError(f"KV cache view for {name} exceeds the backing allocation.")
                kv_cache_raw_tensors[name] = backing[start:end]
            continue

        example_spec = layer_kv_cache_spec[shared_names[0]]
        if isinstance(example_spec, MambaSpec):
            kv_cache_raw_tensors.update(dict.fromkeys(shared_names, allocate(kv_cache_tensor.size)))
            continue
        assert isinstance(example_spec, AttentionSpec)

        for layer_name in shared_names:
            layer_spec = layer_kv_cache_spec[layer_name]
            layer_size = kv_cache_config.num_blocks * layer_spec.page_size_bytes
            if getattr(layer_spec, "store_on_host", False) != getattr(example_spec, "store_on_host", False):
                raise ValueError("Sparse KV offload cannot share a cache allocation with device-resident layers")
            if isinstance(layer_spec, AscendSFAIndexerCacheSpec):
                if not layer_spec.scale_dim:
                    kv_cache_raw_tensors[layer_name] = (allocate(layer_size),)
                    continue
                # Keep keys and scales in one transfer registration, including any alignment gap.
                shapes, dtypes = layer_spec.get_runtime_shapes_and_dtypes(kv_cache_config.num_blocks)
                key_bytes = math.prod(shapes[0]) * get_dtype_size(dtypes[0])
                scale_offset = round_up(key_bytes, get_dtype_size(dtypes[1]))
                raw = allocate(layer_size + scale_offset - key_bytes)
                kv_cache_raw_tensors[layer_name] = (raw[:key_bytes], raw[scale_offset:])
                continue
            if getattr(layer_spec, "store_on_host", False):
                k_dim, v_dim = _get_attention_kv_cache_dims(layer_name, layer_spec)
                k_factor, v_factor = calc_split_factor([k_dim, v_dim])
                kv_cache_raw_tensors[layer_name] = allocate_kv_cache_tensors_for_sparse_kv_offload(
                    int(layer_size // k_factor),
                    int(layer_size // v_factor),
                    KV_CACHE_BUFFER_ALIGNMENT,
                    get_tensor_model_parallel_rank(),
                    get_ascend_config().sparse_kv_offload_config.keep_device_kv_cache,
                    allocate,
                )
                continue
            if isinstance(layer_spec, AscendPackedAttentionSpec) or kv_cache_spec_uses_packed_sfa_main_cache(
                layer_spec
            ):
                kv_cache_raw_tensors[layer_name] = allocate(layer_size)
                continue
            if _uses_single_raw_mla_cache(vllm_config, layer_name, layer_spec):
                kv_cache_raw_tensors[layer_name] = (allocate(layer_size),)
                continue
            if type(layer_spec) is FullAttentionSpec and not enable_sfa(vllm_config):
                if attn_layers is None:
                    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
                layer = attn_layers.get(layer_name)
                backend = layer.get_attn_backend() if layer is not None else None
                # TODO: Remove this DCP guard once DCP KV loading supports
                # the generic packed K/V cache layout.
                use_dcp = getattr(getattr(vllm_config, "parallel_config", None), "decode_context_parallel_size", 1) > 1
                if (
                    (backend is None or not backend.is_sparse())
                    and not use_dcp
                    and not layer_spec.contiguous_cache_components
                ):
                    kv_cache_raw_tensors[layer_name] = allocate(layer_size)
                    continue
                if layer_spec.page_size_bytes != layer_spec.real_page_size_bytes:
                    raise ValueError(
                        f"Sparse Attention backend for {layer_name} requires "
                        "unpadded FullAttention pages for contiguous K/V cache."
                    )
            if isinstance(layer_spec, AscendMLAAttentionSpec):
                layer_spec = _resolve_mla_storage_spec(layer_spec, layer_name, separate=True)
                rows = kv_cache_config.num_blocks * layer_spec.num_states * layer_spec.num_kv_heads
                k_bytes, v_bytes = layer_spec.component_bytes
                k_size, v_size = rows * k_bytes, rows * v_bytes
                if not v_size:
                    kv_cache_raw_tensors[layer_name] = (allocate(k_size),)
                    continue
            else:
                k_dim, v_dim = _get_attention_kv_cache_dims(layer_name, layer_spec)
                if enable_fa_quant(vllm_config):
                    k_factor, v_factor = vllm_config.quant_config.get_kv_quant_split_factor(layer_name, [k_dim, v_dim])
                else:
                    k_factor, v_factor = calc_split_factor([k_dim, v_dim])
                k_size, v_size = int(layer_size // k_factor), int(layer_size // v_factor)
            kv_cache_raw_tensors[layer_name] = (
                allocate(k_size),
                allocate(v_size),
            )

    for name, owner in aliases.items():
        kv_cache_raw_tensors[name] = kv_cache_raw_tensors[owner]
    layer_names = {layer_name for group in kv_cache_config.kv_cache_groups for layer_name in group.layer_names}
    assert layer_names == (kv_cache_raw_tensors.keys() | shared_layers.keys()), (
        "Some layers are not correctly initialized"
    )
    return kv_cache_raw_tensors


def _runtime_cache_groups(
    attn_groups: Iterable[AttentionGroup],
    kernel_block_sizes: Sequence[int],
) -> Iterable[tuple[AttentionGroup, int]]:
    # Encoder-only groups have no runtime KV blocks.
    for group in attn_groups:
        if group.kv_cache_group_id < len(kernel_block_sizes):
            yield group, group.kernel_block_size or kernel_block_sizes[group.kv_cache_group_id]


def _requires_dense_kv_planes(spec: KVCacheSpec) -> bool:
    return type(spec) is SlidingWindowSpec or (type(spec) is FullAttentionSpec and spec.contiguous_cache_components)


def _uses_contiguous_cache_components(backend: Any, layer_spec: KVCacheSpec) -> bool:
    hook = getattr(backend, "uses_contiguous_cache_components", None)
    return bool(hook(layer_spec)) if callable(hook) else bool(hook)


def _uses_upstream_cache_view(backend: Any, spec: KVCacheSpec) -> bool:
    return (
        isinstance(spec, CircularBufferSpec)
        or is_hidden_state_cache_spec(spec)
        or getattr(backend, "uses_upstream_cache_view", False) is True
    )


def _supports_kv_cache_runtime_views(backend: Any, layer_spec: KVCacheSpec) -> bool:
    return (
        hasattr(backend, "get_runtime_shapes_and_dtypes")
        or isinstance(layer_spec, (MambaSpec, AscendPackedAttentionSpec, AscendSFAIndexerCacheSpec))
        or _uses_upstream_cache_view(backend, layer_spec)
    )


def _has_contiguous_cache_in_cross_group_slot(
    kv_cache_config: KVCacheConfig,
    attn_groups: Sequence[AttentionGroup],
) -> bool:
    if len(kv_cache_config.kv_cache_groups) <= 1:
        return False
    group_by_layer = {
        name: group_id for group_id, group in enumerate(kv_cache_config.kv_cache_groups) for name in group.layer_names
    }
    layers_by_slot: dict[int, list[str]] = {}
    for d in kv_cache_config.kv_cache_tensors:
        for idx, name in enumerate(d.layers):
            layers_by_slot.setdefault(d.offset + idx * d.layer_stride, []).append(name)
    shared_layers = {
        name
        for names in layers_by_slot.values()
        if len({group_by_layer.get(name) for name in names} - {None}) > 1
        for name in names
    }
    return bool(shared_layers) and any(
        name in shared_layers
        and _uses_contiguous_cache_components(
            group.backend, kv_cache_config.kv_cache_groups[group_by_layer[name]].kv_cache_specs[name]
        )
        for group in attn_groups
        for name in group.layer_names
    )


def _ascend_cache_view(
    page: torch.Tensor,
    spec: KVCacheSpec,
    backend: Any,
    layout: KVCacheLayout,
    num_blocks: int,
    kernel_block_size: int,
    *,
    single_group: bool = False,
    shared_planes: bool = False,
) -> Any:
    """Interpret Core's layer view without looking up the layer or its placement."""
    if shared_planes:
        # Core owns the layer offset. PA addresses two contiguous planes within that span.
        assert isinstance(spec, AttentionSpec)
        shape = backend.get_kv_cache_shape(
            num_blocks * (spec.block_size // kernel_block_size), kernel_block_size, spec.num_kv_heads, spec.head_size
        )
        return page.as_strided((page.numel(),), (1,)).view(shape).unbind(0)
    if isinstance(spec, MambaSpec):
        return _split_mamba_states(page, spec)
    if not hasattr(backend, "get_runtime_shapes_and_dtypes") and _uses_upstream_cache_view(backend, spec):
        return page
    # Core may already have split manager pages. Recover the byte pitch from
    # the view once, then apply the backend's (possibly finer) split once.
    blocks_per_page, remainder = divmod(page.shape[0], num_blocks)
    if remainder or not blocks_per_page:
        raise ValueError("Core views must contain whole manager pages.")
    block_stride = page.stride(0) * page.element_size() * blocks_per_page
    span = (num_blocks - 1) * block_stride + spec.page_size_bytes
    raw = page.view(torch.int8).as_strided((span,), (1,))
    if isinstance(spec, (AscendPackedAttentionSpec, AscendSFAIndexerCacheSpec)):
        return spec.split(
            raw, kernel_block_size, block_stride, contiguous=_uses_contiguous_cache_components(backend, spec)
        )
    if hasattr(backend, "get_runtime_shapes_and_dtypes"):
        shapes, dtypes = backend.get_runtime_shapes_and_dtypes(
            spec, num_blocks, layout=layout, kernel_block_size=kernel_block_size
        )
    else:
        raise NotImplementedError(f"{backend.__name__} does not implement get_runtime_shapes_and_dtypes.")
    return split_cache_pages(
        raw,
        shapes,
        dtypes,
        num_blocks,
        block_stride,
        spec.page_size_bytes,
        _uses_contiguous_cache_components(backend, spec)
        or (
            single_group
            and backend is AscendAttentionBackend
            and layout == KVCacheLayout.LBNHC
            and _requires_dense_kv_planes(spec)
            and spec.page_size_bytes == spec.real_page_size_bytes
        ),
    )


if not vllm_version_is("0.35.0"):
    from vllm.v1.kv_cache_interface import KVCacheMemory, KVCacheViews
    from vllm.v1.worker.utils import layer_kernel_block_size

    class _SplitKVCacheViews(KVCacheViews):
        """Separate Ascend K/V allocations have no single byte base per block pool."""

        def __init__(self, views: dict[str, Any], kernel_block_sizes: tuple[int, ...]):
            dict.__init__(self, views)
            self.kernel_block_sizes = kernel_block_sizes

        def clear(self) -> None:
            # Layer views own all split buffers. Upstream clear() also
            # detaches a single-pool allocation that this layout lacks.
            dict.clear(self)

        @property
        def memory(self) -> KVCacheMemory:
            raise NotImplementedError("KV connectors requiring pool-relative spans need a unified Ascend KV cache.")


STEP_SHARED_CACHE_MODELS = ("step3p5", "step3p7", "step5", "step5_vl", "step5_mtp")

_UNIFIED_KV_CACHE_MODEL_TYPES = (
    "deepseek_v4",
    "deepseek_v41",
    "deepseek_v41_text",
    "glm5_next",
    "glm5_next_mtp",
    "glm5_next_text",
    "glm_moe_dsa",
    "kimi_linear",
    "qwen3_5_text",
    "qwen3_5_moe_text",
)


def _has_compatible_unified_cache_layout(
    kv_cache_groups: Sequence["KVCacheGroup"],
    layout: KVCacheLayout,
) -> bool:
    if not (layout.is_layer_compact and layout.is_block_compact):
        return False
    return not any(
        getattr(spec, "store_on_host", False) for group in kv_cache_groups for spec in group.kv_cache_specs.values()
    )


def can_use_unified_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_groups: Sequence["KVCacheGroup"],
) -> bool:
    """Return whether cache owners declare unified KV backing compatibility."""
    names = [name for group in kv_cache_groups for name in group.layer_names]
    if not names:
        return False
    resolved_layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if not _has_compatible_unified_cache_layout(kv_cache_groups, resolved_layout):
        return False
    # Without registered owners there is no backend declaration to trust.
    if getattr(vllm_config, "compilation_config", None) is None:
        return False
    attn_layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
    return all(
        (layer := attn_layers.get(name)) is not None
        and getattr(layer.get_attn_backend(), "supports_unified_kv_cache", False) is True
        for name in names
    )


def _can_use_unified_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    layout: KVCacheLayout,
    attn_groups: Sequence[AttentionGroup],
) -> bool:
    """Check that every owner can use the shared backing layout."""
    groups = kv_cache_config.kv_cache_groups
    if not attn_groups or not _has_compatible_unified_cache_layout(groups, layout):
        return False

    model_type = getattr(getattr(vllm_config.model_config, "hf_text_config", None), "model_type", None)
    if can_share_full_and_sliding_kv_cache(
        vllm_config, (spec for group in groups for spec in group.kv_cache_specs.values())
    ):
        # Contiguous K/V planes cannot consume padding between layers or blocks.
        page_size = next(spec.page_size_bytes for group in groups for spec in group.kv_cache_specs.values())
        if (
            kv_cache_config.num_blocks <= 0
            or not kv_cache_config.kv_cache_tensors
            or any(
                d.layer_stride != kv_cache_config.num_blocks * page_size or d.block_stride != page_size
                for d in kv_cache_config.kv_cache_tensors
            )
        ):
            raise ValueError("Invalid shared attention KV cache descriptor.")
        return True

    if model_type in _UNIFIED_KV_CACHE_MODEL_TYPES or get_kvpp_allocation_plan(kv_cache_config) is not None:
        return all(
            _supports_kv_cache_runtime_views(group.backend, group.kv_cache_spec) for group in attn_groups
        ) and not _has_contiguous_cache_in_cross_group_slot(kv_cache_config, attn_groups)

    if all(getattr(group.backend, "supports_unified_kv_cache", False) is True for group in attn_groups):
        return True

    # Per-layer transfer alignment and sharded layouts stay separate.
    if (
        not groups
        or len({tensor.size for tensor in kv_cache_config.kv_cache_tensors}) != 1
        or layout not in (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)
        or getattr(vllm_config, "kv_transfer_config", None) is not None
        or getattr(getattr(vllm_config, "parallel_config", None), "decode_context_parallel_size", 1) != 1
        or get_layerwise_reuse_layout(kv_cache_config) is not None
        or get_shared_backing_layers(groups)
    ):
        return False
    if model_type in STEP_SHARED_CACHE_MODELS and layout == KVCacheLayout.LBNHC:
        # Step's planner overlays groups in a single envelope. Auxiliary owners
        # consume Core pages directly, while attention splits each page into K/V.
        return all(_supports_kv_cache_runtime_views(g.backend, g.kv_cache_spec) for g in attn_groups)
    if len(groups) > 1:
        # Only dense attention and recurrent states can share arbitrary block IDs
        # here. Hidden-state dumps and compressed layouts have separate lifetimes.
        return (
            kv_cache_config.has_mamba_layers
            and any(isinstance(g.kv_cache_spec, AttentionSpec) for g in attn_groups)
            and all(isinstance(s, MambaSpec) or is_dense_kv_spec(s) for g in groups for s in g.kv_cache_specs.values())
            and all(isinstance(g.kv_cache_spec, MambaSpec) or g.backend is AscendAttentionBackend for g in attn_groups)
        )
    specs = groups[0].kv_cache_specs
    if not specs:
        return False
    if all(isinstance(spec, (MambaSpec, AscendPackedAttentionSpec)) for spec in specs.values()):
        return True
    if all(type(spec) is AscendMLAAttentionSpec and spec.has_dense_component_planes for spec in specs.values()):
        return all(hasattr(group.backend, "get_runtime_shapes_and_dtypes") for group in attn_groups)
    if enable_sfa(vllm_config):
        return False
    for group in attn_groups:
        for name in group.layer_names:
            # Group specs may have been resized for metadata builders.
            spec = specs.get(name, group.kv_cache_spec)
            if isinstance(spec, AscendPackedAttentionSpec):
                continue
            if group.backend is not AscendAttentionBackend or not is_dense_kv_spec(spec):
                return False
            if _requires_dense_kv_planes(spec) and (
                layout != KVCacheLayout.LBNHC or spec.page_size_bytes != spec.real_page_size_bytes
            ):
                return False
    return True


def allocate_split_kv_cache(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    kernel_block_sizes: list[int],
    attn_groups: Sequence[AttentionGroup],
    shared_layers: dict[str, str],
) -> dict[str, Any]:
    """Keep disjoint storage for backends without a shared Core placement."""
    if get_kvpp_allocation_plan(kv_cache_config) is not None:
        raise ValueError("KVPP requires unified KV cache allocation.")

    # QSA/GDN allocation and binding must use the same slot and region offsets.
    layout = build_qwen4_kv_cache_layout(kv_cache_config.kv_cache_groups, kv_cache_config.num_blocks)
    raw_tensors = _allocate_kv_cache(kv_cache_config, shared_layers, device, qwen4_cache_layout=layout)
    caches = _reshape_kv_cache_v2(
        attn_groups=attn_groups,
        kv_cache_raw_tensors=raw_tensors,
        cache_dtype=get_current_vllm_config().cache_config.cache_dtype,
        kernel_block_sizes=kernel_block_sizes,
        shared_kv_cache_layers=shared_layers,
        kv_cache_config=kv_cache_config,
        qwen4_cache_layout=layout,
    )
    if vllm_version_is("0.35.0"):
        return caches
    group_sizes = tuple(
        layer_kernel_block_size(i, kernel_block_sizes) or group.block_size
        for i, group in enumerate(kv_cache_config.kv_cache_groups)
    )
    if not kv_cache_config.kv_cache_tensors:
        return KVCacheViews(caches, KVCacheMemory((), (), (), {}), group_sizes)
    # Ascend connectors register the layer tensors directly. Never expose
    # offsets from a single-buffer plan as addresses into disjoint buffers.
    return _SplitKVCacheViews(caches, group_sizes)


def _split_mamba_states(page: torch.Tensor, spec: MambaSpec) -> tuple[torch.Tensor, ...]:
    if not vllm_version_is("0.35.0"):
        return spec.split_states(page)
    # v0.35 only exposes state alignment on the spec. Match MambaBase.bind_kv_cache.
    states = []
    offset = 0
    for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True):
        width = math.prod(shape) * get_dtype_size(dtype)
        states.append(page[:, 0, 0, offset : offset + width].view(dtype).view(len(page), *shape))
        offset += round_up(width, spec.state_alignment)
    return tuple(states)


def _single_layer_cache_view(raw: torch.Tensor, spec: KVCacheSpec, name: str, min_blocks: int):
    """Use Core's page layout for a layer with its own allocation."""
    if not isinstance(raw, torch.Tensor):
        raise ValueError(f"KV cache for {name} must use one raw tensor.")
    blocks, remainder = divmod(raw.nbytes, spec.page_size_bytes)
    if remainder:
        raise ValueError(f"KV cache for {name} is not a whole number of pages.")
    if blocks < min_blocks:
        raise ValueError(f"KV cache for {name} has fewer blocks than KVCacheManager.")
    descriptor = KVCacheTensor(raw.nbytes, [name], raw.nbytes, spec.page_size_bytes)
    (page,) = create_kv_cache_views(raw, spec, blocks, KVCacheLayout.LBHNC, descriptor)
    return _split_mamba_states(page, spec) if isinstance(spec, MambaSpec) else page


def _reshape_kv_cache_v2(
    attn_groups: Sequence[AttentionGroup],
    kv_cache_raw_tensors: dict[str, Any],
    cache_dtype: str,
    kernel_block_sizes: list[int],
    shared_kv_cache_layers: dict[str, str],
    kv_cache_config: "KVCacheConfig | None" = None,
    *,
    qwen4_cache_layout: Qwen4KVCacheLayout | None = None,
) -> dict[str, Any]:
    if kv_cache_config is None:
        raise ValueError("Reshape KV cache requires KVCacheConfig.")

    vllm_config = get_current_vllm_config()
    kv_caches: dict[str, Any] = {}
    layerwise_reuse = qwen4_cache_layout is not None and get_layerwise_reuse_layout(kv_cache_config) is not None
    for group, selected_kernel_block_size in _runtime_cache_groups(attn_groups, kernel_block_sizes):
        group_spec = group.kv_cache_spec
        layer_specs = kv_cache_config.kv_cache_groups[group.kv_cache_group_id].kv_cache_specs
        kernel_block_size = selected_kernel_block_size
        if (
            isinstance(group_spec, AttentionSpec)
            and group_spec.num_states != group_spec.block_size
            # The SFA branch splits the local CP span into backend pages below.
            and not (isinstance(group_spec, AscendSFAIndexerCacheSpec) and group_spec.indexer_cp_size > 1)
        ):
            kernel_block_size = (
                group_spec.get_num_kernel_states(selected_kernel_block_size)
                if getattr(group_spec, "indexes_kv_by_block_stride", False)
                else group_spec.num_states
            )

        for layer_name in group.layer_names:
            if layer_name in shared_kv_cache_layers:
                continue

            kv_cache_spec = layer_specs[layer_name]

            if qwen4_cache_layout is not None:
                views = qwen4_cache_layout.bind_owner_views(
                    layer_name,
                    kv_cache_raw_tensors[layer_name],
                    kernel_block_size,
                    selected_kernel_block_size,
                    layerwise_reuse=layerwise_reuse,
                    kv_cache_layout=getattr(kv_cache_config, "kv_cache_layout", None),
                )
                if views is not None:
                    kv_caches[layer_name] = views
                    continue

            raw_cache = kv_cache_raw_tensors[layer_name]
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
            if isinstance(kv_cache_spec, AscendCacheComponents):
                if isinstance(kv_cache_spec, AscendPackedAttentionSpec) and not isinstance(raw_cache, torch.Tensor):
                    raise ValueError("Packed attention requires one combined raw allocation per layer.")
                if isinstance(kv_cache_spec, AscendMLAAttentionSpec) and not kv_cache_spec.uses_packed_sfa_main_cache:
                    kv_cache_spec = _resolve_mla_storage_spec(
                        kv_cache_spec, layer_name, separate=isinstance(raw_cache, tuple) and len(raw_cache) == 2
                    )
                    if isinstance(raw_cache, tuple) and len(raw_cache) == 1:
                        raw_cache = raw_cache[0]
                # Combined fallback allocations are page-local, unlike the
                # full-layer planes available in a compact Core allocation.
                fused = getattr(kv_cache_spec, "mla_cache_layout", None) == "token_interleaved"
                # Core converts token blocks to stored states for dense MLA.
                block_size = (
                    selected_kernel_block_size
                    if getattr(kv_cache_spec, "mla_cache_layout", None)
                    else kernel_block_size
                )
                views = kv_cache_spec.split(
                    raw_cache, block_size, contiguous=False, min_blocks=kv_cache_config.num_blocks
                )
                kv_caches[layer_name] = views[0] if fused else views
                continue

            if isinstance(kv_cache_spec, MambaSpec) or _uses_upstream_cache_view(group.backend, kv_cache_spec):
                kv_caches[layer_name] = _single_layer_cache_view(
                    raw_cache, kv_cache_spec, layer_name, kv_cache_config.num_blocks
                )
                continue

            if not isinstance(kv_cache_spec, AttentionSpec):
                raise TypeError(f"Unsupported KV cache spec: {type(kv_cache_spec).__name__}.")

            total_bytes = sum(part.nbytes for part in raw_cache) if isinstance(raw_cache, tuple) else raw_cache.nbytes
            page_stride_bytes = kv_cache_spec.page_size_bytes
            num_blocks, remainder = divmod(total_bytes, page_stride_bytes)
            if remainder:
                raise ValueError(f"KV cache for {layer_name} is not a whole number of pages.")
            num_blocks_per_kv_block = kv_cache_spec.num_states // kernel_block_size
            kernel_num_blocks = num_blocks * num_blocks_per_kv_block
            is_draft = getattr(kv_cache_spec, "is_draft", False)
            kv_cache_shape = group.backend.get_kv_cache_shape(
                kernel_num_blocks,
                kernel_block_size,
                kv_cache_spec.num_kv_heads,
                kv_cache_spec.head_size,
                (getattr(kv_cache_spec, "cache_dtype_str", None) or "auto") if is_draft else cache_dtype,
            )
            if isinstance(kv_cache_spec, MLAAttentionSpec):
                k_dim, v_dim = _get_attention_kv_cache_dims(layer_name, kv_cache_spec)
                k_shape = (*kv_cache_shape[:-1], k_dim)
                v_shape = (*kv_cache_shape[:-1], v_dim)
            else:
                if not isinstance(raw_cache, tuple) and (len(kv_cache_shape) != 5 or kv_cache_shape[0] != 2):
                    raise ValueError("Attention cache must have shape [K/V, blocks, block_size, heads, dim].")
                k_shape = kv_cache_shape[1:]
                v_shape = (*k_shape[:-1], kv_cache_spec.head_size_v)

            dtype = kv_cache_spec.dtype
            if isinstance(raw_cache, tuple):
                key, value = raw_cache
                kv_caches[layer_name] = (key.view(dtype).view(k_shape), value.view(dtype).view(v_shape))
            else:
                kv_caches[layer_name] = create_cache_component_views(
                    raw_cache,
                    (k_shape, v_shape),
                    (dtype, dtype),
                    page_stride_bytes,
                    dense_kv_blocks_per_page=num_blocks_per_kv_block,
                )

    return kv_caches
