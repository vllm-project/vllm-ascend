# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import torch
from typing_extensions import Self
from vllm.config import CacheConfig, VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.kv_cache_interface import (
    KVCacheGroup,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    compute_layer_kv_cache_shape_bytes,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

_MultiComponentBase: Any = getattr(kvi, "MultiComponentSpec", object)


@dataclass(frozen=True, kw_only=True)
class AscendGQASpec(kvi.AttentionSpec, _MultiComponentBase):  # type: ignore[misc]
    """Each kernel page stores all K heads followed by all V heads."""

    contiguous_cache_components: bool = False
    if hasattr(kvi, "MultiComponentSpec"):
        slice_for_tp_transfer = kvi.MultiComponentSpec.slice_for_tp_transfer
    else:

        def split(self, cache: torch.Tensor) -> dict[str, torch.Tensor]:
            blocks, heads, tokens, _ = cache.shape
            block_stride, head_stride, state_stride, _ = cache.stride()
            hnd = head_stride >= state_stride
            offset = cache.storage_offset()
            views = {}
            for name, dim in (("k", self.head_size), ("v", self.head_size_v)):
                width = dim * self.dtype.itemsize
                strides = (block_stride, tokens * width, width, 1) if hnd else (block_stride, width, heads * width, 1)
                views[name] = cache.as_strided((blocks, heads, tokens, width), strides, offset)
                offset += heads * tokens * width
            return views

        slice_for_tp_transfer = split

    @property
    def components(self) -> dict[str, KVCacheSpec]:
        # AttentionSpec follows the kernel block size, unlike a fixed state count.
        return {
            name: kvi.AttentionSpec(
                block_size=self.block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=dim,
                dtype=self.dtype,
                state_content_bytes=dim * self.dtype.itemsize,
                max_tp_shards=self.max_tp_shards,
            )
            for name, dim in (("k", self.head_size), ("v", self.head_size_v))
        }

    def split_kv(self, page: torch.Tensor, layout: KVCacheLayout) -> tuple[torch.Tensor, ...]:
        """Core splits byte pages in BHNC order, including padded and shared slots."""
        parts = self.split(page.view(torch.uint8))
        head_major = layout in (KVCacheLayout.LBHNC, KVCacheLayout.BLHNC)
        return tuple((part if head_major else part.transpose(1, 2)).view(self.dtype) for part in parts.values())

    @staticmethod
    def split_dense(
        spec: kvi.AttentionSpec,
        pages: torch.Tensor,
        block_size: int,
        layout: KVCacheLayout,
        *,
        contiguous: bool,
    ) -> tuple[torch.Tensor, ...]:
        """Unpacked Core attention specs and PA's layer-wide K/V planes."""
        if block_size <= 0 or spec.block_size % block_size:
            raise ValueError("Attention kernel block size must divide the manager block size.")
        if (
            spec.tokens_per_state != 1
            or spec.num_head_slots is not None
            or spec.state_content_bytes is not None
            or spec.kv_quant_mode not in (kvi.KVQuantMode.NONE, kvi.KVQuantMode.FP8_PER_TENSOR, kvi.KVQuantMode.CUSTOM)
        ):
            raise ValueError("Dense attention runtime views require one unpacked K/V row per token.")
        blocks = pages.shape[0] * (spec.block_size // block_size)
        if layout in (KVCacheLayout.LBHNC, KVCacheLayout.BLHNC):
            prefix = (blocks, spec.num_kv_heads, block_size)
        elif layout in (KVCacheLayout.LBNHC, KVCacheLayout.BLNHC):
            prefix = (blocks, block_size, spec.num_kv_heads)
        else:
            raise ValueError(f"Unsupported KV cache layout {layout.name}.")
        shapes = ((*prefix, spec.head_size), (*prefix, spec.head_size_v))
        dtypes = (spec.dtype, spec.dtype)
        if contiguous:
            return create_contiguous_cache_component_views(pages, shapes, dtypes, pages.nbytes)
        return create_cache_component_views(pages, shapes, dtypes)


def is_dense_kv_spec(spec: KVCacheSpec) -> bool:
    """Dense GQA stores one uncompressed K vector and V vector per head and token."""
    return (
        type(spec) in (kvi.AttentionSpec, AscendGQASpec)
        and spec.kv_quant_mode == kvi.KVQuantMode.NONE
        and spec.num_head_slots is None
        and spec.state_content_bytes is None
        and spec.tokens_per_state == 1
    )


@dataclass(frozen=True)
class KVCacheBackingLayout:
    """Logical block span and the physical owner of each independently scheduled layer."""

    block_size: int
    backing_layers: dict[str, str]


def get_shared_backing_layers(groups: list[KVCacheGroup]) -> dict[str, str]:
    """The draft group follows its target and shares pages, but not block IDs."""
    return getattr(groups[-1], "backing_layers", {}) if groups else {}


@dataclass(kw_only=True)
class AlignedKVCacheTensor(KVCacheTensor):
    """Allocator padding carried explicitly through copies of the base descriptor."""

    logical_size: int
    alignment: int


def may_override_num_blocks(vllm_config: VllmConfig, num_blocks: int) -> int:
    """Apply the configured override when an Ascend caller starts from bytes."""
    override = vllm_config.cache_config.num_gpu_blocks_override
    return num_blocks if override is None else override


def get_kv_cache_compression_ratio(kv_cache_spec: KVCacheSpec) -> int:
    """Return the MLA compression ratio across vLLM cache-spec APIs."""
    return kv_cache_spec.tokens_per_state


def is_circular_kv_cache_spec(kv_cache_spec: KVCacheSpec) -> bool:
    return isinstance(kv_cache_spec, CircularBufferSpec) or getattr(kv_cache_spec, "is_circular", False)


def declared_kwarg(owner: type, name: str, value: Any) -> dict[str, Any]:
    """Spell one optional field out for a constructor that declares it.

    Used for the fields upstream adds to the sliding-window specs and their
    caches over time -- ``extra_retained_tokens`` on the spec, ``bounded_replay``
    on both the spec and the SWA cache (vLLM #56227). Naming such a keyword
    unconditionally is a ``TypeError`` on a lane that does not have it, and this
    repository supports two: main, which grows the fields, and the release tag,
    which never does. Probing the owner keeps that decision in one place.
    """
    return {name: value} if name in inspect.signature(owner).parameters else {}


# The architectures bounded replay was written for. Upstream wires the feature
# into ``vllm/models/deepseek_v41/`` alone -- the DeepSeek-V4 tree never reads
# the switch -- so the architecture name is the honest test for "this model may
# replay". Both of this project's spellings for the target are listed: missing
# the one a checkpoint declares is a switch that can never be turned on.
#
# The DSpark draft is deliberately left out. Its SWA cache is a different class
# (``DeepseekV41DSparkSWACache``) that does not carry the field, so a draft
# checkpoint would pass a gate that then replays nothing.
BOUNDED_REPLAY_ARCHITECTURES = frozenset(
    {
        "DeepseekV41ForCausalLM",  # this repository's registry key
        "DeepseekV41ForConditionalGeneration",  # the VL spelling
    }
)


def supports_bounded_replay(model_config: Any) -> bool:
    """Whether this model is one the feature was written for."""
    architectures = getattr(model_config, "architectures", None) or ()
    return any(architecture in BOUNDED_REPLAY_ARCHITECTURES for architecture in architectures)


def resolve_bounded_replay(vllm_config: VllmConfig, cache_config: CacheConfig | None) -> bool:
    """Whether a sliding-window layer may declare a replay window.

    The switch comes from upstream (vLLM #56227) and is re-decided here
    because the layer upstream applies it in -- its own SWA attention layer --
    is the one Ascend replaces. The Ascend scheduler conditions, the ones that
    cannot rewind a prefix hit at all, are decided in ``platform.py`` before any
    layer exists: they turn the switch itself off, so this reads the result.

    It reads that switch and nothing else, deliberately: a V4.1 model that does
    not turn it off in its cache config replays.

    There is no capability guard beside them. Keeping a replayed window off the
    blocks below ``replay_start`` -- whose KV the sliding-window group does not
    hold, those positions having been retired to the null block -- is the
    operator's job now: band mode reads ``ori_topk_length`` as the per-token
    visible length and floors the window's left edge with it. See
    ``build_replay_swa_visible_lens`` in ``attention/dsa_v41.py`` for the read
    side and ``npu_sparse_flash_mla``'s band path for the clamp.
    """
    if not supports_bounded_replay(getattr(vllm_config, "model_config", None)):
        # Upstream wires the feature into the DeepSeek-V4.1 tree only -- the V4
        # tree's attention layer never reads the switch -- so a V4 model is
        # silent here too: the feature is not part of this model, and no user
        # can have turned it on for it.
        return False
    # The switch is absent from release lanes without bounded replay. PCP and
    # DP share the same cache contract; decoder batch coordination is handled
    # by DecoderReplayState rather than disabling the cache feature here.
    return bool(getattr(cache_config, "swa_bounded_replay", False))


def requires_padded_page_layout(kv_cache_specs: Iterable[KVCacheSpec]) -> bool:
    """Whether state caches advance by a padded page size shared with attention.

    Ascend mixed pools can bind one physical page to both an attention cache and a
    recurrent state cache. The attention side of such a pool is addressed by an explicit
    physical block stride (``indexes_kv_by_block_stride``) and the state caches are
    padded to that same page size, so every view over the shared page has to advance by
    the padded page size: otherwise a state update for one scheduler block ID would land
    in the pages owned by another block ID.

    The capability belongs to the pool rather than to a single spec, because hybrid
    models also pad Mamba pages through ``cache_config.mamba_page_size_padded`` while
    keeping the packed contiguous state layout, so padding alone does not require this
    layout.
    """
    specs = list(kv_cache_specs)
    state_specs = [spec for spec in specs if isinstance(spec, MambaSpec)]
    if not state_specs:
        return False
    if not any(getattr(spec, "page_size_padded", None) is not None for spec in state_specs):
        return False
    return any(getattr(spec, "indexes_kv_by_block_stride", False) for spec in specs)


def supports_component_major_mla_pd(vllm_config: VllmConfig) -> bool:
    """Whether PD transfer can preserve a component-major MLA cache layout.

    A component-major MLA page packs NoPE and RoPE into one physical slot:
    ``[all NoPE][all RoPE][padding]``.  MooncakeV2 pull connectors transfer
    that page as one raw block when the published base address, block length,
    and block stride describe the complete slot.  Other connectors still use
    the legacy separate NoPE/RoPE protocol.

    Without PD, local layout selection is unrestricted. With supported PD,
    both endpoints must agree on the page layout: raw transfers carry no
    metadata distinguishing component-major from token-fused FlashMLA pages.
    This helper identifies connector support, not cross-endpoint agreement.
    """
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return True

    # Connectors loaded through a custom module path are not identified by the
    # registry name, so conservatively fall back to the legacy layout.
    if getattr(kv_transfer_config, "kv_connector_module_path", None) is not None:
        return False

    connector = getattr(kv_transfer_config, "kv_connector", None)
    extra = getattr(kv_transfer_config, "kv_connector_extra_config", {})
    if connector == "MultiConnector":
        # A single child receives the original cache tensors unchanged. Keep
        # composite/nested/custom connectors on the legacy layout until their
        # transfer and completion contracts have been validated separately.
        if not isinstance(extra, dict):
            return False
        children = extra.get("connectors")
        if not isinstance(children, list) or len(children) != 1:
            return False
        child = children[0]
        if not isinstance(child, dict) or child.get("kv_connector_module_path") is not None:
            return False
        connector = child.get("kv_connector")
        extra = child.get("kv_connector_extra_config", {})

    if connector == "MooncakeConnectorV2":
        # The layerwise worker has a separate transfer contract; preserve the
        # same exclusion for direct and wrapped connectors.
        return isinstance(extra, dict) and not extra.get("use_layerwise", False)
    return connector == "MooncakePullConnector"


def create_contiguous_cache_component_views(
    raw_tensor: torch.Tensor,
    cache_shapes: Sequence[tuple[int, ...]],
    cache_dtypes: Sequence[torch.dtype],
    expected_size: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """A component-major layer is a single slot containing complete component planes."""
    shapes = [(1, *shape) for shape in cache_shapes]
    size = sum(
        math.prod(shape) * get_dtype_size(dtype) for shape, dtype in zip(cache_shapes, cache_dtypes, strict=True)
    )
    if expected_size is not None and (
        size != expected_size or raw_tensor.nbytes != expected_size or not raw_tensor.is_contiguous()
    ):
        raise ValueError("Contiguous cache components require dense unpadded layer blocks.")
    return tuple(view[0] for view in create_cache_component_views(raw_tensor, shapes, cache_dtypes, size))


class AscendCacheComponents(ABC):
    """Expose the same kernel views from Core pages and disjoint component buffers."""

    @property
    @abstractmethod
    def page_size_bytes(self) -> int: ...

    def _resolve_raw_blocks(
        self,
        raw: torch.Tensor | tuple[torch.Tensor, ...],
        page_stride: int | None = None,
        min_blocks: int = 1,
    ) -> tuple[int, int]:
        if isinstance(raw, torch.Tensor) and raw.ndim == 2:
            if raw.shape[1] * raw.element_size() != self.page_size_bytes:
                raise ValueError("2D cache page view width must match page_size_bytes.")
            pitch = raw.stride(0) * raw.element_size() if page_stride is None else page_stride
            if pitch < self.page_size_bytes:
                raise ValueError("Cache slice is smaller than a page.")
            blocks = raw.shape[0]
            if blocks < min_blocks:
                raise ValueError("Cache allocation has fewer blocks than KVCacheManager.")
            return blocks, pitch
        pitch = self.page_size_bytes if page_stride is None else page_stride
        size = raw.nbytes if isinstance(raw, torch.Tensor) else sum(part.nbytes for part in raw)
        if pitch < self.page_size_bytes or size < self.page_size_bytes:
            raise ValueError("Cache slice is smaller than a page.")
        blocks, remainder = divmod(size - self.page_size_bytes, pitch)
        if remainder:
            raise ValueError("Cache allocation must contain whole pages.")
        blocks += 1
        if blocks < min_blocks:
            raise ValueError("Cache allocation has fewer blocks than KVCacheManager.")
        return blocks, pitch

    def _slice_component_views(
        self,
        raw: torch.Tensor | tuple[torch.Tensor, ...],
        shapes: tuple[tuple[int, ...], ...],
        dtypes: tuple[torch.dtype, ...],
        blocks: int,
        pitch: int,
        *,
        contiguous: bool | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if isinstance(raw, tuple):
            return tuple(part.view(dtype).view(shape) for part, dtype, shape in zip(raw, dtypes, shapes, strict=True))
        if contiguous is None:
            contiguous = getattr(self, "contiguous_cache_components", False) and len(shapes) > 1
        if contiguous:
            return create_contiguous_cache_component_views(raw, shapes, dtypes, blocks * pitch)
        if raw.ndim == 2:
            if raw.stride(1) != 1:
                raise ValueError("2D cache page view must be contiguous within each page.")
            pages = raw.view(torch.int8)
        else:
            pages = raw.view(torch.int8).view(-1).unfold(0, self.page_size_bytes, pitch)
        return create_cache_component_views(pages, shapes, dtypes)

    @abstractmethod
    def split(
        self,
        raw: torch.Tensor | tuple[torch.Tensor, ...],
        kernel_block_size: int,
        page_stride: int | None = None,
        *,
        contiguous: bool | None = None,
        min_blocks: int = 1,
    ) -> tuple[torch.Tensor, ...]:
        """Preserve manager pitch even when a layer shares its backing with other owners."""


def uses_contiguous_cache_components(backend, spec: KVCacheSpec) -> bool:
    hook = getattr(backend, "uses_contiguous_cache_components", False)
    return bool(hook(spec) if callable(hook) else hook)


def _resolve_page_layout(page: torch.Tensor, config=None) -> KVCacheLayout:
    """Resolve the page's KVCacheLayout from config, falling back to strides."""
    layout = getattr(config, "kv_cache_layout", None) if config is not None else None
    if isinstance(layout, KVCacheLayout):
        return layout
    if isinstance(layout, str):
        for candidate in KVCacheLayout:
            if candidate.name == layout:
                return candidate
    # Match MultiComponentSpec.split: equal strides on degenerate axes keep LBHNC.
    return KVCacheLayout.LBHNC if page.stride(1) >= page.stride(2) else KVCacheLayout.LBNHC


def _has_cross_group_slot_overlap(config, layer_name: str | None) -> bool:
    """Return True when a layer's physical slot is overlaid by another cache group."""
    if len(getattr(config, "kv_cache_groups", ())) <= 1:
        return False
    group_by_layer = {name: gid for gid, group in enumerate(config.kv_cache_groups) for name in group.layer_names}
    target_group = group_by_layer.get(layer_name) if layer_name is not None else None
    slots: dict[int, set[int]] = {}
    layer_slots: list[int] = []
    for tensor in getattr(config, "kv_cache_tensors", ()):
        for idx, name in enumerate(tensor.layers):
            gid = group_by_layer.get(name)
            if gid is None:
                continue
            slot = tensor.offset + idx * tensor.layer_stride
            slots.setdefault(slot, set()).add(gid)
            if name == layer_name:
                layer_slots.append(slot)
    if layer_name is not None and target_group is not None:
        return any(len(slots[slot]) > 1 for slot in layer_slots)
    return any(len(gids) > 1 for gids in slots.values())


@dataclass
class AscendKVCacheBindings:
    """Single record of views produced during KV cache binding.

    Keeps the runner's raw tensor mapping untouched while exposing explicit
    views to layers, block-copy code, and KV connectors from one binding pass.
    """

    layer_views: dict[str, Any] = field(default_factory=dict)
    copy_views_by_page_id: dict[int, tuple[torch.Tensor, ...]] = field(default_factory=dict)
    transfer_views: dict[str, Any] = field(default_factory=dict)
    shared_targets: dict[str, str] = field(default_factory=dict)

    def clear(self) -> None:
        """Release all bound view references on detach or rebind."""
        self.layer_views.clear()
        self.copy_views_by_page_id.clear()
        self.transfer_views.clear()
        self.shared_targets.clear()

    def resolve_connector_caches(self, kv_caches: dict[str, Any]) -> dict[str, Any]:
        """Map raw 4D manager pages to bound transfer views without mutating ``kv_caches``."""
        return resolve_connector_kv_caches(kv_caches, None, bindings=self)


def resolve_connector_kv_caches(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any] | None,
    *,
    bindings: AscendKVCacheBindings | None = None,
) -> dict[str, Any]:
    """Map raw 4D manager pages to bound device component views for connectors.

    Leaves the caller's ``kv_caches`` mapping unmodified and skips host-mirror
    or offload bundles containing non-device / non-tensor entries.
    """
    if bindings is not None:
        if not bindings.transfer_views:
            return kv_caches
        shared_targets = bindings.shared_targets
    elif forward_context:
        shared_targets = {
            name: target
            for name, layer in forward_context.items()
            if (target := getattr(layer, "kv_sharing_target_layer_name", None))
        }
    else:
        return kv_caches

    resolved = {}
    for name, page in kv_caches.items():
        if name in shared_targets or not (isinstance(page, torch.Tensor) and page.ndim == 4):
            continue
        if bindings is not None:
            bound = bindings.transfer_views.get(name)
            is_ring = isinstance(bound, torch.Tensor)
        else:
            assert forward_context is not None
            layer = forward_context.get(name)
            bound = getattr(layer, "_ascend_transfer_kv_cache", None)
            if bound is None:
                bound = getattr(layer, "kv_cache", None)
            is_ring = isinstance(bound, torch.Tensor) and isinstance(getattr(layer, "spec", None), CircularBufferSpec)
        if isinstance(bound, tuple) and all(isinstance(t, torch.Tensor) and t.device == page.device for t in bound):
            resolved[name] = bound
        elif is_ring and bound.device == page.device and bound.data_ptr() == page.data_ptr():
            # Mooncake checks the ring's logical shape, even when both views share a page.
            resolved[name] = bound
    if not resolved:
        return kv_caches
    # Only propagate a split owner view to an alias of its original page.
    # Keep divergent bindings visible to the connector's sharing validation.
    for reader, owner in shared_targets.items():
        alias = kv_caches.get(reader)
        if (
            owner in resolved
            and isinstance(alias, torch.Tensor)
            and alias.dtype == kv_caches[owner].dtype
            and alias.is_set_to(kv_caches[owner])
        ):
            resolved[reader] = resolved[owner]
    return {**kv_caches, **resolved}


def bind_ascend_kv_caches(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
    kv_cache_config,
    vllm_config: VllmConfig | None = None,
    *,
    record_copy_views: dict[int, tuple[torch.Tensor, ...]] | None = None,
    bindings: AscendKVCacheBindings | None = None,
) -> dict[str, Any]:
    """Split Core 4D pages into backend component views once for layers and connectors.

    Updates ``layer.kv_cache`` and returns a new dict containing the split
    component views without mutating ``kv_caches`` in place. When ``bindings``
    is provided, records layer, block-copy, and transfer views in that single
    container. ``record_copy_views`` is retained for callers that only need the
    ``id(raw_page) -> component_tuple`` mapping.
    """
    result_bindings = bindings if bindings is not None else AscendKVCacheBindings()
    copy_views = (
        record_copy_views if record_copy_views is not None else result_bindings.copy_views_by_page_id
    )
    bound_kv_caches = dict(kv_caches)
    shared_targets = {
        name: target
        for name, layer in forward_context.items()
        if (target := getattr(layer, "kv_sharing_target_layer_name", None))
    }
    result_bindings.shared_targets.update(shared_targets)
    for group in kv_cache_config.kv_cache_groups:
        for name, spec in group.kv_cache_specs.items():
            layer = forward_context.get(name)
            if layer is None:
                continue
            page = getattr(layer, "kv_cache", None)
            if not (isinstance(page, torch.Tensor) and page.ndim == 4):
                continue
            backend = layer.get_attn_backend()
            bind = getattr(backend, "bind_kv_cache", None)
            if bind is None:
                continue
            if (
                vllm_config is not None
                and isinstance(spec, AscendGQASpec)
                and not getattr(spec, "contiguous_cache_components", False)
            ):
                from vllm_ascend.attention.utils import requires_contiguous_pa_kv_cache

                if requires_contiguous_pa_kv_cache(layer, vllm_config, spec):
                    spec = replace(spec, contiguous_cache_components=True)
            bind(layer, page, spec, kv_cache_config)
            bound = getattr(layer, "kv_cache", None)
            if bound is None:
                continue
            result_bindings.layer_views[name] = bound
            is_host_offload = bool(getattr(spec, "store_on_host", False))
            if (
                isinstance(bound, tuple)
                and len(bound) > 1
                and not is_host_offload
                and (
                    getattr(spec, "contiguous_cache_components", False)
                    or uses_contiguous_cache_components(backend, spec)
                )
                and all(isinstance(t, torch.Tensor) and t.device == page.device for t in bound)
            ):
                copy_views[id(page)] = bound
                if bindings is not None and record_copy_views is not None and record_copy_views is not result_bindings.copy_views_by_page_id:
                    result_bindings.copy_views_by_page_id[id(page)] = bound
            transfer_bound = getattr(layer, "_ascend_transfer_kv_cache", None)
            if transfer_bound is None:
                transfer_bound = bound
            if transfer_bound is not page and not is_host_offload:
                # Keep transfer views aligned with the backend's transfer layout
                # (defaulting to layer views). Exclude host-mirror/topk offload bundles.
                result_bindings.transfer_views[name] = transfer_bound
            elif (
                isinstance(transfer_bound, torch.Tensor)
                and isinstance(getattr(layer, "spec", None), CircularBufferSpec)
                and transfer_bound.device == page.device
                and transfer_bound.data_ptr() == page.data_ptr()
            ):
                result_bindings.transfer_views[name] = transfer_bound
    # Keep KV-sharing readers pointing at their owner's split views.
    for reader, owner in shared_targets.items():
        if reader in result_bindings.layer_views and owner in result_bindings.layer_views:
            result_bindings.layer_views[reader] = result_bindings.layer_views[owner]
        if reader in result_bindings.transfer_views and owner in result_bindings.transfer_views:
            result_bindings.transfer_views[reader] = result_bindings.transfer_views[owner]
    for name, view in result_bindings.transfer_views.items():
        if name in bound_kv_caches:
            bound_kv_caches[name] = view
    for reader, owner in shared_targets.items():
        if reader in bound_kv_caches and owner in bound_kv_caches:
            bound_kv_caches[reader] = bound_kv_caches[owner]
    return bound_kv_caches


def can_use_component_planes(pages: torch.Tensor, config, layer) -> bool:
    """Whole-layer planes require exclusive, tightly packed manager pages."""
    if pages.stride(0) != pages.shape[1] or not pages.is_contiguous():
        return False
    name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", None)
    return not _has_cross_group_slot_overlap(config, name)


def manager_cache_pages(spec: KVCacheSpec, page: torch.Tensor, config=None) -> tuple[torch.Tensor, int]:
    """Recover manager byte pages and kernel block size from Core's [B, H, N, C] view."""
    ratio, rem = divmod(spec.num_states, page.shape[2])
    if rem or not ratio:
        raise ValueError("Cache rows do not form whole manager pages.")
    blocks = getattr(config, "num_blocks", None)
    if blocks is None:
        blocks, rem = divmod(page.shape[0], ratio)
        if rem:
            raise ValueError("Cache rows do not form whole manager pages.")
    if not blocks or page.shape[0] % blocks:
        raise ValueError("Core views must contain whole manager pages.")
    pitch = page.stride(0) * page.element_size() * (page.shape[0] // blocks)
    pages = page.view(torch.int8).as_strided((blocks, spec.page_size_bytes), (pitch, 1))
    # An indexer's logical block can span several CP ranks.
    size = page.shape[2] if isinstance(spec, AscendSFAIndexerCacheSpec) else spec.block_size // ratio
    return pages, size


@dataclass(frozen=True)
class DSACacheSpec:
    """Physical DSA layout shared by full, sliding-window and compressor specs."""

    spec: kvi.AttentionSpec

    def split(self, page: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Core has already mapped compression and kernel blocks. Keep each
        # slot's own stride, including gaps between slots of one manager page.
        spec = self.spec
        blocks, heads, states, _ = page.shape
        prefix = (blocks, states, heads)
        shapes: tuple[tuple[int, ...], ...]
        dtypes: tuple[torch.dtype, ...]
        shapes = ((*prefix, spec.head_size),)
        dtypes = (spec.dtype,)
        if getattr(spec, "scale_dim", 0):
            shapes += ((*prefix, spec.scale_dim),)
            dtypes += (spec.scale_dtype,)
        return create_cache_component_views(page, shapes, dtypes)

    def split_kpool(self, page: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """KPool stores one compressed key and an optional scale per state."""
        spec = self.spec
        if spec.num_kv_heads != 1:
            raise ValueError(f"Indexer KPool cache requires one KV head, got {spec.num_kv_heads}.")
        kernel_block_size = page.shape[2] * get_kv_cache_compression_ratio(spec)
        if kernel_block_size <= 0 or spec.block_size % kernel_block_size:
            raise ValueError(
                f"Invalid KPool kernel block size {kernel_block_size} for block_size={spec.block_size} "
                f"and compression_ratio={spec.tokens_per_state}."
            )
        return self.split(page)


class KVCacheViewMixin:
    """Bind the physical layout described by the layer spec to Core's allocation."""

    @classmethod
    def bind_kv_cache(cls, layer, page, spec, config=None):
        if type(spec) is not kvi.AttentionSpec and not isinstance(spec, (AscendGQASpec, AscendCacheComponents)):
            return
        layout = _resolve_page_layout(page, config)
        dense = getattr(cls, "get_dense_kv_cache_layout", None)
        planes = dense is not None and dense(spec, layout) == "planes" and config is not None
        if isinstance(spec, AscendGQASpec) and not planes:
            layer.kv_cache = spec.split_kv(page, layout)
            return
        if (
            isinstance(spec, AscendSFAIndexerCacheSpec)
            and spec.indexer_cp_size > 1
            and not spec.scale_dim
            and spec.sfa_dcp_replicated_indexer_size == 1
            and spec.num_kv_heads == 1
        ):
            # Core has already sharded the indexer. Consecutive kernel slots
            # can have gaps, so do not regroup them into dense manager pages.
            layer.bind_kv_cache(DSACacheSpec(spec).split(page))
            return
        pages, size = manager_cache_pages(spec, page, config)
        contiguous = (planes or uses_contiguous_cache_components(cls, spec)) and can_use_component_planes(
            pages, config, layer
        )
        if isinstance(spec, AscendCacheComponents):
            views = spec.split(pages, size, contiguous=contiguous)
        elif isinstance(spec, AscendGQASpec) and not contiguous:
            views = spec.split_kv(page, layout)
        else:
            views = AscendGQASpec.split_dense(spec, pages, size, layout, contiguous=contiguous)
        layer.bind_kv_cache(views)


class SFACacheBackendMixin(KVCacheViewMixin):
    """SFA and its indexer describe physical components in the cache spec."""

    @staticmethod
    def uses_contiguous_cache_components(spec):
        return getattr(spec, "contiguous_cache_components", True)


@dataclass(frozen=True, kw_only=True)
class AscendMLAAttentionSpec(MLAAttentionSpec, AscendCacheComponents):
    """MLA cache spec with Ascend-specific layout metadata.

    For SFA, this spec describes only the main MLA cache. The indexer K
    tensor, its quantization scale, and DCP replication are described by a
    separate :class:`AscendSFAIndexerCacheSpec`.
    """

    # TP ranks hold the full latent vector, including quantization scales.
    max_tp_shards: int | None = 1
    is_draft: bool = field(default=False, compare=False)
    non_causal_multi_token_decode: bool = False

    # Query-head metadata must not shadow upstream num_heads, which describes
    # physical cache heads (1 for MLA) and drives layout stride calculation.
    num_query_heads: int = 1
    kv_lora_rank: int | None = None
    qk_rope_head_dim: int | None = None
    rope_dtype: torch.dtype | None = None
    # TODO(#23913): Remove this field once FIA and FlashMLA have separate backends.
    mla_cache_layout: Literal["component_major", "token_interleaved"] | None = None
    # True stores each component across all blocks, e.g. [L0 L1][R0 R1].
    # False keeps components within a page or interleaves them per token.
    # TODO: Remove this flag once GLM DSA supports non-contiguous SFA cache components.
    contiguous_cache_components: bool = True
    scale_dim: int = 0
    scale_dtype: torch.dtype = torch.int8
    # Sparse C8 changes the main cache into one packed byte tensor. Keep that
    # main-cache property here; indexer-specific C8 properties belong to the
    # indexer spec.
    cache_sparse_sfa_c8: bool = False
    cache_sparse_sfa_turboquant: bool = False
    # HIF8 C8 (Ascend 950PR/950DT) marks layers whose latent KV cache is
    # per-tensor-quantized to HIF8 with a static scale. Unlike C8/TQ above it
    # does NOT repack the cache: the geometry stays the plain MLA latent
    # layout (kv_lora_rank bytes per token, no embedded scale, empty RoPE
    # view for NoPE models); only the payload dtype becomes uint8 HIF8
    # bytes. The flag exists for group-merge uniformity checks.
    cache_sparse_sfa_hif8: bool = False
    store_on_host: bool = False
    # Ascend kernels consume padded pages through an explicit physical block
    # stride. vLLM main removed this field from AttentionSpec, but it remains
    # part of the Ascend runner/backend contract.
    indexes_kv_by_block_stride: bool = False

    # AttentionGroup replaces block_size with the kernel size for builders.
    # Keep the manager page size for DCP table expansion and address mapping.
    block_table_block_size: int | None = None

    def split(
        self,
        raw: torch.Tensor | tuple[torch.Tensor, ...],
        kernel_block_size: int | None = None,
        page_stride: int | None = None,
        *,
        contiguous: bool | None = None,
        min_blocks: int = 1,
    ) -> tuple[torch.Tensor, ...]:
        num_blocks, pitch = self._resolve_raw_blocks(raw, page_stride, min_blocks)
        if self.uses_packed_sfa_main_cache or self.mla_cache_layout is None:
            shapes, dtypes = self._sfa_shapes_and_dtypes(num_blocks, kernel_block_size)
        else:
            if self.kv_lora_rank is None or self.qk_rope_head_dim is None:
                raise ValueError("MLA runtime views require component dimensions in the cache spec.")
            width = self.kv_lora_rank + self.qk_rope_head_dim
            if width > self.head_size:
                raise ValueError("MLA component widths exceed the cache head size.")
            block_size = self.block_size if kernel_block_size is None else kernel_block_size
            if block_size <= 0 or self.block_size % block_size:
                raise ValueError("MLA kernel block size must divide the manager block size.")
            blocks, heads, states, _ = compute_layer_kv_cache_shape_bytes(self, num_blocks, kernel_block_size)
            prefix = (blocks, states, heads)
            if self.mla_cache_layout == "token_interleaved":
                shapes, dtypes = ((*prefix, width),), (self.dtype,)
            else:
                shapes = ((*prefix, self.kv_lora_rank), (*prefix, self.qk_rope_head_dim))
                dtypes = (self.dtype, self.rope_dtype or self.dtype)
        return self._slice_component_views(raw, shapes, dtypes, num_blocks, pitch, contiguous=contiguous)

    def _sfa_shapes_and_dtypes(
        self, num_blocks: int, kernel_block_size: int | None
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
        tokens = self.num_states if kernel_block_size is None else kernel_block_size
        if tokens <= 0 or self.num_states % tokens:
            raise ValueError("SFA kernel block size must divide the stored state count.")
        blocks = num_blocks * (self.num_states // tokens)
        if self.uses_packed_sfa_main_cache:
            widths: tuple[int, ...] = (self.head_size,)
        else:
            if self.qk_rope_head_dim is None:
                raise ValueError("Unpacked SFA runtime views require qk_rope_head_dim on AscendMLAAttentionSpec.")
            rope_dim = self.qk_rope_head_dim
            nope_dim = self.kv_lora_rank if self.kv_lora_rank is not None else self.head_size - rope_dim
            if nope_dim < 0 or nope_dim + rope_dim != self.head_size:
                raise ValueError(
                    f"Invalid split SFA cache widths: nope={nope_dim}, rope={rope_dim}, head_size={self.head_size}."
                )
            widths = (nope_dim,) if rope_dim == 0 else (nope_dim, rope_dim)
        shapes = tuple((blocks, tokens, self.num_kv_heads, width) for width in widths)
        return shapes, (self.dtype,) * len(shapes)

    def copy_with_new_block_size(self, block_size: int) -> Self:
        return replace(
            super().copy_with_new_block_size(block_size),
            block_table_block_size=self.block_table_block_size or self.block_size,
        )

    @property
    def uses_packed_sfa_main_cache(self) -> bool:
        """Whether the SFA main cache is stored in one packed tensor."""
        return self.cache_sparse_sfa_c8 or self.cache_sparse_sfa_turboquant

    @property
    def supports_single_raw_backing(self) -> bool:
        """Whether this geometry can be exposed from one raw MLA backing."""
        return (
            get_kv_cache_compression_ratio(self) == 1
            and self.model_version is None
            and not self.indexes_kv_by_block_stride
            and not self.uses_packed_sfa_main_cache
            and not self.cache_sparse_sfa_hif8
        )

    @property
    def component_bytes(self) -> tuple[int, int]:
        """Bytes per stored head for independently allocated latent and RoPE planes."""
        if self.kv_lora_rank is None or self.qk_rope_head_dim is None:
            raise ValueError("MLA component sizes require both latent and RoPE dimensions.")
        return self.kv_lora_rank * get_dtype_size(self.dtype), self.qk_rope_head_dim * get_dtype_size(
            self.rope_dtype or self.dtype
        )

    @property
    def has_dense_component_planes(self) -> bool:
        """Both FIA planes cover the complete layer without padding or packed scales."""
        return (
            self.supports_single_raw_backing
            and self.mla_cache_layout == "component_major"
            and self.contiguous_cache_components
            and self.page_size_padded is None
            and self.kv_lora_rank is not None
            and self.qk_rope_head_dim is not None
            and sum(self.component_bytes) * self.num_states * self.num_heads == self.page_size_bytes
            and not self.scale_dim
            and not self.uses_packed_sfa_main_cache
        )

    @property
    def state_content_size_bytes(self) -> int:
        # Core uses this width for both page allocation and kernel-page splits.
        return super().state_content_size_bytes + (
            self.scale_dim * get_dtype_size(self.scale_dtype) if self.scale_dim > 0 else 0
        )

    @property
    def unpadded_page_size_bytes(self) -> int:
        # Logical head slots may differ from the number of stored MLA vectors.
        return self.num_states * self.num_kv_heads * self.state_content_size_bytes

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        # Uniformity probes may include indexer specs, which share the upstream
        # MLA base class but do not have the main cache's layout metadata.
        assert all(isinstance(spec, AscendMLAAttentionSpec) for spec in specs), (
            "All attention layers in the same KV cache group must be AscendMLAAttentionSpec."
        )
        ascend_layouts = {
            (
                spec.scale_dim,
                spec.num_query_heads,
                spec.kv_lora_rank,
                spec.qk_rope_head_dim,
                spec.mla_cache_layout,
                spec.rope_dtype,
                spec.contiguous_cache_components,
                spec.scale_dtype,
                spec.cache_sparse_sfa_c8,
                spec.cache_sparse_sfa_turboquant,
                spec.cache_sparse_sfa_hif8,
                spec.store_on_host,
                spec.alignment,
                get_kv_cache_compression_ratio(spec),
                spec.indexes_kv_by_block_stride,
                spec.dcp_sharded,
            )
            for spec in specs
        }
        assert len(ascend_layouts) == 1, (
            "All attention layers in the same KV cache group must use the same Ascend KV cache layout."
        )
        non_causal_multi_token_decode_set = set(spec.non_causal_multi_token_decode for spec in specs)
        assert len(non_causal_multi_token_decode_set) == 1, (
            "Causal target layers and non-causal multi-token draft layers must use separate KV cache groups."
        )
        first_spec = specs[0]
        assert all(spec == first_spec for spec in specs), "All MLA layers must use the same cache layout."
        # A merged mixed group must remain in the target lookup. Per-layer
        # draft ownership is retained by the group where
        # target and draft have distinct physical layouts.
        return replace(first_spec, is_draft=all(spec.is_draft for spec in specs))

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        max_model_len = vllm_config.model_config.max_model_len
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        # Note(hc): each dcp rank only need save
        # (max_model_len//dcp_world_size) tokens locally.
        if self.dcp_sharded and dcp_world_size > 1:
            max_model_len = cdiv(max_model_len, dcp_world_size)
        return cdiv(max_model_len, self.block_size) * self.page_size_bytes


@dataclass(frozen=True, kw_only=True)
class AscendIndexerKPoolSpec(AscendMLAAttentionSpec):
    """Compressed indexer history with the same DCP token owners as MLA."""

    @property
    def state_content_size_bytes(self) -> int:
        # GLM pooled HiSparse declares the combined K + scale width.
        # Ordinary MLA can instead attach scales to an explicit latent width.
        if self.state_content_bytes is not None:
            return self.state_content_bytes
        return super().state_content_size_bytes


def create_cache_component_views(
    raw_tensor: torch.Tensor,
    cache_shapes: Sequence[tuple[int, ...]],
    cache_dtypes: Sequence[torch.dtype],
    block_stride: int | None = None,
    *,
    dense_kv_blocks_per_page: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Create dense page-internal components with a fixed physical page stride.

    Components can have different ranks and dtypes. Keep the layer slice's
    storage offset and the physical byte pitch, including any padding.
    """
    slots = raw_tensor.view(torch.int8)
    blocks = cache_shapes[0][0]
    if block_stride is None:
        if slots.ndim == 2:
            # Split dense manager pages without collapsing the gap between shared pages.
            ratio, rem = divmod(blocks, slots.shape[0])
            if rem or not ratio or (ratio > 1 and (slots.stride(0) != slots.shape[1] or slots.shape[1] % ratio)):
                raise ValueError("Splitting manager pages requires adjacent physical kernel slots.")
            slots = slots.view(blocks, 1, 1, -1)
        if slots.ndim != 4:
            raise ValueError("A flat cache allocation requires a physical block stride.")
        block_stride = slots.stride(0)
    if dense_kv_blocks_per_page is not None:
        # Dense K/V stores a complete pair in each kernel slot, including padding.
        key, value = cache_shapes
        if len(key) != 4 or len(value) != 4 or key[:3] != value[:3]:
            raise ValueError("Combined cache components must have matching block/token/head dimensions.")
        if dense_kv_blocks_per_page < 1:
            raise ValueError("Combined cache requires a positive kernel-block ratio.")
        block_stride, remainder = divmod(block_stride, dense_kv_blocks_per_page)
        if remainder or block_stride <= 0 or any(block_stride % get_dtype_size(dt) for dt in cache_dtypes):
            raise ValueError("Combined pages must split into dtype-aligned kernel slots.")
        if key[0] * block_stride > raw_tensor.nbytes:
            raise ValueError("Kernel slots exceed the layer's raw cache slice.")
    if any(shape[0] != blocks for shape in cache_shapes):
        raise ValueError("Cache components must have the same block count.")
    widths = [math.prod(shape[1:]) * dtype.itemsize for shape, dtype in zip(cache_shapes, cache_dtypes, strict=True)]
    size = sum(widths)
    if size > block_stride:
        raise ValueError("Cache components do not fit in a physical slot.")
    if slots.ndim == 4:
        if blocks != slots.shape[0] or size > slots.numel() // blocks:
            raise ValueError("Cache components exceed the Core page.")
        if (
            len(widths) == 1
            and raw_tensor.ndim == 4
            and raw_tensor.shape[1] == 1
            and raw_tensor.dtype == cache_dtypes[0]
            and size * blocks == raw_tensor.nbytes
        ):
            return (raw_tensor.view(cache_shapes[0]),)
    elif (blocks - 1) * block_stride + size > raw_tensor.nbytes:
        raise ValueError("Cache view exceeds the backing allocation")
    # Core pages already carry the layer offset and physical block stride.
    if slots.ndim != 4 or slots.shape[1] != 1 or slots.shape[2] != 1 or slots.stride(0) != block_stride:
        slots = slots.as_strided((blocks, 1, 1, size), (block_stride, size, size, 1))
    if hasattr(kvi, "MultiComponentSpec"):
        spec = kvi.MultiComponentSpec(
            block_size=1,
            component_specs=tuple(
                (str(i), kvi.ComponentSpec(block_size=1, state_content_bytes=width)) for i, width in enumerate(widths)
            ),
        )
        parts = spec.split(slots).values()
    else:  # v0.35 has no MultiComponentSpec.
        parts = slots[..., :size].split(widths, dim=-1)
    views = []
    for part, shape, dtype in zip(parts, cache_shapes, cache_dtypes, strict=True):
        if part.storage_offset() % dtype.itemsize or part.stride(0) % dtype.itemsize:
            raise ValueError(f"Cache component placement is not aligned to {dtype}.")
        views.append(part[:, 0, 0].view(dtype).view(shape))
    return tuple(views)


@dataclass(frozen=True, kw_only=True)
class AscendPackedAttentionSpec(kvi.AttentionSpec, AscendCacheComponents):
    """Attention with multiple components in each kernel cache page."""

    contiguous_cache_components: bool = False
    sliding_window: int | None = None
    attention_chunk_size: int | None = None
    is_draft: bool = field(default=False, compare=False)
    non_causal: bool = False
    non_causal_multi_token_decode: bool = False

    def split(
        self,
        raw: torch.Tensor | tuple[torch.Tensor, ...],
        kernel_block_size: int,
        page_stride: int | None = None,
        *,
        contiguous: bool | None = None,
        min_blocks: int = 1,
    ) -> tuple[torch.Tensor, ...]:
        """Expand one packed kernel slot to the layer's physical components."""
        num_blocks, pitch = self._resolve_raw_blocks(raw, page_stride, min_blocks)
        if kernel_block_size <= 0 or self.block_size % kernel_block_size:
            raise ValueError("Kernel block size must divide the manager block size.")
        blocks = num_blocks * (self.block_size // kernel_block_size)
        shapes, dtypes = self.get_packed_cache_layout(kernel_block_size)
        full_shapes = tuple((blocks, *shape) for shape in shapes)
        return self._slice_component_views(raw, full_shapes, dtypes, num_blocks, pitch, contiguous=contiguous)

    @abstractmethod
    def get_packed_cache_layout(
        self, kernel_block_size: int
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
        """Return the in-page component shapes and dtypes in storage order."""


@dataclass(frozen=True, kw_only=True)
class AscendMiniMaxM3Int8CacheSpec(AscendPackedAttentionSpec):
    """INT8 K/V with one FP32 GBSA K scale per token and head."""

    @staticmethod
    def get_backing_layout(layer_configs: dict[str, kvi.KVCacheLayerConfig]) -> KVCacheBackingLayout | None:
        # Loading the model package eagerly would import the model on unrelated workers.
        from vllm_ascend.models.minimax_m3.cache_config import get_dspark_backing_layout

        return get_dspark_backing_layout(layer_configs)

    @property
    def state_content_size_bytes(self) -> int:
        return super().state_content_size_bytes + get_dtype_size(torch.float32)

    def get_packed_cache_layout(
        self, kernel_block_size: int
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
        kv_shape = (kernel_block_size, self.num_kv_heads, self.head_size)
        # The singleton scale lane gives Mooncake the usual HND block axes.
        scale_shape = (self.num_kv_heads, kernel_block_size, 1)
        return (kv_shape, kv_shape, scale_shape), (self.dtype, self.dtype, torch.float32)


@dataclass(frozen=True, kw_only=True)
class AscendSFAIndexerCacheSpec(MLAAttentionSpec, AscendCacheComponents):
    """KV cache spec for SFA indexer K/scale cache.

    The scheduler should treat this as a full-attention-compatible cache so it
    can share block ids with the MLA cache in the same UniformType group. The
    indexer retains its own physical cache region, separate from the MLA cache.
    """

    is_draft: bool = field(default=False, compare=False)
    non_causal_multi_token_decode: bool = False

    # Indexer keys and their scales are replicated across TP ranks.
    max_tp_shards: int | None = 1
    scale_dim: int = 0
    scale_dtype: torch.dtype = torch.int8
    cache_sparse_li_c8: bool = False
    cache_sparse_li_c4: bool = False
    # True stores [K0 K1][S0 S1]. False stores [K0 S0][K1 S1].
    # TODO: Remove this flag once GLM DSA supports non-contiguous Indexer cache components.
    contiguous_cache_components: bool = True
    cache_dtype_str: str | None = None
    sfa_dcp_replicated_indexer_size: int = 1
    # Each TP rank stores block_size / indexer_cp_size tokens per logical block.
    indexer_cp_size: int = 1

    block_table_block_size: int | None = None

    def get_num_kernel_states(self, kernel_block_size: int) -> int:
        # Core divides a manager page into kernel slots before the backend
        # regroups the local rows. Only this rank's rows occupy the page.
        return kernel_block_size // self.indexer_cp_size

    def split(
        self,
        raw: torch.Tensor | tuple[torch.Tensor, ...],
        kernel_block_size: int | None = None,
        page_stride: int | None = None,
        *,
        contiguous: bool | None = None,
        min_blocks: int = 1,
    ) -> tuple[torch.Tensor, ...]:
        """Slice local Indexer keys and scales for both shared and separate storage."""
        num_blocks, pitch = self._resolve_raw_blocks(raw, page_stride, min_blocks)
        local_tokens = self.num_states
        tokens = kernel_block_size or local_tokens
        if tokens <= 0 or local_tokens % tokens:
            raise ValueError("Indexer kernel block size must divide the local block size.")
        blocks = num_blocks * self.sfa_dcp_replicated_indexer_size * (local_tokens // tokens)
        prefix = (blocks, tokens, self.num_kv_heads)
        key = (*prefix, self.head_size)
        shapes: tuple[tuple[int, ...], ...]
        dtypes: tuple[torch.dtype, ...]
        if not self.scale_dim:
            shapes, dtypes = (key,), (self.dtype,)
        else:
            scale = (*prefix, self.scale_dim // 2, 2) if self.cache_sparse_li_c4 else (*prefix, self.scale_dim)
            shapes, dtypes = (key, scale), (self.dtype, self.scale_dtype)
        return self._slice_component_views(raw, shapes, dtypes, num_blocks, pitch, contiguous=contiguous)

    def copy_with_new_block_size(self, block_size: int) -> Self:
        return replace(
            super().copy_with_new_block_size(block_size),
            block_table_block_size=self.block_table_block_size or self.block_size,
        )

    @property
    def state_content_size_bytes(self) -> int:
        # The V2 layout planner derives strides from stored row bytes. Include
        # replicated K/scale regions so its descriptors cover the full page.
        return self.sfa_dcp_replicated_indexer_size * (
            self.head_size * get_dtype_size(self.dtype) + self.scale_dim * get_dtype_size(self.scale_dtype)
        )

    @property
    def page_size_bytes(self) -> int:
        return self.real_page_size_bytes

    @property
    def real_page_size_bytes(self) -> int:
        return self.num_states * self.num_kv_heads * self.state_content_size_bytes

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(spec, AscendSFAIndexerCacheSpec) for spec in specs), (
            "All attention layers in the same KV cache group must be AscendSFAIndexerCacheSpec."
        )
        scale_dim_set = set(spec.scale_dim for spec in specs)
        scale_dtype_set = set(spec.scale_dtype for spec in specs)
        cache_sparse_li_c8_set = set(spec.cache_sparse_li_c8 for spec in specs)
        cache_sparse_li_c4_set = set(spec.cache_sparse_li_c4 for spec in specs)
        sfa_dcp_replicated_indexer_size_set = set(spec.sfa_dcp_replicated_indexer_size for spec in specs)
        assert len({(spec.dcp_sharded, spec.indexer_cp_size) for spec in specs}) == 1
        assert (
            len(scale_dim_set) == 1
            and len(scale_dtype_set) == 1
            and len(cache_sparse_li_c8_set) == 1
            and len(cache_sparse_li_c4_set) == 1
            and len(sfa_dcp_replicated_indexer_size_set) == 1
        ), (
            "All SFA indexer cache layers in the same KV cache group must use "
            "the same dtype, scale layout, quantization method, LI quant flags "
            "and DCP replication size."
        )
        # Preserve Core's role, padding and stride alignment, and reuse its
        # standard-field validation before restoring the Ascend-only fields.
        merged = specs[0]
        assert all(spec == merged for spec in specs), "All SFA indexer layers must use the same cache layout."
        return replace(
            merged,
            scale_dim=scale_dim_set.pop(),
            scale_dtype=scale_dtype_set.pop(),
            cache_sparse_li_c8=cache_sparse_li_c8_set.pop(),
            cache_sparse_li_c4=cache_sparse_li_c4_set.pop(),
            sfa_dcp_replicated_indexer_size=sfa_dcp_replicated_indexer_size_set.pop(),
            indexer_cp_size=specs[0].indexer_cp_size,
        )


@dataclass(frozen=True, kw_only=True)
class AscendSlidingWindowMLASpec(kvi.AttentionSpec):
    """Sliding window attention with MLA cache format."""

    head_size_v: int = 0
    sliding_window: int
    extra_retained_tokens: int = 0

    cache_dtype_str: str | None = None
    # DeepseekV4-only: see MLAAttentionSpec.model_version.
    alignment: int | None = None  # Default to None for no padding.
    model_version: str | None = None
    indexes_kv_by_block_stride: bool = False
    bounded_replay: bool = False
    is_draft: bool = False

    @property
    def num_retained_tokens(self) -> int:
        return self.sliding_window - 1 + self.extra_retained_tokens

    @property
    def prefix_cacheable(self) -> bool:
        return not self.bounded_replay

    @property
    def prefix_replay_tokens(self) -> int:
        return self.sliding_window if self.bounded_replay else 0

    def __post_init__(self):
        pass

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(spec, AscendSlidingWindowMLASpec) for spec in specs), (
            "All attention layers in the same KV cache group must be AscendSlidingWindowMLASpec."
        )
        assert len({spec.alignment for spec in specs}) == 1
        assert len({spec.indexes_kv_by_block_stride for spec in specs}) == 1
        assert len({spec.bounded_replay for spec in specs}) == 1, (
            "All sliding-window layers must use the same replay policy."
        )
        assert len({spec.extra_retained_tokens for spec in specs}) == 1, (
            "All sliding-window layers must use the same retained token count."
        )
        assert all(spec == specs[0] for spec in specs), "All sliding-window layers must use the same cache layout."
        return specs[0]


@dataclass(frozen=True, kw_only=True)
class AscendIndexerKPoolTailSpec(kvi.AttentionSpec, AscendCacheComponents):
    """One fixed FP32 ``[ring_capacity, 2 * head_size]`` page per request.

    ``block_size`` is the logical pool size (``compress_ratio``), while
    ``ring_capacity`` also retains speculative rows. The dedicated manager
    owns one complete ring per request and never slides or grows it.
    """

    sliding_window: int
    extra_retained_tokens: int = 0
    bounded_replay: bool = False
    is_draft: bool = field(default=False, compare=False)
    compress_ratio: int
    ring_capacity: int
    dcp_sharded: bool = False
    model_version: str = "glm5_next"
    cache_role: str = "indexer_tail"
    indexes_kv_by_block_stride: bool = True

    @property
    def is_circular(self) -> bool:
        return True

    @property
    def prefix_cacheable(self) -> bool:
        return False

    def get_num_kernel_states(self, kernel_block_size: int) -> int:
        # One logical pool block owns the whole ring, including lookahead.
        return self.ring_capacity

    def split(
        self,
        raw: torch.Tensor | tuple[torch.Tensor, ...],
        kernel_block_size: int | None = None,
        page_stride: int | None = None,
        *,
        contiguous: bool | None = None,
        min_blocks: int = 1,
    ) -> tuple[torch.Tensor, ...]:
        """Slice the per-request FP32 [k | gate] tail ring over shared small pages."""
        del kernel_block_size
        num_blocks, pitch = self._resolve_raw_blocks(raw, page_stride, min_blocks)
        shapes = ((num_blocks, self.ring_capacity, 2 * self.head_size),)
        dtypes = (self.dtype,)
        return self._slice_component_views(raw, shapes, dtypes, num_blocks, pitch, contiguous=contiguous)

    @property
    def unpadded_page_size_bytes(self) -> int:
        # The tail stores a fixed K/gate pair; the parent handles page padding.
        return 2 * self.ring_capacity * self.head_size * get_dtype_size(self.dtype)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dtype != torch.float32:
            raise ValueError(f"Indexer K-pool tail must use FP32, got {self.dtype}.")
        if self.num_kv_heads != 1 or self.head_size <= 0:
            raise ValueError("Indexer K-pool tail requires one K/gate pair with positive head size.")
        if self.compress_ratio <= 1 or self.ring_capacity < self.compress_ratio:
            raise ValueError("Tail ring capacity must be at least the compression ratio, which must exceed one.")
        if self.block_size != self.compress_ratio:
            raise ValueError("Tail logical block size must equal the compression ratio.")
        if self.sliding_window != self.compress_ratio:
            raise ValueError("Tail sliding_window describes the logical pool size and must equal compress_ratio.")

    @classmethod
    def merge(cls, specs: list[Self]) -> Self:
        assert all(isinstance(spec, cls) for spec in specs)
        first = specs[0]
        assert all(spec == first for spec in specs), "All indexer tails must use the same cache layout."
        return replace(first)

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        del vllm_config
        return self.page_size_bytes

    def max_admission_blocks_per_request(self, max_in_flight_tokens: int, max_model_len: int) -> int:
        return 1

    def max_num_blocks_per_req(self, vllm_config: VllmConfig, max_len: int) -> int:
        return 1

    def is_uniform_with_collection(self, kv_cache_specs: dict[str, KVCacheSpec]) -> bool:
        return all(
            isinstance(spec, AscendIndexerKPoolTailSpec)
            and spec.block_size == self.block_size
            and spec.compress_ratio == self.compress_ratio
            and spec.ring_capacity == self.ring_capacity
            for spec in kv_cache_specs.values()
        )


@dataclass(frozen=True, kw_only=True)
class CircularBufferSpec(kvi.AttentionSpec):
    dcp_sharded: bool = False

    @property
    def uses_slot_mapping(self) -> bool:
        return False

    @property
    def prefix_cacheable(self) -> bool:
        return False

    @classmethod
    def merge(cls, specs):
        first = specs[0]
        assert all(spec == first for spec in specs), "All circular layers must use the same cache layout."
        return first


@dataclass(frozen=True, kw_only=True)
class AscendCircularBufferSpec(CircularBufferSpec):
    """Circular state whose physical pages participate in Ascend KV zeroing."""

    def is_uniform_with_collection(self, kv_cache_specs: dict[str, KVCacheSpec]) -> bool:
        return all(isinstance(spec, AscendCircularBufferSpec) for spec in kv_cache_specs.values())
