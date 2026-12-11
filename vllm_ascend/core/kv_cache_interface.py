# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from typing_extensions import Self
from vllm.config import CacheConfig, VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheSpecRegistry,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    from vllm_ascend.core.kv_cache_compat import legacy_allocation_blocks, legacy_block_table_width


@dataclass(frozen=True)
class KVHandoffGroup:
    """Adapter-declared page geometry and the history needed to resume Decode."""

    layers: tuple[str, ...]
    block_size: int
    page_bytes: int
    dtype: str
    window: int | None = None

    def required_pages(self, prompt_tokens: int) -> range:
        first_token = max(0, prompt_tokens - self.window) if self.window is not None else 0
        return range(first_token // self.block_size, cdiv(prompt_tokens, self.block_size))


@dataclass(frozen=True)
class KVHandoffDescriptor:
    """Model-neutral contract supplied by an adapter, never inferred by a transport.

    Absolute tables retain placeholders for evicted pages. Only the declared
    ranges must contain valid physical IDs. The descriptor is internal; its
    versioned wire representation contains only JSON-compatible values.
    """

    groups: tuple[KVHandoffGroup, ...]
    retain_prompt_tail: bool = True
    absolute_block_ids: bool = True

    def __post_init__(self) -> None:
        names = [name for group in self.groups for name in group.layers]
        if (
            not self.groups
            or not names
            or len(names) != len(set(names))
            or any(
                group.block_size <= 0 or group.page_bytes <= 0 or (group.window is not None and group.window <= 0)
                for group in self.groups
            )
        ):
            raise ValueError("Invalid KV handoff page geometry or layer ownership")

    def wire(self, prompt_tokens: int) -> dict[str, Any]:
        return {
            "version": 1,
            "retain_prompt_tail": self.retain_prompt_tail,
            "absolute_block_ids": self.absolute_block_ids,
            "groups": [
                {
                    "layers": list(group.layers),
                    "block_size": group.block_size,
                    "page_bytes": group.page_bytes,
                    "dtype": group.dtype,
                    "window": group.window,
                    "required_pages": [pages.start, pages.stop],
                }
                for group in self.groups
                for pages in [group.required_pages(prompt_tokens)]
            ],
        }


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
    """Resolve the fixed-block addressing capability through grouped specs."""
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        specs = tuple(kv_cache_spec.kv_cache_specs.values())
        return bool(specs) and all(is_circular_kv_cache_spec(spec) for spec in specs)
    return isinstance(kv_cache_spec, CircularBufferSpec) or getattr(kv_cache_spec, "is_circular", False)


def is_prefix_cacheable(kv_cache_spec: KVCacheSpec) -> bool:
    """Resolve cacheability through uniform wrappers.

    ``prefix_cacheable`` is the upstream API on the lanes that define it; the
    release lane predates it, so an unset attribute means cacheable.
    """
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        return all(is_prefix_cacheable(spec) for spec in kv_cache_spec.kv_cache_specs.values())
    return bool(getattr(kv_cache_spec, "prefix_cacheable", True)) and bool(
        getattr(kv_cache_spec, "participates_in_prefix_caching", True)
    )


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


@dataclass(frozen=True, kw_only=True)
class AscendMLAAttentionSpec(MLAAttentionSpec):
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
            and not self.cache_sparse_sfa_c8
            and not self.cache_sparse_sfa_hif8
        )

    @property
    def real_page_size_bytes(self) -> int:
        return (
            self.num_states
            * self.num_kv_heads
            * (self.head_size * get_dtype_size(self.dtype) + self.scale_dim * get_dtype_size(self.scale_dtype))
        )

    @property
    def unpadded_page_size_bytes(self) -> int:
        return self.real_page_size_bytes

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
        if vllm_version_is("0.34.0"):
            merged = super().merge(specs)
        else:
            assert all(spec == first_spec for spec in specs), "All MLA layers must use the same cache layout."
            merged = first_spec
        return replace(
            merged,
            scale_dim=first_spec.scale_dim,
            num_query_heads=first_spec.num_query_heads,
            kv_lora_rank=first_spec.kv_lora_rank,
            qk_rope_head_dim=first_spec.qk_rope_head_dim,
            scale_dtype=first_spec.scale_dtype,
            alignment=first_spec.alignment,
            cache_sparse_sfa_c8=first_spec.cache_sparse_sfa_c8,
            cache_sparse_sfa_turboquant=first_spec.cache_sparse_sfa_turboquant,
            cache_sparse_sfa_hif8=first_spec.cache_sparse_sfa_hif8,
            store_on_host=first_spec.store_on_host,
            indexes_kv_by_block_stride=first_spec.indexes_kv_by_block_stride,
            # A merged mixed group must remain in the target lookup. Per-layer
            # draft ownership is retained by UniformTypeKVCacheSpecs where
            # target and draft have distinct physical layouts.
            is_draft=all(spec.is_draft for spec in specs),
        )

    def max_num_blocks_per_req(self, vllm_config: VllmConfig, max_len: int) -> int:
        if vllm_version_is("0.34.0"):
            return super().max_num_blocks_per_req(vllm_config, max_len)
        return legacy_block_table_width(self, vllm_config, max_len)

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        max_model_len = vllm_config.model_config.max_model_len
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        # Note(hc): each dcp rank only need save
        # (max_model_len//dcp_world_size) tokens locally.
        if self.dcp_sharded and dcp_world_size > 1:
            max_model_len = cdiv(max_model_len, dcp_world_size)
        return cdiv(max_model_len, self.block_size) * self.page_size_bytes


@dataclass(frozen=True, kw_only=True)
class AscendPackedAttentionSpec(FullAttentionSpec, ABC):
    """Attention with multiple components in each kernel cache page."""

    @abstractmethod
    def get_packed_cache_layout(
        self, kernel_block_size: int
    ) -> tuple[tuple[tuple[int, ...], ...], tuple[torch.dtype, ...]]:
        """Return the in-page component shapes and dtypes in storage order."""


@dataclass(frozen=True, kw_only=True)
class AscendMiniMaxM3Int8CacheSpec(AscendPackedAttentionSpec):
    """INT8 K/V with one FP32 GBSA K scale per token and head."""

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
class AscendSFAIndexerCacheSpec(MLAAttentionSpec):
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
    cache_dtype_str: str | None = None
    sfa_dcp_replicated_indexer_size: int = 1

    block_table_block_size: int | None = None

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        if vllm_version_is("0.34.0"):
            return super().max_memory_usage_bytes(vllm_config)
        return legacy_allocation_blocks(self, vllm_config) * self.page_size_bytes

    def max_num_blocks_per_req(self, vllm_config: VllmConfig, max_len: int) -> int:
        if vllm_version_is("0.34.0"):
            return super().max_num_blocks_per_req(vllm_config, max_len)
        return legacy_block_table_width(self, vllm_config, max_len)

    def copy_with_new_block_size(self, block_size: int) -> Self:
        return replace(
            super().copy_with_new_block_size(block_size),
            block_table_block_size=self.block_table_block_size or self.block_size,
        )

    @property
    def state_content_size_bytes(self) -> int:
        # The V2 layout planner derives strides from stored row bytes. Include
        # replicated K/scale regions so its descriptors cover the full page;
        # the indexer reshape still exposes component-major K/scale views.
        return self.sfa_dcp_replicated_indexer_size * (
            self.head_size * get_dtype_size(self.dtype) + self.scale_dim * get_dtype_size(self.scale_dtype)
        )

    @property
    def page_size_bytes(self) -> int:
        return self.real_page_size_bytes

    @property
    def real_page_size_bytes(self) -> int:
        num_heads_per_page = self.block_size * self.num_kv_heads
        return num_heads_per_page * self.state_content_size_bytes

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
        assert len({spec.dcp_sharded for spec in specs}) == 1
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
        if vllm_version_is("0.34.0"):
            merged = super().merge(specs)
        else:
            merged = specs[0]
            assert all(spec == merged for spec in specs), "All SFA indexer layers must use the same cache layout."
        return replace(
            merged,
            scale_dim=scale_dim_set.pop(),
            scale_dtype=scale_dtype_set.pop(),
            cache_sparse_li_c8=cache_sparse_li_c8_set.pop(),
            cache_sparse_li_c4=cache_sparse_li_c4_set.pop(),
            sfa_dcp_replicated_indexer_size=sfa_dcp_replicated_indexer_size_set.pop(),
        )


@dataclass(frozen=True, kw_only=True)
class AscendSlidingWindowMLASpec(SlidingWindowMLASpec):
    """Sliding window attention with MLA cache format."""

    cache_dtype_str: str | None = None
    # DeepseekV4-only: see MLAAttentionSpec.model_version.
    alignment: int | None = None  # Default to None for no padding.
    model_version: str | None = None
    indexes_kv_by_block_stride: bool = False
    bounded_replay: bool = False
    is_draft: bool = False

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
        if not vllm_version_is("0.34.0"):
            assert len({spec.bounded_replay for spec in specs}) == 1, (
                "All sliding-window layers must use the same replay policy."
            )
            assert len({spec.extra_retained_tokens for spec in specs}) == 1, (
                "All sliding-window layers must use the same retained token count."
            )
            assert all(spec == specs[0] for spec in specs), "All sliding-window layers must use the same cache layout."
            return specs[0]
        return replace(
            super().merge(specs),
            alignment=specs[0].alignment,
            indexes_kv_by_block_stride=specs[0].indexes_kv_by_block_stride,
        )


@dataclass(frozen=True, kw_only=True)
class AscendIndexerKPoolTailSpec(SlidingWindowSpec):
    """One fixed FP32 ``[ring_capacity, 2 * head_size]`` page per request.

    ``block_size`` is the logical pool size (``compress_ratio``), while
    ``ring_capacity`` also retains speculative rows. The dedicated manager
    owns one complete ring per request and never slides or grows it.
    """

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
        if vllm_version_is("0.34.0"):
            return super().merge(specs)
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
class AscendCircularBufferSpec(CircularBufferSpec):
    """Circular state whose physical pages participate in Ascend KV zeroing."""

    def is_uniform_with_collection(self, kv_cache_specs: dict[str, KVCacheSpec]) -> bool:
        return all(isinstance(spec, AscendCircularBufferSpec) for spec in kv_cache_specs.values())


def register_ascend_kv_cache_specs() -> None:
    from vllm_ascend.core.single_type_kv_cache_manager import AscendCircularBufferManager
    from vllm_ascend.models.glm5next.kv_cache import KpoolTailManager

    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendCircularBufferSpec,
        manager_class=AscendCircularBufferManager,
        uniform_type_base_spec=AscendCircularBufferSpec,
    )

    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendMLAAttentionSpec,
        manager_class=FullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )
    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendMiniMaxM3Int8CacheSpec,
        manager_class=FullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )
    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendSFAIndexerCacheSpec,
        manager_class=FullAttentionManager,
        uniform_type_base_spec=FullAttentionSpec,
    )
    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendSlidingWindowMLASpec,
        manager_class=SlidingWindowManager,
        uniform_type_base_spec=SlidingWindowMLASpec,
    )

    KVCacheSpecRegistry.register(
        kvcache_spec_cls=AscendIndexerKPoolTailSpec,
        manager_class=KpoolTailManager,
        uniform_type_base_spec=AscendIndexerKPoolTailSpec,
    )
