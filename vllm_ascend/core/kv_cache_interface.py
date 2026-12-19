# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import torch
from typing_extensions import Self  # noqa: UP035
from vllm.config import CacheConfig, VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheGroup,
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
    get_group_layout,
    legacy_allocation_blocks,
    legacy_block_table_width,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig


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
        assert all(spec == first_spec for spec in specs), "All MLA layers must use the same cache layout."
        # A merged mixed group must remain in the target lookup. Per-layer
        # draft ownership is retained by UniformTypeKVCacheSpecs where
        # target and draft have distinct physical layouts.
        return replace(first_spec, is_draft=all(spec.is_draft for spec in specs))

    def max_num_blocks_per_req(self, vllm_config: VllmConfig, max_len: int) -> int:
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
class AscendIndexerKPoolSpec(AscendMLAAttentionSpec):
    """Compressed indexer history with the same DCP token owners as MLA."""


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

    @staticmethod
    def get_backing_layout(specs: dict[str, KVCacheSpec]) -> KVCacheBackingLayout | None:
        # Loading the model package eagerly would import the model on unrelated workers.
        from vllm_ascend.models.minimax_m3.cache_config import get_dspark_backing_layout

        return get_dspark_backing_layout(specs)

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
    # Each TP rank stores block_size / indexer_cp_size tokens per logical block.
    indexer_cp_size: int = 1

    block_table_block_size: int | None = None

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        return legacy_allocation_blocks(self, vllm_config) * self.page_size_bytes

    def max_num_blocks_per_req(self, vllm_config: VllmConfig, max_len: int) -> int:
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
        num_heads_per_page = (self.block_size // self.indexer_cp_size) * self.num_kv_heads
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
        assert len({spec.bounded_replay for spec in specs}) == 1, (
            "All sliding-window layers must use the same replay policy."
        )
        assert len({spec.extra_retained_tokens for spec in specs}) == 1, (
            "All sliding-window layers must use the same retained token count."
        )
        assert all(spec == specs[0] for spec in specs), "All sliding-window layers must use the same cache layout."
        return specs[0]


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


@dataclass(frozen=True)
class PartialKVHandoffDescriptor:
    """Model-agnostic descriptor for partial-KV prefix handoffs across P/R/D stages."""

    transferable_group_ids: tuple[int, ...]
    rebuild_group_ids: tuple[int, ...]
    transferable_layer_names: tuple[str, ...]
    block_size: int
    strict_outbound: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int) or self.block_size <= 0:
            raise ValueError(f"PartialKVHandoffDescriptor.block_size must be a positive int, got {self.block_size!r}.")
        if not isinstance(self.strict_outbound, bool):
            raise ValueError(
                f"PartialKVHandoffDescriptor.strict_outbound must be a bool, got {self.strict_outbound!r}."
            )
        for field_name, group_ids in (
            ("transferable_group_ids", self.transferable_group_ids),
            ("rebuild_group_ids", self.rebuild_group_ids),
        ):
            if not group_ids:
                raise ValueError(f"PartialKVHandoffDescriptor.{field_name} must be non-empty.")
            if any(isinstance(gid, bool) or not isinstance(gid, int) or gid < 0 for gid in group_ids):
                raise ValueError(
                    f"PartialKVHandoffDescriptor.{field_name} must contain non-negative ints, got {group_ids!r}."
                )
            if len(set(group_ids)) != len(group_ids):
                raise ValueError(f"PartialKVHandoffDescriptor.{field_name} contains duplicate IDs: {group_ids!r}.")
        overlap = set(self.transferable_group_ids).intersection(self.rebuild_group_ids)
        if overlap:
            raise ValueError(
                "PartialKVHandoffDescriptor transferable_group_ids and rebuild_group_ids must be disjoint; "
                f"overlap={sorted(overlap)}."
            )
        if not self.transferable_layer_names:
            raise ValueError("PartialKVHandoffDescriptor.transferable_layer_names must be non-empty.")
        if any(not isinstance(name, str) or not name for name in self.transferable_layer_names):
            raise ValueError("PartialKVHandoffDescriptor.transferable_layer_names must contain non-empty strings.")
        if len(set(self.transferable_layer_names)) != len(self.transferable_layer_names):
            raise ValueError("PartialKVHandoffDescriptor.transferable_layer_names contains duplicate layer names.")

    def align_tokens(self, num_tokens: int) -> int:
        """Align a non-negative token count down to this handoff's block boundary."""
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens < 0:
            raise ValueError(f"Expected a non-negative integer token count, got {num_tokens!r}.")
        return num_tokens - (num_tokens % self.block_size)


@dataclass(frozen=True)
class LayerPrunedKVHandoffCapability:
    """Model-adapter capability contract for layer-pruned global-KV prefill handoff.

    Model adapters that support layer-pruned global-KV prefill expose this
    descriptor on their registered model class via
    ``layer_pruned_kv_handoff_capability``. The shared platform validates
    connector, role, bounded-replay, and parallel-topology constraints against
    the resolved capability and delegates model/cache-layout checks to
    ``validate_config``.
    """

    supported_connectors: tuple[str, ...] = ("MooncakeConnectorV2",)
    disallowed_transfer_backends: tuple[str, ...] = ("memfabric",)
    allowed_roles: tuple[str, ...] = ("kv_producer", "kv_consumer")
    require_swa_bounded_replay: bool = True
    supports_pipeline_parallel: bool = False
    supports_producer_pcp: bool = True
    supports_consumer_pcp: bool = False
    supports_producer_dcp: bool = False
    producer_scheduler_cls: str = "vllm_ascend.core.global_kv_prefill_scheduler.GlobalKVPrefillScheduler"
    validate_config: Callable[[VllmConfig], None] | None = None


def get_group_prefix_replay_tokens(group: Any) -> int:
    """Return a KV cache group's bounded prefix replay window."""
    return int(getattr(group, "prefix_replay_tokens", 0) or 0)


def _group_specs(group: Any) -> tuple[Any, ...]:
    try:
        layout = get_group_layout(group)
    except AttributeError:
        return ()
    if layout is None:
        return ()
    return tuple(layout.kv_cache_specs.values()) if isinstance(layout, UniformTypeKVCacheSpecs) else (layout,)


def _group_is_prefix_cacheable(group: Any) -> bool:
    return bool(group.prefix_cacheable)


def _group_block_size(group: Any) -> int:
    return int(group.block_size)


def is_mamba_kv_group(group: Any) -> bool:
    """Return whether a KV cache group contains recurrent Mamba state."""
    return any(isinstance(spec, MambaSpec) for spec in _group_specs(group))


def is_bounded_replay_rebuild_group(group: Any) -> bool:
    """Return whether a KV cache group can be safely rebuilt by bounded SWA replay.

    Recurrent Mamba groups depend on the full prefix from token 0 and can never
    be omitted from partial-KV transfer, even when ``swa_bounded_replay=True``.
    """
    if is_mamba_kv_group(group):
        return False
    if get_group_prefix_replay_tokens(group) > 0:
        return True
    manager_config = getattr(group, "manager_config", None)
    params = getattr(manager_config, "params", None)
    if getattr(params, "rebuilt_by_replay", False):
        return True
    specs = _group_specs(group)
    return bool(specs) and all(is_circular_kv_cache_spec(spec) for spec in specs)


def is_non_global_kv_group(group: Any) -> bool:
    """Return whether a KV cache group holds SWA or recurrent state omitted from partial-KV handoffs."""
    if getattr(group, "sliding_window_reach", 0) > 0 or getattr(group, "prefix_replay_tokens", 0) > 0:
        return True
    return any(
        isinstance(spec, (SlidingWindowSpec, MambaSpec)) or is_circular_kv_cache_spec(spec)
        for spec in _group_specs(group)
    )


def _classify_partial_kv_groups(
    groups: Sequence[Any],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[str, ...]]:
    """Partition KV cache groups into transferable global vs bounded-replay rebuild groups."""
    if not groups:
        raise ValueError("Layer-pruned partial-KV handoff requires non-empty KV cache groups.")
    if any(is_mamba_kv_group(group) for group in groups):
        raise ValueError("Layer-pruned partial-KV handoff does not support recurrent Mamba KV groups.")

    transferable_ids: list[int] = []
    rebuild_ids: list[int] = []
    transferable_layers: list[str] = []
    for gid, group in enumerate(groups):
        if is_bounded_replay_rebuild_group(group):
            rebuild_ids.append(gid)
        elif (
            getattr(group, "layer_names", ())
            and _group_is_prefix_cacheable(group)
            and not is_non_global_kv_group(group)
        ):
            transferable_ids.append(gid)
            transferable_layers.extend(group.layer_names)
        else:
            raise ValueError(
                f"KV cache group {gid} ({getattr(group, 'layer_names', ())!r}) is neither a "
                "prefix-cacheable global group nor a bounded-replay rebuild group."
            )

    if not transferable_ids or not rebuild_ids:
        raise ValueError(
            "Layer-pruned partial-KV handoff requires both transferable global groups and bounded-replay rebuild "
            f"groups: transferable={transferable_ids}, rebuild={rebuild_ids}."
        )
    if not any(get_group_prefix_replay_tokens(groups[gid]) > 0 for gid in rebuild_ids):
        raise ValueError(
            "Layer-pruned partial-KV handoff requires at least one rebuild group with prefix_replay_tokens > 0."
        )
    return tuple(transferable_ids), tuple(rebuild_ids), tuple(transferable_layers)


def select_partial_kv_transfer_groups(groups: Sequence[Any]) -> list[Any]:
    """Model-agnostically narrow KV-transfer participation to prefix-cacheable global groups."""
    transferable_ids, _, _ = _classify_partial_kv_groups(groups)
    transferable_set = frozenset(transferable_ids)
    return [replace(group, enable_kv_transfer=(gid in transferable_set)) for gid, group in enumerate(groups)]


def build_strict_partial_kv_handoff_descriptor(groups: Sequence[Any]) -> PartialKVHandoffDescriptor:
    """Model-agnostically build a strict PartialKVHandoffDescriptor from KV cache groups."""
    transferable_ids, rebuild_ids, transferable_layers = _classify_partial_kv_groups(groups)
    block_size = math.lcm(*(_group_block_size(groups[gid]) for gid in transferable_ids))
    return PartialKVHandoffDescriptor(
        transferable_group_ids=transferable_ids,
        rebuild_group_ids=rebuild_ids,
        transferable_layer_names=transferable_layers,
        block_size=block_size,
        strict_outbound=True,
    )


def _resolve_handoff_block_size(
    kv_cache_config: Any,
    vllm_config: VllmConfig | None,
    transferable_group_ids: Sequence[int],
) -> int:
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or ()
    if vllm_config is not None and getattr(vllm_config, "cache_config", None) is not None and groups:
        try:
            from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

            block_size, _ = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
            if isinstance(block_size, int) and not isinstance(block_size, bool) and block_size > 0:
                return block_size
        except (AttributeError, TypeError, ValueError):
            pass
    return math.lcm(*(_group_block_size(groups[gid]) for gid in transferable_group_ids))


def resolve_partial_kv_handoff_descriptor(
    kv_cache_config: "KVCacheConfig | Any",
    vllm_config: VllmConfig | None = None,
) -> PartialKVHandoffDescriptor | None:
    """Resolve the model-agnostic PartialKVHandoffDescriptor from a KVCacheConfig.

    Prefers an explicit ``partial_kv_handoff`` descriptor attached by the KV
    cache builder. When absent (for example, on workers after IPC serialization
    or on full-layer ``kv_both`` refiner nodes), deterministically derives the
    descriptor from the groups' transferability and replay/SWA metadata.
    """
    explicit = getattr(kv_cache_config, "partial_kv_handoff", None)
    if isinstance(explicit, PartialKVHandoffDescriptor):
        return explicit

    groups = getattr(kv_cache_config, "kv_cache_groups", None) or ()
    if not groups:
        return None

    raw_transfer_ids = getattr(kv_cache_config, "transfer_group_ids", None)
    if raw_transfer_ids is None:
        transfer_ids = tuple(gid for gid, group in enumerate(groups) if getattr(group, "enable_kv_transfer", True))
    else:
        transfer_ids = tuple(gid for gid in raw_transfer_ids if 0 <= gid < len(groups))
    transfer_id_set = set(transfer_ids)

    # Strict partial-KV mode: KV transfer was intentionally narrowed to exclude
    # at least one group that declares a bounded replay window.
    excluded_replay_ids = tuple(
        gid
        for gid, group in enumerate(groups)
        if gid not in transfer_id_set and get_group_prefix_replay_tokens(group) > 0
    )
    if excluded_replay_ids:
        rebuild_ids = tuple(gid for gid in range(len(groups)) if gid not in transfer_id_set)
        if (
            not transfer_ids
            or any(get_group_prefix_replay_tokens(groups[gid]) > 0 for gid in transfer_ids)
            or any(not is_bounded_replay_rebuild_group(groups[gid]) for gid in rebuild_ids)
        ):
            raise ValueError(
                "Partial KV handoff requires separate transferable global and bounded-replay rebuild KV groups."
            )
        layer_names = tuple(name for gid in transfer_ids for name in getattr(groups[gid], "layer_names", ()))
        return PartialKVHandoffDescriptor(
            transferable_group_ids=transfer_ids,
            rebuild_group_ids=rebuild_ids,
            transferable_layer_names=layer_names,
            block_size=_resolve_handoff_block_size(kv_cache_config, vllm_config, transfer_ids),
            strict_outbound=True,
        )

    # Full-layer hybrid model (e.g., kv_both refiner): derive which groups are
    # global (transferable) vs bounded-replay rebuild groups. Recurrent Mamba
    # hybrids and 0-replay layouts cannot safely omit local groups, even when
    # ``swa_bounded_replay=True``.
    if any(is_mamba_kv_group(group) for group in groups):
        return None
    rebuild_ids = tuple(gid for gid, group in enumerate(groups) if is_bounded_replay_rebuild_group(group))
    if not rebuild_ids or not any(get_group_prefix_replay_tokens(groups[gid]) > 0 for gid in rebuild_ids):
        return None
    rebuild_id_set = set(rebuild_ids)
    global_ids = tuple(
        gid for gid in transfer_ids if gid not in rebuild_id_set and not is_non_global_kv_group(groups[gid])
    )
    if not global_ids or len(global_ids) + len(rebuild_ids) != len(groups):
        return None
    layer_names = tuple(name for gid in global_ids for name in getattr(groups[gid], "layer_names", ()))
    if not layer_names:
        return None
    return PartialKVHandoffDescriptor(
        transferable_group_ids=global_ids,
        rebuild_group_ids=rebuild_ids,
        transferable_layer_names=layer_names,
        block_size=_resolve_handoff_block_size(kv_cache_config, vllm_config, global_ids),
        strict_outbound=False,
    )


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
