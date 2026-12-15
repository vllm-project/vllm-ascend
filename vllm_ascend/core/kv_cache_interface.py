# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

import torch
from typing_extensions import Self
from vllm.config import CacheConfig, VllmConfig
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)


@dataclass(kw_only=True)
class AlignedKVCacheTensor(KVCacheTensor):
    """Allocator padding carried explicitly through copies of the base descriptor."""

    logical_size: int
    alignment: int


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
    if not supports_bounded_replay(vllm_config.model_config):
        # Upstream wires the feature into the DeepSeek-V4.1 tree only -- the V4
        # tree's attention layer never reads the switch -- so a V4 model is
        # silent here too: the feature is not part of this model, and no user
        # can have turned it on for it.
        return False
    # PCP and DP share the same cache contract; decoder batch coordination is
    # handled by DecoderReplayState rather than disabling the cache feature here.
    return bool(cache_config.swa_bounded_replay) if cache_config is not None else False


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
    if not any(spec.page_size_padded is not None for spec in state_specs):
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
            self.tokens_per_state == 1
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


@dataclass(frozen=True, kw_only=True)
class AscendPackedAttentionSpec(AttentionSpec, ABC):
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

    Shares block IDs with the MLA cache when paired under the same manager
    policy while keeping its own physical cache region.
    """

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


@dataclass(frozen=True, kw_only=True)
class AscendIndexerKPoolTailSpec(AttentionSpec):
    """One fixed FP32 ``[ring_capacity, 2 * head_size]`` page per request.

    ``block_size`` is the logical pool size (``compress_ratio``), while
    ``ring_capacity`` also retains speculative rows. The dedicated manager
    owns one complete ring per request and never slides or grows it.
    """

    compress_ratio: int
    ring_capacity: int
    dcp_sharded: bool = False
    model_version: str = "glm5_next"
    cache_role: str = "indexer_tail"  # type: ignore[assignment]
    indexes_kv_by_block_stride: bool = True

    @property
    def uses_slot_mapping(self) -> bool:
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
