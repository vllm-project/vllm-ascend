from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import compress
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata, KVConnectorWorkerMetadata
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashList
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.core.kv_cache_interface import is_prefix_cacheable
from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import KVCacheGroup

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LayerPoolKey


class KVCacheByteRange(NamedTuple):
    """A cache storage span that can be merged before creating a Tensor."""

    storage: Any
    offset: int
    size: int
    device: torch.device

    def as_tensor(self) -> torch.Tensor:
        return torch.empty(0, dtype=torch.int8, device=self.device).set_(self.storage, self.offset, (self.size,), (1,))


@dataclass(slots=True)
class _KVCacheByteRanges:
    storages: list[tuple[Any, int, torch.device]]
    base_addrs: list[int]
    descriptor_indices: Sequence[int]
    addrs: list[int]
    sizes: list[int]


class KVCacheByteRangeMatrix:
    """Columnar spans: retain backend address/size lists, not per-block proxies."""

    def __init__(self):
        self._storages: list[list[tuple[Any, int, torch.device]]] = []
        self._base_addrs: list[list[int]] = []
        self._descriptor_indices: list[Sequence[int]] = []
        self._addrs: list[list[int]] = []
        self._sizes: list[list[int]] = []

    def append(self, spans: _KVCacheByteRanges) -> None:
        self._storages.append(spans.storages)
        self._base_addrs.append(spans.base_addrs)
        self._descriptor_indices.append(spans.descriptor_indices)
        self._addrs.append(spans.addrs)
        self._sizes.append(spans.sizes)

    def get_span(self, row: int, column: int) -> KVCacheByteRange:
        descriptor = self._descriptor_indices[row][column]
        storage, storage_offset, device = self._storages[row][descriptor]
        offset = storage_offset + self._addrs[row][column] - self._base_addrs[row][descriptor]
        return KVCacheByteRange(storage, offset, self._sizes[row][column], device)

    def row_len(self, row: int) -> int:
        return len(self._sizes[row])

    def __len__(self) -> int:
        return len(self._sizes)

    @property
    def device(self) -> torch.device | None:
        return next((device for row in self._storages for _, _, device in row), None)


def is_kv_save_role(kv_role: str, save_decode_cache: bool) -> bool:
    return kv_role in ("kv_producer", "kv_both") or save_decode_cache


@dataclass(frozen=True)
class TPMismatchInfo:
    enabled: bool
    peer_tp_size: int
    effective_tp_size: int
    local_heads_per_rank: int
    effective_heads_per_rank: int
    num_sub_keys: int


def _as_positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def infer_dcp_mismatch_info(
    kv_role: str,
    extra_config: Mapping[str, Any] | object,
    local_dcp_size: int | object,
    local_pcp_size: int | object = 1,
) -> bool:
    """Whether the peer P/D stage disagrees with this stage on CP layout.

    Both the layerwise GVA shard stride and the per-shard save-leader rule
    derive from the local dcp size/rank. In PD-disaggregation the producer
    and consumer are separate worker groups, so when they are started with
    unequal decode-context-parallel sizes they compute different shard
    layouts for the SAME pool region and silently corrupt the KV pool.

    The peer topology is carried through the flat peer keys used by the
    store connector path (``prefill_dcp_size`` / ``decode_dcp_size``),
    mirroring the existing ``prefill_tp_size`` / ``decode_tp_size``
    convention. When the key is absent the single-group path is assumed and
    the local layout is authoritative.
    """
    local_dcp_size = _as_positive_int(local_dcp_size, 1)
    local_pcp_size = _as_positive_int(local_pcp_size, 1)
    if not isinstance(extra_config, Mapping):
        return False
    if kv_role == "kv_consumer":
        peer_dcp_key = "prefill_dcp_size"
        peer_pcp_key = "prefill_pcp_size"
    elif kv_role == "kv_producer":
        peer_dcp_key = "decode_dcp_size"
        peer_pcp_key = "decode_pcp_size"
    else:
        return False
    peer_dcp_size = _as_positive_int(extra_config.get(peer_dcp_key, local_dcp_size), local_dcp_size)
    peer_pcp_size = _as_positive_int(extra_config.get(peer_pcp_key, local_pcp_size), local_pcp_size)
    return peer_dcp_size != local_dcp_size or peer_pcp_size != local_pcp_size


def infer_tp_mismatch_info(
    kv_role: str,
    extra_config: Mapping[str, Any] | object,
    local_tp_size: int | object,
    num_kv_heads: int | object,
    use_mla: bool,
    use_hybrid: bool = False,
) -> TPMismatchInfo:
    local_tp_size = _as_positive_int(local_tp_size, 1)
    num_kv_heads = _as_positive_int(num_kv_heads, 1)
    peer_tp_size = local_tp_size
    if isinstance(extra_config, Mapping):
        peer_key = "prefill_tp_size" if kv_role == "kv_consumer" else "decode_tp_size"
        peer_tp_size = _as_positive_int(extra_config.get(peer_key, local_tp_size), local_tp_size)

    effective_tp_size = max(local_tp_size, peer_tp_size)
    enabled = (
        peer_tp_size != local_tp_size
        and not use_mla
        and not use_hybrid
        and num_kv_heads >= effective_tp_size
        and num_kv_heads % effective_tp_size == 0
    )
    local_heads_per_rank = num_kv_heads // local_tp_size if local_tp_size <= num_kv_heads else 1
    effective_heads_per_rank = num_kv_heads // effective_tp_size if enabled else local_heads_per_rank
    num_sub_keys = local_heads_per_rank // effective_heads_per_rank if enabled else 1
    return TPMismatchInfo(
        enabled=enabled,
        peer_tp_size=peer_tp_size,
        effective_tp_size=effective_tp_size,
        local_heads_per_rank=local_heads_per_rank,
        effective_heads_per_rank=effective_heads_per_rank,
        num_sub_keys=num_sub_keys,
    )


# Parameters related to the key
@dataclass
class KeyMetadata:
    """name of the LLM model"""

    model_name: str
    """ worker id when running under a distributed setting """
    head_or_tp_rank: int
    """ Initialize the current decode context model parallel rank """
    dcp_rank: int
    """ Initialize the current pipeline parallel rank """
    pp_rank: int
    """ Initialize the current kv cache group id """
    kv_cache_group_id: int = 0
    """ Differentiate kv/state keys that share the same chunk hash """
    cache_role: str = "kv"
    """ Family name for compress-aware hybrid cache layouts """
    cache_family: str = "default"


@dataclass(order=True)
class PoolKey:
    key_metadata: KeyMetadata
    chunk_hash: str

    def __hash__(self):
        return hash(
            (
                self.key_metadata.model_name,
                self.key_metadata.head_or_tp_rank,
                self.key_metadata.dcp_rank,
                self.key_metadata.pp_rank,
                self.key_metadata.kv_cache_group_id,
                self.key_metadata.cache_role,
                self.key_metadata.cache_family,
                self.chunk_hash,
            )
        )

    def to_string(self):
        return (
            f"{self.key_metadata.model_name}"
            f"@dcp:{self.key_metadata.dcp_rank}"
            f"@head_or_tp_rank:{self.key_metadata.head_or_tp_rank}"
            f"@pp_rank:{self.key_metadata.pp_rank}"
            f"@group:{self.key_metadata.kv_cache_group_id}"
            f"@cache_role:{self.key_metadata.cache_role}"
            f"@cache_family:{self.key_metadata.cache_family}"
            f"@{self.chunk_hash}"
        )

    def split_layers(self, num_layers: int, layer_offset: int = 0) -> list[LayerPoolKey]:
        """Split the key into multiple keys for each layer"""
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LayerPoolKey

        keys = []
        for layer_id in range(layer_offset, layer_offset + num_layers):
            keys.append(
                LayerPoolKey(
                    self.key_metadata,
                    self.chunk_hash,
                    layer_id,
                )
            )
        return keys


def infer_cache_family_from_ratio(compress_ratio: int | None) -> str:
    if compress_ratio is None:
        return "default"
    if compress_ratio <= 1:
        return "c1"
    return f"c{compress_ratio}"


def _get_layer_compress_ratio(
    layer_name: str,
    compress_ratios: Sequence[int] | None,
    hf_config: Any | None = None,
) -> int | None:
    if compress_ratios is None:
        return None
    if getattr(hf_config, "model_type", None) == "deepseek_v4":
        from vllm_ascend.utils import extract_dsv4_layer_index, get_dsv4_compress_ratio

        return get_dsv4_compress_ratio(hf_config, extract_dsv4_layer_index(hf_config, layer_name))
    from vllm.model_executor.models.utils import extract_layer_index

    return compress_ratios[extract_layer_index(layer_name)]


def _get_group_spec_ratios(group: object) -> set[int | None]:
    if not vllm_version_is("0.34.0") and isinstance(group, KVCacheGroup):
        # Projected PP groups still need the whole group's physical layouts.
        return {getattr(spec, "compress_ratio", None) for spec in group.distinct_specs}
    kv_cache_spec = getattr(group, "kv_cache_spec", None)
    if kv_cache_spec is None:
        return set()
    kv_cache_specs = getattr(kv_cache_spec, "kv_cache_specs", None)
    if kv_cache_specs is not None:
        return {getattr(spec, "compress_ratio", None) for spec in kv_cache_specs.values()}
    return {getattr(kv_cache_spec, "compress_ratio", None)}


def infer_group_cache_families(
    kv_cache_groups: Sequence[object] | None,
    compress_ratios: Sequence[int] | None,
    hf_config: Any | None = None,
) -> list[str]:
    if kv_cache_groups is None:
        return ["default"]

    families: list[str] = []
    for group in kv_cache_groups:
        spec_ratios = _get_group_spec_ratios(group)
        if len(spec_ratios) == 1:
            families.append(infer_cache_family_from_ratio(next(iter(spec_ratios))))
            continue
        if len(spec_ratios) > 1:
            families.append("mixed")
            continue

        layer_names = list(getattr(group, "layer_names", []))
        if compress_ratios is None or not layer_names:
            families.append("default")
            continue

        group_ratios = {_get_layer_compress_ratio(layer_name, compress_ratios, hf_config) for layer_name in layer_names}
        if len(group_ratios) == 1:
            families.append(infer_cache_family_from_ratio(next(iter(group_ratios))))
        else:
            logger.debug(
                "KV cache group has mixed layer compress ratios %s for layers %s; using mixed cache family.",
                sorted(group_ratios, key=lambda ratio: -1 if ratio is None else ratio),
                layer_names,
            )
            families.append("mixed")
    return families


def uses_hybrid_kv_cache(scheduler_config: Any, kv_cache_groups: Sequence[Any] | None) -> bool:
    return bool(
        kv_cache_groups
        and not getattr(scheduler_config, "disable_hybrid_kv_cache_manager", False)
        and len(kv_cache_groups) > 1
        and any(not isinstance(get_group_layout(group), FullAttentionSpec) for group in kv_cache_groups)
    )


def infer_group_block_sizes(
    cache_block_size: int,
    kv_cache_groups: Sequence[Any] | None,
    *,
    dcp_size: int = 1,
) -> list[int]:
    """Resolve token spans using the same sharding rule as Core's managers."""
    if not kv_cache_groups:
        return [cache_block_size * dcp_size]

    block_sizes: list[int] = []
    for group in kv_cache_groups:
        spec = get_group_layout(group)
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = next(iter(spec.kv_cache_specs.values()))
        # Mamba is head-sharded, not token-sharded. Older vLLM specs do not
        # declare dcp_sharded; preserve their attention behavior explicitly.
        token_sharded = not isinstance(spec, MambaSpec) and getattr(spec, "dcp_sharded", True)
        block_sizes.append(spec.block_size * (dcp_size if token_sharded else 1))
    return block_sizes


def get_sharded_mamba_group_ids(kv_cache_config: KVCacheConfig | None) -> set[int]:
    """Return IDs of Mamba cache groups whose states are not TP-replicated."""
    if kv_cache_config is None:
        return set()
    group_ids: set[int] = set()
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        for name in group.layer_names:
            spec = get_group_layout(group)
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            if not isinstance(spec, MambaSpec):
                continue
            tp_replicated = getattr(spec, "tp_replicated", False)
            if not tp_replicated:
                group_ids.add(group_id)
    return group_ids


def infer_cacheable_group_ids(kv_cache_groups: Sequence[Any] | None) -> list[int]:
    if not kv_cache_groups:
        return [0]
    group_ids = [
        i
        for i, group in enumerate(kv_cache_groups)
        if (
            group.prefix_cacheable
            if not vllm_version_is("0.34.0") and isinstance(group, KVCacheGroup)
            else is_prefix_cacheable(get_group_layout(group))
        )
    ]
    assert group_ids, "AscendStore requires at least one prefix-cacheable KV cache group"
    return group_ids


def get_group_block_size(group_block_sizes: Sequence[int], group_id: int) -> int:
    return group_block_sizes[group_id] if group_id < len(group_block_sizes) else group_block_sizes[0]


def get_group_cache_family(group_cache_families: Sequence[str], group_id: int) -> str:
    return group_cache_families[group_id] if group_id < len(group_cache_families) else "default"


def infer_cache_transfer_granularity(
    group_block_sizes: Sequence[int],
    lcm_block_size: int,
    kv_cache_group_ids: Sequence[int],
) -> int:
    granularities = [lcm_block_size]
    for group_id in kv_cache_group_ids:
        granularities.append(get_group_block_size(group_block_sizes, group_id))
    return math.lcm(*granularities)


def get_engine_transfer_config(vllm_config, kv_cache_config):
    # MultiConnector replaces the child's transfer config, not the engine's.
    # The planner retains it; worker RPCs use Core's current-config context.
    resolved = getattr(kv_cache_config, "kv_transfer_config", None)
    if resolved is not None:
        return resolved
    current = get_current_vllm_config_or_none()
    return (current if current is not None else vllm_config).kv_transfer_config


class ChunkedTokenDatabase:
    def __init__(
        self,
        metadata: list[KeyMetadata],
        block_size: list[int],
        partitions: list[int] | None,
        hash_block_size: int | None = None,
    ):
        self.metadata = metadata
        self.block_size = block_size
        self.group_kv_caches_base_addr: dict[int, list[int]] = {}
        # Parallel to group_kv_caches_base_addr. Each entry identifies the
        # backing storage and byte offset so selected pool ranges can also be
        # exposed as int8 tensor views for TP collectives.
        self.group_cache_storages: dict[int, list[tuple[Any, int, torch.device]]] = {}
        self.group_block_len: dict[int, list[int]] = {}
        self.group_block_stride: dict[int, list[int]] = {}
        self.group_layer_cache_entry_offsets: dict[int, list[int]] = {}
        # Per descriptor: physical-block index and count within a logical block.
        # Compact contiguous descriptors cover the whole block as (0, 1).
        self.group_cache_entry_segments: dict[int, list[tuple[int, int]]] = {}
        self.group_cache_families: dict[str, dict[int, str]] = {
            "kv": {},
            "state": {},
        }
        self.group_num_layers: dict[str, dict[int, int]] = {
            "kv": {},
            "state": {},
        }
        self.partitions = partitions
        self.hash_block_size = self.block_size[0] if hash_block_size is None else hash_block_size
        self._key_prefix_cache: dict[tuple[int, str, str], str] = {}
        # Immutable descriptors for a whole logical block, independent of its
        # physical block ID. Shared by the send and receive threads.
        self._full_block_layouts: dict[int, tuple[tuple[tuple[int, int], ...], tuple[int, ...], tuple[int, ...]]] = {}
        self.cache_coordinator: Any | None = None

    def _get_key_prefix(
        self,
        kv_cache_group_id: int,
        cache_role: str = "kv",
        cache_family: str | None = None,
    ) -> str:
        if cache_family is None:
            cache_family = self.group_cache_families.get(cache_role, {}).get(kv_cache_group_id, "default")
        cache_key = (kv_cache_group_id, cache_role, cache_family)
        prefix = self._key_prefix_cache.get(cache_key)
        if prefix is None:
            group_metadata = self.metadata[kv_cache_group_id]
            prefix = (
                f"{group_metadata.model_name}"
                f"@dcp:{group_metadata.dcp_rank}"
                f"@head_or_tp_rank:{group_metadata.head_or_tp_rank}"
                f"@pp_rank:{group_metadata.pp_rank}"
                f"@group:{kv_cache_group_id}"
                f"@cache_role:{cache_role}"
                f"@cache_family:{cache_family}@"
            )
            self._key_prefix_cache[cache_key] = prefix
        return prefix

    def store_mask(
        self,
        aligned_token_len: int,
        num_prompt_tokens: int | None = None,
    ) -> tuple[list[bool], ...] | None:
        if self.cache_coordinator is None:
            return None
        return self.cache_coordinator.store_mask(aligned_token_len, num_prompt_tokens)

    def load_mask(
        self,
        block_hashes: list[BlockHash],
        token_len: int,
    ) -> tuple[list[bool], ...] | None:
        if self.cache_coordinator is None:
            return None
        return self.cache_coordinator.load_mask(block_hashes, token_len)

    def mask_allows_chunk(
        self,
        masks: tuple[list[bool], ...] | None,
        kv_cache_group_id: int,
        start: int,
    ) -> bool:
        if masks is None or kv_cache_group_id >= len(masks):
            return True
        group_mask = masks[kv_cache_group_id]
        block_idx = start // self.get_block_size(kv_cache_group_id)
        return block_idx < len(group_mask) and group_mask[block_idx]

    def _make_key_by_hash(
        self,
        chunk_hash: str,
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        cache_family: str | None = None,
        layer_id: int | None = None,
    ):
        assert self.metadata is not None
        if cache_family is None:
            cache_family = self.group_cache_families.get(cache_role, {}).get(kv_cache_group_id, "default")
        group_metadata = self.metadata[kv_cache_group_id]
        return PoolKey(
            KeyMetadata(
                model_name=group_metadata.model_name,
                head_or_tp_rank=group_metadata.head_or_tp_rank,
                dcp_rank=group_metadata.dcp_rank,
                pp_rank=group_metadata.pp_rank,
                kv_cache_group_id=kv_cache_group_id,
                cache_role=cache_role,
                cache_family=cache_family,
            ),
            chunk_hash,
        )

    def get_block_size(self, kv_cache_group_id: int) -> int:
        if kv_cache_group_id >= len(self.block_size):
            return self.block_size[0]
        return self.block_size[kv_cache_group_id]

    def set_group_buffers(
        self,
        group_kv_caches_base_addr: dict[int, list[int]],
        group_block_len: dict[int, list[int]],
        group_block_stride: dict[int, list[int]] | None = None,
        cache_role: str = "kv",
        group_cache_families: dict[int, str] | None = None,
        group_num_layers: dict[int, int] | None = None,
        group_layer_cache_entry_offsets: dict[int, list[int]] | None = None,
        group_cache_entry_segments: dict[int, list[tuple[int, int]]] | None = None,
        group_cache_storages: dict[int, list[tuple[Any, int, torch.device]]] | None = None,
    ) -> None:
        if cache_role == "state":
            # Keep the interface for future explicit state groups, but this
            # DSV4 branch stores compressor/indexer states in kv_caches.
            pass
        else:
            strides_by_group = group_block_stride or {}
            segments_by_group = group_cache_entry_segments or {}
            layouts: dict[int, tuple[tuple[tuple[int, int], ...], tuple[int, ...], tuple[int, ...]]] = {}
            for group_id, addresses in group_kv_caches_base_addr.items():
                if group_id not in group_block_len:
                    continue
                lengths = group_block_len[group_id]
                strides = strides_by_group.get(group_id) or lengths
                segments = segments_by_group.get(group_id)
                group_block_size = self.get_block_size(group_id)
                descriptors: list[tuple[int, int]] = []
                sizes: list[int] = []
                descriptor_indices: list[int] = []
                if lengths:
                    for index, base_addr in enumerate(addresses):
                        segment_index, segment_count = segments[index] if segments else (0, 1)
                        segment_tokens = group_block_size // segment_count
                        segment_start = segment_index * segment_tokens
                        if segment_tokens <= 0 or not 0 <= segment_start < group_block_size:
                            continue
                        entry = index % len(lengths)
                        overlap = min(segment_tokens, group_block_size - segment_start)
                        descriptors.append((base_addr, strides[entry]))
                        sizes.append(lengths[entry] * overlap // segment_tokens)
                        descriptor_indices.append(index)
                layouts[group_id] = (tuple(descriptors), tuple(sizes), tuple(descriptor_indices))

            self.group_kv_caches_base_addr = group_kv_caches_base_addr
            self.group_block_len = group_block_len
            self.group_block_stride = strides_by_group
            self.group_layer_cache_entry_offsets = group_layer_cache_entry_offsets or {}
            self.group_cache_entry_segments = segments_by_group
            self.group_cache_storages = group_cache_storages or {}
            # Publish the completed snapshot once. Transfer threads only read it.
            self._full_block_layouts = layouts
        if group_cache_families is not None:
            self.group_cache_families[cache_role] = group_cache_families.copy()
            self._key_prefix_cache.clear()
        if group_num_layers is not None:
            self.group_num_layers[cache_role] = group_num_layers.copy()

    def project_group_ids(self, group_ids: list[int]) -> list[int]:
        """Project global cache-group IDs onto locally registered regions."""
        return [group_id for group_id in group_ids if self.group_block_len.get(group_id)]

    def _get_group_buffers(
        self, kv_cache_group_id: int, cache_role: str = "kv"
    ) -> tuple[list[int], list[int], list[int] | None]:
        if cache_role == "state":
            return [], [], []
        return (
            self.group_kv_caches_base_addr[kv_cache_group_id],
            self.group_block_len[kv_cache_group_id],
            self.group_block_stride.get(kv_cache_group_id),
        )

    def load_bytes_upper_bound(self, token_len: int, cached_tokens: int, group_ids: Sequence[int]) -> int:
        """Bound a load before creating per-block ranges; masks can only reduce it."""
        total = 0
        for group_id in group_ids:
            block_size = self.get_block_size(group_id)
            num_blocks = max(0, cdiv(token_len, block_size) - cached_tokens // block_size)
            addrs, lengths, _ = self._get_group_buffers(group_id, "kv")
            if lengths:
                block_bytes = sum(lengths[index % len(lengths)] for index in range(len(addrs)))
                total += num_blocks * block_bytes
        return total

    def _prepare_value_layout(
        self,
        start: int,
        end: int,
        block_ids: list[int],
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        block_id: int | None = None,
        *,
        include_descriptors: bool = False,
    ):
        addr_list: list[int] = []
        size_list: list[int] = []
        descriptor_indices: list[int] | None = [] if include_descriptors else None
        group_block_size = self.get_block_size(kv_cache_group_id)
        if block_id is None:
            block_idx = start // group_block_size
            if block_idx >= len(block_ids):
                return addr_list, size_list, descriptor_indices, 0
            block_id = block_ids[block_idx]
        if cache_role == "state":
            return addr_list, size_list, descriptor_indices, block_id
        block_start = start // group_block_size * group_block_size
        start_in_block = start - block_start
        end_in_block = end - block_start
        if start_in_block == 0 and end_in_block == group_block_size:
            descriptors, sizes, cached_indices = self._full_block_layouts[kv_cache_group_id]
            return (
                [base + block_id * stride for base, stride in descriptors],
                list(sizes),
                cached_indices if include_descriptors else None,
                block_id,
            )

        group_addrs, group_block_len, group_block_stride = self._get_group_buffers(kv_cache_group_id, cache_role)
        length = len(group_block_len)
        if length == 0:
            return addr_list, size_list, descriptor_indices, block_id
        segments = self.group_cache_entry_segments.get(kv_cache_group_id)
        for index, base_addr in enumerate(group_addrs):
            segment_index, segment_count = segments[index] if segments else (0, 1)
            segment_tokens = group_block_size // segment_count
            segment_start = segment_index * segment_tokens
            copy_start = max(start_in_block, segment_start)
            copy_end = min(end_in_block, segment_start + segment_tokens)
            if copy_start >= copy_end:
                continue
            block_len = group_block_len[index % length]
            block_stride = group_block_stride[index % length] if group_block_stride else block_len
            byte_start = block_len * (copy_start - segment_start) // segment_tokens
            byte_end = block_len * (copy_end - segment_start) // segment_tokens
            byte_offset = block_id * block_stride + byte_start
            addr = base_addr + byte_offset
            addr_list.append(addr)
            size_list.append(byte_end - byte_start)
            if descriptor_indices is not None:
                descriptor_indices.append(index)
        return addr_list, size_list, descriptor_indices, block_id

    def prepare_value(
        self,
        start: int,
        end: int,
        block_ids: list[int],
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        block_id: int | None = None,
    ):
        addrs, sizes, _, resolved_block_id = self._prepare_value_layout(
            start,
            end,
            block_ids,
            kv_cache_group_id=kv_cache_group_id,
            cache_role=cache_role,
            block_id=block_id,
        )
        return addrs, sizes, resolved_block_id

    def prepare_value_with_ranges(
        self,
        start: int,
        end: int,
        block_ids: list[int],
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        block_id: int | None = None,
    ) -> tuple[list[int], list[int], _KVCacheByteRanges, int]:
        """Return storage spans without allocating a Tensor for each block."""
        addrs, sizes, descriptor_indices, resolved_block_id = self._prepare_value_layout(
            start,
            end,
            block_ids,
            kv_cache_group_id=kv_cache_group_id,
            cache_role=cache_role,
            block_id=block_id,
            include_descriptors=True,
        )
        assert descriptor_indices is not None
        storages = self.group_cache_storages.get(kv_cache_group_id)
        if addrs and storages is None:
            raise RuntimeError("KV cache storage metadata is unavailable for read deduplication")

        # Keeping thousands of storage-bearing tuples alive per request can
        # trigger full GC pauses and stall every TP peer at the collective.
        indices: Sequence[int] = range(len(storages or []))
        if len(descriptor_indices) != len(storages or []):
            indices = tuple(descriptor_indices)
        base_addrs, _, _ = self._get_group_buffers(kv_cache_group_id, cache_role)
        ranges = _KVCacheByteRanges(storages or [], base_addrs, indices, addrs, sizes)
        return addrs, sizes, ranges, resolved_block_id

    def prepare_value_layer(self, start: int, end: int, block_ids: list[int], layer_id: int):
        group_block_size = self.get_block_size(0)
        block_idx = start // group_block_size
        if block_idx >= len(block_ids):
            return [], [], 0
        block_id = block_ids[block_idx]
        addr_list: list[int] = []
        size_list: list[int] = []
        group_addrs, group_block_len, group_block_stride = self._get_group_buffers(0)
        num_layers = self.group_num_layers.get("kv", {}).get(0, 1)
        if layer_id < 0 or layer_id >= num_layers:
            return [], [], 0
        layer_offsets = self.group_layer_cache_entry_offsets.get(0)
        if layer_offsets is None:
            entries_per_layer = len(group_addrs) // num_layers if num_layers else 0
            start_idx = layer_id * entries_per_layer
            end_idx = start_idx + entries_per_layer
        else:
            start_idx, end_idx = layer_offsets[layer_id : layer_id + 2]
        segments = self.group_cache_entry_segments.get(0)
        start_in_block = start - block_idx * group_block_size
        end_in_block = end - block_idx * group_block_size
        for idx in range(start_idx, end_idx):
            segment_index, segment_count = segments[idx] if segments else (0, 1)
            segment_tokens = group_block_size // segment_count
            segment_start = segment_index * segment_tokens
            copy_start = max(start_in_block, segment_start)
            copy_end = min(end_in_block, segment_start + segment_tokens)
            if copy_start >= copy_end:
                continue
            block_stride = group_block_stride[idx] if group_block_stride else group_block_len[idx]
            byte_start = group_block_len[idx] * (copy_start - segment_start) // segment_tokens
            byte_end = group_block_len[idx] * (copy_end - segment_start) // segment_tokens
            addr = group_addrs[idx] + block_id * block_stride + byte_start
            addr_list.append(addr)
            size_list.append(byte_end - byte_start)
        return addr_list, size_list, block_id

    def _iter_token_chunks(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        cache_family: str | None = None,
        block_ids: list[int] | None = None,
        skip_null_blocks: bool = False,
        chunk_filter: Callable[[int], bool] | None = None,
        shard_rank: int | None = None,
        shard_size: int | None = None,
        chunk_mask: Sequence[bool] | None = None,
        tail_key_boundary: int | None = None,
    ) -> Iterable[tuple[int, int, BlockHash | str, int | None]]:
        # Private circular state has no prefix key, even when its block size
        # happens to be divisible by the request's hashing unit.
        if self.cache_coordinator is not None and kv_cache_group_id not in self.cache_coordinator.cacheable_group_ids:
            return
        if not block_hashes:
            return
        logical_block_size = self.get_block_size(kv_cache_group_id)
        partial = bool(self.cache_coordinator is not None and self.cache_coordinator.enable_partial_hash_hits)
        num_logical_blocks = cdiv(token_len, logical_block_size) if token_len > 0 else 0
        if not partial:
            grouped_hashes = get_block_hashes(block_hashes, logical_block_size, self.hash_block_size)
            if not grouped_hashes:
                return
            num_logical_blocks = min(len(grouped_hashes), num_logical_blocks)
        block_id_offset = max(num_logical_blocks - len(block_ids), 0) if block_ids is not None else 0
        first_chunk = max(0, cdiv(mask_num, logical_block_size), block_id_offset)
        chunk_ids: Iterable[int] = range(first_chunk, num_logical_blocks)
        if chunk_mask is not None:
            # Unlike transfer-range masks, a short lookup/store mask excludes
            # chunks beyond its end. compress stops at the shorter iterator.
            chunk_ids = compress(chunk_ids, chunk_mask[first_chunk:num_logical_blocks])
        candidate_index = 0

        for chunk_id in chunk_ids:
            start_idx = chunk_id * logical_block_size
            end_idx = min(start_idx + logical_block_size, token_len)
            if end_idx <= start_idx:
                continue
            if chunk_filter is not None and not chunk_filter(start_idx):
                continue
            block_id = None
            if block_ids is not None:
                block_idx = start_idx // logical_block_size - block_id_offset
                if block_idx < 0 or block_idx >= len(block_ids):
                    continue
                block_id = block_ids[block_idx]
                if skip_null_blocks and block_id <= 0:
                    continue
            shard_allows = (
                shard_rank is None
                or shard_size is None
                or shard_size <= 1
                or candidate_index % shard_size == shard_rank
            )
            candidate_index += 1
            if not shard_allows:
                continue
            if partial:
                boundary = tail_key_boundary if end_idx == token_len and tail_key_boundary is not None else end_idx
                hash_index = boundary // self.hash_block_size - 1
                if hash_index < 0 or hash_index >= len(block_hashes):
                    raise ValueError("Missing committed hash for a Store chunk")
                chunk_hash = block_hashes[hash_index]
            else:
                chunk_hash = grouped_hashes[chunk_id]
            # Partial-hit keys name a recoverable hash boundary, but their
            # values contain the whole physical page (or Mamba checkpoint).
            if partial:
                end_idx = start_idx + logical_block_size
            yield start_idx, end_idx, chunk_hash, block_id

    def process_tokens(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        cache_role: str = "kv",
        cache_family: str | None = None,
    ) -> Iterable[tuple[int, int, PoolKey]]:
        """Process the tokens and return the corresponding cache engine keys."""
        for start, end, hash_val, _ in self._iter_token_chunks(
            token_len,
            block_hashes,
            mask_num,
            kv_cache_group_id,
            cache_role,
            cache_family,
        ):
            yield (
                start,
                end,
                self._make_key_by_hash(
                    block_hash_to_str(hash_val),
                    kv_cache_group_id=kv_cache_group_id,
                    cache_role=cache_role,
                    cache_family=cache_family,
                ),
            )

    def process_token_key_strings(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        chunk_filter: Callable[[int], bool] | None = None,
        chunk_mask: Sequence[bool] | None = None,
    ) -> Iterable[tuple[int, int, str, BlockHash | str]]:
        """Yield cache key strings directly without materializing PoolKey objects."""
        prefix = self._get_key_prefix(kv_cache_group_id)
        for start, end, hash_val, _ in self._iter_token_chunks(
            token_len,
            block_hashes,
            mask_num,
            kv_cache_group_id,
            chunk_filter=chunk_filter,
            chunk_mask=chunk_mask,
        ):
            yield start, end, prefix + block_hash_to_str(hash_val), hash_val

    def process_token_key_strings_with_block_ids(
        self,
        token_len: int,
        block_hashes: BlockHashList | list[str],
        block_ids: list[int],
        mask_num: int = 0,
        kv_cache_group_id: int = 0,
        skip_null_blocks: bool = False,
        chunk_filter: Callable[[int], bool] | None = None,
        shard_rank: int | None = None,
        shard_size: int | None = None,
        chunk_mask: Sequence[bool] | None = None,
        tail_key_boundary: int | None = None,
    ) -> Iterable[tuple[int, int, str, BlockHash | str, int]]:
        """Yield cache key strings and resolved block ids without PoolKey allocation."""
        prefix = self._get_key_prefix(kv_cache_group_id)
        for start, end, hash_val, block_id in self._iter_token_chunks(
            token_len,
            block_hashes,
            mask_num,
            kv_cache_group_id,
            block_ids=block_ids,
            skip_null_blocks=skip_null_blocks,
            chunk_filter=chunk_filter,
            shard_rank=shard_rank,
            shard_size=shard_size,
            chunk_mask=chunk_mask,
            tail_key_boundary=tail_key_boundary,
        ):
            assert block_id is not None
            yield start, end, prefix + block_hash_to_str(hash_val), hash_val, block_id

    def decode_adaptor_prefill_pp(self, key, addr, size, kv_cache_group_id: int = 0, cache_role: str = "kv"):
        if self.partitions is None or len(self.partitions) == 1:
            return key, addr, size

        new_key = []
        new_addr = []
        new_size = []

        group_num_layers = self.group_num_layers.get(cache_role, {}).get(kv_cache_group_id, 0)
        for i, (addr_list, size_list) in enumerate(zip(addr, size)):
            caches_per_layer = len(addr_list) // group_num_layers if group_num_layers else 2
            caches_per_layer = max(caches_per_layer, 1)
            start = 0
            for j, part in enumerate(self.partitions):
                end = len(addr_list) if j == len(self.partitions) - 1 else start + part * caches_per_layer
                new_str = key[i].replace(  # type: ignore[attr-defined]
                    "@pp_rank:0", f"@pp_rank:{j}", 1
                )
                new_key.append(new_str)
                new_addr.append(addr_list[start:end])
                new_size.append(size_list[start:end])
                start = end
        return new_key, new_addr, new_size


def normalize_block_ids_by_group(block_ids: tuple[list[int], ...] | list[int] | list[list[int]]) -> list[list[int]]:
    if isinstance(block_ids, tuple):
        return [group.copy() for group in block_ids]
    if isinstance(block_ids, list):
        if not block_ids:
            return [[]]
        if isinstance(block_ids[0], list):
            grouped_block_ids = cast(list[list[int]], block_ids)
            return [group.copy() for group in grouped_block_ids]
        flat_block_ids = cast(list[int], block_ids)
        return [flat_block_ids.copy()]
    raise ValueError(f"Unsupported block_ids type {type(block_ids)}")


def get_block_hashes(
    block_hashes: BlockHashList | list[str],
    group_block_size: int,
    hash_block_size: int,
) -> Sequence[BlockHash | str]:
    if group_block_size == hash_block_size:
        return block_hashes
    assert group_block_size % hash_block_size == 0, "block_size must be divisible by hash_block_size"
    return _LazyGroupedBlockHashList(block_hashes, group_block_size // hash_block_size)


class _LazyGroupedBlockHashList(Sequence[BlockHash | str]):
    def __init__(self, block_hashes: Sequence[BlockHash | str], scale_factor: int) -> None:
        self._block_hashes = block_hashes
        self._scale_factor = scale_factor
        self._length = len(block_hashes) // scale_factor

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[idx] for idx in range(*index.indices(self._length))]
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        # Chained hashes make the final fine-grained hash identify the
        # complete larger block. Resolve it lazily so filtered paths avoid
        # traversing hashes for chunks they will not use.
        return self._block_hashes[(index + 1) * self._scale_factor - 1]


def block_hash_to_str(block_hash: BlockHash | str) -> str:
    return block_hash if isinstance(block_hash, str) else block_hash.hex()


def block_hash_to_bytes(block_hash: BlockHash | str) -> bytes:
    if isinstance(block_hash, str):
        if len(block_hash) == 64:
            try:
                return bytes.fromhex(block_hash)
            except ValueError:
                pass
        return block_hash.encode("utf-8")
    return bytes(block_hash)


class TailKeyBoundary(NamedTuple):
    """Hash key of a group's final restored page, independent of hit length.

    Group arbitration can shorten a hit inside a page whose stored key names
    a later hash boundary. This selects that value; it does not extend the hit.
    """

    group_id: int
    num_tokens: int


@dataclass
class StoreLookupResult:
    hit_length: int
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()


class BoundaryPut(NamedTuple):
    """Core-owned state snapshot or attention proof for an exact prefix key."""

    group_id: int
    block_id: int
    num_tokens: int


# Parameters related to the connector metadata
@dataclass
class LoadSpec:
    # Number of tokens cached in vLLM
    vllm_cached_tokens: int
    # Number of tokens that are cached in kvpool
    kvpool_cached_tokens: int
    # Whether the scheduler allow us to load the tokens
    can_load: bool
    # Raw KVPool hit length used to avoid storing an already pooled prefix.
    kvpool_store_skip_tokens: int | None = None

    token_len: int = 0

    # Distinguish the preceding step of this request from external prefix hits.
    layerwise_previous_step: bool = False
    # Append protocol extensions to preserve legacy positional construction.
    tail_key_boundaries: tuple[TailKeyBoundary, ...] = ()

    @property
    def pool_hit_tokens(self) -> int:
        """External pool coverage in tokens.

        Prefers the raw store-skip hit when the store reported one, else the
        cached hit length. Load-range planning and save-range clamping share
        this resolution; policies that must ignore the raw hit (eagle drafts,
        hybrid groups that are not all cacheable) keep guards at call sites.
        """
        return self.kvpool_store_skip_tokens if self.kvpool_store_skip_tokens is not None else self.kvpool_cached_tokens

    def clamp_save_start(self, start_block: int, block_size: int) -> int:
        """Clamp ``start_block`` up past blocks the pool hit already covers.

        No-op unless the hit is loadable (``can_load``): an unloadable hit
        never trims the save range.
        """
        if not self.can_load:
            return start_block
        return max(start_block, self.pool_hit_tokens // block_size)


@dataclass(init=False)
class RequestTracker:
    # Request id
    req_id: str
    token_len: int

    # The block ids that has been allocated so far, grouped by KV cache group.
    # NOTE: allocated blocks could be more than the number of tokens.
    allocated_block_ids_by_group: list[list[int]]

    # The number of tokens that has been savd
    num_saved_tokens: int = 0

    # The token ids that has been scheduled so far
    # NOTE: This field will only be used when you enable kv-event
    token_ids: list[int] | None = None

    # Full prompt length before chunk truncation, used by sparse retention masks.
    num_prompt_tokens: int | None = None

    # End of the range being (re)prefilled. For a resumed request this also
    # includes previously generated tokens, so decode-only offload does not
    # publish intermediate recomputation state.
    prefill_end_tokens: int | None = None
    block_gvas: list[int] = field(default_factory=list)
    block_gvas_by_group: list[list[int]] = field(default_factory=list)
    gva_block_offset: int = 0
    last_block_gva: int | None = None

    # Number of speculative scratch blocks for each Mamba cache group.
    num_mamba_speculative_blocks_by_group: dict[int, int] | None = None

    block_sizes: list[int] | None = None
    partial_tail_sent: bool = False

    def __init__(
        self,
        req_id: str,
        token_len: int,
        allocated_block_ids_by_group: list[list[int]] | None = None,
        allocated_block_ids: list[int] | list[list[int]] | None = None,
        num_saved_tokens: int = 0,
        token_ids: list[int] | None = None,
        num_prompt_tokens: int | None = None,
        prefill_end_tokens: int | None = None,
        block_gvas: list[int] | None = None,
        block_gvas_by_group: list[list[int]] | None = None,
        gva_block_offset: int = 0,
        last_block_gva: int | None = None,
        num_mamba_speculative_blocks_by_group: dict[int, int] | None = None,
        block_sizes: list[int] | None = None,
        partial_tail_sent: bool = False,
    ) -> None:
        self.req_id = req_id
        self.token_len = token_len
        self.num_mamba_speculative_blocks_by_group = num_mamba_speculative_blocks_by_group
        block_ids = allocated_block_ids_by_group
        if block_ids is None:
            block_ids = normalize_block_ids_by_group(allocated_block_ids or [])
        self.allocated_block_ids_by_group = block_ids
        self.num_saved_tokens = num_saved_tokens
        self.token_ids = token_ids
        self.num_prompt_tokens = num_prompt_tokens
        self.prefill_end_tokens = prefill_end_tokens
        self.block_gvas = [] if block_gvas is None else block_gvas
        self.block_gvas_by_group = block_gvas_by_group if block_gvas_by_group is not None else []
        self.gva_block_offset = gva_block_offset
        self.last_block_gva = last_block_gva
        self.block_sizes = block_sizes
        self.partial_tail_sent = partial_tail_sent

    @property
    def allocated_block_ids(self) -> list[int]:
        return self.allocated_block_ids_by_group[0] if self.allocated_block_ids_by_group else []

    @allocated_block_ids.setter
    def allocated_block_ids(self, block_ids: list[int] | list[list[int]]) -> None:
        self.allocated_block_ids_by_group = normalize_block_ids_by_group(block_ids)

    def update(
        self,
        new_block_ids: tuple[list[int], ...] | list[int],
        num_computed_tokens: int = 0,
    ) -> None:
        """Update the request tracker when a running request is scheduled again."""
        normalized = normalize_block_ids_by_group(new_block_ids)
        if len(normalized) > len(self.allocated_block_ids_by_group):
            self.allocated_block_ids_by_group.extend(
                [[] for _ in range(len(normalized) - len(self.allocated_block_ids_by_group))]
            )
        for group_id, ids in enumerate(normalized):
            self.update_mamba_spec_blocks(ids, group_id, num_computed_tokens)
            self.allocated_block_ids_by_group[group_id].extend(ids)

    def update_mamba_spec_blocks(self, block_ids: list[int], kv_cache_group_id: int, num_computed_tokens: int):
        """
        for mamba align groups, each step will:
            - Firstly, remove some previous blocks and append some necessary null blocks
            - Secondly, move the speculative blocks(maybe all or partially) to the last position for reuse
            - Finally, allocate a new block
        so, if a speculative block is moved to last position and replaced with null block,
        we also need to update the previous allocated_block_ids to 0.
        """
        if (
            self.num_mamba_speculative_blocks_by_group is not None
            and (num_speculative_blocks := self.num_mamba_speculative_blocks_by_group.get(kv_cache_group_id))
            is not None
        ):
            assert self.block_sizes is not None and len(self.block_sizes) > kv_cache_group_id
            num_skipped_blocks = (
                max(num_computed_tokens - num_speculative_blocks - 1, 0) // self.block_sizes[kv_cache_group_id]
            )
            num_skipped_blocks = min(len(self.allocated_block_ids_by_group[kv_cache_group_id]), num_skipped_blocks)
            if num_skipped_blocks > 0:
                self.allocated_block_ids_by_group[kv_cache_group_id][:num_skipped_blocks] = [0] * num_skipped_blocks
            if not block_ids or num_speculative_blocks <= 0:
                return
            mask_spec_count = min(len(block_ids) - 1, num_speculative_blocks)
            group_block_ids = self.allocated_block_ids_by_group[kv_cache_group_id]
            if mask_spec_count >= num_speculative_blocks:
                group_block_ids[-num_speculative_blocks:] = [0] * num_speculative_blocks
            else:
                group_block_ids[-num_speculative_blocks : mask_spec_count - num_speculative_blocks] = [0] * (
                    mask_spec_count
                )


@dataclass(init=False)
class ReqMeta:
    # Request id
    req_id: str
    # End token for full-block KV save.
    save_end_token: int
    # Token length after this scheduled step finishes.
    target_token_len: int
    block_ids_by_group: list[list[int]]

    block_hashes: list[BlockHash]

    # First token that has not been saved before this metadata was built.
    save_start_token: int = 0

    # Tokens computed before this step of an uninterrupted running request.
    computed_prefix_tokens: int = 0

    can_save: bool | None = None
    # load_spec
    load_spec: LoadSpec | None = None

    is_last_chunk: bool | None = None

    current_event: torch.npu.Event | None = None
    kv_cache_group_ids: list[int] | None = None
    skip_null_blocks_by_group: list[bool] | None = None
    num_prompt_tokens: int | None = None

    # The following parameters are only used for kv event generation
    # TODO: add lora_request which used for gen lora_id/lora_name in kv event
    token_ids: list[int] | None = None
    original_block_size: list[int] | int | None = None

    event_id: int | None = None
    # Monotonic identity of one queued store operation. Unlike req_id, this
    # value is never reused while the engine is alive, so an old asynchronous
    # operation cannot update the save progress of a new request generation
    # that happens to reuse the same req_id.
    store_job_id: int | None = None
    boundary_puts: list[BoundaryPut] | None = None
    completed_token_len: int | None = None
    publish_partial_tail: bool = False

    def __init__(
        self,
        req_id: str,
        token_len_chunk: int | None = None,
        block_ids_by_group: list[list[int]] | None = None,
        block_hashes: list[BlockHash] | None = None,
        can_save: bool | None = None,
        load_spec: LoadSpec | None = None,
        is_last_chunk: bool | None = None,
        current_event: torch.npu.Event | None = None,
        kv_cache_group_ids: list[int] | None = None,
        skip_null_blocks_by_group: list[bool] | None = None,
        num_prompt_tokens: int | None = None,
        token_ids: list[int] | None = None,
        original_block_size: list[int] | int | None = None,
        block_ids: list[int] | list[list[int]] | None = None,
        event_id: int | None = None,
        store_job_id: int | None = None,
        save_end_token: int | None = None,
        target_token_len: int | None = None,
        save_start_token: int = 0,
        last_block_gva: int | None = None,
        partial_block_index: int | None = None,
        block_ids_np: np.ndarray | None = None,
        block_ids_by_group_np: list[np.ndarray] | None = None,
        block_gvas_np: np.ndarray | None = None,
        block_gvas_by_group_np: list[np.ndarray] | None = None,
        gva_block_offset: int = 0,
        load_block_gvas_np: np.ndarray | None = None,
        load_block_gvas_by_group_np: list[np.ndarray] | None = None,
        load_gva_block_offset: int = 0,
        partial_save_gva_per_group: list[int] | None = None,
        partial_load_gva_per_group: list[int] | None = None,
        save_block_keys: list[str | None] | None = None,
        save_key_block_offset: int = 0,
        save_last_block_key: str | None = None,
        load_block_keys: list[str | None] | None = None,
        load_key_block_offset: int = 0,
        load_last_block_key: str | None = None,
        load_keys: list[str] | None = None,
        boundary_puts: list[BoundaryPut] | None = None,
        completed_token_len: int | None = None,
        publish_partial_tail: bool = False,
        computed_prefix_tokens: int = 0,
    ) -> None:
        if token_len_chunk is None:
            token_len_chunk = 0 if save_end_token is None else save_end_token
        self.req_id = req_id
        self.token_len_chunk = token_len_chunk
        self.save_end_token = token_len_chunk if save_end_token is None else save_end_token
        self.target_token_len = token_len_chunk if target_token_len is None else target_token_len
        self.save_start_token = save_start_token
        self.computed_prefix_tokens = computed_prefix_tokens
        if block_ids_by_group is None:
            block_ids_by_group = normalize_block_ids_by_group(block_ids or [])
        self.block_ids_by_group = block_ids_by_group
        self.block_hashes = [] if block_hashes is None else block_hashes
        self.can_save = can_save
        self.load_spec = load_spec
        self.is_last_chunk = is_last_chunk
        self.current_event = current_event
        self.kv_cache_group_ids = kv_cache_group_ids
        self.skip_null_blocks_by_group = skip_null_blocks_by_group
        self.num_prompt_tokens = num_prompt_tokens
        self.token_ids = token_ids
        self.original_block_size = original_block_size
        self.event_id = event_id
        self.store_job_id = store_job_id
        self.boundary_puts = boundary_puts
        self.completed_token_len = completed_token_len
        self.publish_partial_tail = publish_partial_tail
        self.last_block_gva = last_block_gva
        self.partial_block_index = partial_block_index
        self.block_ids_np = block_ids_np
        self.block_ids_by_group_np = block_ids_by_group_np
        self.block_gvas_np = block_gvas_np
        self.block_gvas_by_group_np = block_gvas_by_group_np
        self.gva_block_offset = gva_block_offset
        self.load_block_gvas_np = load_block_gvas_np
        self.load_block_gvas_by_group_np = load_block_gvas_by_group_np
        self.load_gva_block_offset = load_gva_block_offset
        self.partial_save_gva_per_group = partial_save_gva_per_group or []
        self.partial_load_gva_per_group = partial_load_gva_per_group or []
        self.save_block_keys = [] if save_block_keys is None else list(save_block_keys)
        self.save_key_block_offset = save_key_block_offset
        self.save_last_block_key = save_last_block_key
        self.load_block_keys = [] if load_block_keys is None else list(load_block_keys)
        self.load_key_block_offset = load_key_block_offset
        self.load_last_block_key = load_last_block_key
        self.load_keys = [] if load_keys is None else list(load_keys)

    @property
    def block_ids(self) -> list[int]:
        return self.block_ids_by_group[0] if self.block_ids_by_group else []

    @block_ids.setter
    def block_ids(self, block_ids: list[int] | list[list[int]]) -> None:
        self.block_ids_by_group = normalize_block_ids_by_group(block_ids)

    def get_event_token_ids(self, start: int, end: int) -> list[int] | None:
        """Return token ids for an absolute request range.

        Metadata carries only the newly savable suffix to avoid repeatedly
        serializing the full request history during long decode sequences.
        An empty list means this metadata does not cover the requested range.
        """
        if self.token_ids is None:
            return None
        token_ids_end = self.save_start_token + len(self.token_ids)
        if start < self.save_start_token or end > token_ids_end:
            return []
        return self.token_ids[start - self.save_start_token : end - self.save_start_token]

    last_block_gva: int | None = None
    partial_block_index: int | None = None
    save_keys: list[str] | None = None
    load_keys: list[str] = field(default_factory=list)
    save_block_keys: list[str | None] = field(default_factory=list)
    save_key_block_offset: int = 0
    save_last_block_key: str | None = None
    load_block_keys: list[str | None] = field(default_factory=list)
    load_key_block_offset: int = 0
    load_last_block_key: str | None = None

    block_ids_np: np.ndarray | None = None
    block_ids_by_group_np: list[np.ndarray] | None = None
    block_gvas_np: np.ndarray | None = None
    block_gvas_by_group_np: list[np.ndarray] | None = None
    gva_block_offset: int = 0
    load_block_gvas_by_group_np: list[np.ndarray] | None = None
    partial_save_gva_per_group: list[int] = field(default_factory=list)
    partial_load_gva_per_group: list[int] = field(default_factory=list)
    # Per-group reachable masks for the layerwise transfer, computed once per
    # scheduler step (None = no filtering, e.g. full-attention groups or when
    # the coordinator is unavailable).
    store_masks: tuple[Sequence[bool] | None, ...] | None = None
    load_masks: tuple[Sequence[bool] | None, ...] | None = None

    @staticmethod
    def from_request_tracker(
        tracker: RequestTracker,
        cache_transfer_granularity: int,
        load_spec: LoadSpec | None = None,
        skip_save: bool | None = False,
        block_hashes: list[BlockHash] | None = None,
        is_last_chunk: bool | None = None,
        discard_partial_chunks: bool = True,
        original_block_size: list[int] | int | None = None,
        kv_cache_group_families: list[str] | None = None,
        save_partial_block: bool = False,
        hash_block_size: int | None = None,
        enable_partial_hash_hits: bool = False,
    ) -> ReqMeta | None:
        """Create the request metadata from a request tracker."""
        if block_hashes is None:
            block_hashes = []
        target_token_len = tracker.token_len
        previous_saved_tokens = tracker.num_saved_tokens

        # For save operation: do not save if the following condition is met
        # 1. has already been saved before (num_saved_tokens > 0)
        # 2. number of unsaved tokens is not reached the chunk boundary
        chunk_boundary = (
            cdiv(tracker.num_saved_tokens + 1, cache_transfer_granularity) * cache_transfer_granularity
            if discard_partial_chunks or enable_partial_hash_hits
            else 0
        )
        num_tokens_to_save = (
            (target_token_len // cache_transfer_granularity * cache_transfer_granularity)
            if discard_partial_chunks or enable_partial_hash_hits
            else target_token_len
        )
        hash_block_size = hash_block_size or cache_transfer_granularity
        assert cache_transfer_granularity % hash_block_size == 0
        # Request hashes use hash_block_size, which may be finer than the
        # transfer granularity used to advance num_saved_tokens.
        hashes_per_transfer_block = cache_transfer_granularity // hash_block_size
        full_block_count = target_token_len // cache_transfer_granularity
        available_full_block_count = len(block_hashes) // hashes_per_transfer_block
        boundary_without_hash = (
            target_token_len > 0
            and target_token_len % cache_transfer_granularity == 0
            and full_block_count > available_full_block_count
        )
        # Scheduled draft tokens can cross a page before that page has a
        # committed request hash. Do not mark an unsent page as saved.
        if full_block_count > available_full_block_count:
            num_tokens_to_save = available_full_block_count * cache_transfer_granularity
        if tracker.last_block_gva is not None and (
            target_token_len % cache_transfer_granularity != 0 or boundary_without_hash
        ):
            partial_block_index = (
                full_block_count if target_token_len % cache_transfer_granularity != 0 else full_block_count - 1
            )
        else:
            partial_block_index = None

        should_save_partial_block = save_partial_block and (
            target_token_len % cache_transfer_granularity != 0 or full_block_count > available_full_block_count
        )
        prefill_end = tracker.prefill_end_tokens or tracker.num_prompt_tokens or target_token_len
        publish_partial_tail = (
            enable_partial_hash_hits
            and not skip_save
            and not tracker.partial_tail_sent
            and target_token_len >= prefill_end
        )
        skip_save = skip_save or (
            num_tokens_to_save < chunk_boundary
            and partial_block_index is None
            and not should_save_partial_block
            and not publish_partial_tail
        )
        # A ReqMeta must never carry both a save AND a load.
        # The save would also be wasted work — the bytes are being looked up
        # in the store right now. Later cached_reqs steps save new tokens
        # normally.
        if load_spec is not None and load_spec.can_load and not save_partial_block:
            skip_save = True
        if skip_save and load_spec is None:
            return None

        if not skip_save:
            if publish_partial_tail:
                tracker.partial_tail_sent = True
            tracker.num_saved_tokens = max(
                tracker.num_saved_tokens,
                num_tokens_to_save,
            )

        token_ids = None
        if tracker.token_ids and not skip_save:
            # The worker consumes metadata asynchronously. Own a stable,
            # bounded snapshot rather than sharing the scheduler's growing
            # full-history list.
            token_ids_end = target_token_len if should_save_partial_block else num_tokens_to_save
            token_ids = tracker.token_ids[previous_saved_tokens:token_ids_end].copy()

        if load_spec is not None and load_spec.can_load:
            logger.debug(
                "Scheduled to load %d tokens for request %s",
                load_spec.kvpool_cached_tokens,
                tracker.req_id,
            )
        else:
            load_spec = None
        logger.debug("request:%s, meta save spec:%s, meta load spec:%s", tracker.req_id, not skip_save, load_spec)
        return ReqMeta(
            req_id=tracker.req_id,
            token_len_chunk=num_tokens_to_save,
            save_end_token=num_tokens_to_save,
            target_token_len=target_token_len,
            save_start_token=previous_saved_tokens,
            block_ids_by_group=tracker.allocated_block_ids_by_group,
            can_save=not skip_save,
            load_spec=load_spec,
            block_hashes=block_hashes,
            is_last_chunk=is_last_chunk,
            token_ids=token_ids,
            # A resumed MRV2 request re-prefills prompt + previously generated
            # tokens. Reachability masks must treat that complete range as the
            # prefill boundary for this generation.
            num_prompt_tokens=tracker.prefill_end_tokens or tracker.num_prompt_tokens or target_token_len,
            original_block_size=original_block_size,
            last_block_gva=tracker.last_block_gva,
            partial_block_index=partial_block_index,
            block_ids_np=np.asarray(tracker.allocated_block_ids, dtype=np.int64),
            block_ids_by_group_np=[np.asarray(ids, dtype=np.int64) for ids in tracker.allocated_block_ids_by_group]
            if tracker.allocated_block_ids_by_group
            else None,
            block_gvas_np=np.asarray(tracker.block_gvas, dtype=np.int64),
            block_gvas_by_group_np=[np.asarray(gvas, dtype=np.int64) for gvas in tracker.block_gvas_by_group]
            if hasattr(tracker, "block_gvas_by_group") and tracker.block_gvas_by_group
            else None,
            gva_block_offset=tracker.gva_block_offset,
            kv_cache_group_ids=list(range(len(tracker.allocated_block_ids_by_group))),
            publish_partial_tail=publish_partial_tail and not skip_save,
            completed_token_len=target_token_len,
        )


class AscendConnectorMetadata(KVConnectorMetadata):
    def __init__(
        self,
        preempted_req_ids,
        loading_req_ids: set[str] | None = None,
        *,
        cancelled_load_req_ids: set[str] | None = None,
    ):
        self.requests: list[ReqMeta] = []
        self.preempted_req_ids = preempted_req_ids
        self.loading_req_ids = loading_req_ids or set()
        self.cancelled_load_req_ids = cancelled_load_req_ids if cancelled_load_req_ids is not None else set()
        self.snapshot_batch_id: str | None = None

    def add_request(self, req_meta: ReqMeta) -> None:
        """Add a request to the metadata."""
        self.requests.append(req_meta)


@dataclass
class AscendStoreKVConnectorWorkerMetadata(KVConnectorWorkerMetadata):
    completed_events: dict[int, int] = field(default_factory=dict)
    """key: event_id, value: completed worker count"""

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        assert isinstance(other, AscendStoreKVConnectorWorkerMetadata), (
            "aggregate worker metadata must be type of AscendStoreKVConnectorWorkerMetadata"
        )

        merged: dict[int, int] = dict(self.completed_events)
        for event_id in other.completed_events:
            if event_id not in merged:
                merged[event_id] = other.completed_events[event_id]
            else:
                merged[event_id] = merged[event_id] + other.completed_events[event_id]
        return AscendStoreKVConnectorWorkerMetadata(merged)
