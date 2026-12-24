"""QSA hybrid cache storage for BF16, MXFP4, MXFP8 and INT8."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import groupby
from typing import TYPE_CHECKING, Any, Final

import regex as re
import torch
from vllm import envs as envs_vllm
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.logger import logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_interface import (
    get_kv_cache_compression_ratio,
    may_override_num_blocks,
)
from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_SCALE_BYTES,
    QSAInt8C8Spec,
    QSAMXFP4Spec,
    QSAMXFP8Spec,
    QSAMXSpec,
)
from vllm_ascend.models.qwen4_exp.qsa_quantization import INDEXER_HEAD_DIM, INDEXER_MXFP4_PACKET_BYTES
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_PAGE_SIZE,
    INDEXER_MXFP4_KEY_BYTES,
    INDEXER_MXFP4_SCALE_BYTES,
    MX_GROUP_SIZE,
    MX_SCALE_PACK_SIZE,
)

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig

QSA_MAIN: Final = "qsa_main"
QSA_RAW: Final = "qsa_raw"
QSA_COMPRESSED: Final = "qsa_compressed"
GDN: Final = "gdn"
PLE: Final = "ple"
HIDDEN: Final = "hidden"


@dataclass(frozen=True)
class CacheOwner:
    layer_name: str
    spec: KVCacheSpec
    role: str
    slot: int
    group_id: int


@dataclass(frozen=True)
class SlabRegion:
    """A state component with dense contents and an explicit byte block stride."""

    name: str
    offset: int
    page_size_bytes: int
    num_blocks: int
    block_stride_bytes: int | None = None

    @property
    def block_stride(self) -> int:
        return self.page_size_bytes if self.block_stride_bytes is None else self.block_stride_bytes

    @property
    def size(self) -> int:
        return (self.num_blocks - 1) * self.block_stride + self.page_size_bytes

    @property
    def end(self) -> int:
        return self.offset + self.size


@dataclass(frozen=True)
class Qwen4KVCacheLayout:
    """Shared layer slots with packed K/V-or-state pages and two indexer slabs."""

    regions: tuple[SlabRegion, ...]
    owners: tuple[CacheOwner, ...]
    slot_count: int
    slot_backing_size: int
    alignment: int
    num_blocks: int
    # Layer-specific QSA banks follow the shared slots in the same allocation
    # (for example, a BF16 MTP draft beside packed target layers).
    private_qsa_regions: dict[str, SlabRegion]
    backing_size: int

    def allocate_backing(self, allocate: Callable[[int], torch.Tensor]) -> dict[str, torch.Tensor]:
        """Allocate the shared slab and dense private banks using the planner's byte budget."""
        shared = allocate(self.backing_size)
        return {
            owner.layer_name: allocate(self.num_blocks * _private_page_bytes(owner))
            if owner.role in (PLE, HIDDEN)
            else shared
            for owner in self.owners
        }

    def bind_owner_views(
        self,
        layer_name: str,
        raw_slab: torch.Tensor,
        kernel_block_size: int,
        selected_kernel_block_size: int,
        *,
        layerwise_reuse: bool,
        kv_cache_layout: Any = None,
    ) -> tuple[torch.Tensor, ...] | list[torch.Tensor] | torch.Tensor | None:
        """Bind model-owned views. Hidden states use the standard worker layout."""
        owner = self.owner(layer_name)
        kv_cache_spec = owner.spec
        if not isinstance(raw_slab, torch.Tensor):
            raise ValueError(f"Qwen4 hybrid cache for {layer_name} must use one raw tensor.")
        if owner.role == QSA_MAIN:
            return self.bind_qsa_views(
                raw_slab,
                owner,
                kernel_block_size,
                layerwise_reuse=layerwise_reuse,
                kv_cache_layout=kv_cache_layout,
            )
        if owner.role not in (PLE, HIDDEN):
            slot_offset, region = self.owner_region(owner)
            if layerwise_reuse:
                # The reuse allocation starts at this owner's anchor.
                slot_offset = -region.offset
        if owner.role in (QSA_RAW, QSA_COMPRESSED):
            assert isinstance(kv_cache_spec, AttentionSpec)
            # The raw ring holds its own request-lifetime capacity. The
            # compressed cache stores block_size / tokens_per_state rows.
            storage_block_size = kv_cache_spec.block_size if owner.role == QSA_RAW else kv_cache_spec.num_states
            expected_page_bytes = (
                storage_block_size
                * kv_cache_spec.num_kv_heads
                * kv_cache_spec.head_size
                * get_dtype_size(kv_cache_spec.dtype)
            )
            if expected_page_bytes > region.page_size_bytes:
                raise ValueError(
                    f"{layer_name} Qwen4 hybrid page mismatch: "
                    f"view={expected_page_bytes}, "
                    f"region={region.page_size_bytes}."
                )
            view_stride = region.block_stride
            num_view_blocks = self.num_blocks
            if owner.role == QSA_COMPRESSED:
                # Match MRV2's virtual block table and builder spec:
                # each kernel page owns selected_kernel_block_size / ratio keys.
                kernel_pages = kv_cache_spec.block_size // selected_kernel_block_size
                view_stride, remainder = divmod(view_stride, kernel_pages)
                if remainder:
                    raise ValueError("Indexer region must contain whole kernel pages")
                num_view_blocks *= kernel_pages
                storage_block_size = kv_cache_spec.get_num_kernel_states(selected_kernel_block_size)
            if owner.role == QSA_COMPRESSED and kv_cache_spec.dtype == torch.uint8:
                return make_qsa_indexer_views(
                    raw_slab, kv_cache_spec, num_view_blocks, storage_block_size, slot_offset + region.offset
                )
            return make_slab_view(
                raw_slab,
                dtype=kv_cache_spec.dtype,
                num_blocks=num_view_blocks,
                item_shape=(
                    kv_cache_spec.num_kv_heads,
                    storage_block_size,
                    kv_cache_spec.head_size,
                ),
                storage_offset=slot_offset + region.offset,
                block_stride=view_stride,
            ).transpose(1, 2)
        if owner.role == PLE:
            assert isinstance(kv_cache_spec, MambaSpec)
            return [
                make_slab_view(
                    raw_slab,
                    dtype=kv_cache_spec.dtypes[0],
                    num_blocks=self.num_blocks,
                    item_shape=tuple(kv_cache_spec.shapes[0]),
                    storage_offset=0,
                )
            ]
        if owner.role == GDN:
            assert isinstance(kv_cache_spec, MambaSpec)
            region_names = ("r1", "r2", "r3")[: len(kv_cache_spec.shapes)]
            if len(kv_cache_spec.shapes) not in (2, 3):
                raise RuntimeError(
                    f"Invalid Qwen4 hybrid Mamba role/shape for {layer_name}: "
                    f"role={owner.role}, shapes={kv_cache_spec.shapes}."
                )
            return [
                make_slab_view(
                    raw_slab,
                    dtype=dtype,
                    num_blocks=self.num_blocks,
                    item_shape=tuple(shape),
                    storage_offset=slot_offset + self.region(region_name).offset,
                    block_stride=self.region(region_name).block_stride,
                )
                for shape, dtype, region_name in zip(
                    kv_cache_spec.shapes,
                    kv_cache_spec.dtypes,
                    region_names,
                    strict=True,
                )
            ]
        if owner.role == HIDDEN:
            return None
        raise RuntimeError(f"Unsupported Qwen4 hybrid owner {owner}.")

    def bind_qsa_views(
        self,
        backing: torch.Tensor,
        owner: CacheOwner,
        kernel_block_size: int,
        *,
        layerwise_reuse: bool,
        kv_cache_layout: Any = None,
    ) -> tuple[torch.Tensor, ...]:
        """Bind format-appropriate QSA K/V and scale views for ``owner``."""
        spec = owner.spec
        assert owner.role == QSA_MAIN and isinstance(spec, FullAttentionSpec)
        base, region = self.owner_region(owner)
        storage_offset = 0 if layerwise_reuse else base + region.offset
        if isinstance(spec, QSAInt8C8Spec):
            return make_qsa_int8_c8_kernel_page_cache(
                backing,
                spec=spec,
                num_blocks=self.num_blocks,
                storage_offset=storage_offset,
                block_stride=region.block_stride,
                kernel_block_size=kernel_block_size,
                kv_cache_layout=kv_cache_layout,
            )
        views = make_qsa_kernel_page_cache(
            backing,
            dtype=spec.dtype,
            num_blocks=self.num_blocks,
            manager_block_size=spec.block_size,
            kernel_block_size=kernel_block_size,
            num_kv_heads=spec.num_kv_heads,
            head_size=spec.head_size,
            head_size_v=spec.head_size_v,
            storage_offset=storage_offset,
            block_stride=region.block_stride,
            kv_cache_layout=kv_cache_layout,
            values_per_byte=spec.values_per_byte if isinstance(spec, QSAMXSpec) else 1,
        )
        if isinstance(spec, QSAMXSpec):
            return (
                *views,
                *make_qsa_mxfp_scale_views(
                    backing,
                    spec,
                    self,
                    base,
                    self.num_blocks,
                    kernel_block_size,
                    is_hnd=views[0].shape[1] != kernel_block_size,
                ),
            )
        return views

    def region(self, name: str) -> SlabRegion:
        return next(region for region in self.regions if region.name == name)

    def owner(self, layer_name: str) -> CacheOwner:
        return next(owner for owner in self.owners if owner.layer_name == layer_name)

    def slot_shared_by(self, slot: int) -> list[str]:
        return [
            owner.layer_name
            for owner in self.owners
            if owner.slot == slot
            and owner.role not in (HIDDEN, PLE)
            and owner.layer_name not in self.private_qsa_regions
        ]

    def owner_region(self, owner: CacheOwner) -> tuple[int, SlabRegion]:
        """Base of the owner's slot and its anchor region relative to that base."""
        if owner.layer_name in self.private_qsa_regions:
            return 0, self.private_qsa_regions[owner.layer_name]
        name = {QSA_MAIN: "r0", QSA_RAW: "r4", QSA_COMPRESSED: "r5", GDN: "r1"}[owner.role]
        return owner.slot * self.slot_backing_size, self.region(name)

    def region_name_for_owner(self, layer_name: str) -> str:
        return {
            QSA_MAIN: "r0",
            QSA_RAW: "r4",
            QSA_COMPRESSED: "r5",
            GDN: "r1",
        }[self.owner(layer_name).role]


def _classify_spec(layer_name: str, spec: KVCacheSpec, is_draft: bool) -> str | None:
    if isinstance(spec, HiddenStateCacheSpec):
        return HIDDEN
    if layer_name.endswith(".raw_key_cache") and isinstance(spec, CircularBufferSpec):
        return QSA_RAW
    if (
        layer_name.endswith(".compressed_key_cache")
        and isinstance(spec, MLAAttentionSpec)
        and get_kv_cache_compression_ratio(spec) > 1
    ):
        return QSA_COMPRESSED
    # DFlash2 draft sliding-window layers own private KV storage; they are
    # not QSA main/raw/compressed owners.
    if is_draft and isinstance(spec, SlidingWindowSpec):
        return HIDDEN
    if layer_name.endswith(".attn") and isinstance(spec, FullAttentionSpec):
        return QSA_MAIN
    if isinstance(spec, MambaSpec):
        if len(spec.shapes) in (2, 3):
            return GDN
        if len(spec.shapes) == 1:
            return PLE
    return None


def _qsa_source_name(layer_name: str, role: str) -> str:
    suffix = {
        QSA_MAIN: ".attn",
        QSA_RAW: ".indexer.raw_key_cache",
        QSA_COMPRESSED: ".indexer.compressed_key_cache",
    }[role]
    if not layer_name.endswith(suffix):
        raise ValueError(f"Invalid {role} owner name: {layer_name}")
    return layer_name[: -len(suffix)]


def _layer_sort_key(layer_name: str) -> tuple[int, str]:
    matches = re.findall(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
    if not matches:
        raise ValueError(f"Cannot derive source layer index from {layer_name}")
    return int(matches[-1]), layer_name


def _owner_sort_key(layer_name: str) -> tuple[int, str]:
    matches = re.findall(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
    return (int(matches[-1]) if matches else 1 << 30, layer_name)


def _state_bytes(spec: MambaSpec, index: int) -> int:
    return math.prod(spec.shapes[index]) * get_dtype_size(spec.dtypes[index])


def _qsa_kv_bytes(spec: FullAttentionSpec, tokens: int | None = None) -> int:
    """Combined K/V storage, including inline INT8 scales but excluding separate MX scales."""
    tokens_heads = (spec.block_size if tokens is None else tokens) * spec.num_kv_heads
    if isinstance(spec, QSAInt8C8Spec):
        return 2 * tokens_heads * spec.storage_head_size
    packing = spec.values_per_byte if isinstance(spec, QSAMXSpec) else 1
    return tokens_heads * (spec.head_size // packing + spec.head_size_v // packing) * get_dtype_size(spec.dtype)


def _real_page_size_bytes(spec: KVCacheSpec) -> int:
    return int(getattr(spec, "real_page_size_bytes", spec.page_size_bytes))


def build_qwen4_kv_cache_layout(
    kv_cache_groups: list[KVCacheGroupSpec],
    num_blocks: int,
) -> Qwen4KVCacheLayout | None:
    """Build shared QSA/GDN slots; PLE and hidden states have private storage."""

    if num_blocks <= 0:
        raise ValueError("Qwen4 hybrid layout requires a positive block count")
    role_members: dict[str, list[tuple[str, KVCacheSpec]]] = {
        QSA_MAIN: [],
        QSA_RAW: [],
        QSA_COMPRESSED: [],
        GDN: [],
        PLE: [],
        HIDDEN: [],
    }
    owner_group_ids: dict[str, int] = {}
    unknown: list[tuple[str, KVCacheSpec]] = []
    missing_member_specs: list[str] = []
    for group_id, group in enumerate(kv_cache_groups):
        is_draft = getattr(group, "is_eagle_group", False)
        manager_config = getattr(group, "manager_config", None)
        is_dflash_window = False
        if manager_config is not None:
            # Native groups retain the draft allocation policy, rather than
            # the legacy group-level EAGLE flag.
            from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

            is_dflash_window = manager_config.manager_cls is DFlashSlidingWindowManager
        group_spec = getattr(group, "kv_cache_spec", None)
        missing = (
            set(group.layer_names) - group_spec.kv_cache_specs.keys()
            if isinstance(group_spec, UniformTypeKVCacheSpecs)
            else set()
        )
        missing_member_specs.extend(sorted(missing))
        for layer_name, spec in get_group_layer_layouts(group, excluded_layers=missing).items():
            owner_group_ids[layer_name] = group_id
            if is_dflash_window and type(spec) is AttentionSpec:
                role: str | None = HIDDEN
            else:
                role = _classify_spec(layer_name, spec, is_draft or is_dflash_window)
            if role is None:
                unknown.append((layer_name, spec))
            else:
                role_members[role].append((layer_name, spec))

    if not role_members[QSA_RAW]:
        return None
    if missing_member_specs:
        raise ValueError(f"Qwen4 QSA hybrid cache layout has group members without cache specs: {missing_member_specs}")
    # PLE belongs to only the pipeline stage that owns the PLE layer, so it is
    # optional in a per-stage layout.  When present it still receives its
    # private allocation and owner mapping below.
    required = (QSA_MAIN, QSA_RAW, QSA_COMPRESSED, GDN)
    owner_roles = (*required, PLE)
    missing_roles = [role for role in required if not role_members[role]]
    if missing_roles or unknown:
        details = [(name, type(spec).__name__) for name, spec in unknown]
        raise ValueError(f"Qwen4 QSA hybrid cache layout is incomplete: missing={missing_roles}, unsupported={details}")

    qsa_by_role: dict[str, dict[str, tuple[str, KVCacheSpec]]] = {}
    for role in (QSA_MAIN, QSA_RAW, QSA_COMPRESSED):
        qsa_owners: dict[str, tuple[str, KVCacheSpec]] = {}
        for layer_name, spec in role_members[role]:
            source = _qsa_source_name(layer_name, role)
            if source in qsa_owners:
                raise ValueError(f"Duplicate {role} owner for source {source}")
            qsa_owners[source] = (layer_name, spec)
        qsa_by_role[role] = qsa_owners
    source_sets = {role: set(owners) for role, owners in qsa_by_role.items()}
    if len({frozenset(sources) for sources in source_sets.values()}) != 1:
        raise ValueError(f"QSA main/raw/compressed owners do not form a one-to-one source-layer mapping: {source_sets}")
    qsa_sources = sorted(source_sets[QSA_MAIN], key=_layer_sort_key)
    for role in (QSA_MAIN, QSA_RAW, QSA_COMPRESSED):
        role_members[role] = [qsa_by_role[role][source] for source in qsa_sources]
    for role in (GDN, PLE, HIDDEN):
        role_members[role].sort(key=lambda item: _owner_sort_key(item[0]))

    dtype_sizes = {
        get_dtype_size(dtype)
        for role in owner_roles
        for _, spec in role_members[role]
        for dtype in (spec.dtypes if isinstance(spec, MambaSpec) else (spec.dtype,))
    }
    alignment = math.lcm(16, *dtype_sizes)
    gdn_specs = [spec for _, spec in role_members[GDN] if isinstance(spec, MambaSpec)]
    max_ssm_bytes = max(_state_bytes(spec, 1) for spec in gdn_specs)
    conv_bytes = max(_state_bytes(spec, 0) for spec in gdn_specs)
    replay_bytes = max((_state_bytes(spec, 2) if len(spec.shapes) == 3 else 0) for spec in gdn_specs)
    for layer_name, spec in role_members[QSA_MAIN]:
        assert isinstance(spec, FullAttentionSpec)
        if isinstance(spec, (QSAMXFP4Spec, QSAInt8C8Spec)):
            # C4 and INT8 C8 views explicitly honor the shared pool stride; they need not
            # grow their logical block to fit a GDN state in their useful bytes.
            minimum_block_size = GBSA_PAGE_SIZE
        else:
            kv_token_bytes = spec.num_kv_heads * (spec.head_size + spec.head_size_v) * get_dtype_size(spec.dtype)
            minimum_block_size = round_up((max_ssm_bytes + kv_token_bytes - 1) // kv_token_bytes, GBSA_PAGE_SIZE)
        if spec.block_size < minimum_block_size or spec.block_size % GBSA_PAGE_SIZE:
            raise ValueError(
                f"{layer_name} block_size={spec.block_size} violates packed K/V-SSM alignment: "
                f"minimum={minimum_block_size}, kernel_multiple={GBSA_PAGE_SIZE}"
            )
    for source in qsa_sources:
        main_name, main_spec = qsa_by_role[QSA_MAIN][source]
        compressed_name, compressed_spec = qsa_by_role[QSA_COMPRESSED][source]
        raw_name, raw_spec = qsa_by_role[QSA_RAW][source]
        assert isinstance(main_spec, FullAttentionSpec)
        assert isinstance(compressed_spec, MLAAttentionSpec)
        assert isinstance(raw_spec, CircularBufferSpec)
        compress_ratio = get_kv_cache_compression_ratio(compressed_spec)
        same_block_table = owner_group_ids[main_name] == owner_group_ids[compressed_name]
        if same_block_table and compressed_spec.block_size != main_spec.block_size:
            raise ValueError(
                f"{compressed_name} logical block_size="
                f"{compressed_spec.block_size} does not match QSA main "
                f"block_size={main_spec.block_size} in their composite group"
            )
        if compressed_spec.block_size % compress_ratio:
            raise ValueError(
                f"{compressed_name} block_size={compressed_spec.block_size} is not divisible by ratio={compress_ratio}"
            )
        if raw_spec.block_size % compress_ratio:
            raise ValueError(
                f"{raw_name} circular capacity={raw_spec.block_size} is not aligned to ratio={compress_ratio}"
            )

    main_specs = {name: spec for name, spec in role_members[QSA_MAIN] if isinstance(spec, FullAttentionSpec)}
    mx_specs = [spec for spec in main_specs.values() if isinstance(spec, QSAMXSpec)]
    int8_specs = [spec for spec in main_specs.values() if isinstance(spec, QSAInt8C8Spec)]
    if mx_specs and int8_specs:
        raise ValueError("Qwen4 QSA cache layout cannot mix MX and INT8 formats in the same pool")
    quantized_specs: list[FullAttentionSpec] = [*mx_specs, *int8_specs]
    # A skipped layer has wider K/V pages. Give it its own bank so a BF16
    # draft does not increase the shared page stride of every target layer.
    shared_specs = quantized_specs or list(main_specs.values())
    max_kv_bytes = max(_qsa_kv_bytes(spec) for spec in shared_specs)
    # Independent scheduler groups own disjoint block IDs. QSA uses the
    # whole page; GDN interprets the same bytes as adjacent conv and SSM.
    ssm_offset = conv_bytes
    has_mxfp4 = any(isinstance(spec, QSAMXFP4Spec) for spec in shared_specs)
    if has_mxfp4:
        ssm_offset = round_up(conv_bytes, alignment)
        # C4 can pad each kernel page to a packed token-pair boundary. A
        # shared C8 owner still requires a whole K/V pair at each page stride.
        subpage_alignment = math.lcm(
            *(
                spec.block_size
                // GBSA_PAGE_SIZE
                * _qsa_kv_bytes(spec, 1 if isinstance(spec, QSAMXFP4Spec) else GBSA_PAGE_SIZE)
                for spec in shared_specs
            )
        )
    else:
        subpage_alignment = math.lcm(
            16,
            *(
                2 * GBSA_PAGE_SIZE * spec.num_kv_heads * size * get_dtype_size(spec.dtype)
                for spec in shared_specs
                for size in (spec.head_size, spec.head_size_v)
                if not isinstance(spec, QSAInt8C8Spec)
            ),
            *(16 * (spec.block_size // GBSA_PAGE_SIZE) for spec in shared_specs),
            # GBSA requires the INT8 stride of each 128-token subpage to
            # be a multiple of the K/V row width, in bytes.
            *(
                (spec.block_size // GBSA_PAGE_SIZE) * spec.num_kv_heads * spec.head_size
                for spec in shared_specs
                if isinstance(spec, QSAInt8C8Spec)
            ),
        )
    replay_offset = ssm_offset + max_ssm_bytes
    state_stride = round_up(max(replay_offset + replay_bytes, max_kv_bytes), subpage_alignment)
    # State groups have disjoint block IDs and can reuse the same slots.
    # QSA owners use the same global ordinal across all three roles.
    owners: list[CacheOwner] = []
    for role in owner_roles:
        group_slots: dict[int, int] = {}
        for ordinal, (layer_name, spec) in enumerate(role_members[role]):
            group_id = owner_group_ids[layer_name]
            slot = group_slots.get(group_id, 0) if role in (GDN, PLE) else ordinal
            owners.append(CacheOwner(layer_name, spec, role, slot, group_id))
            group_slots[group_id] = slot + 1

    private_qsa_page_bytes: dict[str, int] = {}
    if quantized_specs:
        for name, spec in main_specs.items():
            if not isinstance(spec, (QSAMXSpec, QSAInt8C8Spec)):
                page_bytes = _qsa_kv_bytes(spec)
                if state_stride % page_bytes:
                    private_qsa_page_bytes[name] = page_bytes

    compressed_specs = role_members[QSA_COMPRESSED]
    if has_mxfp4:
        # A private BF16 draft should neither reserve a shared slot nor
        # widen the compressed indexer bank of every target layer.
        slot_count = 1 + max(
            owner.slot
            for owner in owners
            if owner.role == GDN or (owner.role == QSA_MAIN and owner.layer_name not in private_qsa_page_bytes)
        )
        compressed_specs = [
            qsa_by_role[QSA_COMPRESSED][source]
            for source in qsa_sources
            if isinstance(qsa_by_role[QSA_MAIN][source][1], QSAMXSpec)
        ]
    else:
        slot_count = 1 + max(owner.slot for owner in owners)
    indexer_page_bytes = {
        QSA_RAW: max(_real_page_size_bytes(spec) for _, spec in role_members[QSA_RAW]),
        QSA_COMPRESSED: max(_real_page_size_bytes(spec) for _, spec in compressed_specs),
    }
    if has_mxfp4:
        for owner in owners:
            if owner.role in indexer_page_bytes:
                page_bytes = _real_page_size_bytes(owner.spec)
                if owner.slot >= slot_count or page_bytes > indexer_page_bytes[owner.role]:
                    private_qsa_page_bytes[owner.layer_name] = page_bytes
    owners.extend(
        CacheOwner(layer_name, spec, HIDDEN, slot, owner_group_ids[layer_name])
        for slot, (layer_name, spec) in enumerate(role_members[HIDDEN])
    )

    regions = [
        SlabRegion("r0", 0, state_stride, num_blocks),
        SlabRegion("r1", 0, conv_bytes, num_blocks, state_stride),
        SlabRegion("r2", ssm_offset, max_ssm_bytes, num_blocks, state_stride),
    ]
    if replay_bytes:
        regions.append(SlabRegion("r3", replay_offset, replay_bytes, num_blocks, state_stride))
    cursor = state_stride * num_blocks
    for name, role in (("r4", QSA_RAW), ("r5", QSA_COMPRESSED)):
        cursor = round_up(cursor, alignment)
        region = SlabRegion(name, cursor, indexer_page_bytes[role], num_blocks)
        regions.append(region)
        cursor = region.end
    if mx_specs:
        scale_page_bytes = max(
            spec.block_size * spec.num_kv_heads * spec.head_size // MX_GROUP_SIZE for spec in mx_specs
        )
        for name in ("qsa_k_scale", "qsa_v_scale"):
            cursor = round_up(cursor, alignment)
            regions.append(SlabRegion(name, cursor, scale_page_bytes, num_blocks))
            cursor += scale_page_bytes * num_blocks
    # BF16 Union GBSA reads K/V directly from r0. A 64-byte skew on
    # alternate slots slows A5 loads. Align the slot tail once, keeping
    # the page pitches and intra-slot offsets used by KV transfer intact.
    slot_alignment = alignment if mx_specs else math.lcm(alignment, 128)
    slot_backing_size = round_up(cursor, slot_alignment)
    backing_size = slot_count * slot_backing_size
    private_qsa_regions: dict[str, SlabRegion] = {}
    for name, page_bytes in private_qsa_page_bytes.items():
        offset = round_up(backing_size, alignment)
        region = SlabRegion(name, offset, page_bytes, num_blocks)
        private_qsa_regions[name] = region
        backing_size = region.end
    layout = Qwen4KVCacheLayout(
        regions=tuple(regions),
        backing_size=backing_size,
        private_qsa_regions=private_qsa_regions,
        owners=tuple(owners),
        slot_count=slot_count,
        slot_backing_size=slot_backing_size,
        alignment=alignment,
        num_blocks=num_blocks,
    )

    assert layout.region("r1").offset + conv_bytes <= layout.region("r2").offset
    if replay_bytes:
        assert layout.region("r2").offset + max_ssm_bytes <= layout.region("r3").offset
        assert layout.region("r3").offset + replay_bytes <= state_stride
    assert layout.region("r4").offset >= state_stride * num_blocks
    assert layout.region("r2").offset + max_ssm_bytes <= state_stride
    assert layout.region("r5").offset >= layout.region("r4").end
    for region in layout.regions:
        assert region.offset % alignment == 0
        assert region.end <= slot_backing_size
    for owner in layout.owners:
        if owner.role in (HIDDEN, PLE):
            continue
        base, region = layout.owner_region(owner)
        assert base + region.end <= layout.backing_size
        dtypes = owner.spec.dtypes if isinstance(owner.spec, MambaSpec) else (owner.spec.dtype,)
        assert all(region.offset % get_dtype_size(dtype) == 0 for dtype in dtypes)
        if owner.role == QSA_MAIN:
            assert isinstance(owner.spec, FullAttentionSpec)
            assert _qsa_kv_bytes(owner.spec) <= region.page_size_bytes
    return layout


def make_slab_view(
    backing: torch.Tensor,
    *,
    dtype: torch.dtype,
    num_blocks: int,
    item_shape: tuple[int, ...],
    storage_offset: int,
    block_stride: int | None = None,
) -> torch.Tensor:
    """Create dense block contents with an explicit physical byte stride."""

    dtype_size = get_dtype_size(dtype)
    if storage_offset % dtype_size:
        raise ValueError("Slab cache offset must align to the view dtype")
    item_bytes = math.prod(item_shape) * dtype_size
    block_stride = item_bytes if block_stride is None else block_stride
    if block_stride < item_bytes or block_stride % dtype_size:
        raise ValueError("Slab block stride must fit one item and align to its dtype")
    required_bytes = (num_blocks - 1) * block_stride + item_bytes
    if storage_offset + required_bytes > backing.numel():
        raise ValueError("Slab cache view exceeds its backing allocation")
    inner_strides = tuple(math.prod(item_shape[index + 1 :]) for index in range(len(item_shape)))
    result = (
        backing[storage_offset : storage_offset + required_bytes]
        .view(dtype)
        .as_strided((num_blocks, *item_shape), (block_stride // dtype_size, *inner_strides))
    )
    return result


def use_hnd_kv_cache_layout(
    kv_cache_layout: Any = None,
    config: VllmConfig | None = None,
) -> bool:
    hnd_layouts = ("LBHNC", "HND", "BLHNC")
    if kv_cache_layout is not None:
        return getattr(kv_cache_layout, "name", kv_cache_layout) in hnd_layouts
    if config is None:
        config = get_current_vllm_config_or_none()
    if config is not None and getattr(config.cache_config, "kv_cache_layout", None) is not None:
        return config.cache_config.get_resolved_kv_cache_layout().name in hnd_layouts
    return envs_vllm.VLLM_KV_CACHE_LAYOUT in hnd_layouts


def make_qsa_kernel_page_cache(
    backing: torch.Tensor,
    *,
    dtype: torch.dtype,
    num_blocks: int,
    manager_block_size: int,
    kernel_block_size: int,
    num_kv_heads: int,
    head_size: int,
    head_size_v: int,
    storage_offset: int,
    block_stride: int,
    kv_cache_layout: Any = None,
    values_per_byte: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleave K/V per kernel page and expose two strided tensor views."""
    dtype_size = get_dtype_size(dtype)
    if manager_block_size % kernel_block_size or head_size != head_size_v or head_size % values_per_byte:
        raise ValueError("QSA kernel-page pools require equal, packable K/V widths and whole kernel pages")
    width = head_size // values_per_byte
    page_bytes = kernel_block_size * num_kv_heads * width * dtype_size
    pair_bytes = 2 * page_bytes
    kernel_pages = manager_block_size // kernel_block_size
    # Preserve the manager-page pitch shared by all owners in the slab.
    kernel_stride, remainder = divmod(block_stride, kernel_pages)
    stride_alignment = pair_bytes if values_per_byte == 1 else pair_bytes // kernel_block_size
    if remainder or kernel_stride < pair_bytes or kernel_stride % stride_alignment:
        raise ValueError("QSA manager page must contain aligned kernel K/V pairs")
    physical_page_count = num_blocks * kernel_pages
    use_hnd = use_hnd_kv_cache_layout(kv_cache_layout)
    key, value = (
        make_slab_view(
            backing,
            dtype=dtype,
            num_blocks=physical_page_count,
            item_shape=(num_kv_heads, kernel_block_size, width)
            if use_hnd
            else (kernel_block_size, num_kv_heads, width),
            storage_offset=storage_offset + offset,
            block_stride=kernel_stride,
        )
        for offset in (0, page_bytes)
    )
    return key, value


def make_qsa_int8_c8_kernel_page_cache(
    backing: torch.Tensor,
    *,
    spec: QSAInt8C8Spec,
    num_blocks: int,
    storage_offset: int,
    block_stride: int,
    kernel_block_size: int = GBSA_PAGE_SIZE,
    kv_cache_layout: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack INT8 K, INT8 V, and 4D HND FP32 K scales into each kernel page (A2/A3)."""
    if kernel_block_size <= 0:
        raise ValueError("QSA INT8 C8 kernel_block_size must be positive")
    kernel_pages = spec.block_size // kernel_block_size
    if not kernel_pages or spec.block_size % kernel_block_size or block_stride % kernel_pages:
        raise ValueError(f"QSA INT8 C8 manager pages must split into whole {kernel_block_size}-token pages")
    page_stride = block_stride // kernel_pages
    width = spec.head_size
    row_bytes = spec.num_kv_heads * width
    key_bytes = kernel_block_size * row_bytes
    scale_bytes = kernel_block_size * spec.num_kv_heads * INT8_C8_SCALE_BYTES
    if page_stride < 2 * key_bytes + scale_bytes or page_stride % row_bytes or page_stride % INT8_C8_SCALE_BYTES:
        raise ValueError("QSA INT8 C8 page stride must fit K, V and FP32 K scales and align to K/V row and FP32 widths")
    use_hnd = use_hnd_kv_cache_layout(kv_cache_layout)
    key, value = (
        make_slab_view(
            backing,
            dtype=torch.int8,
            num_blocks=num_blocks * kernel_pages,
            item_shape=(spec.num_kv_heads, kernel_block_size, width)
            if use_hnd
            else (kernel_block_size, spec.num_kv_heads, width),
            storage_offset=storage_offset + offset,
            block_stride=page_stride,
        )
        for offset in (0, key_bytes)
    )
    # Expose head-major FP32 K scales as a 4D HND view [pages, kv_heads, kernel_block_size, 1]
    # so Mooncake P2P KV transfer handles K scales natively with zero connector special cases.
    key_scales = make_slab_view(
        backing,
        dtype=torch.float32,
        num_blocks=num_blocks * kernel_pages,
        item_shape=(spec.num_kv_heads, kernel_block_size, 1),
        storage_offset=storage_offset + 2 * key_bytes,
        block_stride=page_stride,
    )
    return key, value, key_scales


def make_qsa_mxfp_scale_views(
    raw_slab: torch.Tensor,
    kv_cache_spec: FullAttentionSpec,
    qwen4_cache_layout: Qwen4KVCacheLayout,
    slot_offset: int,
    num_blocks: int,
    kernel_block_size: int,
    *,
    is_hnd: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create contiguous E8M0 K/V scale views for A5 MXFP QSA caches."""
    pages = num_blocks * kv_cache_spec.block_size // kernel_block_size
    scale_views = []
    for name, shape in (
        (
            "qsa_k_scale",
            (kernel_block_size, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size // 32),
        ),
        ("qsa_v_scale", (2, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size * 2)),
    ):
        scale_region = qwen4_cache_layout.region(name)
        scale_views.append(
            make_slab_view(
                raw_slab,
                dtype=torch.uint8,
                num_blocks=pages,
                item_shape=(shape[1], shape[0], shape[2]) if is_hnd else shape,
                storage_offset=slot_offset + scale_region.offset,
            )
        )
    return (scale_views[0], scale_views[1])


def make_qsa_indexer_views(
    raw_slab: torch.Tensor,
    kv_cache_spec: MLAAttentionSpec,
    num_view_blocks: int,
    storage_block_size: int,
    base_offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bind separate key and scale planes for either A5 quantized indexer format."""
    if kv_cache_spec.num_kv_heads != 1:
        raise ValueError("Quantized QSA indexer requires a single key head")
    width = kv_cache_spec.head_size
    scale_shape: tuple[int, ...]
    if width == INDEXER_MXFP4_PACKET_BYTES:
        key_width, key_dtype = INDEXER_MXFP4_KEY_BYTES, torch.uint8
        scale_shape = (INDEXER_MXFP4_SCALE_BYTES // MX_SCALE_PACK_SIZE, MX_SCALE_PACK_SIZE)
        scale_dtype = torch.float8_e8m0fnu
    elif width == INDEXER_HEAD_DIM + get_dtype_size(torch.float32):
        key_width, key_dtype = INDEXER_HEAD_DIM, torch.float8_e4m3fn
        scale_shape, scale_dtype = (1,), torch.float32
    else:
        raise ValueError(f"Unsupported quantized QSA indexer packet width {width}")
    key_bytes = storage_block_size * key_width
    scale_bytes = storage_block_size * math.prod(scale_shape) * get_dtype_size(scale_dtype)
    return (
        make_slab_view(
            raw_slab,
            dtype=key_dtype,
            num_blocks=num_view_blocks,
            item_shape=(storage_block_size, 1, key_width),
            storage_offset=base_offset,
            block_stride=key_bytes,
        ),
        make_slab_view(
            raw_slab,
            dtype=scale_dtype,
            num_blocks=num_view_blocks,
            item_shape=(storage_block_size, 1, *scale_shape),
            storage_offset=base_offset + num_view_blocks * key_bytes,
            block_stride=scale_bytes,
        ),
    )


def _prepare_qsa_composite_groups(
    kv_cache_spec: dict[str, KVCacheSpec],
) -> tuple[set[str], set[str], set[str]] | None:
    """Identify the three cache owners of every QSA source layer.

    The Qwen4 hybrid backing aliases main K/V and compressed-key pages by the
    same physical block ID, while the raw-key ring has one request-lifetime
    block.  Grouping must therefore express those lifetimes before the main
    block manager and admission planner see the specs.
    """

    raw = {
        name[: -len(".indexer.raw_key_cache")]: (name, spec)
        for name, spec in kv_cache_spec.items()
        if name.endswith(".indexer.raw_key_cache") and isinstance(spec, CircularBufferSpec)
    }
    if not raw:
        return None
    all_main = {
        name[: -len(".attn")]: (name, spec)
        for name, spec in kv_cache_spec.items()
        if name.endswith(".attn") and isinstance(spec, FullAttentionSpec) and not isinstance(spec, MLAAttentionSpec)
    }
    all_compressed = {
        name[: -len(".indexer.compressed_key_cache")]: (name, spec)
        for name, spec in kv_cache_spec.items()
        if name.endswith(".indexer.compressed_key_cache")
        and isinstance(spec, MLAAttentionSpec)
        and get_kv_cache_compression_ratio(spec) > 1
    }
    missing_main = set(raw) - set(all_main)
    missing_compressed = set(raw) - set(all_compressed)
    if missing_main or missing_compressed:
        raise ValueError(
            "QSA raw cache owners must have matching main/compressed owners: "
            f"missing_main={sorted(missing_main)}, "
            f"missing_compressed={sorted(missing_compressed)}"
        )
    main = {source: all_main[source] for source in raw}
    compressed = {source: all_compressed[source] for source in raw}
    if not any(isinstance(spec, MambaSpec) and len(spec.shapes) in (2, 3) for spec in kv_cache_spec.values()):
        raise ValueError("Qwen4 QSA cache layout requires GDN state specs")

    main_names: set[str] = set()
    compressed_names: set[str] = set()
    raw_names: set[str] = set()
    for source in sorted(main):
        main_name, main_spec = main[source]
        compressed_name, compressed_spec = compressed[source]
        raw_name, raw_spec = raw[source]
        assert isinstance(main_spec, FullAttentionSpec)
        assert isinstance(compressed_spec, MLAAttentionSpec)
        assert isinstance(raw_spec, CircularBufferSpec)
        ratio = get_kv_cache_compression_ratio(compressed_spec)
        if main_spec.block_size != compressed_spec.block_size:
            raise ValueError(
                f"{main_name} block_size={main_spec.block_size} does not match "
                f"{compressed_name} block_size={compressed_spec.block_size}"
            )
        if main_spec.block_size % 128 or main_spec.block_size % ratio:
            raise ValueError(
                f"QSA block_size={main_spec.block_size} violates kernel/compression alignment (ratio={ratio})"
            )
        if raw_spec.block_size % ratio:
            raise ValueError(
                f"{raw_name} capacity={raw_spec.block_size} is not compression-ratio aligned (ratio={ratio})"
            )
        main_names.add(main_name)
        compressed_names.add(compressed_name)
        raw_names.add(raw_name)
    return main_names, compressed_names, raw_names


def _merge_qsa_composite_groups(
    groups: list[KVCacheGroupSpec],
    kv_cache_spec: dict[str, KVCacheSpec],
    main_names: set[str],
    compressed_names: set[str],
    raw_names: set[str],
) -> list[KVCacheGroupSpec]:
    """Give QSA aliases the block-table lifetimes their backing requires."""

    def merge_owners(
        current: list[KVCacheGroupSpec],
        owner_names: set[str],
        description: str,
        ordered_names: list[str] | None = None,
    ) -> list[KVCacheGroupSpec]:
        consumed: list[int] = []
        eagle = False
        for index, group in enumerate(current):
            members = set(group.layer_names)
            if not members & owner_names:
                continue
            if not members <= owner_names:
                raise ValueError(f"QSA {description} owners were mixed with another cache role")
            consumed.append(index)
            eagle = eagle or group.is_eagle_group
        if not consumed:
            raise ValueError(f"QSA {description} owners were not grouped")
        covered = set().union(*(set(current[index].layer_names) for index in consumed))
        if covered != owner_names:
            raise ValueError(f"QSA {description} grouping lost cache owners")
        ordered = ordered_names or [name for name in kv_cache_spec if name in owner_names]
        if set(ordered) != owner_names or len(ordered) != len(owner_names):
            raise ValueError(f"QSA {description} owner order does not match its cache owners")
        uniform = UniformTypeKVCacheSpecs.from_specs({name: kv_cache_spec[name] for name in ordered})
        if uniform is None:
            raise ValueError(f"QSA {description} owners do not have one lifetime")
        merged = KVCacheGroupSpec(
            ordered,
            uniform,
            is_eagle_group=eagle,
        )
        first = min(consumed)
        return [
            merged if index == first else group
            for index, group in enumerate(current)
            if index == first or index not in consumed
        ]

    result = merge_owners(
        groups,
        main_names | compressed_names,
        "main/compressed",
        [name for name in kv_cache_spec if name in main_names]
        + [name for name in kv_cache_spec if name in compressed_names],
    )
    return merge_owners(result, raw_names, "raw circular")


def _merge_mamba_state_groups(
    groups: list[KVCacheGroupSpec],
    slot_count: int,
) -> list[KVCacheGroupSpec]:
    """Pack compatible state layers into groups bounded by the QSA slot count.

    Each group gets a separate scheduler block table and reuses slot ordinals.
    Geometry and draft/target boundaries remain separate allocation domains.
    """
    buckets: dict[tuple, list[tuple[int, str, MambaSpec]]] = {}
    for index, group in enumerate(groups):
        spec = group.kv_cache_spec
        layer_specs = (
            spec.kv_cache_specs
            if isinstance(spec, UniformTypeKVCacheSpecs)
            else {name: spec for name in group.layer_names}
        )
        if not all(isinstance(member, MambaSpec) for member in layer_specs.values()):
            continue
        for name, member in layer_specs.items():
            key = (member, group.is_eagle_group)
            buckets.setdefault(key, []).append((index, name, member))
    replacements: dict[int, list[KVCacheGroupSpec]] = {}
    drop: set[int] = set()
    for members in buckets.values():
        first = members[0][0]
        drop.update(index for index, _, _ in members)
        # Interleave layers in model order while keeping each group within the slot limit.
        members.sort(key=lambda member: _owner_sort_key(member[1]))
        num_groups = cdiv(len(members), slot_count)
        for i in range(num_groups):
            chunk = members[i::num_groups]
            specs = {name: spec for _, name, spec in chunk}
            uniform = UniformTypeKVCacheSpecs.from_specs(specs)
            assert uniform is not None
            replacements.setdefault(first, []).append(
                KVCacheGroupSpec(
                    list(specs),
                    chunk[0][2] if len(chunk) == 1 else uniform,
                    is_eagle_group=groups[first].is_eagle_group,
                )
            )
    result: list[KVCacheGroupSpec] = []
    for index, group in enumerate(groups):
        result.extend(replacements.get(index, []))
        if index not in drop:
            result.append(group)
    return result


def _private_page_bytes(owner: CacheOwner) -> int:
    # PLE has one dense state bank, independent of QSA slot count and page padding.
    return owner.spec.real_page_size_bytes if owner.role == PLE else owner.spec.page_size_bytes


def is_qsa_hisparse_enabled(vllm_config: VllmConfig) -> bool:
    """Return whether HiSparse is enabled for Qwen4Exp (Qwen3.8-Flash-Next)."""
    if vllm_config.attention_config.hisparse_config is None:
        return False
    model_config = vllm_config.model_config
    return model_config is not None and model_config.hf_config.model_type == "qwen4_exp"


def align_qsa_indexer_pages(configs: dict[str, KVCacheLayerConfig]) -> dict[str, KVCacheLayerConfig]:
    """Size Core's shared indexer stride for both quantized and BF16 draft pages."""
    from vllm.v1.kv_cache_interface import SparseCacheRole

    indexers = {
        name: config.spec
        for name, config in configs.items()
        if isinstance(config.spec, MLAAttentionSpec) and config.spec.cache_role is SparseCacheRole.INDEXER
    }
    widths = {spec.page_size_bytes for spec in indexers.values()}
    if len(widths) < 2:
        return configs

    # Core sizes a uniform slot from the mean page size before spreading
    # indexers over a device block. Pad only the planning inputs so the slot
    # fits the widest layer without changing its logical rows or dtype.
    width = max(widths)
    return configs | {
        name: replace(configs[name], spec=replace(spec, page_size_padded=width))
        for name, spec in indexers.items()
        if spec.page_size_bytes < width
    }


def qsa_resident_max_len(vllm_config: VllmConfig) -> int | None:
    """Opt in only when every KV row is generated locally, including the prompt."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    limit = extra.get("qsa_resident_max_len")
    if limit is None:
        return None
    if transfer.kv_connector != "HiSparseConnector" or transfer.kv_role != "kv_consumer":
        raise ValueError("Resident QSA requires standalone Decode HiSparseConnector without imported KV")
    if vllm_config.cache_config.enable_prefix_caching:
        raise ValueError("Resident QSA requires local prefill without prefix caching")
    if type(limit) is not int or limit <= 0 or limit != vllm_config.model_config.max_model_len:
        raise ValueError("qsa_resident_max_len must match the positive max_model_len")
    return limit


QSA_COLD_PAGES_PER_BLOCK = 6


def qsa_resident_packing(vllm_config: VllmConfig) -> int:
    """Number of resident 128-token pages charged to one device block."""
    cache = getattr(vllm_config, "cache_config", None)
    return 2 if getattr(cache, "cache_dtype", None) == "mxfp4" and qsa_resident_max_len(vllm_config) else 1


def qsa_cold_range(vllm_config: VllmConfig) -> tuple[int, int]:
    """Half-open interval of logical 128-token pages backed by Host KV."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    if "qsa_cold_pages" not in extra and "qsa_cold_start" not in extra:
        return 0, 0
    limit = qsa_resident_max_len(vllm_config)
    if limit is None:
        raise ValueError("QSA cold pages require qsa_resident_max_len")
    start = extra.get("qsa_cold_start", 64)
    pages = extra.get("qsa_cold_pages")
    if type(start) is not int or start < 0:
        raise ValueError("qsa_cold_start must be a nonnegative page index")
    if type(pages) is not int or pages <= 0 or pages % QSA_COLD_PAGES_PER_BLOCK:
        raise ValueError("qsa_cold_pages must be a positive multiple of 6")
    if start % qsa_resident_packing(vllm_config):
        raise ValueError("QSA cold range must start on a packed device block boundary")
    end = start + pages
    if end >= limit // GBSA_PAGE_SIZE:
        raise ValueError("QSA cold range must leave at least one full resident tail page")
    return start, end


def qsa_lru_groups(vllm_config: VllmConfig) -> int:
    """Per-request, per-layer capacity. Use only the existing cold HMA blocks."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    extra = getattr(transfer, "kv_connector_extra_config", None) or {}
    capacity = extra.get("qsa_lru_groups", 0)
    if type(capacity) is not int or capacity < 0 or capacity > 2048 or capacity % 32:
        raise ValueError("qsa_lru_groups must be a multiple of 32 between 0 and 2048")
    if capacity:
        start, end = qsa_cold_range(vllm_config)
        # Even a disjoint MTP2 selection must fit without overwriting hits.
        slots = (end - start) // QSA_COLD_PAGES_PER_BLOCK * 32
        if slots < max(capacity, 3 * 515) or (end - start) * 32 >= 1 << 19:
            raise ValueError("qsa_lru_groups needs enough cold pages for the cache and one MTP2 step")
    return capacity


def validate_qsa_c8_hisparse_transfer(vllm_config: VllmConfig) -> None:
    """C8 QSA can import its Host Source only through the Decode-side Pull adapter."""
    qsa_cold_range(vllm_config)
    qsa_lru_groups(vllm_config)
    if qsa_resident_max_len(vllm_config) is not None:
        return
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    if transfer is not None and transfer.kv_connector == "MultiConnector" and transfer.kv_role == "kv_consumer":
        children = transfer.kv_connector_extra_config.get("connectors", ())
        consumer = {child.get("kv_connector"): child for child in children if child.get("kv_role") == "kv_consumer"}
        mooncake = consumer.get("MooncakeConnectorV2", {}).get("kv_connector_extra_config") or {}
        if (
            "HiSparseConnector" in consumer
            and mooncake.get("transfer_backend") == "memfabric"
            and not mooncake.get("use_layerwise", False)
        ):
            return
    raise NotImplementedError(
        "QSA HiSparse requires BF16 KV outside Decode-side Mooncake MemFabric Pull. "
        "For C8, configure a kv_consumer MultiConnector with HiSparseConnector and "
        "MooncakeConnectorV2 using transfer_backend='memfabric' without layerwise transfer."
    )


def get_qwen4_exp_pool_bytes_per_block(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> int | None:
    """Charge shared slots once, plus one private bank per PLE/hidden owner."""
    layout = build_qwen4_kv_cache_layout(kv_cache_groups, num_blocks=1)
    if layout is None:
        return None
    private_bytes = sum(_private_page_bytes(owner) for owner in layout.owners if owner.role in (HIDDEN, PLE))
    return layout.backing_size + private_bytes


def get_qwen4_exp_kv_cache_groups(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheSpec],
    get_default_groups: Callable[[VllmConfig, dict[str, KVCacheSpec]], list[KVCacheGroupSpec]],
) -> list[KVCacheGroupSpec] | None:
    """Build model-specific alias lifetimes on top of upstream grouping."""
    owners = _prepare_qsa_composite_groups(kv_cache_spec)
    if owners is None:
        return None
    # Platform._align_hybrid_block_size only aligns the main FullAttentionSpec
    # with MambaSpec. Upstream QSA side caches (CircularBufferSpec and
    # QSACompressedKeyCache's MLAAttentionSpec) remain smaller than
    # mamba_page_size; pad them here before upstream get_default_groups runs
    # unify_kv_cache_spec_page_size (which rejects non-divisible MLA padding
    # with NotImplementedError and would scale a circular buffer's block_size).
    # No-op when specs are already padded.
    mamba_page_size = max(
        (spec.page_size_bytes for spec in kv_cache_spec.values() if isinstance(spec, MambaSpec)),
        default=0,
    )
    aligned_specs = {
        name: (
            replace(spec, page_size_padded=mamba_page_size)
            if isinstance(spec, AttentionSpec) and spec.page_size_bytes < mamba_page_size
            else spec
        )
        for name, spec in kv_cache_spec.items()
    }
    groups = get_default_groups(vllm_config, aligned_specs)
    groups = _merge_qsa_composite_groups(groups, aligned_specs, *owners)
    groups = _merge_mamba_state_groups(groups, len(owners[0]))
    logger.info(
        "Using Qwen4 cache grouping: %d main/compressed owners, %d raw circular owners, %d total cache groups",
        len(owners[0]) + len(owners[1]),
        len(owners[2]),
        len(groups),
    )
    return groups


def get_qwen4_exp_kv_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    available_memory: int,
    *,
    num_blocks: int | None = None,
) -> KVCacheConfig | None:
    """Plan state slabs and block-packed K/V-or-SSM pages per ordinal slot.

    The main descriptor API cannot express that one logical QSA/GDN owner has
    two disjoint physical regions.  Descriptors therefore publish the anchor
    region and shared backing geometry; the Ascend runner reconstructs every
    role from the same capability-derived layout.  Different cache groups
    deliberately alias the same allocation because a physical block ID is
    owned by only one group at a time.
    """
    probe = build_qwen4_kv_cache_layout(
        kv_cache_groups,
        num_blocks=1,
    )
    if probe is None:
        return None

    private_owners = [owner for owner in probe.owners if owner.role in (HIDDEN, PLE)]
    private_bytes_per_block = sum(_private_page_bytes(owner) for owner in private_owners)
    slab_bytes_per_block = probe.slot_backing_size
    bytes_per_block = probe.backing_size + private_bytes_per_block
    candidate = available_memory // bytes_per_block if num_blocks is None else 0
    while candidate > 0:
        candidate_layout = build_qwen4_kv_cache_layout(
            kv_cache_groups,
            num_blocks=candidate,
        )
        assert candidate_layout is not None
        required = candidate_layout.backing_size + private_bytes_per_block * candidate
        if required <= available_memory:
            break
        candidate -= 1
    if num_blocks is None:
        num_blocks = may_override_num_blocks(vllm_config, candidate)
    layout = build_qwen4_kv_cache_layout(
        kv_cache_groups,
        num_blocks=num_blocks,
    )
    assert layout is not None
    logger.info_once(
        "Qwen4 cache pool: %d blocks, slot bytes per block %d, pool block %d bytes, available %d bytes",
        num_blocks,
        slab_bytes_per_block,
        bytes_per_block,
        available_memory,
    )

    tensors: list[KVCacheTensor] = []
    for role in (QSA_MAIN, QSA_RAW, QSA_COMPRESSED, GDN):
        owners_by_group: dict[tuple[int, str], list[CacheOwner]] = {}
        for owner in layout.owners:
            if owner.role == role:
                _, region = layout.owner_region(owner)
                owners_by_group.setdefault((owner.group_id, region.name), []).append(owner)
        for group_owners in owners_by_group.values():
            owners = sorted(group_owners, key=lambda owner: owner.slot)
            for _, members in groupby(
                enumerate(owners),
                key=lambda item: item[1].slot - item[0],
            ):
                component_owners = [owner for _, owner in members]
                base, region = layout.owner_region(component_owners[0])
                tensors.append(
                    KVCacheTensor(
                        size=layout.backing_size,
                        layers=[owner.layer_name for owner in component_owners],
                        layer_stride=layout.slot_backing_size,
                        block_stride=region.block_stride,
                        offset=base + region.offset,
                    )
                )
    tensors.extend(
        KVCacheTensor(
            size=_private_page_bytes(owner) * num_blocks,
            layers=[owner.layer_name],
            layer_stride=_private_page_bytes(owner) * num_blocks,
            block_stride=_private_page_bytes(owner),
            offset=0,
        )
        for owner in private_owners
    )

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=(vllm_config.cache_config.prefix_cache_retention_interval),
    )


__all__ = [
    "GDN",
    "HIDDEN",
    "PLE",
    "QSAInt8C8Spec",
    "QSAMXFP4Spec",
    "QSAMXFP8Spec",
    "QSA_COMPRESSED",
    "QSA_MAIN",
    "QSA_RAW",
    "Qwen4KVCacheLayout",
    "build_qwen4_kv_cache_layout",
    "get_qwen4_exp_kv_cache_config",
    "get_qwen4_exp_kv_cache_groups",
    "get_qwen4_exp_pool_bytes_per_block",
    "make_qsa_indexer_views",
    "make_qsa_int8_c8_kernel_page_cache",
    "make_qsa_kernel_page_cache",
    "make_qsa_mxfp_scale_views",
    "make_slab_view",
]
