"""QSA hybrid cache storage."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final

import regex as re
import torch
import vllm.v1.kv_cache_interface as kvi
from vllm import envs as envs_vllm
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.logger import logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheBlockSpan,
    KVCacheConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.attention.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
)
from vllm_ascend.attention.kv_cache_interface import (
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
from vllm_ascend.models.qwen4_exp.qsa_quantization import INDEXER_HEAD_DIM
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_PAGE_SIZE,
    INDEXER_MXFP4_KEY_BYTES,
    INDEXER_MXFP4_SCALE_BYTES,
    MX_GROUP_SIZE,
    MX_SCALE_PACK_SIZE,
)

QSA_INDEXER_KERNEL_BLOCK_SIZE = 512
QSA_MAIN: Final = "qsa_main"
QSA_RAW: Final = "qsa_raw"
QSA_COMPRESSED: Final = "qsa_compressed"
GDN: Final = "gdn"
PLE: Final = "ple"
HIDDEN: Final = "hidden"
QSA_SCALE_SUFFIXES = (".attn.k_scale", ".attn.v_scale", ".indexer.compressed_key_cache.scale")


def is_qwen4_exp_model(vllm_config: VllmConfig) -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    model_type = getattr(getattr(model_config, "hf_text_config", None), "model_type", None)
    return model_type in QWEN4_EXP_MODEL_TYPES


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
    if layer_name.endswith(_QSA_ROLE_SUFFIXES[QSA_RAW]) and isinstance(spec, CircularBufferSpec):
        return QSA_RAW
    if (
        layer_name.endswith(_QSA_ROLE_SUFFIXES[QSA_COMPRESSED])
        and isinstance(spec, MLAAttentionSpec)
        and get_kv_cache_compression_ratio(spec) > 1
    ):
        return QSA_COMPRESSED
    if is_draft and isinstance(spec, AttentionSpec):
        return DRAFT
    if (
        layer_name.endswith(_QSA_ROLE_SUFFIXES[QSA_MAIN])
        and isinstance(spec, FullAttentionSpec)
        and not isinstance(spec, MLAAttentionSpec)
    ):
        return QSA_MAIN
    if isinstance(spec, MambaSpec):
        if len(spec.shapes) in (2, 3):
            return GDN
        if len(spec.shapes) == 1:
            return PLE
    return None


def is_qwen4_exp_kv_cache_groups(kv_cache_groups: list[KVCacheGroupSpec]) -> bool:
    """Return True when the groups belong to a Qwen4 QSA hybrid cache layout."""
    return any(
        _classify_spec(layer_name, spec) == QSA_RAW
        for group in kv_cache_groups
        for layer_name, spec in get_group_layer_layouts(group).items()
    )


def _qsa_source_name(layer_name: str, role: str) -> str:
    suffix = _QSA_ROLE_SUFFIXES[role]
    if not layer_name.endswith(suffix):
        raise ValueError(f"Invalid {role} owner name: {layer_name}")
    return layer_name[: -len(suffix)]


def _layer_sort_key(layer_name: str) -> tuple[int, str]:
    matches = _LAYER_INDEX_RE.findall(layer_name)
    if not matches:
        raise ValueError(f"Cannot derive source layer index from {layer_name}")
    return int(matches[-1]), layer_name


def _owner_sort_key(layer_name: str) -> tuple[int, str]:
    matches = _LAYER_INDEX_RE.findall(layer_name)
    return (int(matches[-1]) if matches else 1 << 30, layer_name)


@dataclass(frozen=True)
class _Qwen4RoleMembers:
    role_members: dict[str, list[tuple[str, KVCacheSpec]]]
    owner_group_ids: dict[str, int]


def _qsa_kv_bytes(spec: FullAttentionSpec, tokens: int | None = None) -> int:
    """Combined K/V storage, including inline INT8 scales but excluding separate MX scales."""
    tokens_heads = (spec.block_size if tokens is None else tokens) * spec.num_kv_heads
    if isinstance(spec, QSAInt8C8Spec):
        return 2 * tokens_heads * spec.storage_head_size
    packing = spec.values_per_byte if isinstance(spec, QSAMXSpec) else 1
    return tokens_heads * (spec.head_size // packing + spec.head_size_v // packing) * get_dtype_size(spec.dtype)


def _real_page_size_bytes(spec: KVCacheSpec) -> int:
    if isinstance(spec, MLAAttentionSpec) and spec.dtype == torch.uint8:
        # The indexer bank includes both the key and its scale plane.
        return spec.num_states * spec.head_size
    return int(getattr(spec, "real_page_size_bytes", spec.page_size_bytes))


def build_qwen4_kv_cache_layout(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> _Qwen4RoleMembers | None:
    """Classify and validate Qwen4 cache owners without legacy slab sizing."""
    role_members: dict[str, list[tuple[str, KVCacheSpec]]] = {
        QSA_MAIN: [],
        QSA_RAW: [],
        QSA_COMPRESSED: [],
        GDN: [],
        PLE: [],
        HIDDEN: [],
        DRAFT: [],
    }
    owner_group_ids: dict[str, int] = {}
    unknown: list[tuple[str, KVCacheSpec]] = []
    raw_suffix = _QSA_ROLE_SUFFIXES[QSA_RAW]
    raw_qsa_sources = {
        name[: -len(raw_suffix)] for group in kv_cache_groups for name in group.layer_names if name.endswith(raw_suffix)
    }
    qsa_owner_names = {f"{source}{suffix}" for source in raw_qsa_sources for suffix in _QSA_ROLE_SUFFIXES.values()}
    missing_member_specs: list[str] = []
    for group_id, group in enumerate(kv_cache_groups):
        is_draft = getattr(group, "is_eagle_group", False)
        manager_config = getattr(group, "manager_config", None)
        is_dflash_window = False
        if manager_config is not None:
            # Native groups retain the draft allocation policy, rather than
            # the legacy group-level EAGLE flag.
            from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

            is_dflash_window = issubclass(manager_config.manager_cls, DFlashSlidingWindowManager)
        group_spec = getattr(group, "kv_cache_spec", None)
        missing = (
            set(group.layer_names) - group_spec.kv_cache_specs.keys()
            if isinstance(group_spec, UniformTypeKVCacheSpecs)
            else set()
        )
        missing_member_specs.extend(sorted(missing))
        for layer_name, spec in get_group_layer_layouts(group, excluded_layers=missing).items():
            if layer_name.endswith(QSA_SCALE_SUFFIXES):
                continue
            owner_group_ids[layer_name] = group_id
            if is_dflash_window and type(spec) is AttentionSpec:
                role: str | None = DRAFT
            else:
                role = _classify_spec(
                    layer_name,
                    spec,
                    (is_draft or is_dflash_window or getattr(spec, "is_draft", False))
                    and layer_name not in qsa_owner_names,
                )
            if role is None:
                unknown.append((layer_name, spec))
            else:
                role_members[role].append((layer_name, spec))

    if not role_members[QSA_RAW]:
        return None
    if missing_member_specs:
        raise ValueError(f"Qwen4 QSA hybrid cache layout has group members without cache specs: {missing_member_specs}")
    # GDN and PLE are stage-local and allocated only where present. The
    # QSA owners, on the other hand, must form complete per-layer triples.
    required = (QSA_MAIN, QSA_RAW, QSA_COMPRESSED)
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
    for role in (GDN, PLE, HIDDEN, DRAFT):
        role_members[role].sort(key=lambda item: _owner_sort_key(item[0]))

    for source in qsa_sources:
        main_name, main_spec = qsa_by_role[QSA_MAIN][source]
        compressed_name, compressed_spec = qsa_by_role[QSA_COMPRESSED][source]
        raw_name, raw_spec = qsa_by_role[QSA_RAW][source]
        assert isinstance(main_spec, FullAttentionSpec)
        assert isinstance(compressed_spec, MLAAttentionSpec)
        assert isinstance(raw_spec, CircularBufferSpec)
        if main_spec.block_size % GBSA_PAGE_SIZE:
            raise ValueError(f"{main_name} block_size={main_spec.block_size} must be a multiple of {GBSA_PAGE_SIZE}")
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


def qsa_page_views(page, spans, blocks):
    """The bound page starts at the first span, including any pool prefix."""
    raw = page.view(torch.int8)
    base = raw.storage_offset() - spans[0].offset
    return tuple(raw.as_strided((blocks, s.length), (s.block_stride, 1), base + s.offset) for s in spans)


def qsa_cache_views(page, spec, components, kv_cache_layout):
    blocks = components[0].shape[0]
    backing = components[0].view(-1)
    kernel_block_size = spec.block_size * blocks // page.shape[0]
    if isinstance(spec, QSAInt8C8Spec):
        return make_qsa_int8_c8_kernel_page_cache(
            backing,
            spec=spec,
            num_blocks=blocks,
            storage_offset=0,
            block_stride=components[0].stride(0),
            kernel_block_size=kernel_block_size,
            kv_cache_layout=kv_cache_layout,
        )
    views = make_qsa_kernel_page_cache(
        backing,
        dtype=torch.float8_e4m3fn if isinstance(spec, QSAMXFP8Spec) else spec.dtype,
        num_blocks=blocks,
        manager_block_size=spec.block_size,
        kernel_block_size=kernel_block_size,
        num_kv_heads=spec.num_kv_heads,
        head_size=spec.head_size,
        head_size_v=spec.head_size_v,
        storage_offset=0,
        block_stride=components[0].stride(0),
        kv_cache_layout=kv_cache_layout,
        values_per_byte=spec.values_per_byte if isinstance(spec, QSAMXSpec) else 1,
    )
    if not isinstance(spec, QSAMXSpec):
        return views
    k_shape = (kernel_block_size, spec.num_kv_heads, spec.head_size // 32)
    v_shape = (2, spec.num_kv_heads, spec.head_size * 2)
    if use_hnd_kv_cache_layout(kv_cache_layout):
        k_shape = (k_shape[1], k_shape[0], k_shape[2])
        v_shape = (v_shape[1], v_shape[0], v_shape[2])
    return (
        *views,
        components[1].view(torch.uint8).view(-1, *k_shape),
        components[2].view(torch.uint8).view(-1, *v_shape),
    )


def make_qsa_indexer_views(page, components):
    num_view_blocks, heads, storage_block_size, width = page.shape
    if heads != 1:
        raise ValueError("Quantized QSA indexer requires a single key head")
    scale_shape: tuple[int, ...]
    if width == INDEXER_MXFP4_KEY_BYTES:
        key_width, key_dtype = INDEXER_MXFP4_KEY_BYTES, torch.uint8
        scale_shape = (INDEXER_MXFP4_SCALE_BYTES // MX_SCALE_PACK_SIZE, MX_SCALE_PACK_SIZE)
        scale_dtype = torch.float8_e8m0fnu
    elif width == INDEXER_HEAD_DIM:
        key_width, key_dtype = INDEXER_HEAD_DIM, torch.float8_e4m3fn
        scale_shape, scale_dtype = (1,), torch.float32
    else:
        raise ValueError(f"Unsupported quantized QSA indexer packet width {width}")
    return (
        components[0].view(key_dtype).view(num_view_blocks, storage_block_size, 1, key_width),
        components[1].view(scale_dtype).view(num_view_blocks, storage_block_size, 1, *scale_shape),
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
        _qsa_source_name(name, QSA_RAW): (name, spec)
        for name, spec in kv_cache_spec.items()
        if _classify_spec(name, spec) == QSA_RAW
    }
    if not raw:
        return None
    all_main = {
        _qsa_source_name(name, QSA_MAIN): (name, spec)
        for name, spec in kv_cache_spec.items()
        if _classify_spec(name, spec) == QSA_MAIN
    }
    all_compressed = {
        _qsa_source_name(name, QSA_COMPRESSED): (name, spec)
        for name, spec in kv_cache_spec.items()
        if _classify_spec(name, spec) == QSA_COMPRESSED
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
        if main_spec.block_size % GBSA_PAGE_SIZE or main_spec.block_size % ratio:
            raise ValueError(
                f"QSA block_size={main_spec.block_size} violates kernel/compression alignment (ratio={ratio})"
            )
        if raw_spec.block_size % ratio:
            raise ValueError(
                f"{raw_name} capacity={raw_spec.block_size} is not compression-ratio aligned (ratio={ratio})"
            )
        main_names.add(main_name)
        compressed_names.add(compressed_name)
        compressed_names.update(source + suffix for suffix in QSA_SCALE_SUFFIXES if source + suffix in kv_cache_spec)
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


def _get_qwen4_exp_cache_slots(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> list[tuple[int, list[str]]]:
    collected = _collect_qwen4_role_members(kv_cache_groups)
    if collected is None:
        return []

    role_members = collected.role_members
    owner_group_ids = collected.owner_group_ids
    slots: list[tuple[int, list[str]]] = []
    shared_slots: list[tuple[int, list[str], set[int]]] = []
    for layer_name, spec in role_members[QSA_MAIN]:
        names = [layer_name]
        slots.append((spec.page_size_bytes, names))
        # QSA main pages (BF16, INT8, MXFP8, MXFP4) are block-packed per kernel
        # page with 512-byte-aligned strides, so disjoint GDN scheduler groups
        # can overlay their block-strided state pages onto the same slots.
        shared_slots.append((spec.page_size_bytes, names, {owner_group_ids[layer_name]}))
    shared_slots.sort(key=lambda slot: slot[0])
    max_qsa_main_stride = max((stride for stride, _, _ in shared_slots), default=0)
    private_gdn_pages: list[int] = []
    for layer_name, spec in role_members[GDN]:
        assert isinstance(spec, MambaSpec)
        page_size = spec.page_size_bytes
        group_id = owner_group_ids[layer_name]
        alignment = math.lcm(*(get_dtype_size(dtype) for dtype in spec.dtypes))
        # Each scheduler group may use a slot once. Other groups can reuse
        # its pages because live manager block IDs belong to just one group.
        for stride, names, groups in shared_slots:
            if page_size <= stride and stride % alignment == 0 and group_id not in groups:
                names.append(layer_name)
                groups.add(group_id)
                break
        else:
            # Heterogeneous or quantized layouts, small block sizes and PP
            # stages with more state layers than QSA slots allocate a GDN slot
            # in the same backing and register it in shared_slots so disjoint
            # GDN scheduler groups can still overlay with each other.
            names = [layer_name]
            slots.append((page_size, names))
            shared_slots.append((page_size, names, {group_id}))
            shared_slots.sort(key=lambda slot: slot[0])
            private_gdn_pages.append(page_size)
    if private_gdn_pages:
        logger.warning_once(
            "Qwen4 cache planner could not overlay %d GDN state layer(s) onto QSA main slots "
            "(largest GDN page %d bytes, largest QSA main page %d bytes). They use private "
            "slots in the shared backing, which increases the bytes per cache block. Check "
            "the block size and KV cache dtype if this is unexpected.",
            len(private_gdn_pages),
            max(private_gdn_pages),
            max_qsa_main_stride,
        )
    for role in (QSA_RAW, QSA_COMPRESSED, PLE, HIDDEN, DRAFT):
        for layer_name, spec in role_members[role]:
            slots.append((spec.page_size_bytes, [layer_name]))
    return slots


def is_qsa_hisparse_enabled(vllm_config: VllmConfig) -> bool:
    """Return whether HiSparse is enabled for Qwen4Exp (Qwen3.8-Flash-Next)."""
    if vllm_config.attention_config.hisparse_config is None:
        return False
    model_config = vllm_config.model_config
    return model_config is not None and model_config.hf_config.model_type == "qwen4_exp"


def get_qwen4_exp_pool_bytes_per_block(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> int | None:
    """Charge each shared slot and each private bank once."""
    slots = _get_qwen4_exp_cache_slots(kv_cache_groups)
    return sum(round_up(page_size, _CACHE_BANK_ALIGNMENT) for page_size, _ in slots) or None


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
    # QSACompressedKeyCache's MLAAttentionSpec) and quantized MX/GDN layers can
    # be smaller than a skipped BF16 target layer; temporarily pad each bucket
    # to its largest page size before upstream get_default_groups runs
    # unify_kv_cache_spec_page_size (which rejects non-divisible MLA padding
    # with NotImplementedError and would scale a circular buffer's block_size),
    # then restore compact specs below.
    def _align_bucket(bucket: dict[str, KVCacheSpec]) -> dict[str, KVCacheSpec]:
        max_page_size = max(
            (spec.page_size_bytes for spec in bucket.values() if isinstance(spec, (AttentionSpec, MambaSpec))),
            default=0,
        )
        return {
            name: (
                replace(spec, page_size_padded=max_page_size)
                if isinstance(spec, (AttentionSpec, MambaSpec)) and spec.page_size_bytes < max_page_size
                else spec
            )
            for name, spec in bucket.items()
        }

    compact_specs = kv_cache_spec.copy()
    strip_padding = is_qwen4_exp_model(vllm_config)
    if strip_padding:
        # Keep QSA kernel pages, raw rings, and Mamba (GDN/PLE) specs compact
        # so GDN overlays onto QSA main slots whenever its real page fits.
        qsa_names = set.union(*owners)
        for name, spec in list(compact_specs.items()):
            if name not in qsa_names and _classify_spec(name, spec, getattr(spec, "is_draft", False)) not in (
                PLE,
                GDN,
                DRAFT,
            ):
                continue
            assert isinstance(spec, (AttentionSpec, MambaSpec))
            if spec.page_size_padded is not None:
                compact_specs[name] = replace(spec, page_size_padded=None)
    draft_specs = {name: spec for name, spec in kv_cache_spec.items() if getattr(spec, "is_draft", False)}
    target_specs = {name: spec for name, spec in kv_cache_spec.items() if name not in draft_specs}
    groups = get_default_groups(vllm_config, _align_bucket(target_specs))
    if draft_specs:
        groups.extend(get_default_groups(vllm_config, _align_bucket(draft_specs)))
    if strip_padding:
        unpadded_groups: list[KVCacheGroupSpec] = []
        for group in groups:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                updated = {name: compact_specs.get(name, member) for name, member in spec.kv_cache_specs.items()}
                uniform = UniformTypeKVCacheSpecs.from_specs(updated)
                unpadded_groups.append(replace(group, kv_cache_spec=uniform or spec))
            else:
                compact = compact_specs.get(group.layer_names[0], spec)
                unpadded_groups.append(replace(group, kv_cache_spec=compact))
        groups = unpadded_groups
    groups = _merge_qsa_composite_groups(groups, compact_specs, *owners)
    groups = _merge_mamba_state_groups(groups, len(owners[0]))
    logger.info(
        "Using Qwen4 cache grouping: %d main/compressed owners, %d raw circular owners, %d total cache groups",
        len(owners[0]) + len(owners[1]),
        len(owners[2]),
        len(groups),
    )
    return groups


class Qwen4KVCacheConfig(KVCacheConfig):
    def prepare_layers(self, context, layout):
        # Core's bind_kv_cache receives just the page, so publish its layout first.
        by_layer = self.layer_spans(layout)
        for name, spans in by_layer.items():
            if name not in context:
                continue
            spec = self.kv_cache_groups[self.group_id_by_layer[name]].kv_cache_specs[name]
            if isinstance(spec, QSAMXSpec):
                spans += by_layer[name + ".k_scale"] + by_layer[name + ".v_scale"]
            elif (
                isinstance(spec, MLAAttentionSpec)
                and name.endswith(".compressed_key_cache")
                and spec.dtype == torch.uint8
            ):
                spans += by_layer[name + ".scale"]
            if _classify_spec(name, spec, False) in (QSA_MAIN, QSA_COMPRESSED, GDN):
                context[name].qsa_page_layout = (spec, spans, self.num_blocks, layout)

    def segments(self, layout):
        # GDN states share a single slot. Compressed keys and scales occupy
        # independent planes with different page pitches.
        segments = set()
        for name, spans in self.layer_spans(layout).items():
            spec = self.kv_cache_groups[self.group_id_by_layer[name]].kv_cache_specs[name]
            if isinstance(spec, MambaSpec):
                segments.add(spans[0]._replace(length=spans[0].block_stride))
            else:
                segments.update(spans)
        return tuple(sorted(segments))

    def layer_spans(self, layout) -> dict[str, tuple[KVCacheBlockSpan, ...]]:
        """Only GDN partitions an aliased slot into several states."""
        spans = super().layer_spans(layout)
        plan = build_qwen4_kv_cache_layout(self.kv_cache_groups, self.num_blocks)
        assert plan is not None
        for owner in plan.owners:
            name, spec = owner.layer_name, owner.spec
            if owner.role == GDN:
                assert isinstance(spec, MambaSpec)
                base, _ = plan.owner_region(owner)
                spans[name] = tuple(
                    KVCacheBlockSpan(0, base + r.offset, r.block_stride, _state_bytes(spec, i))
                    for i, r in enumerate(map(plan.region, ("r1", "r2", "r3")[: len(spec.shapes)]))
                )
        return spans


def get_qwen4_exp_kv_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    available_memory: int = 0,
    *,
    num_blocks: int | None = None,
) -> KVCacheConfig | None:
    """Plan state slabs and block-packed K/V-or-SSM pages per ordinal slot.

    Groups can overlay the same bytes because each block ID belongs to one group at a time.
    """
    probe = build_qwen4_kv_cache_layout(
        kv_cache_groups,
        num_blocks=1,
    )
    if probe is None:
        return None

    bytes_per_block = sum(round_up(page_size, _CACHE_BANK_ALIGNMENT) for page_size, _ in slots)
    if num_blocks is None:
        num_blocks = available_memory // bytes_per_block
    backing_size = num_blocks * bytes_per_block
    logger.info_once(
        "Qwen4 cache pool: %d blocks, pool block %d bytes, backing %d bytes",
        num_blocks,
        bytes_per_block,
        backing_size,
    )

    pool_size = layout.backing_size + private_bytes_per_block * num_blocks
    tensors: list[KVCacheTensor] = []
    # Scale planes and K/V must split at the same GBSA page boundaries.
    scale_groups = {
        i for i, g in enumerate(kv_cache_groups) if any(n.endswith(QSA_SCALE_SUFFIXES) for n in g.layer_names)
    }
    for role in (QSA_MAIN, QSA_RAW, QSA_COMPRESSED, GDN):
        owners_by_group: dict[tuple[int, str, KVCacheSpec], list[CacheOwner]] = {}
        for owner in layout.owners:
            if owner.role != role:
                continue
            _, region = layout.owner_region(owner)
            # Large indexers select their own kernel block size, independently of QSA.
            separate = (
                role == QSA_COMPRESSED
                and owner.group_id not in scale_groups
                and owner.spec.block_size % QSA_INDEXER_KERNEL_BLOCK_SIZE == 0
            )
            key = owner.layer_name if separate else region.name
            owners_by_group.setdefault((owner.group_id, key, owner.spec), []).append(owner)
        for (_, key, spec), group_owners in owners_by_group.items():
            owners = sorted(group_owners, key=lambda owner: owner.slot)
            for _, members in groupby(enumerate(owners), key=lambda item: item[1].slot - item[0]):
                layers = [owner for _, owner in members]
                first = layers[0]
                base, region = layout.owner_region(first)
                planes = {"": region}
                layer_stride = layout.slot_backing_size
                if isinstance(spec, QSAMXSpec):
                    planes[".k_scale"] = layout.region("qsa_k_scale")
                    planes[".v_scale"] = layout.region("qsa_v_scale")
                elif role == QSA_COMPRESSED:
                    assert isinstance(spec, MLAAttentionSpec)
                    if key != region.name:
                        layer_stride = spec.dtype.itemsize
                    if spec.dtype == torch.uint8:
                        scale = kv_cache_groups[first.group_id].kv_cache_specs[first.layer_name + ".scale"]
                        scale_bytes = scale.unpadded_page_size_bytes
                        keys = SlabRegion("keys", region.offset, _real_page_size_bytes(spec) - scale_bytes, num_blocks)
                        planes[""] = keys
                        planes[".scale"] = SlabRegion("scale", keys.end, scale_bytes, num_blocks)
                for suffix, plane in planes.items():
                    tensors.append(
                        KVCacheTensor(
                            size=pool_size,
                            layers=[owner.layer_name + suffix for owner in layers],
                            layer_stride=layer_stride,
                            block_stride=plane.block_stride,
                            offset=base + plane.offset,
                        )
                    )
    cursor = layout.backing_size
    for owner in private_owners:
        page_bytes = _private_page_bytes(owner)
        tensors.append(
            KVCacheTensor(
                size=pool_size,
                layers=[owner.layer_name],
                layer_stride=page_bytes * num_blocks,
                block_stride=page_bytes,
                offset=cursor,
            )
        )
        cursor += page_bytes * num_blocks
    # Core splits manager blocks only when the spec describes the physical pitch.
    groups = list(kv_cache_groups)
    strides = {name: t.block_stride for t in tensors for name in t.layers}
    for i, group in enumerate(groups):
        specs = group.kv_cache_specs.copy()
        changed = False
        for name, spec in specs.items():
            if isinstance(spec, MambaSpec) and len(spec.shapes) > 1 and not getattr(spec, "component_specs", True):
                # Include alignment gaps in the Core copy view, even when no QSA
                # layer aliases the tail of this GDN slot.
                components: list[tuple[str, KVCacheSpec]] = []
                end = 0
                for j, (label, component) in enumerate(spec.components.items()):
                    offset = layout.region(f"r{j + 1}").offset
                    if offset > end:
                        pad = kvi.ComponentSpec(block_size=spec.block_size, state_content_bytes=offset - end)
                        components.append((f"pad{j}", pad))
                    components.append((label, component))
                    end = offset + _state_bytes(spec, j)
                if len(components) > len(spec.shapes):
                    specs[name] = replace(spec, component_specs=tuple(components), page_size_padded=strides[name])
                    changed = True
            elif (
                isinstance(spec, MLAAttentionSpec)
                and name.endswith(".compressed_key_cache")
                and spec.dtype == torch.uint8
            ):
                specs[name] = replace(
                    spec, state_content_bytes=strides[name] // spec.num_states, page_size_padded=strides[name]
                )
                changed = True
            elif isinstance(spec, AttentionSpec) and name in strides and spec.page_size_bytes != strides[name]:
                specs[name] = replace(spec, page_size_padded=strides[name])
                changed = True
        if changed:
            if isinstance(group, KVCacheGroupSpec):
                groups[i] = replace(
                    group, kv_cache_spec=UniformTypeKVCacheSpecs(block_size=group.block_size, kv_cache_specs=specs)
                )
            else:
                groups[i] = replace(group, kv_cache_specs=specs)

    return Qwen4KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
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
    "QSA_INDEXER_KERNEL_BLOCK_SIZE",
    "QSA_RAW",
    "Qwen4KVCacheLayout",
    "Qwen4KVCacheConfig",
    "build_qwen4_kv_cache_layout",
    "get_qwen4_exp_kv_cache_config",
    "get_qwen4_exp_kv_cache_groups",
    "get_qwen4_exp_pool_bytes_per_block",
    "make_qsa_indexer_views",
    "make_qsa_int8_c8_kernel_page_cache",
    "make_qsa_kernel_page_cache",
    "qsa_page_views",
    "qsa_cache_views",
    "make_slab_view",
]
