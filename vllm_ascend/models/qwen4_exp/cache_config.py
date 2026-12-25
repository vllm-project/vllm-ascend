"""QSA hybrid cache storage."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final

import regex as re
from vllm.config import VllmConfig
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
from vllm_ascend.models.qwen4_exp.qsa_quantization import INDEXER_HEAD_DIM, INDEXER_MXFP4_PACKET_BYTES
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_PAGE_SIZE,
    INDEXER_MXFP4_KEY_BYTES,
    INDEXER_MXFP4_SCALE_BYTES,
    MX_GROUP_SIZE,
    MX_SCALE_PACK_SIZE,
)

QWEN4_EXP_MODEL_TYPES: Final = ("qwen4_exp", "qwen4_exp_text", "qwen4_exp_mtp")
QSA_MAIN: Final = "qsa_main"
QSA_RAW: Final = "qsa_raw"
QSA_COMPRESSED: Final = "qsa_compressed"
GDN: Final = "gdn"
PLE: Final = "ple"
HIDDEN: Final = "hidden"
DRAFT: Final = "draft"
_CACHE_BANK_ALIGNMENT: Final = 16
_QSA_ROLE_SUFFIXES: Final = {
    QSA_MAIN: ".attn",
    QSA_RAW: ".indexer.raw_key_cache",
    QSA_COMPRESSED: ".indexer.compressed_key_cache",
}
_LAYER_INDEX_RE: Final = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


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

    def allocate_backing(self, allocate: Callable[[int], torch.Tensor]) -> dict[str, torch.Tensor]:
        """Allocate the shared slab and dense private banks using the planner's byte budget."""
        shared = allocate(self.backing_size)
        return {
            owner.layer_name: allocate(self.num_blocks * _private_page_bytes(owner))
            if owner.role in (PLE, HIDDEN)
            else shared
            for owner in self.owners
        }

    def core_config(self, config: KVCacheConfig, context, sizes, layout) -> KVCacheConfig:
        """Append PLE and hidden banks without changing shared slot offsets."""
        for owner in self.owners:
            layer = context.get(owner.layer_name)
            if layer is not None and owner.role in (QSA_MAIN, QSA_COMPRESSED, GDN):
                layer.qsa_cache = self, owner.layer_name, layout, sizes[owner.group_id]
        cursor = self.backing_size
        tensors = []
        for tensor in config.kv_cache_tensors:
            if self.owner(tensor.layers[0]).role in (PLE, HIDDEN):
                tensor = replace(tensor, offset=cursor)
                cursor += tensor.size
            tensors.append(tensor)
        return replace(config, kv_cache_tensors=[replace(t, size=cursor) for t in tensors])

    def get_kv_cache_view(self, spec, page, *, name, layout, size, **kwargs):
        """Resolve private banks from the owning Core page without replacing it."""
        owner = self.owner(name)
        if owner.role in (PLE, HIDDEN, QSA_RAW):
            return page
        base, region = self.owner_region(owner)
        page = page.view(torch.int8)
        raw = page.as_strided((self.backing_size,), (1,), page.storage_offset() - base - region.offset)
        return self.bind_owner_views(name, raw, size, size, layerwise_reuse=False, kv_cache_layout=layout)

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


def qsa_cache_view(layer, page):
    """Resolve the regions owned by a QSA, compressed-key or GDN layer."""
    if isinstance(page, torch.Tensor) and hasattr(layer, "qsa_cache"):
        plan, name, layout, size = layer.qsa_cache
        return plan.get_kv_cache_view(None, page, name=name, layout=layout, size=size)
    return page


def bind_qsa_cache(layer, page):
    layer.kv_cache = qsa_cache_view(layer, page)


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


def _collect_qwen4_role_members(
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

    return _Qwen4RoleMembers(role_members=role_members, owner_group_ids=owner_group_ids)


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


def get_qwen4_exp_kv_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroupSpec],
    available_memory: int = 0,
    *,
    num_blocks: int | None = None,
) -> KVCacheConfig | None:
    """Plan shared QSA/GDN slots and their companion banks in one backing."""
    slots = _get_qwen4_exp_cache_slots(kv_cache_groups)
    if not slots:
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

    tensors: list[KVCacheTensor] = []
    offset = 0
    for page_size, names in slots:
        # Publish one descriptor per owner with the same placement for each
        # alias. A nonzero layer stride keeps kernel-page splitting enabled.
        tensors.extend(
            KVCacheTensor(
                size=backing_size,
                layers=[name],
                layer_stride=num_blocks * page_size,
                block_stride=page_size,
                offset=offset,
            )
            for name in names
        )
        offset += num_blocks * round_up(page_size, _CACHE_BANK_ALIGNMENT)

    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
    config.qsa_layout = layout
    return config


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
