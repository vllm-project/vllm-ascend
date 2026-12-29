"""QSA hybrid cache storage."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Final

import regex as re
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.kv_cache_planning import can_share_block_table
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_interface import (
    get_draft_layer_names,
    get_kv_cache_compression_ratio,
    with_draft_layers,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE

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


def _classify_layer(
    layer_name: str,
    spec: KVCacheSpec,
    manager_cls: type,
    *,
    is_draft: bool = False,
) -> str | None:
    if isinstance(spec, HiddenStateCacheSpec):
        return HIDDEN
    if (
        layer_name.endswith(_QSA_ROLE_SUFFIXES[QSA_RAW])
        and issubclass(manager_cls, CircularBufferManager)
        and isinstance(spec, AttentionSpec)
    ):
        return QSA_RAW
    if (
        layer_name.endswith(_QSA_ROLE_SUFFIXES[QSA_COMPRESSED])
        and isinstance(spec, MLAAttentionSpec)
        and get_kv_cache_compression_ratio(spec) > 1
    ):
        return QSA_COMPRESSED
    if (
        issubclass(manager_cls, DFlashSlidingWindowManager)
        and isinstance(spec, AttentionSpec)
        and not isinstance(spec, MLAAttentionSpec)
    ):
        return DRAFT
    if is_draft and isinstance(spec, AttentionSpec) and not issubclass(manager_cls, CircularBufferManager):
        return DRAFT
    if (
        layer_name.endswith(_QSA_ROLE_SUFFIXES[QSA_MAIN])
        and issubclass(manager_cls, FullAttentionManager)
        and isinstance(spec, AttentionSpec)
        and not isinstance(spec, MLAAttentionSpec)
    ):
        return QSA_MAIN
    if isinstance(spec, MambaSpec):
        if len(spec.shapes) in (2, 3):
            return GDN
        if len(spec.shapes) == 1:
            return PLE
    return None


def is_qwen4_exp_kv_cache_groups(kv_cache_groups: Sequence[KVCacheGroup]) -> bool:
    """Return True when the groups belong to a Qwen4 QSA hybrid cache layout."""
    raw_suffix = _QSA_ROLE_SUFFIXES[QSA_RAW]
    return any(
        layer_name.endswith(raw_suffix) and _classify_layer(layer_name, spec, group.manager_cls) == QSA_RAW
        for group in kv_cache_groups
        for layer_name, spec in group.kv_cache_specs.items()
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
    kv_cache_groups: Sequence[KVCacheGroup],
) -> _Qwen4RoleMembers | None:
    """Classify and validate Qwen4 cache owners without legacy slab sizing."""
    raw_suffix = _QSA_ROLE_SUFFIXES[QSA_RAW]
    raw_qsa_sources = {
        name[: -len(raw_suffix)] for group in kv_cache_groups for name in group.layer_names if name.endswith(raw_suffix)
    }
    if not raw_qsa_sources:
        return None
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
    qsa_owner_names = {f"{source}{suffix}" for source in raw_qsa_sources for suffix in _QSA_ROLE_SUFFIXES.values()}
    for group_id, group in enumerate(kv_cache_groups):
        group_draft_layers = get_draft_layer_names(group)
        manager_cls = group.manager_cls
        for layer_name, spec in group.kv_cache_specs.items():
            owner_group_ids[layer_name] = group_id
            # TODO(#26398): Remove getattr(spec, "is_draft", False) once Stage D
            # deletes kv_cache_compat.bridge_attention_layout().
            is_draft = (
                layer_name in group_draft_layers or getattr(spec, "is_draft", False)
            ) and layer_name not in qsa_owner_names
            role = _classify_layer(layer_name, spec, manager_cls, is_draft=is_draft)
            if role is None:
                unknown.append((layer_name, spec))
            else:
                role_members[role].append((layer_name, spec))

    if not role_members[QSA_RAW]:
        return None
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
        assert isinstance(main_spec, AttentionSpec)
        assert isinstance(compressed_spec, MLAAttentionSpec)
        assert isinstance(raw_spec, AttentionSpec)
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
    kv_cache_spec: dict[str, KVCacheLayerConfig],
) -> tuple[set[str], set[str], set[str]] | None:
    """Identify the three cache owners of every QSA source layer.

    The Qwen4 hybrid backing aliases main K/V and compressed-key pages by the
    same physical block ID, while the raw-key ring has one request-lifetime
    block.  Grouping must therefore express those lifetimes before the main
    block manager and admission planner see the specs.
    """
    raw = {
        _qsa_source_name(name, QSA_RAW): (name, lc.spec)
        for name, lc in kv_cache_spec.items()
        if _classify_layer(name, lc.spec, lc.manager_cls) == QSA_RAW
    }
    if not raw:
        return None
    qsa_owner_names = {f"{source}{suffix}" for source in raw for suffix in _QSA_ROLE_SUFFIXES.values()}
    all_main = {
        _qsa_source_name(name, QSA_MAIN): (name, lc.spec)
        for name, lc in kv_cache_spec.items()
        if _classify_layer(
            name,
            lc.spec,
            lc.manager_cls,
            is_draft=lc.is_draft and name not in qsa_owner_names,
        )
        == QSA_MAIN
    }
    all_compressed = {
        _qsa_source_name(name, QSA_COMPRESSED): (name, lc.spec)
        for name, lc in kv_cache_spec.items()
        if _classify_layer(
            name,
            lc.spec,
            lc.manager_cls,
            is_draft=lc.is_draft and name not in qsa_owner_names,
        )
        == QSA_COMPRESSED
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
        assert isinstance(main_spec, AttentionSpec)
        assert isinstance(compressed_spec, MLAAttentionSpec)
        assert isinstance(raw_spec, AttentionSpec)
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
    groups: list[KVCacheGroup],
    kv_cache_spec: dict[str, KVCacheLayerConfig],
    main_names: set[str],
    compressed_names: set[str],
    raw_names: set[str],
) -> list[KVCacheGroup]:
    """Give QSA aliases the block-table lifetimes their backing requires."""

    def merge_owners(
        current: list[KVCacheGroup],
        owner_names: set[str],
        description: str,
        ordered_names: list[str] | None = None,
    ) -> list[KVCacheGroup]:
        consumed: list[int] = []
        for index, group in enumerate(current):
            members = set(group.layer_names)
            if not members & owner_names:
                continue
            if not members <= owner_names:
                raise ValueError(f"QSA {description} owners were mixed with another cache role")
            consumed.append(index)
        if not consumed:
            raise ValueError(f"QSA {description} owners were not grouped")
        covered = set().union(*(set(current[index].layer_names) for index in consumed))
        if covered != owner_names:
            raise ValueError(f"QSA {description} grouping lost cache owners")
        ordered = ordered_names or [name for name in kv_cache_spec if name in owner_names]
        if set(ordered) != owner_names or len(ordered) != len(owner_names):
            raise ValueError(f"QSA {description} owner order does not match its cache owners")
        layer_configs = {name: kv_cache_spec[name] for name in ordered}
        if not can_share_block_table(layer_configs):
            raise ValueError(f"QSA {description} owners do not have one lifetime")
        first_group = current[consumed[0]]
        draft_layers = frozenset(name for name, lc in layer_configs.items() if lc.is_draft).union(
            *(get_draft_layer_names(current[index]) for index in consumed)
        )
        merged = with_draft_layers(
            KVCacheGroup.from_layers(
                layer_configs,
                host_resident=first_group.host_resident,
                enable_kv_transfer=first_group.enable_kv_transfer,
                role=first_group.role,
            ),
            draft_layers,
        )
        first = consumed[0]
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
    groups: list[KVCacheGroup],
    slot_count: int,
) -> list[KVCacheGroup]:
    """Pack compatible state layers into groups bounded by the QSA slot count.

    Each group gets a separate scheduler block table and reuses slot ordinals.
    Geometry and draft/target boundaries remain separate allocation domains.
    """
    buckets: dict[tuple, list[tuple[int, str, MambaSpec]]] = {}
    for index, group in enumerate(groups):
        if not group.kv_cache_specs or not all(
            isinstance(member, MambaSpec) for member in group.kv_cache_specs.values()
        ):
            continue
        group_draft_layers = get_draft_layer_names(group)
        for name, member in group.kv_cache_specs.items():
            assert isinstance(member, MambaSpec)
            is_draft = name in group_draft_layers
            key = (
                member,
                group.manager_config,
                group.host_resident,
                group.enable_kv_transfer,
                group.role,
                is_draft,
            )
            buckets.setdefault(key, []).append((index, name, member))
    replacements: dict[int, list[KVCacheGroup]] = {}
    drop: set[int] = set()
    for (
        _,
        manager_config,
        host_resident,
        enable_kv_transfer,
        role,
        is_draft,
    ), members in buckets.items():
        first = members[0][0]
        drop.update(index for index, _, _ in members)
        # Interleave layers in model order while keeping each group within the slot limit.
        members.sort(key=lambda member: _owner_sort_key(member[1]))
        num_groups = cdiv(len(members), slot_count)
        for i in range(num_groups):
            chunk = members[i::num_groups]
            layer_configs = {
                name: KVCacheLayerConfig(manager_config, spec, is_draft=is_draft) for _, name, spec in chunk
            }
            packed_group = KVCacheGroup.from_layers(
                layer_configs,
                host_resident=host_resident,
                enable_kv_transfer=enable_kv_transfer,
                role=role,
            )
            if is_draft:
                packed_group = with_draft_layers(packed_group, layer_configs)
            replacements.setdefault(first, []).append(packed_group)
    result: list[KVCacheGroup] = []
    for index, group in enumerate(groups):
        result.extend(replacements.get(index, []))
        if index not in drop:
            result.append(group)
    return result


def _get_qwen4_exp_cache_slots(
    kv_cache_groups: Sequence[KVCacheGroup],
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
    kv_cache_groups: Sequence[KVCacheGroup],
) -> int | None:
    """Charge each shared slot and each private bank once."""
    slots = _get_qwen4_exp_cache_slots(kv_cache_groups)
    return sum(round_up(page_size, _CACHE_BANK_ALIGNMENT) for page_size, _ in slots) or None


def get_qwen4_exp_kv_cache_groups(
    vllm_config: VllmConfig,
    kv_cache_spec: dict[str, KVCacheLayerConfig],
    get_default_groups: Callable[[VllmConfig, dict[str, KVCacheLayerConfig]], list[KVCacheGroup]],
) -> list[KVCacheGroup] | None:
    """Build model-specific alias lifetimes on top of upstream grouping."""
    owners = _prepare_qsa_composite_groups(kv_cache_spec)
    if owners is None:
        return None

    # Platform._align_hybrid_block_size only aligns the main AttentionSpec
    # with MambaSpec. Upstream QSA side caches (CircularBufferManager's
    # AttentionSpec and QSACompressedKeyCache's MLAAttentionSpec) and quantized
    # MX/GDN layers can be smaller than a skipped BF16 target layer; temporarily
    # pad each bucket to its largest page size before upstream get_default_groups
    # runs unify_kv_cache_spec_page_size (which rejects non-divisible MLA padding
    # with NotImplementedError and would scale a circular buffer's block_size),
    # then restore compact specs below.
    def _align_bucket(bucket: dict[str, KVCacheLayerConfig]) -> dict[str, KVCacheLayerConfig]:
        max_page_size = max(
            (lc.spec.page_size_bytes for lc in bucket.values() if isinstance(lc.spec, (AttentionSpec, MambaSpec))),
            default=0,
        )
        return {
            name: (
                replace(lc, spec=replace(lc.spec, page_size_padded=max_page_size))
                if isinstance(lc.spec, (AttentionSpec, MambaSpec)) and lc.spec.page_size_bytes < max_page_size
                else lc
            )
            for name, lc in bucket.items()
        }

    compact_configs = kv_cache_spec.copy()
    strip_padding = is_qwen4_exp_model(vllm_config)
    qsa_names = set.union(*owners)
    if strip_padding:
        # Keep QSA kernel pages, raw rings, and Mamba (GDN/PLE) specs compact
        # so GDN overlays onto QSA main slots whenever its real page fits.
        for name, lc in list(compact_configs.items()):
            if name not in qsa_names and _classify_layer(name, lc.spec, lc.manager_cls, is_draft=lc.is_draft) not in (
                PLE,
                GDN,
                DRAFT,
            ):
                continue
            assert isinstance(lc.spec, (AttentionSpec, MambaSpec))
            if lc.spec.page_size_padded is not None:
                compact_configs[name] = replace(lc, spec=replace(lc.spec, page_size_padded=None))
    draft_configs = {name: lc for name, lc in kv_cache_spec.items() if name not in qsa_names and lc.is_draft}
    target_configs = {name: lc for name, lc in kv_cache_spec.items() if name not in draft_configs}
    groups = list(get_default_groups(vllm_config, _align_bucket(target_configs))) if target_configs else []
    if draft_configs:
        groups.extend(
            with_draft_layers(group, group.layer_names)
            for group in get_default_groups(vllm_config, _align_bucket(draft_configs))
        )
    if strip_padding:
        groups = [
            replace(
                group,
                kv_cache_specs={name: compact_configs[name].spec for name in group.layer_names},
            )
            for group in groups
        ]
    groups = _merge_qsa_composite_groups(groups, compact_configs, *owners)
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
    kv_cache_groups: list[KVCacheGroup],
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

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
