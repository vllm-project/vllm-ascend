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

from vllm_ascend.core.kv_cache_compat import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    UniformTypeKVCacheSpecs,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_interface import get_kv_cache_compression_ratio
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


def _classify_spec(layer_name: str, spec: KVCacheSpec, is_draft: bool = False) -> str | None:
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
    if is_draft and isinstance(spec, AttentionSpec) and not isinstance(spec, CircularBufferSpec):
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
        is_draft = getattr(group, "is_eagle_group", False) or getattr(group, "draft_prefix_only", False)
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


def _group_prefix_cacheable(group: KVCacheGroupSpec) -> bool:
    """Whether a group's layers participate in hash-addressed offloading."""
    if hasattr(group, "prefix_cacheable"):
        return bool(group.prefix_cacheable)
    return all(spec.prefix_cacheable for spec in get_group_layer_layouts(group).values())


def _qwen4_offload_bytes_per_block(
    kv_cache_groups: list[KVCacheGroupSpec],
    kv_cache_tensors: list[KVCacheTensor],
) -> int:
    """Bytes per block the Ascend offloading connector registers in the CPU tier.

    Mirrors ``AscendOffloadingConnectorWorker.register_kv_caches``: only
    transferable prefix-cacheable groups are registered, canonical views share
    a pool per block stride, and overlapping views of one pool (e.g. a GDN
    state over a QSA main slot) are deduplicated into the union of their byte
    ranges.
    """
    placements = {
        layer_name: (tensor.offset, tensor.block_stride) for tensor in kv_cache_tensors for layer_name in tensor.layers
    }
    pools: dict[int, list[tuple[int, int]]] = {}
    seen_layers: set[str] = set()
    for group in kv_cache_groups:
        if not (group.enable_kv_transfer and _group_prefix_cacheable(group)):
            continue
        for layer_name, spec in get_group_layer_layouts(group).items():
            if layer_name in seen_layers:
                continue
            seen_layers.add(layer_name)
            offset, block_stride = placements[layer_name]
            intervals = pools.setdefault(block_stride, [])
            if isinstance(spec, MambaSpec):
                states = tuple(
                    math.prod(shape) * get_dtype_size(dtype)
                    for shape, dtype in zip(spec.shapes, spec.dtypes, strict=True)
                )
                if (
                    spec.page_size_padded is not None
                    and len(states) == 2
                    and block_stride == spec.page_size_bytes
                    and sum(states) <= spec.page_size_bytes
                ):
                    # Both states share one padded physical page; the connector
                    # registers the whole page as a single byte view.
                    intervals.append((offset, offset + spec.page_size_bytes))
                    continue
                state_offset = offset
                for state_bytes in states:
                    intervals.append((state_offset, state_offset + state_bytes))
                    state_offset += state_bytes
            elif isinstance(spec, AttentionSpec):
                # The connector's attention view spans the physical manager page
                # when the tensor reserves it, capped by the descriptor stride.
                width = min(spec.page_size_bytes, block_stride) if block_stride > 0 else spec.page_size_bytes
                intervals.append((offset, offset + width))
            else:
                raise NotImplementedError(f"Unsupported KV cache spec: {type(spec).__name__}")
    total = 0
    for intervals in pools.values():
        intervals.sort()
        start, end = intervals[0]
        for next_start, next_end in intervals[1:]:
            if next_start > end:
                total += end - start
                start, end = next_start, next_end
            else:
                end = max(end, next_end)
        total += end - start
    return total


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
    qsa_names = set.union(*owners)
    if strip_padding:
        # Keep QSA kernel pages, raw rings, and Mamba (GDN/PLE) specs compact
        # so GDN overlays onto QSA main slots whenever its real page fits.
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
    draft_specs = {
        name: spec for name, spec in kv_cache_spec.items() if name not in qsa_names and getattr(spec, "is_draft", False)
    }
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

    offload_bytes_per_block: int | None = _qwen4_offload_bytes_per_block(kv_cache_groups, tensors)
    if getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None:
        # HiSparse offloads a dedicated host-block pool with its own geometry.
        offload_bytes_per_block = None
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
    # Declared by vllm#71334; older vLLM pins predate the field, where the
    # value stays informational and does not alter runtime sizing.
    config.offload_bytes_per_block = offload_bytes_per_block
    return config
