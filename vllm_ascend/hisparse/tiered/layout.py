# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Lay HiSparse device and hot groups out by residency class.

Core packs one unit per index group: a leader and the layers reusing its
top-k share a block, so the pool evicts them together. The role-tiered layout
packs leaders and followers in separate passes: each leader is its own unit,
the followers of one index group stay together in one unit (a follower unit
resolves as a whole, so a block must hold it entirely), and the two kinds
never share a block. Block bytes stay those of Core's layout.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from vllm.logger import logger
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheGroupRole, KVCacheLayerConfig

from vllm_ascend.ascend_config import HisparseResidencyConfig
from vllm_ascend.hisparse.tiered.spec import (
    HISPARSE_DEVICE_SUFFIX,
    HISPARSE_FOLLOWER_CLASS,
    HISPARSE_HOT_SUFFIX,
    HISPARSE_LEADER_CLASS,
    HiSparseResidencyClass,
    with_residency_class,
)
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager as HiSparseDeviceManager
else:
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseDeviceManager

from vllm.v1.core.single_type_kv_cache_manager import HiSparseHotManager

_SUFFIXES = (HISPARSE_DEVICE_SUFFIX, HISPARSE_HOT_SUFFIX)


@dataclass(frozen=True)
class ResidencyUnit:
    """Layers packed together: a leader alone, or the followers of one index group."""

    residency_class: HiSparseResidencyClass
    layer_names: tuple[str, ...]


def is_role_tiered(vllm_config) -> bool:
    """Whether the role-tiered layout is configured (Core's HiSparse must be on)."""
    hisparse_config = getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None)
    return hisparse_config is not None and HisparseResidencyConfig.from_vllm_config(vllm_config).role_tiered_offload


def residency_units(layer_names: Sequence[str], is_leader: Mapping[str, bool]) -> list[ResidencyUnit]:
    """Split layers, in order, into leader units and follower units.

    A layer that produces its top-k is a leader unit of its own; a run of
    layers reusing the preceding leader's top-k is one follower unit.
    """
    units: list[ResidencyUnit] = []
    for name in layer_names:
        if is_leader.get(name, False):
            units.append(ResidencyUnit(HISPARSE_LEADER_CLASS, (name,)))
        elif units and units[-1].residency_class == HISPARSE_FOLLOWER_CLASS:
            units[-1] = replace(units[-1], layer_names=(*units[-1].layer_names, name))
        else:
            units.append(ResidencyUnit(HISPARSE_FOLLOWER_CLASS, (name,)))
    return units


def pack_units(
    units: Sequence[ResidencyUnit],
    unit_bytes: Mapping[ResidencyUnit, int],
    page_limit: int,
) -> list[list[ResidencyUnit]]:
    """Fill blocks up to ``page_limit``, leaders first, then followers: a unit
    never splits and a block never mixes classes. Packing each class in a
    pass of its own lets the leaders of several index groups share a block
    although followers sit between them in layer order. An oversized unit
    sits alone."""
    partitions: list[list[ResidencyUnit]] = []
    for residency_class in (HISPARSE_LEADER_CLASS, HISPARSE_FOLLOWER_CLASS):
        current: list[ResidencyUnit] = []
        used = 0
        for unit in (unit for unit in units if unit.residency_class == residency_class):
            size = unit_bytes[unit]
            if current and used + size > page_limit:
                partitions.append(current)
                current, used = [], 0
            current.append(unit)
            used += size
        if current:
            partitions.append(current)
    return partitions


def repack_role_tiered_groups(
    vllm_config, groups: list[KVCacheGroup], source_configs: Mapping[str, KVCacheLayerConfig]
) -> list[KVCacheGroup]:
    """Re-lay Core's HiSparse device and hot groups by residency class.

    Core's groups decide the block bytes: the page limit is the larger of the
    indexer group and the largest regular group, exactly what Core packed to.
    Host, indexer and regular groups are returned unchanged; without the
    role-tiered layout configured, or for a model without followers, Core's
    groups are returned as they are.
    """
    device_groups = [g for g in groups if issubclass(g.manager_cls, HiSparseDeviceManager)]
    hot_groups = [g for g in groups if issubclass(g.manager_cls, HiSparseHotManager)]
    if not device_groups or not hot_groups or not is_role_tiered(vllm_config):
        return groups
    host_group = next((g for g in groups if g.host_resident), None)
    if host_group is None:
        raise ValueError("HiSparse page groups need a host-resident group to size their pages against.")
    indexer_groups = [g for g in groups if g.role is KVCacheGroupRole.HISPARSE_INDEXER]
    # KVCacheGroup is an unhashable dataclass; identity tells the groups apart.
    page_group_ids = {id(g) for g in (*device_groups, *hot_groups)}
    indexer_group_ids = {id(g) for g in indexer_groups}
    regular_bytes = max(
        (
            g.page_size_bytes
            for g in groups
            if g is not host_group and id(g) not in page_group_ids and id(g) not in indexer_group_ids
        ),
        default=0,
    )
    page_limit = max(regular_bytes, max((g.page_size_bytes for g in indexer_groups), default=0))

    # Layer configs by source layer name, for each page suffix.
    layer_configs: dict[str, dict[str, KVCacheLayerConfig]] = {suffix: {} for suffix in _SUFFIXES}
    for suffix, page_groups_of_suffix in zip(_SUFFIXES, (device_groups, hot_groups), strict=True):
        for group in page_groups_of_suffix:
            for name, spec in group.kv_cache_specs.items():
                source = name[: -len(suffix)]
                layer_configs[suffix][source] = KVCacheLayerConfig(group.manager_config, spec)
    device_layers = layer_configs[HISPARSE_DEVICE_SUFFIX]
    is_leader = {name: getattr(config.spec, "is_index_group_leader", False) for name, config in source_configs.items()}
    units = residency_units(list(device_layers), is_leader)
    if not any(unit.residency_class == HISPARSE_FOLLOWER_CLASS for unit in units):
        return groups

    unit_bytes = {unit: sum(device_layers[name].spec.page_size_bytes for name in unit.layer_names) for unit in units}
    partitions = pack_units(units, unit_bytes, page_limit)
    repacked: list[KVCacheGroup] = []
    for suffix in _SUFFIXES:
        for partition in partitions:
            residency_class = partition[0].residency_class
            repacked.append(
                KVCacheGroup.from_layers(
                    {
                        f"{name}{suffix}": replace(
                            layer_configs[suffix][name],
                            spec=with_residency_class(layer_configs[suffix][name].spec, residency_class),
                        )
                        for unit in partition
                        for name in unit.layer_names
                    },
                    enable_kv_transfer=False,
                )
            )
    leader_groups = sum(partition[0].residency_class == HISPARSE_LEADER_CLASS for partition in partitions)
    logger.info_once(
        "HiSparse role-tiered layout: %d leader layers in %d groups, %d follower layers in %d groups.",
        sum(len(unit.layer_names) for unit in units if unit.residency_class == HISPARSE_LEADER_CLASS),
        leader_groups,
        sum(len(unit.layer_names) for unit in units if unit.residency_class == HISPARSE_FOLLOWER_CLASS),
        len(partitions) - leader_groups,
    )
    # Core emits the device groups, then the hot groups; both take the place
    # of the first of Core's page groups.
    result: list[KVCacheGroup] = []
    inserted = False
    for group in groups:
        if id(group) not in page_group_ids:
            result.append(group)
        elif not inserted:
            result.extend(repacked)
            inserted = True
    return result
