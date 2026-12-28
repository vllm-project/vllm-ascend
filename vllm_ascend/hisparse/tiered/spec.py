# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Residency classes of HiSparse page groups.

The layers that produce an index group's top-k are ``leader``; the layers
reusing it are ``follower``. Core's layout puts both in one group, so every
layer is a leader there; the role-tiered layout on Ascend gives each class
its own groups, tagged on the page spec.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

from vllm.v1.kv_cache_interface import HiSparseHotPageSpec, HiSparsePageSpec, KVCacheGroup

from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.35.0"):
    from vllm.v1.hisparse.layout import HISPARSE_RESIDENT_SUFFIX as HISPARSE_DEVICE_SUFFIX
else:
    from vllm.v1.hisparse.layout import HISPARSE_DEVICE_SUFFIX

from vllm.v1.hisparse.layout import HISPARSE_HOT_SUFFIX

HiSparseResidencyClass = Literal["leader", "follower"]
HISPARSE_LEADER_CLASS: HiSparseResidencyClass = "leader"
HISPARSE_FOLLOWER_CLASS: HiSparseResidencyClass = "follower"
HISPARSE_RESIDENCY_CLASSES: tuple[HiSparseResidencyClass, ...] = (
    HISPARSE_LEADER_CLASS,
    HISPARSE_FOLLOWER_CLASS,
)


def _check_residency_class(residency_class: str) -> None:
    if residency_class not in HISPARSE_RESIDENCY_CLASSES:
        raise ValueError(
            f"HiSparse residency_class must be one of {HISPARSE_RESIDENCY_CLASSES}, got {residency_class!r}."
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class AscendHiSparsePageSpec(HiSparsePageSpec):
    """A raw page whose group holds layers of one residency class."""

    residency_class: HiSparseResidencyClass = HISPARSE_LEADER_CLASS

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_residency_class(self.residency_class)


@dataclasses.dataclass(frozen=True, kw_only=True)
class AscendHiSparseHotPageSpec(HiSparseHotPageSpec):
    """A hot-cache page, read as flat rows, with its residency class."""

    residency_class: HiSparseResidencyClass = HISPARSE_LEADER_CLASS

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_residency_class(self.residency_class)


def with_residency_class(spec: HiSparsePageSpec, residency_class: HiSparseResidencyClass) -> HiSparsePageSpec:
    """The same page spec, carrying its residency class."""
    fields = {f.name: getattr(spec, f.name) for f in dataclasses.fields(spec) if f.init}
    spec_cls = AscendHiSparseHotPageSpec if isinstance(spec, HiSparseHotPageSpec) else AscendHiSparsePageSpec
    return spec_cls(**{**fields, "residency_class": residency_class})  # type: ignore[return-value]


def hisparse_residency_class(group: KVCacheGroup) -> HiSparseResidencyClass:
    """The residency class of a HiSparse page group; every layer of the group
    shares it, since the layout only packs layers of one class into a block.
    A group Core laid out has none, hence the leader default."""
    specs = set(group.kv_cache_specs.values())
    if not specs:
        return HISPARSE_LEADER_CLASS
    if len(specs) != 1:
        raise ValueError("HiSparse page group layers must share one page spec; the layout packs one class per block.")
    return getattr(next(iter(specs)), "residency_class", HISPARSE_LEADER_CLASS)


__all__ = [
    "HISPARSE_DEVICE_SUFFIX",
    "HISPARSE_FOLLOWER_CLASS",
    "HISPARSE_HOT_SUFFIX",
    "HISPARSE_LEADER_CLASS",
    "HISPARSE_RESIDENCY_CLASSES",
    "AscendHiSparseHotPageSpec",
    "AscendHiSparsePageSpec",
    "HiSparseResidencyClass",
    "hisparse_residency_class",
    "with_residency_class",
]
