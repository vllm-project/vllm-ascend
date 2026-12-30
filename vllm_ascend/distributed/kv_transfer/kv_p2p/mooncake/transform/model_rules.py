# SPDX-License-Identifier: Apache-2.0
"""Resolve model structure once at registration. Kernels only see row formats."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

from . import KVTransform, Plane, create_transform


@dataclass(frozen=True)
class CopyRows:
    """Explicitly compatible data, potentially requiring a different page mapping."""

    dtype: torch.dtype

    @property
    def mode(self) -> str:
        return f"copy_{self.dtype}"

    def layouts(self, spec, producer):
        planes = (Plane(spec.head_size, self.dtype),)
        return planes, planes


@dataclass(frozen=True)
class TransformProfile:
    """Each cache role must select a converter or an explicit row copy."""

    role_for: Callable[[Any], str]
    rules: Mapping[str, KVTransform | CopyRows]
    validate_spec: Callable[[Any, tuple[Plane, ...]], None] | None = None

    def select(self, spec):
        role = self.role_for(spec)
        if role not in self.rules:
            raise ValueError(f"No conversion rule for {role}")
        return role, self.rules[role]


def _dsa_role(spec) -> str:
    from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSlidingWindowMLASpec

    if isinstance(spec, AscendSlidingWindowMLASpec):
        if spec.dtype == torch.float32:
            return "state"
        if spec.model_version == "deepseek_v4":
            return "swa"
    elif isinstance(spec, AscendMLAAttentionSpec) and spec.model_version == "deepseek_v4":
        if spec.scale_dim == 1 and spec.head_size == 128:
            return "indexer"
        if spec.scale_dim == 0:
            return "main"
    raise ValueError(f"Unsupported DeepSeek V4 cache spec: {spec!r}")


def _validate_dsa_spec(spec, planes: tuple[Plane, ...]) -> None:
    if (
        spec.head_size != planes[0].width
        or spec.dtype != planes[0].dtype
        or (len(planes) > 1 and spec.scale_dtype != planes[1].dtype)
    ):
        raise ValueError(f"DeepSeek V4 spec does not match the configured planes: {spec!r}")


def _dsa_profile(*, bf16: bool = False) -> TransformProfile:
    from .kv_converters import TRANSFORMS

    main: KVTransform | CopyRows = CopyRows(torch.bfloat16) if bf16 else TRANSFORMS["dsa_bf16_to_fp8"]()
    return TransformProfile(
        _dsa_role,
        {
            "main": main,
            "swa": main,
            "indexer": TRANSFORMS["dsa_indexer_int8_to_fp8"](),
            "state": CopyRows(torch.float32),
        },
        validate_spec=_validate_dsa_spec,
    )


PROFILES: Mapping[str, Callable[[], TransformProfile]] = MappingProxyType(
    {
        "deepseek_v4_a3_to_a5": _dsa_profile,
        "deepseek_v4_a3_to_a5_bf16": lambda: _dsa_profile(bf16=True),
    }
)


def resolve_transform(name: str) -> TransformProfile | KVTransform:
    if isinstance(name, str) and name in PROFILES:
        return PROFILES[name]()
    transform = create_transform(name)
    if transform is None:
        raise ValueError(f"Unregistered Mooncake kv_transform: {name!r}")
    return transform
