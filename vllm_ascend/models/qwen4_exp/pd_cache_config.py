# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Explicit physical QSA raw-ring capacity contracts for asymmetric PD."""

from pydantic import ConfigDict, Field, StrictInt, TypeAdapter, field_validator, model_validator

from vllm_ascend.config_utils import config


@config(config=ConfigDict(frozen=True))
class QSARawCacheConfig:
    """Reserve matching rings without enabling speculative execution on P.

    Explicit per-ratio capacities must hold the model's entire native verify
    span. The optional common minimum can enlarge every ratio. Neither option
    changes proposal depth, token positions, cache dtype or transfer metadata.
    """

    minimum_capacity: StrictInt | None = Field(default=None, ge=1)
    capacities_by_ratio: dict[str, StrictInt] = Field(default_factory=dict)

    @field_validator("capacities_by_ratio", mode="before")
    @classmethod
    def _normalize_ratio_keys(cls, value):
        if not isinstance(value, dict):
            raise ValueError("capacities_by_ratio must be a compression-ratio mapping")
        result = {}
        for key, capacity in value.items():
            if type(key) is int and key > 0:
                canonical = str(key)
            elif type(key) is str and key.isascii() and key.isdecimal() and str(int(key)) == key and int(key) > 0:
                canonical = key
            else:
                raise ValueError("compression ratios must be positive canonical integers")
            if canonical in result:
                raise ValueError("compression ratio is configured more than once")
            result[canonical] = capacity
        return result

    @model_validator(mode="after")
    def _validate_capacities(self):
        values = list(self.capacities_by_ratio.values())
        if self.minimum_capacity is not None:
            values.append(self.minimum_capacity)
        if any(value < 1 or value & (value - 1) for value in values):
            raise ValueError("QSA raw cache capacities must be positive powers of two")
        return self

    def resolve(self, compress_ratio: int, native_required: int) -> int:
        """Return actual storage/alignment capacity; never shrink native state."""
        explicit = self.capacities_by_ratio.get(str(compress_ratio))
        if explicit is not None and explicit < native_required:
            raise ValueError(
                f"QSA raw capacity {explicit} for compression ratio {compress_ratio} is smaller than "
                f"the native required capacity {native_required}; use the same sufficient contract on both PD peers"
            )
        if explicit is not None:
            if self.minimum_capacity is not None and explicit < self.minimum_capacity:
                raise ValueError("Explicit QSA raw capacity is smaller than minimum_capacity")
            return explicit
        return max(native_required, self.minimum_capacity or native_required)


_ADAPTER = TypeAdapter(QSARawCacheConfig)


def get_qsa_raw_cache_config(vllm_config) -> QSARawCacheConfig:
    """Read during native block alignment, before the Ascend singleton exists."""
    additional = getattr(vllm_config, "additional_config", None) or {}
    return _ADAPTER.validate_python(additional.get("qsa_raw_cache_config", {}))
