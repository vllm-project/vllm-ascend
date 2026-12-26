# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dependency-free schema shared by early platform setup and AscendConfig."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TreeSpecDecodeConfig:
    enabled: bool = False
    budget: int = 0
    topk: int = 1
    depth_penalty: float | None = None
    keep_origin_chain: bool = False

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.keep_origin_chain) is not bool:
            raise ValueError("tree_spec_decode switches must be boolean")
        if type(self.budget) is not int or not int(self.enabled) <= self.budget <= 63:
            raise ValueError("tree_spec_decode.budget must fit 64 rows including the root and be positive when enabled")
        if type(self.topk) is not int or not 1 <= self.topk <= 16:
            raise ValueError("tree_spec_decode.topk must be an integer in [1, 16]")
        penalty = self.depth_penalty
        if penalty is not None and (type(penalty) not in (int, float) or not math.isfinite(penalty) or penalty < 0):
            raise ValueError("tree_spec_decode.depth_penalty must be finite and nonnegative")

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise ValueError("tree_spec_decode must be an object")
        try:
            return cls(**value)
        except TypeError as exc:
            raise ValueError(f"Invalid tree_spec_decode options: {exc}") from exc

    def validate_backend(self, spec):
        if not self.enabled:
            return
        if getattr(spec, "method", None) not in ("dflash", "dspark"):
            raise ValueError("tree_spec_decode requires DFlash or DSpark")
        depth = spec.num_speculative_tokens
        if not depth or not depth <= self.budget <= depth * self.topk:
            raise ValueError("tree_spec_decode requires depth <= budget <= depth * topk")
        if getattr(spec, "enable_adaptive_verification", False) or getattr(
            spec, "num_speculative_tokens_per_batch_size", None
        ):
            raise ValueError("tree_spec_decode requires fixed verification depth")
