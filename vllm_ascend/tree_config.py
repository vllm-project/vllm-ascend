# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dependency-free schema shared by early platform setup and AscendConfig."""

import math
from dataclasses import dataclass
from typing import Literal


def normalize_tree_config(additional_config):
    """Canonicalize in place before model and worker code read the raw config."""
    if additional_config is None or "tree_spec_config" not in additional_config:
        return
    if "tree_spec_decode" in additional_config:
        raise ValueError("Specify only one of tree_spec_decode and tree_spec_config")
    additional_config["tree_spec_decode"] = additional_config.pop("tree_spec_config")


@dataclass(frozen=True)
class TreeSpecDecodeConfig:
    enabled: bool = False
    budget: int = 0
    topk: int = 1
    depth_penalty: float | None = None
    keep_origin_chain: bool = False
    tree_builder_mode: Literal["legacy", "best-first"] = "legacy"
    max_depth: int | None = None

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
        if self.tree_builder_mode not in ("legacy", "best-first"):
            raise ValueError("tree_spec_decode.tree_builder_mode must be 'legacy' or 'best-first'")
        if self.max_depth is not None and (type(self.max_depth) is not int or self.max_depth < 1):
            raise ValueError("tree_spec_decode.max_depth must be a positive integer")
        if self.tree_builder_mode == "best-first" and (penalty or self.keep_origin_chain):
            raise ValueError("best-first does not support nonzero depth_penalty or keep_origin_chain")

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
        depth = getattr(spec, "num_speculative_tokens", None)
        if type(depth) is not int or not depth <= self.budget <= depth * self.topk:
            raise ValueError("tree_spec_decode requires depth <= budget <= depth * topk")
        if self.max_depth is not None and not 1 <= self.max_depth <= depth:
            raise ValueError("tree_spec_decode.max_depth must be in [1, num_speculative_tokens]")
        if self.tree_builder_mode == "best-first":
            if spec.method != "dspark":
                raise ValueError("best-first requires DSpark")
            levels = self.max_depth or depth
            if sum(self.topk**i for i in range(1, levels + 1)) < self.budget:
                raise ValueError("best-first budget exceeds reachable nodes at max_depth")
        if getattr(spec, "enable_adaptive_verification", False) or getattr(
            spec, "num_speculative_tokens_per_batch_size", None
        ):
            raise ValueError("tree_spec_decode requires fixed verification depth")
