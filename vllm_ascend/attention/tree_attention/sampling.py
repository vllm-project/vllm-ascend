# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-local request admission for target-only tree verification."""

from __future__ import annotations

import copy
import importlib.metadata
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor

from vllm_ascend.attention.tree_attention.common_tree import TreeSpecConfig

if TYPE_CHECKING:
    import torch
    from vllm.config import ModelConfig, VllmConfig
    from vllm.sampling_params import SamplingParams


class TreeSamplingGuard(LogitsProcessor):
    """Use the V2 per-engine validation hook without modifying any logits."""

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        TreeSpecConfig.validate_sampling_params(sampling_params)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        # Direct EngineCore clients can bypass the frontend. False preserves
        # the native greedy fast path for the initial token.
        self.validate_params(sampling_params)
        return False

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        return logits


# vLLM resolves the same import name in its frontend and worker processes.
_GUARD = f"{TreeSamplingGuard.__module__}:{TreeSamplingGuard.__qualname__}"


def check_tree_processors(model_config: ModelConfig) -> None:
    """Reject modifiers that verification of vocabulary shards would bypass."""
    configured = getattr(model_config, "logits_processors", None)
    if configured and configured != [_GUARD]:
        raise ValueError("MegaTree does not support custom logits processors")
    if importlib.metadata.entry_points(group="vllm.logits_processors"):
        raise ValueError("MegaTree does not support installed logits processor plugins")


def register_tree_sampling_guard(vllm_config: VllmConfig) -> None:
    """Install after validation, without mutating settings shared by other engines."""
    if vllm_config.model_config.logits_processors == [_GUARD]:
        return
    model_config = copy.copy(vllm_config.model_config)
    model_config.logits_processors = [_GUARD]
    vllm_config.model_config = model_config
