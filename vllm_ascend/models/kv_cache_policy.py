# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Scheduler-safe model policies for placement beyond Core's default layout."""

from collections.abc import Callable
from dataclasses import dataclass

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup


@dataclass(frozen=True)
class KVCacheLayoutPolicy:
    """Pair a model family's grouping rule with its physical placement rule."""

    name: str
    get_groups: Callable[..., list[KVCacheGroup] | None]
    matches_groups: Callable[[VllmConfig, list[KVCacheGroup]], bool]
    place_groups: Callable[..., KVCacheConfig | None]


def get_layout_policies() -> tuple[KVCacheLayoutPolicy, ...]:
    """Resolve in priority order on both global and PP-projected inputs."""
    from vllm_ascend.models.deepseek_v4 import cache_config as v4
    from vllm_ascend.models.deepseek_v41 import cache_config as v41
    from vllm_ascend.models.glm5next import cache_config as glm
    from vllm_ascend.models.kimi_k3 import paired_sfa_cache as kimi
    from vllm_ascend.models.qwen4_exp import cache_config as qsa
    from vllm_ascend.models.step5 import cache_config as step5

    return tuple(model.kv_cache_policy() for model in (v41, step5, kimi, glm, qsa, v4))
