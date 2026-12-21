# SPDX-License-Identifier: Apache-2.0
"""KV cache layout preferences for Ascend transfers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.utils import get_kv_connector_cache_layout

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def prefer_transfer_layout(config: VllmConfig, layouts: list[str]) -> list[str]:
    """Rank the block-outer HND fallback without changing backend support."""
    # Core maps the connector's legacy HND preference to LBHNC. If it
    # cannot match, Core falls back to the first common backend layout.
    if (
        "BLHNC" in layouts
        and "LBHNC" not in layouts
        and layouts[0] != "BLHNC"
        and config.cache_config.kv_cache_layout is None
        and envs.VLLM_KV_CACHE_LAYOUT is None
        and get_kv_connector_cache_layout(config) == "HND"
    ):
        return ["BLHNC", *(name for name in layouts if name != "BLHNC")]
    return layouts
