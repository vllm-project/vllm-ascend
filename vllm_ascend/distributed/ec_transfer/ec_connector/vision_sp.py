# SPDX-License-Identifier: Apache-2.0
"""Assign one publisher to each sequence-parallel vision encoder."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.logger import logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator


def is_vision_sp_follower(vllm_config: VllmConfig, tp: GroupCoordinator) -> bool:
    """Only TP rank zero publishes the full embedding, including on the whole-image path."""
    if tp.world_size != vllm_config.parallel_config.tensor_parallel_size or not 0 <= tp.rank_in_group < tp.world_size:
        raise RuntimeError("Vision SP requires the configured encoder TP group")
    follower = tp.rank_in_group != 0
    logger.info("Vision SP encoder TP rank %d, EC publisher=%s", tp.rank_in_group, not follower)
    return follower
