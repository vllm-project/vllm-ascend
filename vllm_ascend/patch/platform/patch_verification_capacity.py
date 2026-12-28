# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Reserve decode-side verification rows outside the public context limit.

Graph-only fine-grained TP needs every DP rank to replay a captured decode
graph.  Near the context limit the scheduler otherwise shortens a speculative
verification step below ``1 + num_speculative_tokens`` and the whole DP group
falls back to eager execution.  This module gives those verification rows a
private engine-side capacity while keeping the public model context and the
output stopping limit unchanged.
"""

from __future__ import annotations

import math
from typing import Any

from vllm.logger import init_logger
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

# Start with the model whose target and DSpark position paths were exercised
# end to end on this release branch.  Extend this set only together with the
# matching RoPE/tail-position coverage.
_AUDITED_TARGET_ARCHITECTURES = frozenset({"KimiK31ForConditionalGeneration"})


def _decode_graph_is_full(config: Any) -> bool:
    from vllm.config import CUDAGraphMode

    mode = config.compilation_config.cudagraph_mode
    decode_mode = mode.decode_mode() if hasattr(mode, "decode_mode") else mode
    return decode_mode == CUDAGraphMode.FULL


def compute_verification_capacity(config: Any) -> int | None:
    """Return the internal verification limit, or ``None`` when inactive.

    The public limit stays available as ``config.model_config.max_model_len``
    until :func:`reserve_verification_capacity` raises the engine-private
    storage limit.  Call this only after the final configuration has been
    validated (in particular after fine-grained TP downgrade checks and final
    cudagraph-mode selection).
    """
    spec = getattr(config, "speculative_config", None)
    if spec is None or getattr(spec, "method", None) != "dspark":
        return None
    if getattr(spec, "num_speculative_tokens", 0) <= 0:
        return None
    if getattr(spec, "enable_adaptive_verification", False):
        return None
    uses_dynamic = getattr(spec, "uses_dynamic_speculative_decoding", None)
    if callable(uses_dynamic) and uses_dynamic():
        return None

    target = config.model_config
    if getattr(target, "architecture", None) not in _AUDITED_TARGET_ARCHITECTURES:
        return None
    if getattr(target, "enforce_eager", False):
        return None
    if getattr(target, "original_max_model_len", None) == -1:
        return None

    kv_transfer = getattr(config, "kv_transfer_config", None)
    if (
        kv_transfer is None
        or getattr(kv_transfer, "kv_role", None) != "kv_consumer"
        or not getattr(kv_transfer, "is_kv_consumer", False)
        or getattr(kv_transfer, "is_kv_producer", False)
    ):
        return None

    scheduler = config.scheduler_config
    from vllm_ascend.core.recompute_scheduler import RecomputeSchedulerConfig

    if not isinstance(scheduler, RecomputeSchedulerConfig):
        return None

    parallel = config.parallel_config
    if parallel.data_parallel_size <= 1 or parallel.pipeline_parallel_size != 1:
        return None

    if not _decode_graph_is_full(config):
        return None

    from vllm_ascend.ascend_config import get_ascend_config

    if not get_ascend_config().finegrained_tp_config.requires_graph(config):
        return None

    # K > 0.  Async scheduling can keep one verification step in flight; its
    # drafts must remain schedulable until rejection rolls them back.
    num_spec = int(spec.num_speculative_tokens)
    in_flight = 2 if scheduler.async_scheduling else 1
    return int(target.max_model_len) + num_spec * in_flight


def _allocation_alignment(config: Any, public_max_model_len: int) -> int:
    """Keep internal storage aligned with the existing hybrid block geometry."""
    block_size = int(config.cache_config.block_size)
    alignment = block_size
    mamba_block_size = getattr(config.cache_config, "mamba_block_size", None)
    # With prefix caching disabled this is derived from max_model_len and is
    # changed to the internal allocation below.  With prefix caching enabled
    # it is a real cache granularity and must stay unchanged.
    if config.cache_config.enable_prefix_caching and mamba_block_size not in (None, public_max_model_len):
        alignment = math.lcm(alignment, int(mamba_block_size))
    return alignment


def reserve_verification_capacity(config: Any) -> None:
    """Apply the private capacity before workers and KV cache planning start.

    Only the engine subprocess mutates its config here.  The API server and
    the scheduler's public stopping limit continue to use the user-visible
    ``max_model_len``.
    """
    capacity = compute_verification_capacity(config)
    if capacity is None:
        return

    from vllm_ascend.core.recompute_scheduler import RecomputeSchedulerConfig

    scheduler = config.scheduler_config
    if not isinstance(scheduler, RecomputeSchedulerConfig):
        return
    if scheduler.decode_verification_capacity is not None:
        return

    public_limit = int(config.model_config.max_model_len)
    alignment = _allocation_alignment(config, public_limit)
    # Round allocation, not the scheduling limit.  An unaligned context-sized
    # Mamba block can inflate the hybrid KV group LCM and graph workspace.
    allocation = int(round_up(capacity, alignment))

    scheduler.public_max_model_len = public_limit
    scheduler.decode_verification_capacity = capacity

    # Keep the public config unchanged.  This engine-private limit only sizes
    # workers, request state, block tables and KV planning for verification
    # rows that the scheduler is allowed to issue.
    config.model_config.max_model_len = allocation
    draft = getattr(config.speculative_config, "draft_model_config", None)
    if draft is not None:
        draft.max_model_len = allocation
    if not config.cache_config.enable_prefix_caching:
        config.cache_config.mamba_block_size = allocation

    logger.info(
        "Reserved internal verification capacity for graph-only fine-grained TP: "
        "public max_model_len=%d, verification capacity=%d, aligned allocation=%d",
        public_limit,
        capacity,
        allocation,
    )
