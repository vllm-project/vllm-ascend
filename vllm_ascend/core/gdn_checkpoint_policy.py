# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Scheduling policy for GDN internal prefill checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def _default_scheduler_path(vllm_config: VllmConfig) -> str:
    scheduler = vllm_config.scheduler_config
    async_scheduling = getattr(scheduler, "async_scheduling", False)
    name = "AsyncScheduler" if async_scheduling else "Scheduler"
    module = "vllm.v1.core.sched.async_scheduler" if async_scheduling else "vllm.v1.core.sched.scheduler"
    return f"{module}.{name}"


def is_gdn_checkpoint_eligible(vllm_config: VllmConfig) -> bool:
    """Return whether the configuration preserves checkpoint boundaries."""
    transfer = vllm_config.kv_transfer_config
    if transfer is None:
        # Local prefill keeps the original checkpoint eligibility. Layer
        # initialization performs the model and cache capability checks.
        return True

    # Limit PD to the non-pooled pull producer. Its prefix lookup and final
    # state transfer share the same truncated prompt endpoint.
    extra_config = transfer.kv_connector_extra_config or {}
    if (
        transfer.kv_connector != "MooncakeConnectorV2"
        or transfer.kv_role != "kv_producer"
        or not {"prefill", "decode"} <= set(extra_config)
        or "pool" in extra_config
        or extra_config.get("use_layerwise", False)
        or not getattr(vllm_config.model_config, "enforce_eager", False)
        or not getattr(vllm_config.cache_config, "enable_prefix_caching", False)
        or getattr(vllm_config.cache_config, "prefix_cache_retention_interval", None) != 0
        or getattr(vllm_config.parallel_config, "prefill_context_parallel_size", 1) != 1
        or getattr(vllm_config.parallel_config, "decode_context_parallel_size", 1) != 1
        or getattr(vllm_config.parallel_config, "use_ubatching", False)
    ):
        return False

    return True


def get_gdn_scheduler_cls(vllm_config: VllmConfig) -> str | None:
    """Return the default scheduler path for an eligible configuration."""
    return _default_scheduler_path(vllm_config) if is_gdn_checkpoint_eligible(vllm_config) else None


def is_gdn_checkpoint_producer(vllm_config: VllmConfig) -> bool:
    """Return whether the configuration is an eligible PD producer."""
    if vllm_config.kv_transfer_config is None:
        return False
    return is_gdn_checkpoint_eligible(vllm_config)
