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
    if transfer is not None:
        # Limit PD to the non-pooled pull producer. Its prefix lookup and
        # final state transfer share the same truncated prompt endpoint.
        if (
            transfer.kv_connector != "MooncakeConnectorV2"
            or transfer.kv_role != "kv_producer"
            or set(transfer.kv_connector_extra_config or {}) != {"prefill", "decode"}
            or not getattr(vllm_config.model_config, "enforce_eager", False)
        ):
            return False

    parallel = vllm_config.parallel_config
    cache = vllm_config.cache_config
    if (
        not getattr(cache, "enable_prefix_caching", False)
        or getattr(cache, "prefix_cache_retention_interval", None) != 0
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
        or getattr(parallel, "use_ubatching", False)
    ):
        return False

    scheduler = vllm_config.scheduler_config
    return (
        scheduler.scheduler_cls in (None, _default_scheduler_path(vllm_config))
        and getattr(vllm_config, "diffusion_config", None) is None
        and not getattr(scheduler, "enable_balance_scheduling", False)
    )


def get_gdn_scheduler_cls(vllm_config: VllmConfig) -> str | None:
    """Return the default scheduler path for an eligible configuration."""
    return _default_scheduler_path(vllm_config) if is_gdn_checkpoint_eligible(vllm_config) else None


def is_gdn_checkpoint_producer(vllm_config: VllmConfig) -> bool:
    """Return whether the configuration is an eligible PD producer."""
    if vllm_config.kv_transfer_config is None:
        return False
    return is_gdn_checkpoint_eligible(vllm_config)
