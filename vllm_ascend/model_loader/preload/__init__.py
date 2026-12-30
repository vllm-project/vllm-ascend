# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend adapters for the legacy vLLM preload daemon."""

import importlib.util

PRELOAD_REQUIREMENT = (
    "a vLLM build with the legacy vllm.preload WeightCacheDaemon API. "
    "The earlier weight_cache layout and the newer WeightVault API are unsupported"
)


def preload_supported() -> bool:
    # TODO: vllm-project/vllm#76924 kept vllm.preload but replaced the daemon.
    # Remove this legacy API check once Ascend supports WeightVault.
    if importlib.util.find_spec("vllm.preload") is None:
        return False

    from vllm.preload import daemon

    return hasattr(daemon, "WeightCacheDaemon") and hasattr(daemon, "_run_daemon")


def check_preload_supported() -> None:
    if not preload_supported():
        raise ValueError(
            f"Ascend preload (load_format='ipc_cache') requires {PRELOAD_REQUIREMENT}. "
            "Use a compatible vLLM build or another load format."
        )


def register_preload_loader() -> None:
    if not preload_supported():
        return
    # General plugins also run in spawned workers, before model construction.
    from vllm.model_executor import model_loader
    from vllm.model_executor.model_loader.ipc_weight_cache_loader import IpcWeightCacheLoader

    from .loader import AscendIpcWeightCacheLoader

    registry = model_loader._LOAD_FORMAT_TO_MODEL_LOADER
    current = registry.get("ipc_cache")
    if current is AscendIpcWeightCacheLoader:
        return
    if current is IpcWeightCacheLoader:
        # Expected platform adaptation of the upstream loader, not a conflict.
        registry["ipc_cache"] = AscendIpcWeightCacheLoader
        return

    # Preserve upstream warnings for unexpected conflicts with other plugins.
    model_loader.register_model_loader("ipc_cache")(AscendIpcWeightCacheLoader)
