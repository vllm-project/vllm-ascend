# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Ascend adapters for the upstream ``vllm.preload`` IPC weight cache.

Ascend preload follows the vLLM commit pinned by vllm-ascend main, which ships
``vllm.preload``. Released vLLM v0.34.0 and v0.35.0 still use the earlier
``weight_cache`` layout, which Ascend does not adapt; ordinary loading there
stays available and ``load_format="ipc_cache"`` is rejected at startup.
"""

import importlib.util

PRELOAD_MODULE = "vllm.preload"
PRELOAD_REQUIREMENT = (
    f"a vLLM build that provides {PRELOAD_MODULE} (the vLLM main commit pinned by vllm-ascend main "
    "or newer; vLLM v0.34.0 and v0.35.0 releases are unsupported)"
)


def preload_supported() -> bool:
    # Feature detection instead of a version check: v0.35.0 is newer than
    # 0.34.0 but still ships the old weight_cache layout.
    return importlib.util.find_spec(PRELOAD_MODULE) is not None


def check_preload_supported() -> None:
    if not preload_supported():
        raise ValueError(
            f"Ascend preload (load_format='ipc_cache') requires {PRELOAD_REQUIREMENT}. "
            "Upgrade vLLM or use another load format."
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
