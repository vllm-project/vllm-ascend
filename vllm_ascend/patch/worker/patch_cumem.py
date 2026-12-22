# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Keep CuMem from rewriting global allocator settings for NPU pluggable pools."""

from vllm.device_allocator import alloc_conf, cumem
from vllm.platforms import current_platform


def _pool_alloc_conf() -> str:
    # torch_npu already uses non-expandable segments for pluggable pools.
    if current_platform.device_type == "npu":
        return ""
    return alloc_conf.current_alloc_conf()


def install() -> None:
    """Adapt only the reader imported by CuMem, leaving other callers alone."""
    if cumem.current_alloc_conf is _pool_alloc_conf:
        return
    if cumem.current_alloc_conf is not alloc_conf.current_alloc_conf:
        raise RuntimeError("CaMem cannot replace an existing custom CuMem config reader")
    cumem.current_alloc_conf = _pool_alloc_conf
