# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
# 1 GiB hugepage KV-cache backing slab allocation adapted from DeepInfer's
# ACL_MEM_MALLOC_HUGE1G_ONLY strategy (deepseek-ai/DeepInfer@70081482).

from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch
from vllm.logger import logger
from vllm.utils.mem_constants import GiB_bytes

import vllm_ascend.envs as envs_ascend
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

if TYPE_CHECKING:
    from vllm.config import VllmConfig

HUGE1G_PAGE_BYTES = 1 << 30
# Minimum alignment for sub-allocations sliced out of a shared 1 GiB slab when
# KV transfer does not mandate a larger (2 MiB) buffer alignment.
DEFAULT_SLAB_SLICE_ALIGNMENT = 256

_ACTIVE_HUGE1G_SLAB_POOL: ContextVar[Huge1GKVCacheSlabPool | None] = ContextVar(
    "vllm_ascend_active_huge1g_kv_slab_pool",
    default=None,
)


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return (value + alignment - 1) // alignment * alignment


def _parse_optional_bool_env(name: str, raw: str | None) -> bool | None:
    if raw is None or not raw.strip():
        return None
    value = raw.strip()
    if value == "1":
        return True
    if value == "0":
        return False
    raise ValueError(f"Invalid value for environment variable {name}: {raw!r}. Expected '0' or '1'.")


def is_huge1g_kv_cache_enabled(vllm_config: VllmConfig | None) -> bool:
    """Return whether 1 GiB hugepage KV-cache allocation should be attempted."""
    model_config = getattr(vllm_config, "model_config", None)
    if getattr(model_config, "enable_sleep_mode", False):
        logger.info_once("Skipping 1 GiB hugepage KV cache allocation because sleep mode requires CaMemAllocator.")
        return False

    env_override = _parse_optional_bool_env(
        "VLLM_ASCEND_ENABLE_KV_CACHE_HUGE1G",
        envs_ascend.VLLM_ASCEND_ENABLE_KV_CACHE_HUGE1G,
    )
    if env_override is not None:
        return env_override

    try:
        return bool(get_ascend_config().enable_kv_cache_huge1g)
    except Exception:
        return get_current_hardware_profile().supports(HardwareCapability.HUGE1G_KV_CACHE)


def supports_huge1g_malloc() -> bool:
    """Return whether the compiled C++ extension exposes ACL_MEM_MALLOC_HUGE1G_ONLY."""
    c_ops = getattr(torch.ops, "_C_ascend", None)
    fn = getattr(c_ops, "supports_huge1g_malloc", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _release_cached_npu_memory() -> None:
    """Return PyTorch caching-allocator segments to CANN before 1 GiB malloc."""
    gc.collect()
    npu = getattr(torch, "npu", None)
    empty_cache = getattr(npu, "empty_cache", None)
    if callable(empty_cache):
        empty_cache()


def _resolve_npu_device_index(device: torch.device | str) -> int:
    resolved = torch.device(device)
    if resolved.index is not None:
        return int(resolved.index)
    npu = getattr(torch, "npu", None)
    current_device = getattr(npu, "current_device", None)
    if callable(current_device):
        return int(current_device())
    return 0


def _get_free_huge1g_memory(device: torch.device) -> int | None:
    """Query free 1 GiB backing after the full-size attempt released idle segments."""
    c_ops = getattr(torch.ops, "_C_ascend", None)
    query = getattr(c_ops, "get_free_huge1g_memory", None)
    if query is None:
        return None
    try:
        return query(_resolve_npu_device_index(device))
    except RuntimeError as error:
        logger.debug("Could not query free 1 GiB pages on %s (%s)", device, error)
        return None


def try_allocate_huge1g_int8_tensor(
    num_bytes: int,
    device: torch.device | str,
    *,
    vllm_config: VllmConfig | None = None,
    zero_init: bool = True,
) -> torch.Tensor | None:
    """Try to allocate a 1D int8 NPU tensor backed by 1 GiB hugepages.

    Returns ``None`` when the feature is disabled, unsupported by the runtime or
    hardware, the request is smaller than 1 GiB, or ``aclrtMalloc`` cannot
    satisfy the 1 GiB-rounded request so the caller can fall back cleanly to
    standard ``torch.zeros``.
    """
    resolved_device = torch.device(device)
    if num_bytes < HUGE1G_PAGE_BYTES or resolved_device.type != "npu":
        return None
    if not is_huge1g_kv_cache_enabled(vllm_config):
        return None
    if not supports_huge1g_malloc():
        return None

    c_ops = getattr(torch.ops, "_C_ascend", None)
    alloc_fn = getattr(c_ops, "allocate_huge1g_int8_tensor", None)
    if alloc_fn is None:
        return None

    _release_cached_npu_memory()
    device_index = _resolve_npu_device_index(resolved_device)
    try:
        slab = alloc_fn(int(num_bytes), device_index)
    except Exception as exc:
        logger.warning(
            "1 GiB hugepage KV cache allocation raised %s for %.2f GiB on %s; falling back to default NPU allocator.",
            exc,
            num_bytes / GiB_bytes,
            resolved_device,
        )
        return None

    if slab is None:
        aligned_gib = _align_up(num_bytes, HUGE1G_PAGE_BYTES) // HUGE1G_PAGE_BYTES
        logger.warning(
            "aclrtMalloc(ACL_MEM_MALLOC_HUGE1G_ONLY) returned null for %.2f GiB "
            "(aligned=%d GiB) on %s; falling back to default NPU allocator.",
            num_bytes / GiB_bytes,
            aligned_gib,
            resolved_device,
        )
        return None

    if zero_init:
        slab.zero_()

    aligned_gib = _align_up(num_bytes, HUGE1G_PAGE_BYTES) // HUGE1G_PAGE_BYTES
    logger.info(
        "Allocated %.2f GiB KV cache slab with 1 GiB hugepages (backing=%d GiB, ptr=0x%x, device=%s).",
        num_bytes / GiB_bytes,
        aligned_gib,
        slab.data_ptr(),
        resolved_device,
    )
    return slab


class Huge1GKVCacheSlabPool:
    """Slices aligned per-layer int8 KV-cache views from one 1 GiB hugepage slab.

    Allocating ``ACL_MEM_MALLOC_HUGE1G_ONLY`` per layer would round each small
    layer buffer up to 1 GiB and waste tens of GiB of HBM. Instead, allocate a
    single contiguous 1 GiB-aligned slab for the whole KV-cache pool, zero it
    once on device, and carve aligned contiguous views for each layer.
    """

    def __init__(
        self,
        slab: torch.Tensor,
        device: torch.device | str,
        min_slice_alignment: int = DEFAULT_SLAB_SLICE_ALIGNMENT,
    ):
        self._slab = slab
        self._device = torch.device(device)
        self._min_slice_alignment = max(1, int(min_slice_alignment))
        self._offset = 0
        self._alloc_count = 0
        self._overflow_count = 0

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def capacity_bytes(self) -> int:
        return int(self._slab.numel())

    @property
    def used_bytes(self) -> int:
        return self._offset

    @property
    def alloc_count(self) -> int:
        return self._alloc_count

    @property
    def overflow_count(self) -> int:
        return self._overflow_count

    @classmethod
    def try_create(
        cls,
        total_bytes: int,
        device: torch.device | str,
        *,
        min_slice_alignment: int = DEFAULT_SLAB_SLICE_ALIGNMENT,
        vllm_config: VllmConfig | None = None,
        allow_partial: bool = True,
    ) -> Huge1GKVCacheSlabPool | None:
        resolved_device = torch.device(device)
        if total_bytes < HUGE1G_PAGE_BYTES or resolved_device.type != "npu":
            return None
        slab = try_allocate_huge1g_int8_tensor(
            total_bytes,
            resolved_device,
            vllm_config=vllm_config,
            zero_init=True,
        )
        if slab is None and allow_partial:
            available_bytes = _get_free_huge1g_memory(resolved_device)
            partial_bytes = total_bytes if available_bytes is None else min(total_bytes, available_bytes)
            floored_bytes = (partial_bytes // HUGE1G_PAGE_BYTES) * HUGE1G_PAGE_BYTES
            if floored_bytes >= HUGE1G_PAGE_BYTES and floored_bytes < total_bytes:
                slab = try_allocate_huge1g_int8_tensor(
                    floored_bytes,
                    resolved_device,
                    vllm_config=vllm_config,
                    zero_init=True,
                )
                if slab is not None:
                    logger.info(
                        "Using partial 1 GiB hugepage KV slab (%.2f / %.2f GiB); "
                        "remaining tail buffers will use the default NPU allocator.",
                        floored_bytes / GiB_bytes,
                        total_bytes / GiB_bytes,
                    )
        if slab is None:
            return None
        return cls(slab=slab, device=resolved_device, min_slice_alignment=min_slice_alignment)

    def allocate(self, numel: int, alignment: int = DEFAULT_SLAB_SLICE_ALIGNMENT) -> torch.Tensor | None:
        """Carve a contiguous aligned ``numel``-byte int8 view from the slab.

        Returns ``None`` if the remaining capacity cannot satisfy the request so
        the caller can fall back transparently to ``torch.zeros``.
        """
        if numel <= 0:
            raise ValueError(f"Invalid cache tensor size: {numel}")
        slice_align = max(self._min_slice_alignment, int(alignment))
        # The slab base pointer is 1 GiB aligned on NPU; compute the exact start
        # offset from the actual base pointer so CPU unit tests also satisfy
        # arbitrary alignment invariants.
        base_ptr = self._slab.data_ptr()
        aligned_ptr = _align_up(base_ptr + self._offset, slice_align)
        start = aligned_ptr - base_ptr
        end = start + numel
        if end > self._slab.numel():
            self._overflow_count += 1
            return None
        self._offset = end
        self._alloc_count += 1
        return self._slab[start:end]


def get_active_huge1g_slab_pool() -> Huge1GKVCacheSlabPool | None:
    return _ACTIVE_HUGE1G_SLAB_POOL.get()


@contextmanager
def active_huge1g_slab_pool(pool: Huge1GKVCacheSlabPool | None) -> Iterator[Huge1GKVCacheSlabPool | None]:
    token = _ACTIVE_HUGE1G_SLAB_POOL.set(pool)
    try:
        yield pool
    finally:
        _ACTIVE_HUGE1G_SLAB_POOL.reset(token)
