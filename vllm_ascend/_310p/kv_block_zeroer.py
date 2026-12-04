#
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

import ctypes
from collections.abc import Iterable
from functools import cache
from typing import Any

import torch
from vllm.logger import logger
from vllm.v1.worker.utils import AttentionGroup, KVBlockZeroer

from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
)

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only test environments
    torch_npu = None

_ACL_FORMAT_ND = 2
_ACL_FORMAT_FRACTAL_NZ = 29


@cache
def _get_acl_memset():
    try:
        memset = ctypes.CDLL("libascendcl.so").aclrtMemsetAsync
    except (AttributeError, OSError) as exc:
        logger.warning_once("aclrtMemsetAsync is unavailable; falling back to KV slice zeroing: %s", exc)
        return None
    memset.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_size_t, ctypes.c_void_p)
    memset.restype = ctypes.c_int
    return memset


def _can_use_direct_memset(kv: torch.Tensor) -> tuple[bool, int]:
    """Return (can_memset, block_bytes) only when dim-0 physical layout is proven safe."""
    if torch_npu is None:
        return False, 0
    if kv.device.type != "npu" or kv.ndim < 2 or kv.shape[0] <= 0:
        return False, 0
    if kv.storage_offset() != 0 or not kv.is_contiguous():
        return False, 0
    fmt = torch_npu.get_npu_format(kv)
    if fmt == _ACL_FORMAT_FRACTAL_NZ:
        # FRACTAL_NZ tiles the last two dims in 16x16 blocks; restricting to the
        # verified 4D 310P KV layout guarantees dim-0 is strictly outside the
        # fractalized axes, and 16-alignment avoids cross-block padding.
        if kv.ndim != 4 or kv.shape[-1] % 16 != 0 or kv.shape[-2] % 16 != 0:
            return False, 0
    elif fmt != _ACL_FORMAT_ND:
        return False, 0
    block_bytes = (kv.numel() // kv.shape[0]) * kv.element_size()
    if block_bytes <= 0 or kv.untyped_storage().nbytes() != kv.shape[0] * block_bytes:
        return False, 0
    return True, block_bytes


def _coalesce_block_ranges(block_ids: list[int], ratio: int) -> list[tuple[int, int]]:
    sorted_ids = sorted(set(block_ids))
    ranges: list[tuple[int, int]] = []
    run_start = run_prev = sorted_ids[0]
    for bid in sorted_ids[1:]:
        if bid == run_prev + 1:
            run_prev = bid
        else:
            ranges.append((run_start * ratio, (run_prev + 1) * ratio))
            run_start = run_prev = bid
    ranges.append((run_start * ratio, (run_prev + 1) * ratio))
    return ranges


class AscendKVBlockZeroer310(KVBlockZeroer):
    """310P KV block zeroer without Triton.

    Atlas 300I DUO does not support Triton. For MTP >= 2 hybrid models, newly
    allocated attention KV blocks must be zeroed directly.

    310P attention KV tensors use ``ACL_FORMAT_FRACTAL_NZ``. Calling
    ``kv[start:end].zero_()`` on an NZ tensor slice forces ``torch_npu`` to run
    full-tensor ``TransData(FRACTAL_NZ <-> ND)`` three times per call (~34 ms
    per layer per block). When the physical dim-0 block layout and bounds are
    verified, we zero the target byte ranges directly on the current NPU stream
    via ``aclrtMemsetAsync``; otherwise we fall back to ``kv[start:end].zero_()``.
    """

    def __init__(self, device: torch.device, pin_memory: bool) -> None:
        self.device = device
        self.pin_memory = pin_memory
        self._kv_tensors: list[torch.Tensor] = []
        # Parallel metadata aligned with _kv_tensors: (page_ratio, base_ptr, block_bytes, can_memset)
        self._kv_meta: list[tuple[int, int, int, bool]] = []
        self._logical_page_ratio: int = 1

    def init_meta(
        self,
        attn_groups_iter: Iterable["AttentionGroup"],
        kernel_block_sizes: list[list[int]],
        cache_dtype: str,
        runner_only_attn_layers: set[str],
        static_forward_context: dict[str, Any],
    ) -> None:
        seen_ptrs: set[int] = set()
        self._kv_tensors = []
        self._kv_meta = []
        self._logical_page_ratio = 1

        for group in attn_groups_iter:
            spec = group.kv_cache_spec
            if not isinstance(spec, FullAttentionSpec):
                continue
            if group.kv_cache_group_id >= len(kernel_block_sizes):
                continue
            # Always use the runner-adjusted kernel_block_sizes (allocator source of truth),
            # not group.kernel_block_size which can hold the pre-adjustment metadata value.
            kernel_bs = kernel_block_sizes[group.kv_cache_group_id][0]
            ratio = spec.block_size // kernel_bs
            if not self._kv_tensors:
                self._logical_page_ratio = ratio

            for layer_name in group.layer_names:
                if layer_name in runner_only_attn_layers:
                    continue
                kv_tuple = static_forward_context[layer_name].kv_cache
                assert len(kv_tuple) == 2, "K and V are not stored separately"
                for kv in kv_tuple:
                    dp = kv.data_ptr()
                    if dp in seen_ptrs:
                        continue
                    seen_ptrs.add(dp)
                    can_memset, block_bytes = _can_use_direct_memset(kv)
                    self._kv_tensors.append(kv)
                    self._kv_meta.append((ratio, dp, block_bytes, can_memset))

    def zero_block_ids(self, block_ids: list[int]) -> None:
        if not block_ids or not self._kv_tensors:
            return

        # Compatibility fallback when tests populate _kv_tensors directly without init_meta().
        if len(self._kv_meta) != len(self._kv_tensors):
            fallback_ranges = _coalesce_block_ranges(block_ids, self._logical_page_ratio)
            for start, end in fallback_ranges:
                for kv in self._kv_tensors:
                    kv[start:end].zero_()
            return

        memset = _get_acl_memset() if any(can_memset for _, _, _, can_memset in self._kv_meta) else None
        stream = torch.npu.current_stream(self.device).npu_stream if memset is not None else 0
        ranges_by_ratio: dict[int, list[tuple[int, int]]] = {}
        for kv, (ratio, base_ptr, block_bytes, can_memset) in zip(self._kv_tensors, self._kv_meta):
            ranges = ranges_by_ratio.get(ratio)
            if ranges is None:
                ranges = _coalesce_block_ranges(block_ids, ratio)
                ranges_by_ratio[ratio] = ranges
            num_phys_blocks = kv.shape[0]
            for start, end in ranges:
                if memset is not None and can_memset and 0 <= start < end <= num_phys_blocks:
                    nbytes = (end - start) * block_bytes
                    dest_max = (num_phys_blocks - start) * block_bytes
                    ret = memset(base_ptr + start * block_bytes, dest_max, 0, nbytes, stream)
                    if ret == 0:
                        continue
                    logger.warning_once("aclrtMemsetAsync failed with error %d; falling back to KV slice zeroing.", ret)
                kv[start:end].zero_()
