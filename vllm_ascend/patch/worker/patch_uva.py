# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/block_table.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
import math
import os
from collections.abc import Callable, Sequence
from importlib.metadata import version
from typing import Final, cast

import numpy as np
import torch
import vllm.v1.worker.gpu.buffer_utils
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend import envs
from vllm_ascend.utils import vllm_version_is

#: Default floor for routing a buffer through real NPU UVA. Anything smaller
#: stays on the device, where kernels may use scalar accesses and atomics.
_DEFAULT_UVA_MIN_BYTES: Final[int] = 256 << 20


def check_triton_ascend_version_valid() -> bool:
    """
    Check triton-ascend version and warn about UVA feature disablement.
    If the installed version isn't affected by the UVA issue, return True.
    """
    # Triton Ascend versions affected by the UVA pointer validation issue.
    UVA_INCOMPATIBLE_VERSIONS = ("3.2.1", "3.2.2")
    installed_version = version("triton-ascend")
    if installed_version in UVA_INCOMPATIBLE_VERSIONS:
        logger.warning(
            "triton-ascend %s disables the UVA feature.\n"
            "Related bug issue: https://github.com/triton-lang/triton-ascend/issues/783",
            installed_version,
        )
        return False
    return True


def is_uva_available() -> bool:
    """check if uva feature is supported in this environment"""
    # FIXME(chenboxun): Some triton-ascend versions reject pinned CPU tensors.
    # Thus UVA is disabled for affected versions.
    # (Related bug issue link: https://github.com/triton-lang/triton-ascend/issues/783)
    return (
        "pinned_mem_register:True" in os.environ.get("PYTORCH_NPU_ALLOC_CONF", {})
        and check_triton_ascend_version_valid()
    )


def _real_uva_min_bytes() -> int:
    """Smallest buffer routed through real NPU UVA.

    Ascend kernels only reach UVA host memory with block-wide accesses: vector
    loads/stores work, but a *scalar* access (or an atomic) to host memory
    faults the AI core with "The scalar instruction accesses an invalid GM
    address or the cross-device memory access times out" and can hang the
    device. The sampler reads per-request state one element at a time
    (temperature, top_k, seeds, prompt_len, prefill_len), so those tensors must
    stay device-resident even when UVA is enabled.

    Only the large, cold tables are worth mapping: the dense all-token-id table
    (int32, max_num_reqs x max_model_len) is touched exclusively through masked
    block loads and stores. A size floor keeps the two classes apart without
    naming call sites.
    """
    raw = envs.VLLM_ASCEND_UVA_MIN_BYTES
    if raw is None:
        return _DEFAULT_UVA_MIN_BYTES
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        logger.warning(
            "Invalid VLLM_ASCEND_UVA_MIN_BYTES=%r; using %d bytes.",
            raw,
            _DEFAULT_UVA_MIN_BYTES,
        )
        return _DEFAULT_UVA_MIN_BYTES


def _map_real_uva(cpu: torch.Tensor) -> torch.Tensor | None:
    """Return an NPU view of pinned host memory, or None when unsupported."""
    import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401

    return torch.ops._C_ascend.get_npu_view_from_cpu_tensor(cpu)


def _buffer_nbytes(size: int | Sequence[int], dtype: torch.dtype) -> int:
    numel = size if isinstance(size, int) else math.prod(size)
    return int(numel) * dtype.itemsize


def get_row_indices_from_key(key: int | slice | tuple, dim_size: int) -> set[int]:
    """get the set of row indices involved in the given key."""
    if isinstance(key, int):
        # parse index such as np[1]
        key = key if key >= 0 else dim_size + key
        # handle negative index
        if key < 0 or key >= dim_size:
            raise IndexError(f"row index {key} out of [0, {dim_size})")
        return {key}
    elif isinstance(key, slice):
        # parse slice such as np[1:3]
        start, stop, step = key.indices(dim_size)
        return set(range(start, stop, step))
    elif isinstance(key, tuple):
        # parse row slice such as np[1,:100]
        if len(key) == 0:
            return set(range(dim_size))
        return get_row_indices_from_key(key[0], dim_size)
    else:
        # for other types such as list/ndarray, we return all rows.
        return set(range(dim_size))


class MonitoredNumPyArray:
    """A wrapper around a NumPy array that monitors modifications."""

    def __init__(self, array: np.ndarray, callback: Callable, prefix_callback: Callable | None = None):
        self._array = array
        self._callback = callback
        self._prefix_callback = prefix_callback

    def __setitem__(self, key, value):
        self._array[key] = value
        dim_size = self._array.shape[0]
        slice_key = key[0] if isinstance(key, tuple) and key else key
        if self._prefix_callback is not None and isinstance(slice_key, slice):
            start, stop, step = slice_key.indices(dim_size)
            if start == 0 and step == 1:
                self._prefix_callback(stop)
                return
        row_indices = get_row_indices_from_key(key, dim_size)
        for row in row_indices:
            self._callback(row)

    def __getitem__(self, key):
        return self._array[key]

    def __getattr__(self, name):
        return getattr(self._array, name)


class MonitoredTorchTensor:
    """A wrapper around a torch tensor that monitors modifications."""

    def __init__(self, tensor: torch.Tensor, callback: Callable, prefix_callback: Callable | None = None):
        self._tensor = tensor
        self._callback = callback
        self._prefix_callback = prefix_callback

    def __setitem__(self, key, value):
        self._tensor[key] = value
        dim_size = self._tensor.size(0)
        slice_key = key[0] if isinstance(key, tuple) and key else key
        if self._prefix_callback is not None and isinstance(slice_key, slice):
            start, stop, step = slice_key.indices(dim_size)
            if start == 0 and step == 1:
                self._prefix_callback(stop)
                return
        row_indices = get_row_indices_from_key(key, dim_size)
        for row in row_indices:
            self._callback(row)

    def __getitem__(self, key):
        return self._tensor[key]

    def __getattr__(self, name):
        return getattr(self._tensor, name)


def _zeros_on_npu(cpu: torch.Tensor) -> torch.Tensor:
    """Zero an NPU buffer matching ``cpu``.

    ``aclnnInplaceZero`` rejects ``DT_UINT64``. Prompt-embeds pointer tables
    use that dtype, so zero an int64 allocation and view it back. The zero
    bit pattern is identical, and callers still see ``uint64``.
    """
    if cpu.dtype == torch.uint64:
        return torch.zeros(cpu.shape, dtype=torch.int64, device="npu").view(torch.uint64)
    return torch.zeros_like(cpu, device="npu")


def _int64_storage(tensor: torch.Tensor) -> torch.Tensor:
    """View a uint64 tensor as int64 so NPU copy kernels accept it."""
    if tensor.dtype == torch.uint64:
        return tensor.view(torch.int64)
    return tensor


class UvaBufferWrapper:
    """
    Ascend NPU doesn't support UVA tensors directly.
    This is a wrapper class that provides CPU and NPU views of a UVA tensor.
    However if users add environment parameter below, UVA feature is Supported.
    os.environ['PYTORCH_NPU_ALLOC_CONF'] = 'pinned_mem_register:True'
    """

    def __init__(self, size: int | Sequence[int], dtype: torch.dtype):
        self._cpu: torch.Tensor = torch.zeros(size, dtype=dtype, device="cpu", pin_memory=True)
        self._np: np.ndarray = self._cpu.numpy()
        self._modified_indices: set[int] = set()
        self._dirty_prefix_end = 0
        # Small, hot buffers (per-request sampler state and the staged-write
        # pools) stay device-resident: kernels touch them with scalar accesses,
        # which cannot read host memory. See _real_uva_min_bytes().
        requested_real_uva = is_uva_available() and _buffer_nbytes(size, dtype) >= _real_uva_min_bytes()
        view = _map_real_uva(self._cpu) if requested_real_uva else None
        self._use_real_uva = view is not None
        if requested_real_uva and not self._use_real_uva:
            logger.warning_once("Pinned CPU memory is not mapped for NPU UVA; using the async H2D fallback")
        self._uva: torch.Tensor = view if view is not None else _zeros_on_npu(self._cpu)

    def _mark_cpu_modified(self, key: int):
        self._modified_indices.add(key)

    def _mark_prefix_modified(self, end: int) -> None:
        # UvaBufferPool writes [:n]; retain one bound instead of n Python indices.
        self._dirty_prefix_end = max(self._dirty_prefix_end, end)

    @property
    def cpu(self):
        return (
            self._cpu
            if self._use_real_uva
            else MonitoredTorchTensor(self._cpu, self._mark_cpu_modified, self._mark_prefix_modified)
        )

    @property
    def np(self):
        return (
            self._np
            if self._use_real_uva
            else MonitoredNumPyArray(self._np, self._mark_cpu_modified, self._mark_prefix_modified)
        )

    def _sync_dirty_rows(self) -> None:
        if self._use_real_uva:
            return
        prefix_end = self._dirty_prefix_end
        if prefix_end:
            _int64_storage(self._uva[:prefix_end]).copy_(_int64_storage(self._cpu[:prefix_end]), non_blocking=True)
        # Sparse writes can precede or follow a prefix write. Only copy rows
        # outside the prefix, and retire both markers after successful enqueue.
        dirty_rows = sorted(row for row in self._modified_indices if row >= prefix_end)
        if dirty_rows:
            n_dirty = len(dirty_rows)
            start_row = dirty_rows[0]
            if dirty_rows[-1] - start_row == n_dirty - 1:
                # Individual row marks can cover any contiguous range.
                # Slice copy_ preserves the pinned source for async DMA.
                _int64_storage(self._uva[start_row : start_row + n_dirty]).copy_(
                    _int64_storage(self._cpu[start_row : start_row + n_dirty]), non_blocking=True
                )
            else:
                # Sparse modification pattern — fall back to indexed copy.
                # Explicitly re-pin the CPU source so that non_blocking is
                # not silently degraded. uint64 is copied through its int64
                # storage because NPU rejects DT_UINT64 in the copy kernel.
                src = self._cpu[dirty_rows].pin_memory()
                if src.dtype == torch.uint64:
                    copied = _int64_storage(src).to(device="npu", non_blocking=True)
                    _int64_storage(self._uva)[dirty_rows] = copied
                else:
                    self._uva[dirty_rows] = src.to(device="npu", non_blocking=True)
        self._modified_indices.clear()
        self._dirty_prefix_end = 0

    def uva(self, n: int | None = None) -> torch.Tensor:
        """Get the device data of the buffer.

        vLLM main (#56908) turned UvaBuffer.uva into a method taking an
        optional row count; the pool and StagedWriteTensor call it.
        """
        self._sync_dirty_rows()
        return self._uva if n is None else self._uva[:n]

    def copy_chunks_to_uva(self, chunks: Sequence, n: int) -> torch.Tensor:
        """Concatenate staged chunks into the CPU mirror and mark them dirty.

        vLLM main (#63633) stages values by reference and copies them with
        ``np.concatenate(out=...)``, which bypasses ``MonitoredNumPyArray``'s
        ``__setitem__``, so mark the written rows explicitly.
        """
        np.concatenate(chunks, out=self._np[:n], casting="unsafe")
        self._mark_prefix_modified(n)
        return self.uva(n)


vllm.v1.worker.gpu.buffer_utils.UvaBuffer = UvaBufferWrapper


def _prompt_embeds_device_readable(self, tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if self.use_uva and is_uva_available():
        import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401

        if not (tensor.is_pinned() and tensor.dtype == dtype and tensor.is_contiguous()):
            tensor = torch.empty(tensor.shape, dtype=dtype, device="cpu", pin_memory=True).copy_(tensor)
        # PromptEmbedsState stores data_ptr() in the kernel's pointer table.
        # Only the mapped view provides a device address for pinned host data.
        view = torch.ops._C_ascend.get_npu_view_from_cpu_tensor(tensor)
        if view is not None:
            return view
    return async_tensor_h2d(tensor, device=self.device, dtype=dtype).contiguous()


if not vllm_version_is("0.35.0"):
    from vllm.v1.worker.gpu.model_states.prompt_embeds import PromptEmbedsState

    PromptEmbedsState._device_readable = _prompt_embeds_device_readable


def _copy_chunks_to_uva(self, chunks: Sequence, n: int) -> torch.Tensor:
    buf = self._next_buf(n)
    if isinstance(buf, UvaBufferWrapper):
        return cast(UvaBufferWrapper, buf).copy_chunks_to_uva(chunks, n)
    # NonUvaBuffer keeps its own CPU mirror and copy on uva().
    np.concatenate(chunks, out=buf.np[:n], casting="unsafe")
    return buf.uva(n)


vllm.v1.worker.gpu.buffer_utils.UvaBufferPool.copy_chunks_to_uva = _copy_chunks_to_uva  # type: ignore
