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
import os
from collections.abc import Callable, Sequence
from importlib.metadata import version
from typing import cast

import numpy as np
import torch
import vllm.v1.worker.gpu.buffer_utils
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.utils import vllm_version_is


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


class _DirtyRows:
    """Track which rows of the host shadow need a device refresh.

    A buffer has one row per request slot, so ``size`` follows ``max_num_reqs``
    (``max_num_reqs * num_dims`` for the M-RoPE position table) and the mask
    stays in the kilobyte range. Recording the dirty rows as ``set(range(n))``
    and calling a Python callback once per row made a single ``np[:n] = x``
    cost hundreds of milliseconds on the host, and that prefix write runs on
    every step.

    The common write pattern is a contiguous prefix (``buf.np[:n] = x``), which
    is tracked in O(1). Anything scattered falls back to a vectorised boolean
    mask, so the per-write cost stays in NumPy instead of Python.

    A write that arrives through a raw alias cannot be observed at all, so once
    the mirror hands one out the tracker goes "sticky": every later sync
    publishes the whole buffer. Outside ``[0, _prefix)`` the rows are only
    *assumed* clean, and an alias can change any row at any time, so that
    assumption no longer holds.
    """

    __slots__ = ("_size", "_prefix", "_mask", "_mask_pending", "_aliased")

    def __init__(self, size: int) -> None:
        self._size = size
        # Rows in [0, _prefix) are known to be dirty. The prefix only grows
        # through writes that cover it from row 0, so no per-row bookkeeping
        # is needed to prove the coverage.
        self._prefix = 0
        # The mask is allocated on the first scattered write and then kept, so
        # that one scattered write does not make every later sync re-zero the
        # row buffer. This flag is what keeps the scan off the hot path: it is
        # the only reason take() has to look at the mask at all.
        self._mask: np.ndarray | None = None
        self._mask_pending = False
        self._aliased = False

    def mark_aliased(self) -> None:
        """Record that a writable alias of the mirror escaped.

        The alias keeps working after ``take()`` clears the tracked rows, so
        the buffer can no longer be published piecemeal.
        """
        self._aliased = True

    def mark(self, key) -> None:
        """Record the rows touched by an ``arr[key] = value`` write.

        NumPy has already performed the write by the time this runs, so the
        only job here is to classify the key: whole buffer, a slice, a single
        row, or an explicit row list/mask.
        """
        if isinstance(key, tuple):
            if not key:
                # ``arr[()] = value`` addresses the whole buffer in NumPy.
                self._mark_whole()
                return
            # The buffers are two-dimensional and writes are row-wise, so only
            # the first axis selects which rows change.
            key = key[0]
        if key is None or key is Ellipsis:
            # ``arr[None] = v`` broadcasts over the whole buffer, and so does
            # ``arr[...] = v``.
            self._mark_whole()
        elif isinstance(key, slice):
            self._mark_slice(key)
        elif isinstance(key, (bool, np.bool_)):
            # NumPy reads a scalar boolean as a mask over the whole array.
            self._mark_whole()
        elif isinstance(key, (int, np.integer)):
            self._mark_index(int(key))
        else:
            self._mark_rows(key if isinstance(key, np.ndarray) else np.asarray(key))

    def _mark_slice(self, key: slice) -> None:
        """Rows selected by a slice, in both directions and when empty."""
        start, stop, step = key.indices(self._size)
        if step < 0:
            # A reversed slice can never extend the prefix, and its empty form
            # is ``stop >= start`` - the opposite of the forward case.
            if stop < start:
                self._mark_rows(np.arange(start, stop, step))
            return
        if stop <= start:
            return
        if step == 1 and start <= self._prefix:
            # Joining [0, _prefix) with [start, stop) is still a prefix, so the
            # whole run is covered without touching the mask.
            if stop > self._prefix:
                self._prefix = stop
            return
        self._mark_rows(np.arange(start, stop, step))

    def _mark_index(self, index: int) -> None:
        """A single row, resolved against negative indices like NumPy does."""
        row = index + self._size if index < 0 else index
        if row < 0 or row >= self._size:
            raise IndexError(f"row index {index} out of [0, {self._size})")
        if row == self._prefix:
            # Appending to the prefix keeps it contiguous.
            self._prefix += 1
        elif row > self._prefix:
            # A row below the prefix is already covered by it. Set the bit
            # directly: the 310P staged-write path lands here once per request
            # and tensor, so a single-row write must not allocate an index
            # array of its own.
            if self._mask is None:
                self._mask = np.zeros(self._size, dtype=bool)
            self._mask[row] = True
            self._mask_pending = True

    def _mark_whole(self) -> None:
        self._prefix = self._size

    def _mark_rows(self, rows: np.ndarray) -> None:
        if rows.size == 0:
            # ``arr[[]] = v`` writes nothing. NumPy accepts the empty list (it
            # infers an integer index), but ``np.asarray([])`` here is float64
            # and would raise on the mask; an empty multi-dimensional boolean
            # mask selects no elements either, so both are no-ops.
            return
        if not (np.issubdtype(rows.dtype, np.integer) or rows.dtype == np.bool_):
            # NumPy accepted a key we cannot read as rows, for example an
            # object that only implements ``__index__``. The write already
            # happened, so publish everything rather than drop it.
            self._mark_whole()
            return
        if rows.dtype == np.bool_ and rows.ndim > 1:
            # ``arr[arr > 0] = v`` selects elements, not rows, and NumPy has
            # already performed that write by the time we get here. Refresh
            # the whole buffer instead of raising IndexError on the 1-D mask.
            self._mark_whole()
            return
        if self._mask is None:
            self._mask = np.zeros(self._size, dtype=bool)
        self._mask[rows] = True
        self._mask_pending = True

    def take(self) -> list[tuple[int, int]]:
        """Return the coalesced ``[start, stop)`` runs to copy, then reset."""
        if self._aliased:
            # A raw alias was handed out at some point: any row may have
            # changed since the last sync, and nothing tells us which.
            self._prefix = self._size
        runs: list[tuple[int, int]] = []
        covered = 0
        if self._prefix:
            runs.append((0, self._prefix))
            covered = self._prefix
        if self._mask_pending:
            mask = self._mask
            assert mask is not None  # _mark_rows allocates before the flag
            index = np.flatnonzero(mask[covered:])
            mask[:] = False
            self._mask_pending = False
            if index.size:
                index += covered
                breaks = np.flatnonzero(np.diff(index) != 1) + 1
                for run in np.split(index, breaks):
                    start, stop = int(run[0]), int(run[-1]) + 1
                    if runs and runs[-1][1] == start:
                        # The first scattered run can touch the prefix; one
                        # H2D copy covers both.
                        runs[-1] = (runs[-1][0], stop)
                    else:
                        runs.append((start, stop))
        self._prefix = 0
        return runs


class MonitoredNumPyArray:
    """A NumPy mirror that reports the rows a write touches.

    ``__setitem__`` is the only write the tracker can observe, so it is the
    only write the mirror accepts. Every other access goes through a read-only
    alias of the same memory: a write through a view, ``np.asarray``,
    ``np.put``, ``flat``/``data`` or an in-place method raises instead of
    reaching the mirror with no callback and leaving the device copy stale.

    What stays outside the tracker cannot be closed here: the raw pointer
    (``.ctypes``) and a tensor built with ``torch.from_numpy`` over any of these
    arrays, because torch ignores NumPy's writeable flag. The proxy is also not
    an ``ndarray``, so arithmetic, comparison and the ``np.*`` helpers are not
    forwarded; read through ``np.asarray(buf.np)`` when a real array is needed.
    """

    def __init__(self, array: np.ndarray, callback: Callable):
        self._array = array
        # ``np.frombuffer`` over a read-only memoryview, not ``array.view()``:
        # a plain read-only view can have its writeable flag turned back on
        # whenever the base stays writeable, which it has to here. Build the
        # memoryview from ``array.data`` because mypy does not treat ``ndarray``
        # itself as a buffer.
        self._readonly = np.frombuffer(array.data.toreadonly(), dtype=array.dtype).reshape(array.shape)
        self._callback = callback

    _OWN_FIELDS = ("_array", "_readonly", "_callback")

    def __setattr__(self, name, value):
        if name not in self._OWN_FIELDS:
            # Without this, ``buf.np.shape = ...`` would quietly land in the
            # instance dictionary and shadow the forwarding instead of failing.
            raise AttributeError(f"{type(self).__name__}.{name} cannot be assigned; write through buf.np[...] = value")
        object.__setattr__(self, name, value)

    def __setitem__(self, key, value):
        self._array[key] = value
        self._callback(key)

    def __len__(self) -> int:
        return len(self._array)

    def __array__(self, dtype=None, copy=None):
        array = np.asarray(self._readonly, dtype=dtype)
        if copy:
            array = array.copy()
        return array

    def __getitem__(self, key):
        return self._readonly[key]

    def __getattr__(self, name):
        return getattr(self._readonly, name)


class MonitoredTorchTensor:
    """A torch mirror that reports the rows a write touches.

    ``__setitem__`` and the in-place methods (torch's trailing-underscore
    convention) are the writes the tracker can observe. In-place methods mark
    the whole buffer, which is slower but never stale.

    Everything that hands out a writable alias of the mirror makes the buffer
    *sticky*: a delegated call or attribute returning a tensor over the same
    storage (``to`` with the same dtype, ``detach``, ``view``, ``T``,
    ``split``, ...), a storage handle, and the NumPy / DLPack protocols
    (``np.asarray(buf.cpu)``, ``torch.as_tensor(buf.cpu)``,
    ``torch.from_dlpack(buf.cpu)``). From then on every ``uva()`` publishes the
    whole buffer, because the alias can be written after any number of syncs
    and nothing reports those writes. Buffers that only use
    ``buf.cpu[...] = value`` never pay that cost.

    ``.numpy()`` and ``__array__`` hand out a read-only array when the result
    shares the mirror (but still mark the buffer sticky, since
    ``torch.from_numpy`` can rewrap it as writable). A dtype conversion
    (``np.asarray(buf.cpu, dtype=...)``) is an explicit copy and does not. A
    caller-side copy such as ``np.array(buf.cpu)`` may still mark the buffer
    sticky: whether NumPy passes ``copy=True`` to ``__array__`` depends on the
    NumPy version, and the shared array is handed out before the copy in older
    ones. ``.data`` is refused.
    In-place methods return this proxy rather than the raw tensor, so a retained
    result keeps going through the tracker. One write still stays outside the
    tracker: a view returned by ``__getitem__`` (``t.cpu[0:2].fill_(9)``),
    because wrapping every read would make it pay for a proxy. The in-repo
    callers only read through it; write through ``.np`` or ``__setitem__``
    instead.
    """

    def __init__(self, tensor: torch.Tensor, callback: Callable, alias_callback: Callable | None = None):
        self._tensor = tensor
        self._callback = callback
        self._alias_callback = alias_callback
        self._storage_ptr = tensor.untyped_storage().data_ptr()

    _OWN_FIELDS = ("_tensor", "_callback", "_alias_callback", "_storage_ptr")

    def __setattr__(self, name, value):
        if name not in self._OWN_FIELDS:
            # Same shadowing risk as the NumPy proxy: ``buf.cpu.shape = ...``
            # would otherwise be accepted and change nothing.
            raise AttributeError(f"{type(self).__name__}.{name} cannot be assigned; write through buf.cpu[...] = value")
        object.__setattr__(self, name, value)

    def __setitem__(self, key, value):
        self._tensor[key] = value
        rows = key[0] if isinstance(key, tuple) and key else key
        if self._is_uint8_key(rows):
            # torch's Boolean masks are uint8, and a 0-d one broadcasts over
            # the whole tensor. The write already happened, and NumPy would
            # read the same object as a row index, so publish everything.
            self._callback(slice(None))
            return
        self._callback(key)

    def __len__(self) -> int:
        return len(self._tensor)

    def __getitem__(self, key):
        # See the class docstring: a view write is the one remaining way to
        # reach the mirror unnoticed, and readers need a real tensor here.
        return self._tensor[key]

    def _mark_alias(self) -> None:
        """A writable alias escaped: publish now and on every later sync."""
        self._callback(slice(None))
        if self._alias_callback is not None:
            self._alias_callback()

    def _array_shares_mirror(self, array: np.ndarray) -> bool:
        # Compare against the tensor's data pointer, not the storage base: a
        # ``storage_offset`` view would otherwise look like a detached copy.
        return array.__array_interface__["data"][0] == self._tensor.data_ptr()

    @staticmethod
    def _is_uint8_key(key) -> bool:
        if isinstance(key, torch.Tensor):
            return key.dtype == torch.uint8
        if isinstance(key, np.ndarray):
            return key.dtype == np.uint8
        return False

    def _is_mirror_alias(self, value) -> bool:
        """Whether ``value`` is a tensor, or a tuple of tensors, over our memory."""
        if isinstance(value, torch.Tensor):
            return value.untyped_storage().data_ptr() == self._storage_ptr
        if isinstance(value, tuple) and value:
            return self._is_mirror_alias(value[0])
        return False

    def __getattr__(self, name):
        if name == "data":
            raise AttributeError("'.data' bypasses the UVA dirty tracking; write through '.np' or the tensor itself")
        attr = getattr(self._tensor, name)
        if name == "numpy":

            def _numpy(*args, **kwargs):
                self._mark_alias()
                array = attr(*args, **kwargs)
                array.flags.writeable = False
                return array

            return _numpy
        if name == "__array__":

            def _array(dtype=None, copy=None):
                array = self._tensor.__array__()
                if dtype is not None and np.dtype(dtype) != array.dtype:
                    # A dtype conversion is always a copy. Do it here instead
                    # of delegating to ``Tensor.__array__(dtype)``, whose
                    # behaviour differs across torch versions: older ones ignore
                    # the dtype and hand back the mirror unchanged.
                    if copy is False:
                        raise ValueError("Unable to avoid copy while creating an array as requested.")
                    return array.astype(dtype, copy=True)
                shares_mirror = self._array_shares_mirror(array)
                if copy is False and not shares_mirror:
                    # NumPy 2 asks ``__array__(copy=False)`` and expects a
                    # ValueError instead of a silent copy.
                    raise ValueError("Unable to avoid copy while creating an array as requested.")
                if copy or not shares_mirror:
                    return array.copy() if copy else array
                self._mark_alias()
                array.flags.writeable = False
                return array

            return _array
        if name in ("__array_interface__", "__array_struct__"):
            # NumPy can build a writable array straight from either pointer.
            self._mark_alias()
            return attr
        if name == "__dlpack__":

            def _dlpack(*args, **kwargs):
                self._mark_alias()
                return attr(*args, **kwargs)

            return _dlpack
        if name in ("storage", "untyped_storage"):
            # Raw storage access can write any element; publish everything.
            self._mark_alias()
            return attr
        if isinstance(attr, torch.Tensor) and self._is_mirror_alias(attr):
            # ``.T``/``.mT``/``.H``/``.real`` hand out a writable view of the
            # mirror, so a write through one has to be published too.
            self._mark_alias()
        if not callable(attr):
            return attr

        def _call(*args, **kwargs):
            inplace = name.endswith("_") and not name.startswith("__")
            result = attr(*args, **kwargs)
            if inplace:
                # The receiver always changes, so the whole buffer is dirty
                # whichever rows it touches. Return the proxy rather than the
                # raw tensor: torch returns ``self``, and a caller that keeps
                # that result could otherwise write through it untracked.
                self._callback(slice(None))
                return self
            if self._is_mirror_alias(result):
                # ``to``/``detach``/``view``/``split``... returned the mirror
                # itself or a view of it; keep publishing every sync.
                self._mark_alias()
            return result

        return _call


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
        self._dirty = _DirtyRows(self._cpu.size(0))
        requested_real_uva = is_uva_available()
        if requested_real_uva:
            import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401

        view = torch.ops._C_ascend.get_npu_view_from_cpu_tensor(self._cpu) if requested_real_uva else None
        self._use_real_uva = view is not None
        if requested_real_uva and not self._use_real_uva:
            logger.warning_once("Pinned CPU memory is not mapped for NPU UVA; using the async H2D fallback")
        self._uva: torch.Tensor = view if view is not None else _zeros_on_npu(self._cpu)
        # Views are either raw (real UVA) or monitored wrappers (emulated path),
        # so both attributes are explicitly typed as a union.
        self._cpu_view: torch.Tensor | MonitoredTorchTensor
        self._np_view: np.ndarray | MonitoredNumPyArray
        if self._use_real_uva:
            self._cpu_view = self._cpu
            self._np_view = self._np
        else:
            self._cpu_view = MonitoredTorchTensor(self._cpu, self._dirty.mark, self._dirty.mark_aliased)
            self._np_view = MonitoredNumPyArray(self._np, self._dirty.mark)

    @property
    def cpu(self):
        return self._cpu_view

    @property
    def np(self):
        return self._np_view

    def _sync_dirty_rows(self) -> None:
        if self._use_real_uva:
            return
        runs = self._dirty.take()
        for index, (start, stop) in enumerate(runs):
            # A slice of the pinned host buffer is still pinned, so the copy
            # stays asynchronous without an intermediate staged tensor.
            try:
                _int64_storage(self._uva[start:stop]).copy_(_int64_storage(self._cpu[start:stop]), non_blocking=True)
            except Exception:
                # take() has already reset the tracker, so put the ranges that
                # were not refreshed back to keep a failed sync retryable
                # instead of leaving the device copy silently stale.
                for pending_start, pending_stop in runs[index:]:
                    self._dirty.mark(slice(pending_start, pending_stop))
                raise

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
        self._dirty.mark(slice(0, n))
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
