# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply a thread-local Linux NUMA policy while mounting a DRAM segment."""

import ctypes
import os
from collections.abc import Iterator
from contextlib import contextmanager

_MPOL_BIND = 2
_NUMA_NODE_MASK_BITS = 1024


@contextmanager
def store_memory_node(node: int | str | None) -> Iterator[None]:
    """Temporarily bind the current thread's allocations to ``node`` via libnuma.

    When ``node`` is ``None`` or blank, this is a no-op. Any prior thread
    memory policy is saved with ``get_mempolicy`` and restored in ``finally``.
    """
    if node is None:
        yield
        return
    if isinstance(node, str):
        node = node.strip()
        if not node:
            yield
            return
    node_id = int(node)
    bits = 8 * ctypes.sizeof(ctypes.c_ulong)
    width = _NUMA_NODE_MASK_BITS
    if not 0 <= node_id < width:
        raise ValueError(f"Invalid NUMA node {node_id}")
    lib = ctypes.CDLL("libnuma.so.1", use_errno=True)
    mask_type = ctypes.c_ulong * (width // bits)
    saved_mode = ctypes.c_int()
    saved_mask = mask_type()
    new_mask = mask_type()
    new_mask[node_id // bits] = 1 << (node_id % bits)

    def _check(rc: int) -> None:
        if rc != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))

    _check(lib.get_mempolicy(ctypes.byref(saved_mode), saved_mask, width, None, 0))
    _check(lib.set_mempolicy(_MPOL_BIND, new_mask, width))
    try:
        yield
    finally:
        restore_mask = saved_mask if saved_mode.value else None
        restore_width = width if saved_mode.value else 0
        _check(lib.set_mempolicy(saved_mode.value, restore_mask, restore_width))
