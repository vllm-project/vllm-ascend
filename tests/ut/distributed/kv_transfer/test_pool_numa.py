# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
from unittest.mock import MagicMock

import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import pool_numa


def test_store_memory_node_noop_when_unset(monkeypatch):
    cdll = MagicMock()
    monkeypatch.setattr(pool_numa.ctypes, "CDLL", cdll)
    with pool_numa.store_memory_node(None):
        pass
    with pool_numa.store_memory_node("   "):
        pass
    cdll.assert_not_called()


@pytest.mark.parametrize("bad_node", [-1, 1024, "9999"])
def test_store_memory_node_rejects_out_of_range(bad_node):
    with pytest.raises(ValueError, match="Invalid NUMA node"), pool_numa.store_memory_node(bad_node):
        pass


def test_store_memory_node_binds_and_restores_policy_on_exception(monkeypatch):
    calls: list[tuple[str, int, list[int] | None, int]] = []

    class _FakeLibNuma:
        def get_mempolicy(self, mode_ptr, mask, width, addr, flags):
            mode_ptr._obj.value = 0  # MPOL_DEFAULT
            calls.append(("get", 0, None, width))
            return 0

        def set_mempolicy(self, mode, mask, width):
            snapshot = list(mask) if mask is not None else None
            calls.append(("set", mode, snapshot, width))
            return 0

    monkeypatch.setattr(pool_numa.ctypes, "CDLL", lambda name, use_errno=True: _FakeLibNuma())

    with pytest.raises(RuntimeError, match="boom"), pool_numa.store_memory_node("3"):
        raise RuntimeError("boom")

    assert len(calls) == 3
    assert calls[0][0] == "get"
    assert calls[1][0] == "set" and calls[1][1] == pool_numa._MPOL_BIND
    bits = 8 * ctypes.sizeof(ctypes.c_ulong)
    assert calls[1][2] is not None and calls[1][2][3 // bits] == (1 << (3 % bits))
    # Restores default policy (mode=0, mask=None, width=0) even after exception.
    assert calls[2] == ("set", 0, None, 0)
