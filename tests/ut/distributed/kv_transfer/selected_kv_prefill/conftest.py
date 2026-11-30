# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest


@pytest.fixture
def patched_npu_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Install fake NPU streams/events lazily to keep pytest collection import-free."""
    from tests.ut.distributed.kv_transfer.selected_kv_prefill._helpers import setup_patched_npu_env

    return setup_patched_npu_env(monkeypatch)


@pytest.fixture
def sim_env(patched_npu_env: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, Any, Any]]:
    """Build/load the host simulator library lazily for each test."""
    from tests.ut.distributed.kv_transfer.selected_kv_prefill._helpers import load_host_sim

    ops, lib = load_host_sim()
    lib.selected_kv_sim_reset()
    monkeypatch.setattr("torch.ops._C_ascend", ops, raising=False)
    try:
        yield ops, lib, patched_npu_env
    finally:
        lib.selected_kv_sim_reset()
