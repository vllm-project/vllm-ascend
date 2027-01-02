# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_registry_module():
    repo_root = Path(__file__).resolve().parents[4]
    target = repo_root / "vllm_ascend" / "patch" / "worker" / "_hccl_pg_registry.py"
    mod_name = "_test_hccl_pg_registry_mod"
    spec = importlib.util.spec_from_file_location(mod_name, target)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop(mod_name, None)


def test_acquire_destroys_duplicate_handle_outside_registry_lock(monkeypatch):
    mod = _load_registry_module()
    registry = mod.HcclPgRegistry()
    key = mod.make_hccl_pg_key([0, 1], "hccl", None, "shared")
    assert key is not None

    first_handle = object()
    dup_handle = object()
    lock_was_held: list[bool] = []
    destroyed: list[object] = []

    def _fake_destroy(handle: object) -> None:
        lock_was_held.append(registry._registry_lock.locked())
        destroyed.append(handle)

    monkeypatch.setattr(mod, "_destroy_process_group", _fake_destroy)
    monkeypatch.setattr(mod, "_is_non_group_member", lambda h: False)

    def _racy_create() -> object:
        # Simulate another thread inserting the same key while create_fn runs.
        registry._entries[key] = mod.RegistryEntry(handle=first_handle, refcount=1)
        return dup_handle

    got = registry.acquire(
        ranks=[0, 1],
        backend="hccl",
        pg_options=None,
        reuse_domain="shared",
        create_fn=_racy_create,
    )
    assert got is first_handle
    assert destroyed == [dup_handle]
    assert lock_was_held == [False]
    assert registry._entries[key].refcount == 2


def test_acquire_rolls_back_refcount_when_duplicate_destroy_fails(monkeypatch):
    mod = _load_registry_module()
    registry = mod.HcclPgRegistry()
    key = mod.make_hccl_pg_key([0, 1], "hccl", None, "shared")
    assert key is not None

    first_handle = object()
    dup_handle = object()

    def _failing_destroy(handle: object) -> None:
        raise RuntimeError("destroy failed")

    monkeypatch.setattr(mod, "_destroy_process_group", _failing_destroy)
    monkeypatch.setattr(mod, "_is_non_group_member", lambda h: False)

    def _racy_create() -> object:
        registry._entries[key] = mod.RegistryEntry(handle=first_handle, refcount=1)
        return dup_handle

    with pytest.raises(RuntimeError, match="destroy failed"):
        registry.acquire(
            ranks=[0, 1],
            backend="hccl",
            pg_options=None,
            reuse_domain="shared",
            create_fn=_racy_create,
        )

    assert registry._entries[key].refcount == 1


def test_make_hccl_pg_key_fails_closed_on_unhashable_hccl_config():
    mod = _load_registry_module()
    key = mod.make_hccl_pg_key([0, 1], "hccl", {"hccl_config": {"blob": bytearray(b"abc")}}, "shared")
    assert key is None
