# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the HiSparse residency healing patch.

The tests stub the vLLM and torch modules the patch imports, so they run
without vLLM or NPU hardware. Core's ``advance_scheduled`` anchor is carried by
the stub's docstring so the patch's source check passes.
"""

import dataclasses
import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

NUM_MANAGERS = 2
BLOCK_SIZE = 128
UPSTREAM_ENV_HEAL = "VLLM_ASCEND_HISPARSE_RESIDENCY_HEAL"
UPSTREAM_ENV_HEAL_MAX_PAGES = "VLLM_ASCEND_HISPARSE_RESIDENCY_HEAL_MAX_PAGES"
HEAL_MAX_PAGES_DEFAULT = 4096


def _find_repo_root():
    override = os.environ.get("HISPARSE_REPO_ROOT")
    if override:
        return Path(override)
    for parent in Path(__file__).resolve().parents:
        if (parent / "vllm_ascend" / "envs.py").is_file():
            return parent
    return None


REPO_ROOT = _find_repo_root()


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Stub coordinator world.  Each request keeps its tail page resident (as it is
# after complete_host_import), so the healable bulk is pages 0 .. n-2.
# ---------------------------------------------------------------------------


class _Block:
    def __init__(self, block_id):
        self.block_id = block_id
        self.is_null = block_id < 0


NULL_BLOCK = _Block(-1)


class _Pool:
    def __init__(self, free):
        self.free = free

    def get_num_free_blocks(self):
        return self.free


class _Manager:
    block_size = BLOCK_SIZE

    def __init__(self):
        self.rows = {}

    def get_residency_pages(self, request_id, pages):
        row = self.rows.get(request_id, {})
        return [row.get(page, NULL_BLOCK) for page in pages]


class _State:
    def __init__(self, pending=()):
        self.pending_pages = set(pending)


def _core_promote(self, request_id, num_pages, *args, **kwargs):
    """Core's selection rule (no allocation); records the call."""
    host_blocks = self.host_manager.req_to_blocks[request_id]
    num_pages = min(num_pages, len(host_blocks), self._num_resident_pages(request_id))
    state = self._get_request_state(request_id)
    candidates = [
        page for page in range(num_pages) if not host_blocks[page].is_null and page not in state.pending_pages
    ]
    columns = [manager.get_residency_pages(request_id, candidates) for manager in self.resident_managers]
    spare = self.gpu_pool.get_num_free_blocks() - self.transition_watermark
    pages = [page for page, blocks in zip(candidates, zip(*columns)) if all(block.is_null for block in blocks)][
        : max(spare, 0) // len(self.resident_managers)
    ]
    self.promote_calls.append(
        {"request_id": request_id, "num_pages": num_pages, "watermark": self.transition_watermark, "pages": list(pages)}
    )
    return pages


def _make_coordinator(requests, free=64, watermark=0, pin_min_free=8):
    """requests: dict rid -> {"pages": n, "resident": set(), "pending": set(), "host_readable": bool}."""
    coordinator = types.SimpleNamespace()
    coordinator.gpu_pool = _Pool(free)
    coordinator.transition_watermark = watermark
    coordinator.resident_managers = tuple(_Manager() for _ in range(NUM_MANAGERS))
    req_to_blocks = {}
    states = {}
    for rid, spec in requests.items():
        num_pages = spec["pages"]
        req_to_blocks[rid] = [_Block(10000 + page) for page in range(num_pages)]
        states[rid] = _State(spec.get("pending", ()))
        resident = set(spec.get("resident", ())) | {num_pages - 1}  # tail stays resident
        for manager in coordinator.resident_managers:
            manager.rows[rid] = {page: _Block(20000 + page) for page in resident}
    coordinator.host_manager = SimpleNamespace(req_to_blocks=req_to_blocks)
    coordinator.request_states = states
    coordinator._num_resident_pages = lambda rid: requests[rid]["pages"]
    coordinator._get_request_state = lambda rid: states[rid]
    coordinator._can_read_from_host = lambda rid: requests[rid].get("host_readable", True)
    # The integrated patch reads the pin floor as an attribute set by the
    # watermarks patch.
    coordinator._ascend_pin_min_free_blocks = pin_min_free
    coordinator.promote_calls = []
    coordinator.plan_calls = []
    coordinator._promote_imported_pages = types.MethodType(_core_promote, coordinator)

    def _plan(request_id, pages, budget, *, restore=False):
        coordinator.plan_calls.append(
            {"request_id": request_id, "pages": tuple(pages), "budget": budget, "restore": restore}
        )

    coordinator._plan_page_transfers = _plan
    return coordinator


def _advance_original(self, requests, *args, **kwargs):
    """Core step stub; the source carries the patch anchors:
    self.update_residency(request_id) and _pd_step_summary."""
    self.advance_calls.append({"requests": requests, "args": args, "kwargs": kwargs})
    return "step-result"


def _make_class():
    cls = type("HiSparseCoordinator", (), {"advance_scheduled": _advance_original})
    return cls


def _instance(cls, coordinator):
    instance = cls()
    for name in vars(coordinator):
        setattr(instance, name, getattr(coordinator, name))
    instance.advance_calls = []
    return instance


def _stub_package(monkeypatch, name):
    module = types.ModuleType(name)
    module.__path__ = []
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture(scope="module")
def upstream_envs():
    if REPO_ROOT is None:
        pytest.skip("repo root not found; set HISPARSE_REPO_ROOT")
    envs = _load_module("vllm_ascend.envs_heal_under_test", REPO_ROOT / "vllm_ascend" / "envs.py")
    if UPSTREAM_ENV_HEAL not in envs.env_variables:
        pytest.skip(f"{UPSTREAM_ENV_HEAL} not landed in envs.py yet")
    return envs


class TestUpstreamEnvContract:
    @pytest.mark.parametrize("raw,expected", [(None, False), ("1", True), ("0", False)])
    def test_heal_default_off(self, upstream_envs, monkeypatch, raw, expected):
        monkeypatch.delenv(UPSTREAM_ENV_HEAL, raising=False)
        if raw is not None:
            monkeypatch.setenv(UPSTREAM_ENV_HEAL, raw)
        assert upstream_envs.env_variables[UPSTREAM_ENV_HEAL]() is expected

    def test_heal_invalid_raises(self, upstream_envs, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "yes")
        with pytest.raises(ValueError, match=UPSTREAM_ENV_HEAL):
            upstream_envs.env_variables[UPSTREAM_ENV_HEAL]()

    @pytest.mark.parametrize("raw,expected", [(None, 4096), ("8", 8), ("0", 0)])
    def test_heal_max_pages(self, upstream_envs, monkeypatch, raw, expected):
        monkeypatch.delenv(UPSTREAM_ENV_HEAL_MAX_PAGES, raising=False)
        if raw is not None:
            monkeypatch.setenv(UPSTREAM_ENV_HEAL_MAX_PAGES, raw)
        assert upstream_envs.env_variables[UPSTREAM_ENV_HEAL_MAX_PAGES]() == expected

    def test_heal_max_pages_negative_raises(self, upstream_envs, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL_MAX_PAGES, "-1")
        with pytest.raises(ValueError, match=UPSTREAM_ENV_HEAL_MAX_PAGES):
            upstream_envs.env_variables[UPSTREAM_ENV_HEAL_MAX_PAGES]()


@pytest.fixture
def upstream_heal(upstream_envs, monkeypatch):
    """Load the integrated healing patch with stubbed vllm modules."""
    repo_root = REPO_ROOT
    patch_path = repo_root / "vllm_ascend" / "patch" / "platform" / "patch_hisparse_residency_heal.py"
    if not patch_path.is_file():
        pytest.skip("patch_hisparse_residency_heal.py not landed yet")
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    _stub_package(monkeypatch, "vllm")
    logger_module = _stub_package(monkeypatch, "vllm.logger")
    logger_module.logger = SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        debug=lambda *a, **k: None,
        exception=lambda *a, **k: None,
    )
    _stub_package(monkeypatch, "vllm.v1")
    _stub_package(monkeypatch, "vllm.v1.hisparse")
    types_module = types.ModuleType("vllm.v1.hisparse.types")
    types_module.SparseKVPageTransfer = dataclasses.make_dataclass(
        "SparseKVPageTransfer",
        [("transfer_id", int), ("host_block_id", int), ("resident_block_ids", tuple), ("restore", bool, False)],
        frozen=True,
        slots=True,
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.hisparse.types", types_module)
    coordinator_module = types.ModuleType("vllm.v1.hisparse.coordinator")
    coordinator_module.HiSparseCoordinator = _make_class()
    monkeypatch.setitem(sys.modules, "vllm.v1.hisparse.coordinator", coordinator_module)
    ascend = _stub_package(monkeypatch, "vllm_ascend")
    ascend.__path__ = [str(repo_root / "vllm_ascend")]
    envs_module = _load_module("vllm_ascend.envs_heal_load", repo_root / "vllm_ascend" / "envs.py")
    ascend.envs = envs_module
    monkeypatch.setitem(sys.modules, "vllm_ascend.envs", envs_module)
    return _load_module("patch_hisparse_residency_heal_under_test", patch_path)


class TestUpstreamHealOne:
    def test_refuses_when_retention_unfixed(self, upstream_heal, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "1")
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=64, pin_min_free=0)
        upstream_heal._heal_one(coordinator)
        assert coordinator.promote_calls == []

    def test_full_residency_gate(self, upstream_heal, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "1")
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=13)
        upstream_heal._heal_one(coordinator)
        assert coordinator.promote_calls == []

    def test_heals_and_restores_watermark(self, upstream_heal, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "1")
        monkeypatch.delenv(UPSTREAM_ENV_HEAL_MAX_PAGES, raising=False)
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=64, watermark=0)
        upstream_heal._heal_one(coordinator)
        assert [call["request_id"] for call in coordinator.promote_calls] == ["r0"]
        assert coordinator.plan_calls[0]["restore"] is True
        assert coordinator.transition_watermark == 0

    def test_disabled_by_default(self, upstream_heal, monkeypatch):
        monkeypatch.delenv(UPSTREAM_ENV_HEAL, raising=False)
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=64)
        cls = _make_class()
        instance = _instance(cls, coordinator)
        assert upstream_heal.advance_scheduled(instance, ["r0"]) == "step-result"
        assert instance.advance_calls and coordinator.promote_calls == []

    def test_max_pages_budget_bounds_restore(self, upstream_heal, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "1")
        monkeypatch.setenv(UPSTREAM_ENV_HEAL_MAX_PAGES, "2")
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=64, watermark=0)
        upstream_heal._heal_one(coordinator)
        assert coordinator.promote_calls[0]["pages"] == [0, 1]
        assert coordinator.plan_calls[0]["budget"] == 2
        assert coordinator.transition_watermark == 0

    def test_watermark_restored_when_promote_raises(self, upstream_heal, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "1")
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=64, watermark=5)

        def _boom(request_id, num_pages):
            raise RuntimeError("promote failed")

        coordinator._promote_imported_pages = _boom
        with pytest.raises(RuntimeError, match="promote failed"):
            upstream_heal._heal_one(coordinator)
        assert coordinator.transition_watermark == 5


def _capped_promote_factory(envs_module):
    """A promotion stub that mirrors the deferred-restore patch's import cap.

    With ``apply_cap=True`` (the import path) it truncates to the hot-set cap;
    with ``apply_cap=False`` (the healing path) it keeps the full selection.
    """

    def _capped_promote(self, request_id, num_pages, *, defer=False, apply_cap=True):
        pages = _core_promote(self, request_id, num_pages)
        cap = envs_module.VLLM_ASCEND_HISPARSE_IMPORT_HOT_PAGES
        if apply_cap and cap >= 0:
            pages = pages[:cap]
        self.promote_calls[-1]["pages"] = list(pages)
        self.promote_calls[-1]["apply_cap"] = apply_cap
        return pages

    return _capped_promote


class TestHealBypassesImportCap:
    """A zero import hot-set cap must not silently disable the healing pass."""

    def test_zero_cap_does_not_disable_heal(self, upstream_heal, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "1")
        monkeypatch.delenv(UPSTREAM_ENV_HEAL_MAX_PAGES, raising=False)
        envs_module = upstream_heal.envs
        monkeypatch.setattr(envs_module, "VLLM_ASCEND_HISPARSE_IMPORT_HOT_PAGES", 0, raising=False)
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=64, watermark=0)
        coordinator._promote_imported_pages = types.MethodType(_capped_promote_factory(envs_module), coordinator)
        upstream_heal._heal_one(coordinator)
        assert coordinator.promote_calls[0]["apply_cap"] is False
        assert coordinator.promote_calls[0]["pages"]  # bulk restored despite cap=0
        assert coordinator.plan_calls[0]["restore"] is True

    def test_import_path_still_caps_to_zero(self, upstream_heal, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "1")
        envs_module = upstream_heal.envs
        monkeypatch.setattr(envs_module, "VLLM_ASCEND_HISPARSE_IMPORT_HOT_PAGES", 0, raising=False)
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=64, watermark=0)
        promote = types.MethodType(_capped_promote_factory(envs_module), coordinator)
        # The import path (apply_cap default True) promotes nothing under cap=0.
        assert promote("r0", 7) == []


class TestUpstreamAdvanceWrapper:
    """The integrated patch wraps advance_scheduled at import time (_install)."""

    def test_enabled_heals_after_core_step(self, upstream_heal, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "1")
        cls = _make_class()
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=64)
        instance = _instance(cls, coordinator)
        assert upstream_heal.advance_scheduled(instance, ["r0"]) == "step-result"
        assert [call["request_id"] for call in coordinator.promote_calls] == ["r0"]
        assert coordinator.plan_calls[0]["restore"] is True

    def test_heal_failure_never_breaks_step(self, upstream_heal, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "1")
        cls = _make_class()
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=64)

        def _boom(request_id, num_pages):
            raise RuntimeError("heal failed")

        coordinator._promote_imported_pages = _boom
        instance = _instance(cls, coordinator)
        assert upstream_heal.advance_scheduled(instance, ["r0"]) == "step-result"

    def test_core_failure_propagates(self, upstream_heal, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HEAL, "1")
        cls = _make_class()
        coordinator = _make_coordinator({"r0": {"pages": 8}}, free=64)
        instance = _instance(cls, coordinator)

        def _boom(self, requests, *args, **kwargs):
            raise RuntimeError("core step failed")

        monkeypatch.setattr(upstream_heal, "_ORIGINAL_ADVANCE_SCHEDULED", _boom)
        with pytest.raises(RuntimeError, match="core step failed"):
            upstream_heal.advance_scheduled(instance, ["r0"])
        assert coordinator.promote_calls == []

    def test_install_marks_and_binds_once(self, upstream_heal):
        assert getattr(upstream_heal.advance_scheduled, upstream_heal._PATCH_APPLIED, False) is True
        assert upstream_heal.HiSparseCoordinator.advance_scheduled is upstream_heal.advance_scheduled
        upstream_heal._install()  # second call is a no-op
