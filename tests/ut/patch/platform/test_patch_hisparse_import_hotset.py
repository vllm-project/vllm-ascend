# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the HiSparse hot-set import cap (deferred restore patch).

The tests stub the vLLM and torch modules the patch imports, so they run
without vLLM or NPU hardware. Core's promote rule is copied from vLLM 65ada0c4.
"""

import dataclasses
import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REQUEST_ID = "r0"
NUM_MANAGERS = 2

UPSTREAM_ENV_HOT_PAGES = "VLLM_ASCEND_HISPARSE_IMPORT_HOT_PAGES"


def _find_repo_root():
    """Locate the vllm-ascend checkout (works in-repo and from the draft dir)."""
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


class _Block:
    def __init__(self, block_id):
        self.block_id = block_id
        self.is_null = block_id < 0


NULL_BLOCK = _Block(-1)


class _Pool:
    def __init__(self, free):
        self.free = free
        self._next_id = 50000

    def get_num_free_blocks(self):
        return self.free

    def get_new_blocks(self, count):
        self.free -= count
        blocks = [_Block(self._next_id + i) for i in range(count)]
        self._next_id += count
        return blocks


class _Manager:
    def __init__(self):
        # rows[request_id][page_idx] -> _Block; missing page means NULL.
        self.rows = {}
        self.adopted = []

    def get_residency_pages(self, request_id, pages):
        row = self.rows.get(request_id, {})
        return [row.get(page, NULL_BLOCK) for page in pages]

    def adopt_resident_pages(self, request_id, pages, blocks):
        row = self.rows.setdefault(request_id, {})
        for page, block in zip(pages, blocks):
            row[page] = block
        self.adopted.append((tuple(pages), tuple(blocks)))
        return list(pages)


class _State:
    def __init__(self, pending=()):
        self.pending_pages = set(pending)
        self.stale_pages = set()
        self.synced_pages = 0


def _core_promote_imported_pages(self, request_id, num_pages, *args, **kwargs):
    """Core's selection rule; records what the wrapper let through."""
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
    self.calls.append(
        {
            "num_pages": num_pages,
            "spare": spare,
            "watermark": self.transition_watermark,
            "args": args,
            "kwargs": kwargs,
            "pages": list(pages),
        }
    )
    return pages


def _make_coordinator(num_pages=8, free=64, watermark=0, resident_pages=(), pending=()):
    """Build a stub coordinator instance with Core's promote rule attached."""
    coordinator = types.SimpleNamespace()
    coordinator.gpu_pool = _Pool(free)
    coordinator.host_manager = SimpleNamespace(
        req_to_blocks={REQUEST_ID: [_Block(10000 + page) for page in range(num_pages)]}
    )
    coordinator.resident_managers = tuple(_Manager() for _ in range(NUM_MANAGERS))
    for manager in coordinator.resident_managers:
        for page in resident_pages:
            manager.rows.setdefault(REQUEST_ID, {})[page] = _Block(20000 + page)
    coordinator.transition_watermark = watermark
    coordinator.request_states = {REQUEST_ID: _State(pending)}
    coordinator._num_resident_pages = lambda request_id: num_pages
    coordinator._get_request_state = lambda request_id: coordinator.request_states[request_id]
    coordinator.calls = []
    coordinator._promote_imported_pages = types.MethodType(_core_promote_imported_pages, coordinator)
    return coordinator


def _load_envs_module(repo_root):
    return _load_module("vllm_ascend.envs_under_test", repo_root / "vllm_ascend" / "envs.py")


@pytest.fixture(scope="module")
def upstream_envs():
    if REPO_ROOT is None:
        pytest.skip("repo root not found; set HISPARSE_REPO_ROOT")
    envs = _load_envs_module(REPO_ROOT)
    if UPSTREAM_ENV_HOT_PAGES not in envs.env_variables:
        pytest.skip(f"{UPSTREAM_ENV_HOT_PAGES} not landed in envs.py yet")
    return envs


class TestUpstreamEnvContract:
    def test_hot_pages_default_disabled(self, upstream_envs, monkeypatch):
        monkeypatch.delenv(UPSTREAM_ENV_HOT_PAGES, raising=False)
        assert upstream_envs.env_variables[UPSTREAM_ENV_HOT_PAGES]() == -1

    @pytest.mark.parametrize("raw,expected", [("0", 0), ("5", 5)])
    def test_hot_pages_values(self, upstream_envs, monkeypatch, raw, expected):
        monkeypatch.setenv(UPSTREAM_ENV_HOT_PAGES, raw)
        assert upstream_envs.env_variables[UPSTREAM_ENV_HOT_PAGES]() == expected

    def test_hot_pages_explicit_minus_one_accepted_as_sentinel(self, upstream_envs, monkeypatch):
        # The integrated entry uses _int_env(default=-1, minimum=-1): both *unset*
        # and an explicit "-1" keep Core's rule (restore as many pages as the pool
        # has spare above the transition watermark). The -1 sentinel is admitted
        # so a deployment can disable the cap explicitly; see test_envs.py.
        monkeypatch.setenv(UPSTREAM_ENV_HOT_PAGES, "-1")
        assert upstream_envs.env_variables[UPSTREAM_ENV_HOT_PAGES]() == -1

    def test_hot_pages_below_sentinel_rejected(self, upstream_envs, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HOT_PAGES, "-2")
        with pytest.raises(ValueError, match=UPSTREAM_ENV_HOT_PAGES):
            upstream_envs.env_variables[UPSTREAM_ENV_HOT_PAGES]()

    def test_hot_pages_invalid_raises(self, upstream_envs, monkeypatch):
        monkeypatch.setenv(UPSTREAM_ENV_HOT_PAGES, "abc")
        with pytest.raises(ValueError, match=UPSTREAM_ENV_HOT_PAGES):
            upstream_envs.env_variables[UPSTREAM_ENV_HOT_PAGES]()


def _stub_package(monkeypatch, name):
    module = types.ModuleType(name)
    module.__path__ = []
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def upstream_patch(upstream_envs, monkeypatch):
    """Load the real deferred-restore patch with stubbed vllm/torch modules."""
    repo_root = REPO_ROOT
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
    # _apply_patch() imports the worker and coordinator modules at load time.
    # Stub them so the module loads; the anchor check then refuses installation
    # against the stubs (logged warning), which is fine: the tests below call
    # the wrapper functions directly on a stub coordinator.
    for name in (
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.hisparse",
    ):
        _stub_package(monkeypatch, name)
    worker_module = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker")

    class _StubWorker:
        def _restore_pages(self, *args, **kwargs):
            raise AssertionError("stub worker must not run")

    worker_module.HiSparseConnectorWorker = _StubWorker
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)
    coordinator_module = types.ModuleType("vllm.v1.hisparse.coordinator")

    class _StubCoordinator:
        def complete_host_import(self, *args, **kwargs):
            raise AssertionError("stub coordinator must not run")

        _plan_page_transfers = complete_host_import
        _complete_host_writes = complete_host_import
        _promote_imported_pages = complete_host_import

    coordinator_module.HiSparseCoordinator = _StubCoordinator
    monkeypatch.setitem(sys.modules, "vllm.v1.hisparse.coordinator", coordinator_module)
    ascend = _stub_package(monkeypatch, "vllm_ascend")
    ascend.__path__ = [str(repo_root / "vllm_ascend")]
    envs_module = _load_envs_module(repo_root)
    ascend.envs = envs_module
    monkeypatch.setitem(sys.modules, "vllm_ascend.envs", envs_module)
    patch = _load_module(
        "patch_hisparse_deferred_restore_hotset_under_test",
        repo_root / "vllm_ascend" / "patch" / "platform" / "patch_hisparse_deferred_restore.py",
    )
    return patch, envs_module


class TestUpstreamPromoteCap:
    def test_disabled_keeps_core_behavior(self, upstream_patch, monkeypatch):
        patch, _ = upstream_patch
        monkeypatch.delenv(UPSTREAM_ENV_HOT_PAGES, raising=False)
        coordinator = _make_coordinator(num_pages=8, free=64, watermark=0)
        assert patch._promote_imported_pages(coordinator, REQUEST_ID, 8) == list(range(8))

    def test_cap_zero_returns_no_pages(self, upstream_patch, monkeypatch):
        patch, _ = upstream_patch
        monkeypatch.setenv(UPSTREAM_ENV_HOT_PAGES, "0")
        coordinator = _make_coordinator(num_pages=8, free=64, watermark=0)
        assert patch._promote_imported_pages(coordinator, REQUEST_ID, 8) == []
        assert coordinator.gpu_pool.free == 64  # nothing allocated

    def test_cap_n_head_first_prefix(self, upstream_patch, monkeypatch):
        patch, _ = upstream_patch
        monkeypatch.setenv(UPSTREAM_ENV_HOT_PAGES, "3")
        coordinator = _make_coordinator(num_pages=8, free=64, watermark=0)
        assert patch._promote_imported_pages(coordinator, REQUEST_ID, 8) == [0, 1, 2]
        assert coordinator.gpu_pool.free == 64 - 3 * NUM_MANAGERS

    def test_cap_does_not_override_spare_limit(self, upstream_patch, monkeypatch):
        patch, _ = upstream_patch
        monkeypatch.setenv(UPSTREAM_ENV_HOT_PAGES, "8")
        # spare 4 -> Core already limits to 2 pages; cap 8 must not raise it.
        coordinator = _make_coordinator(num_pages=8, free=4, watermark=0)
        assert patch._promote_imported_pages(coordinator, REQUEST_ID, 8) == [0, 1]

    def test_cap_skips_resident_and_pending_pages(self, upstream_patch, monkeypatch):
        patch, _ = upstream_patch
        monkeypatch.setenv(UPSTREAM_ENV_HOT_PAGES, "2")
        coordinator = _make_coordinator(num_pages=8, free=64, watermark=0, resident_pages=(0,), pending=(1,))
        assert patch._promote_imported_pages(coordinator, REQUEST_ID, 8) == [2, 3]
