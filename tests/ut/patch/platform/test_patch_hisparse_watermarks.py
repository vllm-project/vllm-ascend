# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the HiSparse watermark patch.

The tests stub the vLLM modules the patch imports, so they run without vLLM
or NPU hardware. Core's methods are copied from vLLM 65ada0c4.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
PATCH_PATH = REPO_ROOT / "vllm_ascend" / "patch" / "platform" / "patch_hisparse_watermarks.py"
TRANSITION_ENV = "VLLM_ASCEND_HISPARSE_TRANSITION_WATERMARK"
PIN_ENV = "VLLM_ASCEND_HISPARSE_PIN_WATERMARK"
POOL_BLOCKS = 25_861
ACTIVE_TAIL_PAGES = 2


class _Pool:
    def __init__(self, num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self.free = num_blocks

    def get_num_free_blocks(self) -> int:
        return self.free


class _State:
    """Resident pages of one request: ``pinned_clean`` pages of one block each."""

    def __init__(self, num_pages: int) -> None:
        self.pinned_clean = set(range(num_pages))
        self.pending_pages: dict[int, Any] = {}
        self.valid_pages = set(range(num_pages))
        self.publication = None
        self.ready_prefix_pages = 0


class _HotManager:
    def __init__(self, blocks_per_request: int) -> None:
        self.blocks_per_request = blocks_per_request
        self.hot_requested: list[str] = []

    def require_hot(self, request_id: str) -> None:
        self.hot_requested.append(request_id)


class _CoreCoordinator:
    """Core's coordinator before the patch (vLLM 65ada0c4), reduced to the policy."""

    def __init__(self, kv_cache_config: SimpleNamespace, hot_blocks_per_request: int = 0) -> None:
        self.hot_managers = (_HotManager(hot_blocks_per_request),)
        self.resident_managers = (object(),)
        self.gpu_pool = _Pool(kv_cache_config.num_blocks)
        self.states: dict[str, _State] = {}
        self.host_readable: set[str] = set()
        self.released: dict[str, list[int]] = {}
        hot_managers = self.hot_managers
        hot_cost = sum(manager.blocks_per_request for manager in hot_managers)
        self.transition_watermark = max(hot_cost, kv_cache_config.num_blocks // 10)
        self.request_states: dict[str, _State] = self.states
        self.pending_spills: dict[str, Any] = {}
        self.copied: list[tuple[str, int]] = []
        self.freed_host_blocks: list[int] = []
        self.published: list[str] = []
        self.host_manager = SimpleNamespace(block_pool=SimpleNamespace(free_blocks=self.freed_host_blocks.extend))

    def _complete_host_writes(self) -> None:
        """Core's completion of Host writes (vLLM 65ada0c4)."""
        completed = [
            pending
            for pending in self.pending_spills.values()
            if pending.enqueue_applied
            and pending.expected_worker_completions
            and pending.worker_completions >= pending.expected_worker_completions
        ]
        completed_request_ids: dict[str, None] = {}
        clean_runs: list[tuple[str, list[int]]] = []
        for pending in completed:
            self.pending_spills.pop(pending.transfer_id, None)
            request_id, page_idx = pending.page
            pending.request_state.pending_pages.pop(page_idx, None)
            if self.request_states.get(request_id) is pending.request_state:
                if not pending.restore:
                    pending.request_state.valid_pages.add(page_idx)
                completed_request_ids[request_id] = None
                if page_idx in pending.request_state.valid_pages:
                    pending.request_state.pinned_clean.add(page_idx)
                    if clean_runs and clean_runs[-1][0] == request_id:
                        clean_runs[-1][1].append(page_idx)
                    else:
                        clean_runs.append((request_id, [page_idx]))
                    if pending.restore:
                        self._record_copy(request_id, page_idx, pending.host_block)
            elif pending.request_state.publication is not None:
                if not pending.restore:
                    pending.request_state.valid_pages.add(page_idx)
                self._publish_detached_blocks(pending.request_state)
            assert self.host_manager is not None
            self.host_manager.block_pool.free_blocks([pending.host_block])
        for request_id, pages in clean_runs:
            if self._can_read_from_host(request_id):
                self._unpin_pages(request_id, self.request_states[request_id], pages)
        for request_id in completed_request_ids:
            state = self.request_states[request_id]
            while state.ready_prefix_pages in state.valid_pages:
                state.ready_prefix_pages += 1
            self._publish_host_blocks_if_ready(request_id)

    def update_residency(self, request_id: str) -> None:
        """Core's per-step residency policy for a scheduled request."""
        if not self.resident_managers:
            return
        state = self._get_request_state(request_id)
        self._adopt_pending_copies(request_id, state)
        if not self._can_read_from_host(request_id):
            if self.gpu_pool.get_num_free_blocks() >= self.transition_watermark and not self._fills_admission_window(
                request_id
            ):
                return
            for manager in self.hot_managers:
                manager.require_hot(request_id)
            return
        self._unpin_clean_pages(request_id, state)

    def _unpin_clean_pages(self, request_id: str, state: _State) -> None:
        # Tail first, so a prefix loses its tail pages before its head.
        if not state.pinned_clean:
            return
        self._unpin_pages(request_id, state, sorted(state.pinned_clean, reverse=True))

    # Helpers that Core provides; the tests only need their contract.
    def _get_request_state(self, request_id: str) -> _State:
        return self.states[request_id]

    def _adopt_pending_copies(self, request_id: str, state: _State) -> None:
        pass

    def _can_read_from_host(self, request_id: str) -> bool:
        return request_id in self.host_readable

    def _fills_admission_window(self, request_id: str) -> bool:
        return False

    def _iter_unpinnable_pages(self, request_id: str, state: _State, page_indices: list[int]):
        num_unpinnable = len(state.valid_pages) - ACTIVE_TAIL_PAGES
        for page_idx in page_indices:
            if page_idx < num_unpinnable and page_idx not in state.pending_pages:
                yield page_idx, (object(),)

    def _unpin_pages(self, request_id: str, state: _State, page_indices) -> None:
        released = [page_idx for page_idx, _ in self._iter_unpinnable_pages(request_id, state, page_indices)]
        for page_idx in released:
            state.pinned_clean.discard(page_idx)
            self.gpu_pool.free += 1
        self.released.setdefault(request_id, []).extend(released)

    # Host write bookkeeping that Core provides; only the contract matters here.
    def _record_copy(self, request_id: str, page_idx: int, host_block: Any) -> None:
        self.copied.append((request_id, page_idx))

    def _publish_detached_blocks(self, state: _State) -> None:
        pass

    def _publish_host_blocks_if_ready(self, request_id: str) -> None:
        self.published.append(request_id)


def _write(request_id: str, page_idx: int, transfer_id: str, restore: bool, state: _State) -> SimpleNamespace:
    return SimpleNamespace(
        page=(request_id, page_idx),
        transfer_id=transfer_id,
        restore=restore,
        host_block=11 + int(transfer_id),
        request_state=state,
        enqueue_applied=True,
        expected_worker_completions=2,
        worker_completions=2,
    )


class _LogRecorder:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, message: str, *args: Any) -> None:
        self.warnings.append(message % args if args else message)


def _package(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__path__ = []
    return module


@pytest.fixture
def coordinator(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Install the vLLM stubs, load the patch and return a coordinator factory."""
    for name in (TRANSITION_ENV, PIN_ENV):
        monkeypatch.delenv(name, raising=False)

    def install(cls: type = _CoreCoordinator) -> Any:
        stubbed = ("vllm", "vllm.logger", "vllm.v1", "vllm.v1.hisparse", "vllm.v1.hisparse.coordinator", "vllm_ascend")
        for name in stubbed:
            monkeypatch.delitem(sys.modules, name, raising=False)
        vllm = ModuleType("vllm")
        vllm.__path__ = []
        logger_module = ModuleType("vllm.logger")
        logger_module.logger = _LogRecorder()
        hisparse = ModuleType("vllm.v1.hisparse")
        hisparse.__path__ = []
        coordinator_module = ModuleType("vllm.v1.hisparse.coordinator")
        # A fresh class per test keeps the module-level Core copy pristine.
        patched_cls = type("HiSparseCoordinatorUnderTest", (cls,), {})
        coordinator_module.HiSparseCoordinator = patched_cls
        ascend = ModuleType("vllm_ascend")
        ascend.__path__ = [str(REPO_ROOT / "vllm_ascend")]
        for name, module in (
            ("vllm", vllm),
            ("vllm.logger", logger_module),
            ("vllm.v1", _package("vllm.v1")),
            ("vllm.v1.hisparse", hisparse),
            ("vllm.v1.hisparse.coordinator", coordinator_module),
            ("vllm_ascend", ascend),
        ):
            monkeypatch.setitem(sys.modules, name, module)
        spec = importlib.util.spec_from_file_location("patch_hisparse_watermarks_under_test", PATCH_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return SimpleNamespace(cls=patched_cls, logger=logger_module.logger)

    return install


def _config() -> SimpleNamespace:
    return SimpleNamespace(num_blocks=POOL_BLOCKS)


def _host_readable_request(coordinator: Any, request_id: str, num_pages: int) -> None:
    coordinator.states[request_id] = _State(num_pages)
    coordinator.host_readable.add(request_id)
    # The pages are resident, so the pool gave up one block per page.
    coordinator.gpu_pool.free -= num_pages


def test_transition_watermark_defaults_to_three_percent(coordinator: Any) -> None:
    installed = coordinator()
    assert installed.cls(_config()).transition_watermark == 775
    assert _CoreCoordinator(_config()).transition_watermark == 2586


def test_transition_watermark_never_drops_below_the_hot_region_cost(coordinator: Any) -> None:
    installed = coordinator()
    # 1,000 blocks per request for the hot region is more than 3 percent.
    assert installed.cls(_config(), hot_blocks_per_request=1000).transition_watermark == 1000


def test_core_transition_watermark_can_be_restored(coordinator: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    installed = coordinator()
    monkeypatch.setenv(TRANSITION_ENV, "0.1")
    assert installed.cls(_config()).transition_watermark == 2586


def test_pages_stay_pinned_while_the_pool_has_room(coordinator: Any) -> None:
    installed = coordinator()
    engine = installed.cls(_config())
    _host_readable_request(engine, "r", 8001)
    engine.gpu_pool.free = 775
    engine.update_residency("r")
    assert engine.states["r"].pinned_clean == set(range(8001))
    assert engine.released == {}

    # Core releases every clean page of a Host-readable request.
    core = _CoreCoordinator(_config())
    _host_readable_request(core, "r", 8001)
    core.update_residency("r")
    assert core.states["r"].pinned_clean == {7999, 8000}
    assert len(core.released["r"]) == 8001 - ACTIVE_TAIL_PAGES


def test_pages_are_released_tail_first_below_the_line(coordinator: Any) -> None:
    installed = coordinator()
    engine = installed.cls(_config())
    _host_readable_request(engine, "r", 8001)
    engine.gpu_pool.free = 500
    engine.update_residency("r")
    released = engine.released["r"]
    # 275 blocks bring the pool back to the 775-block line.
    assert len(released) == 275
    assert released == sorted(released, reverse=True)
    assert released[0] == 8001 - ACTIVE_TAIL_PAGES - 1
    assert min(released) == 8001 - ACTIVE_TAIL_PAGES - 275
    assert engine.states["r"].pinned_clean == set(range(8001 - ACTIVE_TAIL_PAGES - 275)) | {7999, 8000}


def test_pin_watermark_zero_restores_core_policy(coordinator: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    installed = coordinator()
    monkeypatch.setenv(PIN_ENV, "0")
    engine = installed.cls(_config())
    _host_readable_request(engine, "r", 8001)
    engine.update_residency("r")
    # Only the active tail stays resident, as in Core.
    assert engine.states["r"].pinned_clean == {7999, 8000}
    assert len(engine.released["r"]) == 8001 - ACTIVE_TAIL_PAGES


def test_requests_that_cannot_read_from_host_keep_the_core_policy(coordinator: Any) -> None:
    installed = coordinator()
    engine = installed.cls(_config())
    engine.states["r"] = _State(8001)

    # Enough free blocks for imports: nothing changes.
    engine.gpu_pool.free = engine.transition_watermark
    engine.update_residency("r")
    assert engine.hot_managers[0].hot_requested == []

    # Below the transition watermark the request asks for a hot region, even
    # though the pool is still above the pin watermark.
    engine.gpu_pool.free = 700
    engine.update_residency("r")
    assert engine.hot_managers[0].hot_requested == ["r"]
    assert engine.states["r"].pinned_clean == set(range(8001))


def test_coordinator_without_resident_managers_is_untouched(coordinator: Any) -> None:
    installed = coordinator()
    engine = installed.cls(_config())
    engine.resident_managers = ()
    engine.transition_watermark = 0
    engine.update_residency("r")
    assert engine.released == {}


def test_completed_restores_stay_pinned_when_the_pool_has_room(coordinator: Any) -> None:
    installed = coordinator()
    engine = installed.cls(_config())
    _host_readable_request(engine, "r", 8001)
    state = engine.states["r"]
    engine.gpu_pool.free = 800
    for page_idx, transfer_id in ((5, "0"), (6, "1")):
        state.pinned_clean.discard(page_idx)
        state.pending_pages[page_idx] = None
        engine.pending_spills[transfer_id] = _write("r", page_idx, transfer_id, True, state)
    engine._complete_host_writes()
    # Without the patch Core hands both pages back: the next import takes them.
    core = _CoreCoordinator(_config())
    _host_readable_request(core, "r", 8001)
    core_state = core.states["r"]
    for page_idx, transfer_id in ((5, "0"), (6, "1")):
        core_state.pinned_clean.discard(page_idx)
        core_state.pending_pages[page_idx] = None
        core.pending_spills[transfer_id] = _write("r", page_idx, transfer_id, True, core_state)
    core.gpu_pool.free = 800
    core._complete_host_writes()
    assert core.released == {"r": [5, 6]}
    assert core.gpu_pool.free == 802
    assert engine.released == {}
    assert engine.gpu_pool.free == 800
    assert state.pinned_clean == set(range(8001))


def test_completed_restores_are_released_below_the_pin_line(coordinator: Any) -> None:
    installed = coordinator()
    engine = installed.cls(_config())
    _host_readable_request(engine, "r", 8001)
    state = engine.states["r"]
    engine.gpu_pool.free = 700
    state.pinned_clean.discard(5)
    state.pending_pages[5] = None
    engine.pending_spills["0"] = _write("r", 5, "0", True, state)
    engine._complete_host_writes()
    assert engine.released == {"r": [5]}


def test_pages_of_local_spills_are_still_released(coordinator: Any) -> None:
    installed = coordinator()
    engine = installed.cls(_config())
    _host_readable_request(engine, "r", 8001)
    state = engine.states["r"]
    engine.gpu_pool.free = 25_861
    state.valid_pages.discard(5)
    state.pending_pages[5] = None
    engine.pending_spills["0"] = _write("r", 5, "0", False, state)
    engine._complete_host_writes()
    assert engine.released == {"r": [5]}


def test_pin_watermark_zero_releases_completed_restores(coordinator: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    installed = coordinator()
    monkeypatch.setenv(PIN_ENV, "0")
    engine = installed.cls(_config())
    _host_readable_request(engine, "r", 8001)
    state = engine.states["r"]
    engine.gpu_pool.free = 25_861
    state.pinned_clean.discard(5)
    state.pending_pages[5] = None
    engine.pending_spills["0"] = _write("r", 5, "0", True, state)
    engine._complete_host_writes()
    assert engine.released == {"r": [5]}


def test_completion_keeps_the_core_bookkeeping(coordinator: Any) -> None:
    installed = coordinator()
    engine = installed.cls(_config())
    _host_readable_request(engine, "r", 8001)
    state = engine.states["r"]
    engine.gpu_pool.free = 800
    state.valid_pages = {3}
    state.pinned_clean = set()
    state.ready_prefix_pages = 3
    state.pending_pages[3] = None
    engine.pending_spills["0"] = _write("r", 3, "0", True, state)
    engine._complete_host_writes()
    assert engine.pending_spills == {}
    assert state.pending_pages == {}
    assert state.valid_pages == {3}
    assert state.ready_prefix_pages == 4
    assert engine.copied == [("r", 3)]
    assert engine.freed_host_blocks == [11]
    assert engine.published == ["r"]


def test_changed_core_methods_are_left_untouched(coordinator: Any) -> None:
    class _Changed(_CoreCoordinator):
        def update_residency(self, request_id: str) -> None:
            self.released[request_id] = ["changed"]

    class _ChangedCompletion(_CoreCoordinator):
        def _complete_host_writes(self) -> None:
            self.released["r"] = ["changed"]

    for cls, method in ((_Changed, "update_residency"), (_ChangedCompletion, "_complete_host_writes")):
        installed = coordinator(cls)
        assert not getattr(getattr(installed.cls, method), "_ascend_watermarks_applied", False)
        engine = installed.cls(_config())
        if method == "update_residency":
            engine.update_residency("r")
        else:
            engine._complete_host_writes()
        assert engine.released == {"r": ["changed"]}
        assert any(method in message for message in installed.logger.warnings)
    # The constructor is installed only together with the residency methods.
    engine = coordinator(_Changed).cls(_config())
    assert engine.transition_watermark == 2586
