# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the HiSparse deferred restore patch.

The tests stub the vLLM and torch modules the patch imports, so they run
without vLLM or NPU hardware. Core's methods are copied from vLLM 65ada0c4.
"""

import dataclasses
import importlib.util
import itertools
import pickle
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
PATCH_PATH = REPO_ROOT / "vllm_ascend" / "patch" / "platform" / "patch_hisparse_deferred_restore.py"
ENVS_PATH = REPO_ROOT / "vllm_ascend" / "envs.py"
ENV = "VLLM_ASCEND_HISPARSE_DEFERRED_RESTORE"
BLOCK_SIZE = 128
NUM_MANAGERS = 2
DEFERRED_ENV_VALUE = "8"
# Core's page transfer type, replaced per test by `_install_world`.
SparseKVPageTransfer: Any = None


class _Block:
    def __init__(self, block_id: int) -> None:
        self.block_id = block_id
        self.is_null = block_id < 0

    def __repr__(self) -> str:
        return f"_Block({self.block_id})"


NULL_BLOCK = _Block(-1)


class _Pool:
    def __init__(self, num_blocks: int) -> None:
        self.free = num_blocks
        self.touched: list[_Block] = []
        self.unpinned: list[_Block] = []
        self._next_id = 0

    def get_num_free_blocks(self) -> int:
        return self.free

    def get_new_blocks(self, count: int) -> list[_Block]:
        self.free -= count
        blocks = [_Block(self._next_id + index) for index in range(count)]
        self._next_id += count
        return blocks

    def touch(self, blocks: list[_Block]) -> None:
        self.touched.extend(blocks)

    def unpin_blocks(self, blocks: list[_Block], watcher: Any) -> None:
        self.unpinned.extend(blocks)


class _HostPool(_Pool):
    def free_blocks(self, blocks: list[_Block]) -> None:
        self.unpinned.extend(blocks)


class _Manager:
    """The pages of one request: a Host block per page, device rows on binding."""

    block_size = BLOCK_SIZE

    def __init__(self) -> None:
        self.rows: dict[str, list[_Block | None]] = {}
        self.hot: list[str] = []
        self.adopted: list[tuple[int, ...]] = []

    def get_residency_pages(self, request_id: str, pages: list[int]) -> list[_Block]:
        return [self.rows[request_id][page] or NULL_BLOCK for page in pages]

    def adopt_resident_pages(self, request_id: str, pages: Any, blocks: list[_Block]) -> list[int]:
        adopted = []
        for page, block in zip(pages, blocks):
            if self.rows[request_id][page] is None:
                self.rows[request_id][page] = block
                adopted.append(page)
        self.adopted.append(tuple(adopted))
        return adopted

    def require_hot(self, request_id: str) -> None:
        self.hot.append(request_id)


class _State:
    def __init__(self) -> None:
        self.valid_pages: set[int] = set()
        self.ready_prefix_pages = 0
        self.pending_pages: dict[int, int] = {}
        self.publication: Any = None
        self.copies_recorded_blocks = 0
        self.pinned_clean: set[int] = set()
        self.synced_pages = 0
        self.stale_pages: set[int] = set()
        self.copies: list[int] = []


class _PendingSpill:
    def __init__(
        self,
        transfer_id: int,
        page: Any,
        request_state: _State,
        host_block: _Block,
        resident_blocks: Any,
        restore: bool,
    ) -> None:
        self.transfer_id = transfer_id
        self.page = page
        self.request_state = request_state
        self.host_block = host_block
        self.resident_blocks = resident_blocks
        self.restore = restore
        self.expected_worker_completions = 0
        self.worker_completions = 0
        self.enqueue_applied = False


class _LogRecorder:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def warning(self, message: str, *args: Any) -> None:
        self.messages.append(message % args if args else message)

    info = warning


class _CoreCoordinator:
    """Core's coordinator before the patch (vLLM 65ada0c4), reduced to the import."""

    def __init__(self, num_pages: int) -> None:
        self.gpu_pool = _Pool(4 * NUM_MANAGERS * num_pages)
        self.host_manager = SimpleNamespace(
            req_to_blocks={"r0": [_Block(10_000 + page) for page in range(num_pages)]},
            block_pool=_HostPool(num_pages),
        )
        self.managers = [_Manager() for _ in range(NUM_MANAGERS)]
        for manager in self.managers:
            manager.rows["r0"] = [None] * num_pages
        self.resident_managers = tuple(self.managers)
        self.hot_managers = (self.managers[0],)
        self.request_states = {"r0": _State()}
        self._resident_requests = {"r0"}
        self.pending_spills: dict[int, _PendingSpill] = {}
        self.spills_to_send: list[Any] = []
        self.next_spill_id = 0
        self.transition_watermark = 0
        self.published: list[str] = []
        self._reuse_watcher = None

    def _get_request_state(self, request_id: str) -> _State:
        return self.request_states[request_id]

    def _num_resident_pages(self, request_id: str) -> int:
        return len(self.host_manager.req_to_blocks[request_id])

    def _adopt_pending_copies(self, request_id: str, state: _State) -> None:
        pass

    def _publish_host_blocks_if_ready(self, request_id: str) -> None:
        self.published.append(request_id)

    def _can_read_from_host(self, request_id: str) -> bool:
        return True

    def _unpin_pages(self, request_id: str, state: _State, pages: list[int]) -> None:
        state.pinned_clean.difference_update(pages)

    def _publish_detached_blocks(self, state: _State) -> None:
        pass

    def _record_copy(self, request_id: str, page_idx: int, host_block: _Block) -> None:
        self.request_states[request_id].copies.append(page_idx)

    def complete_host_import(self, request_id: str, num_computed_tokens: int, *, restore: bool = True) -> None:
        """Core's rule."""
        if not self.resident_managers:
            return
        block_size = self.resident_managers[0].block_size
        num_pages = num_computed_tokens // block_size
        state = self._get_request_state(request_id)
        state.valid_pages = set(range(num_pages))
        state.ready_prefix_pages = num_pages
        if not restore:
            state.copies_recorded_blocks = max(state.copies_recorded_blocks, num_pages)
        elif num_computed_tokens:
            self._adopt_pending_copies(request_id, state)
            tail_page = (num_computed_tokens - 1) // block_size
            pages = (tail_page, *self._promote_imported_pages(request_id, tail_page))
            self._plan_page_transfers(request_id, pages, budget=len(pages), restore=True)
        self._publish_host_blocks_if_ready(request_id)

    def _promote_imported_pages(self, request_id: str, num_pages: int) -> list[int]:
        """Core's rule."""
        assert self.host_manager is not None
        num_managers = len(self.resident_managers)
        spare = self.gpu_pool.get_num_free_blocks() - self.transition_watermark
        host_blocks = self.host_manager.req_to_blocks[request_id]
        num_pages = min(num_pages, len(host_blocks), self._num_resident_pages(request_id))
        state = self._get_request_state(request_id)
        candidates = [
            page_idx
            for page_idx in range(num_pages)
            if not host_blocks[page_idx].is_null and page_idx not in state.pending_pages
        ]
        columns = [manager.get_residency_pages(request_id, candidates) for manager in self.resident_managers]
        pages = [
            page_idx for page_idx, blocks in zip(candidates, zip(*columns)) if all(block.is_null for block in blocks)
        ][: max(spare, 0) // num_managers]
        if not pages:
            return []
        blocks = self.gpu_pool.get_new_blocks(len(pages) * num_managers)
        for slot, manager in enumerate(self.resident_managers):
            adopted = manager.adopt_resident_pages(request_id, pages, blocks[slot::num_managers])
            assert len(adopted) == len(pages), f"Cannot promote pages of {request_id}"
        state.stale_pages.update(page_idx for page_idx in pages if page_idx < state.synced_pages)
        return pages

    def _plan_page_transfers(self, request_id: str, page_indices: Any, budget: int, *, restore: bool = False) -> None:
        """Core's rule."""
        assert self.host_manager is not None
        host_blocks = self.host_manager.req_to_blocks.get(request_id)
        if host_blocks is None:
            return
        state = self._get_request_state(request_id)
        num_pages = min(len(host_blocks), self._num_resident_pages(request_id))
        candidates = (
            page_idx
            for page_idx in page_indices
            if page_idx < num_pages and page_idx not in state.pending_pages and not host_blocks[page_idx].is_null
        )
        pinned_host_blocks: list[_Block] = []
        pinned_blocks: list[_Block] = []
        pending_spill = _PendingSpill
        while budget > 0 and (pages := list(itertools.islice(candidates, budget))):
            columns = [manager.get_residency_pages(request_id, pages) for manager in self.resident_managers]
            for page_idx, blocks in zip(pages, zip(*columns)):
                if any(block.is_null for block in blocks):
                    continue
                host_block = host_blocks[page_idx]
                budget -= 1
                pinned_host_blocks.append(host_block)
                pinned_blocks.extend(blocks)
                spill_id = self.next_spill_id
                self.next_spill_id += 1
                plan = SparseKVPageTransfer(
                    transfer_id=spill_id,
                    host_block_id=host_block.block_id,
                    resident_block_ids=tuple(block.block_id for block in blocks),
                    restore=restore,
                )
                self.pending_spills[spill_id] = pending_spill(
                    transfer_id=spill_id,
                    page=(request_id, page_idx),
                    request_state=state,
                    host_block=host_block,
                    resident_blocks=blocks,
                    restore=restore,
                )
                state.pending_pages[page_idx] = spill_id
                self.spills_to_send.append(plan)
        if pinned_blocks:
            self.host_manager.block_pool.touch(pinned_host_blocks)
            self.gpu_pool.touch(pinned_blocks)

    def _complete_host_writes(self) -> None:
        """Core's rule."""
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


class _CoreWorker:
    def _restore_pages(self, transfers: list[Any]) -> None:
        """Core's restore: copy, then record the completion event on the stream."""
        import torch

        stream = torch.accelerator.current_stream()
        self.copied.append(([transfer.transfer_id for transfer in transfers], stream.name))
        completion_event = torch.Event()
        completion_event.record(stream)
        self._record_transfer_completion(transfers, stream=stream)

    def _record_transfer_completion(self, transfers: list[Any], stream: Any) -> None:
        self.completed.append((tuple(transfer.transfer_id for transfer in transfers), stream.name))


def _install_torch(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A torch with the stream of the step and one side stream; returns the waits."""
    current = SimpleNamespace(name="compute")
    waits: list[str] = []

    class Stream:
        def __init__(self) -> None:
            self.name = "side"

        def wait_stream(self, other: Any) -> None:
            waits.append(f"{self.name} waits for {other.name}")

    @contextmanager
    def stream(side: Stream):
        nonlocal current
        previous, current = current, side
        try:
            yield
        finally:
            current = previous

    torch = ModuleType("torch")
    torch.accelerator = SimpleNamespace(current_stream=lambda: current)
    torch.npu = SimpleNamespace(Stream=Stream, stream=stream, current_stream=lambda: current)
    torch.Event = lambda: SimpleNamespace(record=lambda s: None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return waits


def _install_world(monkeypatch: pytest.MonkeyPatch, coordinator: type = _CoreCoordinator) -> Any:
    """Install the vLLM stubs with Core's classes and load the real env module."""
    stubbed = (
        "vllm",
        "vllm.logger",
        "vllm.v1",
        "vllm.v1.hisparse",
        "vllm.v1.hisparse.types",
        "vllm.v1.hisparse.coordinator",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.hisparse",
        "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker",
        "vllm_ascend",
    )
    for name in stubbed:
        monkeypatch.delitem(sys.modules, name, raising=False)
    vllm = ModuleType("vllm")
    vllm.__path__ = []
    logger_module = ModuleType("vllm.logger")
    logger_module.logger = _LogRecorder()
    types_module = ModuleType("vllm.v1.hisparse.types")
    # A fresh type per test keeps Core's type pristine.
    core_transfer = dataclasses.make_dataclass(
        "SparseKVPageTransfer",
        [
            ("transfer_id", int),
            ("host_block_id", int),
            ("resident_block_ids", tuple[int, ...]),
            ("restore", bool, dataclasses.field(default=False)),
        ],
        frozen=True,
        slots=True,
    )
    monkeypatch.setitem(globals(), "SparseKVPageTransfer", core_transfer)
    types_module.SparseKVPageTransfer = core_transfer
    coordinator_module = ModuleType("vllm.v1.hisparse.coordinator")
    # A fresh class per test keeps the module-level Core copy pristine.
    coordinator_module.HiSparseCoordinator = type("HiSparseCoordinatorUnderTest", (coordinator,), {})
    coordinator_module._PendingSpill = _PendingSpill
    coordinator_module.SparseKVPageTransfer = core_transfer
    worker_module = ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker")
    worker_module.HiSparseConnectorWorker = type("HiSparseConnectorWorkerUnderTest", (_CoreWorker,), {})
    ascend = ModuleType("vllm_ascend")
    ascend.__path__ = [str(REPO_ROOT / "vllm_ascend")]
    envs_spec = importlib.util.spec_from_file_location("vllm_ascend.envs", ENVS_PATH)
    envs = importlib.util.module_from_spec(envs_spec)
    envs_spec.loader.exec_module(envs)
    ascend.envs = envs
    modules = {
        "vllm": vllm,
        "vllm.logger": logger_module,
        "vllm.v1": _package("vllm.v1"),
        "vllm.v1.hisparse": _package("vllm.v1.hisparse"),
        "vllm.v1.hisparse.types": types_module,
        "vllm.v1.hisparse.coordinator": coordinator_module,
        "vllm.distributed": _package("vllm.distributed"),
        "vllm.distributed.kv_transfer": _package("vllm.distributed.kv_transfer"),
        "vllm.distributed.kv_transfer.kv_connector": _package("vllm.distributed.kv_transfer.kv_connector"),
        "vllm.distributed.kv_transfer.kv_connector.v1": _package("vllm.distributed.kv_transfer.kv_connector.v1"),
        "vllm.distributed.kv_transfer.kv_connector.v1.hisparse": _package(
            "vllm.distributed.kv_transfer.kv_connector.v1.hisparse"
        ),
        "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker": worker_module,
        "vllm_ascend": ascend,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("patch_hisparse_deferred_restore_under_test", PATCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return SimpleNamespace(
        coordinator=coordinator_module.HiSparseCoordinator,
        core_coordinator=coordinator,
        worker=worker_module.HiSparseConnectorWorker,
        types=types_module,
        coordinator_module=coordinator_module,
        logger=logger_module.logger,
        envs=envs,
    )


def _package(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__path__ = []
    return module


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv(ENV, raising=False)
    waits = _install_torch(monkeypatch)
    world = _install_world(monkeypatch)
    world.waits = waits
    return world


def _import(coordinator: Any, num_pages: int) -> None:
    coordinator.complete_host_import("r0", num_pages * BLOCK_SIZE - 1)


def _rows(coordinator: Any, manager_index: int = 0) -> list[int]:
    return [block.block_id if block else -1 for block in coordinator.managers[manager_index].rows["r0"]]


def _report_all_completions(coordinator: Any) -> None:
    for pending in coordinator.pending_spills.values():
        pending.enqueue_applied = True
        pending.expected_worker_completions = 1
        pending.worker_completions = 1


def _kept_pages(coordinator: Any) -> dict[int, int]:
    """Block ids kept for the deferred pages of the first manager."""
    return {page: blocks[0].block_id for page, blocks in coordinator._ascend_inflight_restore["r0"][0][1].items()}


def test_transfer_type_gains_deferred_flag(world: Any) -> None:
    transfer = world.types.SparseKVPageTransfer(transfer_id=3, host_block_id=7, resident_block_ids=(11,))
    assert dataclasses.asdict(transfer) == {
        "transfer_id": 3,
        "host_block_id": 7,
        "resident_block_ids": (11,),
        "restore": False,
        "deferred": False,
    }
    marked = dataclasses.replace(transfer, deferred=True)
    # The command to the worker is serialised by the type Core names there.
    assert pickle.loads(pickle.dumps(marked)) == marked
    # Every module that had bound Core's type sees the extended one.
    assert world.coordinator_module.SparseKVPageTransfer is world.types.SparseKVPageTransfer


def test_disabled_restores_like_core(world: Any) -> None:
    core = _CoreCoordinator(num_pages=6)
    _import(core, num_pages=6)
    patched = world.coordinator(num_pages=6)
    _import(patched, num_pages=6)
    assert [dataclasses.asdict(plan) for plan in patched.spills_to_send] == [
        dataclasses.asdict(plan) | {"deferred": False} for plan in core.spills_to_send
    ]
    # Core does not restore the last page of the import; it stays in the Host rows.
    assert len(patched.spills_to_send) == 5
    assert _rows(patched) == _rows(core) == [2 * page for page in range(5)] + [-1]
    assert patched.request_states["r0"].stale_pages == core.request_states["r0"].stale_pages
    assert patched.managers[0].hot == []
    assert not hasattr(patched, "_ascend_inflight_restore")


@pytest.mark.parametrize("value", ["", "0"])
def test_disabled_restores_like_core_with_explicit_zero(
    world: Any, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(ENV, value)
    patched = world.coordinator(num_pages=6)
    _import(patched, num_pages=6)
    assert len(patched.spills_to_send) == 5
    assert all(not plan.deferred for plan in patched.spills_to_send)
    assert _rows(patched) == [2 * page for page in range(5)] + [-1]


def test_enabled_defers_the_bulk_pages(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, DEFERRED_ENV_VALUE)
    patched = world.coordinator(num_pages=9)
    _import(patched, num_pages=9)
    plans = {pending.page[1]: plan for plan, pending in zip(patched.spills_to_send, patched.pending_spills.values())}
    # 8 bulk pages before the last page: all of them are restored behind the decode.
    assert sorted(plans) == list(range(8))
    assert all(plan.deferred and plan.restore for plan in plans.values())
    assert sorted(patched.request_states["r0"].pending_pages) == list(range(8))
    # Their rows stay unbound, so the request reads them from the Host.
    assert _rows(patched) == [-1] * 9
    assert _rows(patched, 1) == [-1] * 9
    assert patched.managers[0].hot == ["r0"]
    kept = _kept_pages(patched)
    assert kept == {page: plans[page].resident_block_ids[0] for page in range(8)}
    assert patched.request_states["r0"].copies == []


def test_enabled_restores_a_short_import_inline(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, DEFERRED_ENV_VALUE)
    patched = world.coordinator(num_pages=8)
    _import(patched, num_pages=8)
    assert len(patched.spills_to_send) == 7
    assert all(not plan.deferred for plan in patched.spills_to_send)
    assert _rows(patched) == [2 * page for page in range(7)] + [-1]
    assert patched.managers[0].hot == []


def test_instance_of_a_subclass_defers_like_core(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Core classes are not looked up through the class of the instance."""
    monkeypatch.setenv(ENV, DEFERRED_ENV_VALUE)
    # Another patch may install a subclass of the coordinator in a module of its own.
    other_module = ModuleType("other_patch.hisparse")
    subclass = type("WrappedCoordinator", (world.coordinator,), {})
    subclass.__module__ = other_module.__name__
    other_module.HiSparseCoordinator = subclass
    monkeypatch.setitem(sys.modules, other_module.__name__, other_module)
    patched = subclass(num_pages=9)
    _import(patched, num_pages=9)
    assert sorted(patched.request_states["r0"].pending_pages) == list(range(8))
    assert sorted(pending.page[1] for pending in patched.pending_spills.values()) == list(range(8))


def test_completion_binds_the_deferred_pages(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, DEFERRED_ENV_VALUE)
    patched = world.coordinator(num_pages=12)
    _import(patched, num_pages=12)
    kept = _kept_pages(patched)
    assert sorted(kept) == list(range(11))
    _report_all_completions(patched)
    patched._complete_host_writes()
    assert _rows(patched) == [kept[page] for page in range(11)] + [-1]
    assert all(block >= 0 for block in _rows(patched)[:11]) and all(block >= 0 for block in _rows(patched, 1)[:11])
    # The worker is told about the new rows with the next residency update.
    assert patched.request_states["r0"].stale_pages == set(range(11))
    assert patched.request_states["r0"].pending_pages == {}
    assert patched.request_states["r0"].copies == list(range(11))
    assert "r0" not in patched._resident_requests
    assert patched._ascend_inflight_restore == {}
    assert patched.gpu_pool.unpinned == []


def test_completion_frees_the_pages_of_a_finished_request(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, DEFERRED_ENV_VALUE)
    patched = world.coordinator(num_pages=12)
    _import(patched, num_pages=12)
    kept = [block for blocks in patched._ascend_inflight_restore["r0"][0][1].values() for block in blocks]
    assert len(kept) == 11 * NUM_MANAGERS
    del patched.request_states["r0"]
    for manager in patched.managers:
        del manager.rows["r0"]
    _report_all_completions(patched)
    patched._complete_host_writes()
    assert sorted(block.block_id for block in patched.gpu_pool.unpinned) == sorted(block.block_id for block in kept)
    assert patched._ascend_inflight_restore == {}
    assert patched.managers[0].adopted == []


def test_worker_copies_deferred_pages_on_a_side_stream(world: Any) -> None:
    worker = world.worker()
    worker.copied = []
    worker.completed = []
    plans = [
        world.types.SparseKVPageTransfer(
            transfer_id=index, host_block_id=index, resident_block_ids=(index,), restore=True, deferred=index != 1
        )
        for index in range(3)
    ]
    worker._restore_pages(plans)
    # The bulk starts after the work queued on the stream of the step, the
    # tail page is copied on it.
    assert worker.copied == [([0, 2], "side"), ([1], "compute")]
    assert worker.completed == [((0, 2), "side"), ((1,), "compute")]
    assert world.waits == ["side waits for compute"]
    worker._restore_pages([plans[1]])
    assert worker.copied[-1] == ([1], "compute")
    worker._restore_pages(plans)
    assert worker.copied[-2] == ([0, 2], "side")
    # One side stream per worker.
    assert world.waits == ["side waits for compute"] * 2


def test_worker_without_deferred_pages_calls_core_once(world: Any) -> None:
    worker = world.worker()
    worker.copied = []
    worker.completed = []
    plans = [
        world.types.SparseKVPageTransfer(
            transfer_id=index, host_block_id=index, resident_block_ids=(index,), restore=True
        )
        for index in range(2)
    ]
    worker._restore_pages(plans)
    assert worker.copied == [([0, 1], "compute")]
    assert world.waits == []


def test_changed_core_is_not_patched(monkeypatch: pytest.MonkeyPatch) -> None:
    class Changed(_CoreCoordinator):
        def _plan_page_transfers(self, *args: Any, **kwargs: Any) -> None:
            return None

    monkeypatch.delenv(ENV, raising=False)
    _install_torch(monkeypatch)
    world = _install_world(monkeypatch, coordinator=Changed)
    patched = world.coordinator(num_pages=6)
    for name in ("_plan_page_transfers", "_complete_host_writes", "_promote_imported_pages", "complete_host_import"):
        assert getattr(type(patched), name) is getattr(Changed, name)
    assert world.worker._restore_pages is _CoreWorker._restore_pages
    assert any("patch_hisparse_deferred_restore.py" in message for message in world.logger.messages)
    _import(patched, num_pages=6)
    # Core's promotion binds the pages; nothing is kept for a deferred restore.
    assert _rows(patched) == [2 * page for page in range(5)] + [-1]
    assert not hasattr(patched, "_ascend_inflight_restore")
    assert patched.managers[0].hot == []


def test_env_parsing(world: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    values = world.envs.env_variables
    assert values[ENV]() == 0
    monkeypatch.setenv(ENV, DEFERRED_ENV_VALUE)
    assert values[ENV]() == 8
    monkeypatch.setenv(ENV, "abc")
    with pytest.raises(ValueError, match=ENV):
        values[ENV]()
    monkeypatch.setenv(ENV, "-1")
    with pytest.raises(ValueError, match=ENV):
        values[ENV]()
