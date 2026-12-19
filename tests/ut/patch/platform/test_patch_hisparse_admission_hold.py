# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for the HiSparse admission-hold patch.

The tests stub the vLLM modules the patch imports, so they run without vLLM
or NPU hardware. Core's method is copied from vLLM 65ada0c4.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
PATCH_PATH = REPO_ROOT / "vllm_ascend" / "patch" / "platform" / "patch_hisparse_admission_hold.py"
ENV_NAME = "VLLM_ASCEND_HISPARSE_ADMISSION_HOLD"
BLOCK_SIZE = 128
POOL_BLOCKS = 25_861
WATERMARK = 775
ADMISSION_SENTINEL = POOL_BLOCKS + 1
MILLION_TOKEN_PAGES = 8001


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


class _Block:
    def __init__(self, is_null: bool) -> None:
        self.is_null = is_null


class _CoreManager:
    """Parent of Core's HiSparseSourceManager: one page per block of tokens."""

    block_size = BLOCK_SIZE

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: list,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
    ) -> int:
        return -(-num_tokens // self.block_size)


class _CoreHiSparseSourceManager(_CoreManager):
    """Core's method before the patch (vLLM 65ada0c4)."""

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: list,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        assert self.coordinator is not None
        available = self.block_pool.get_num_free_blocks()
        if apply_admission_cap and total_computed_tokens > num_local_computed_tokens:
            num_tokens += self.coordinator.import_step_tokens
            available -= self.coordinator.reserved_import_pages
            self.coordinator.size_import(request_id, cdiv(num_tokens, self.block_size))
        required = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
        )
        if required > available:
            return self.coordinator.gpu_pool.num_gpu_blocks + 1
        return 0


class _ChangedManager(_CoreManager):
    """Stands for a Core version whose method no longer has the anchor lines."""

    def get_num_blocks_to_allocate(self, *args: Any, **kwargs: Any) -> int:
        return 0


class _LogRecorder:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, message: str, *args: Any) -> None:
        self.warnings.append(message % args if args else message)


def _load_patch(module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, PATCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def core_manager(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Install the vLLM stubs and return a builder of Core's source manager."""
    monkeypatch.delenv(ENV_NAME, raising=False)

    def install(method_owner: type) -> Any:
        for name in (
            "vllm",
            "vllm.logger",
            "vllm.utils",
            "vllm.utils.math_utils",
            "vllm.v1",
            "vllm.v1.core",
            "vllm.v1.core.single_type_kv_cache_manager",
            "vllm_ascend",
        ):
            monkeypatch.delitem(sys.modules, name, raising=False)

        vllm = ModuleType("vllm")
        vllm.__path__ = []
        logger = _LogRecorder()
        logger_module = ModuleType("vllm.logger")
        logger_module.logger = logger
        utils = ModuleType("vllm.utils")
        utils.__path__ = []
        math_utils = ModuleType("vllm.utils.math_utils")
        math_utils.cdiv = lambda a, b: -(-a // b)
        v1 = ModuleType("vllm.v1")
        v1.__path__ = []
        core = ModuleType("vllm.v1.core")
        core.__path__ = []
        manager_module = ModuleType("vllm.v1.core.single_type_kv_cache_manager")
        manager_module.HiSparseSourceManager = type(
            "HiSparseSourceManager", (_CoreManager,), {"get_num_blocks_to_allocate": method_owner}
        )
        # ``from vllm_ascend import envs`` has to load the real envs.py.
        ascend = ModuleType("vllm_ascend")
        ascend.__path__ = [str(REPO_ROOT / "vllm_ascend")]

        for name, module in (
            ("vllm", vllm),
            ("vllm.logger", logger_module),
            ("vllm.utils", utils),
            ("vllm.utils.math_utils", math_utils),
            ("vllm.v1", v1),
            ("vllm.v1.core", core),
            ("vllm.v1.core.single_type_kv_cache_manager", manager_module),
            ("vllm_ascend", ascend),
        ):
            monkeypatch.setitem(sys.modules, name, module)
        _load_patch(f"patch_hisparse_admission_hold_{method_owner.__name__}")
        return SimpleNamespace(cls=manager_module.HiSparseSourceManager, logger=logger)

    return install


def _manager(cls: type, *, free_blocks: int, live_requests: list[int], null_pages: int = 0) -> Any:
    """Build a source manager; ``live_requests`` holds the resident pages per request."""
    sized: list[tuple[str, int]] = []
    blocks = {
        f"live{i}": [_Block(False)] * pages + [_Block(True)] * null_pages for i, pages in enumerate(live_requests)
    }
    coordinator = SimpleNamespace(
        transition_watermark=WATERMARK,
        resident_managers=[SimpleNamespace(req_to_blocks=blocks)],
        reserved_import_pages=0,
        import_step_tokens=0,
        gpu_pool=SimpleNamespace(num_gpu_blocks=POOL_BLOCKS),
        size_import=lambda request_id, pages: sized.append((request_id, pages)),
    )
    manager = cls()
    manager.coordinator = coordinator
    manager.block_pool = SimpleNamespace(get_num_free_blocks=lambda: free_blocks, num_gpu_blocks=POOL_BLOCKS)
    return SimpleNamespace(manager=manager, sized=sized)


def _import(manager: Any, pages: int) -> int:
    """Admit ``pages`` pages imported from a remote prefill instance."""
    return manager.get_num_blocks_to_allocate(
        "new",
        pages * BLOCK_SIZE,
        [],
        total_computed_tokens=pages * BLOCK_SIZE,
        num_local_computed_tokens=0,
        num_tokens_main_model=1,
        apply_admission_cap=True,
    )


def test_hold_rejects_import_the_pool_cannot_keep_resident(core_manager: Any) -> None:
    installed = core_manager(_CoreHiSparseSourceManager.get_num_blocks_to_allocate)

    # Three 1M-token requests are resident and the pool has enough free pages
    # for a fourth one.
    held = _manager(
        installed.cls,
        free_blocks=MILLION_TOKEN_PAGES,
        live_requests=[MILLION_TOKEN_PAGES] * 3,
    )
    assert _import(held.manager, MILLION_TOKEN_PAGES) == ADMISSION_SENTINEL

    # Core admits the same request.
    core = _manager(
        _CoreHiSparseSourceManager,
        free_blocks=MILLION_TOKEN_PAGES,
        live_requests=[MILLION_TOKEN_PAGES] * 3,
    )
    assert _import(core.manager, MILLION_TOKEN_PAGES) == 0


def test_hold_counts_the_watermark_on_an_idle_engine(core_manager: Any) -> None:
    installed = core_manager(_CoreHiSparseSourceManager.get_num_blocks_to_allocate)

    tight = _manager(installed.cls, free_blocks=MILLION_TOKEN_PAGES + WATERMARK - 1, live_requests=[])
    assert _import(tight.manager, MILLION_TOKEN_PAGES) == ADMISSION_SENTINEL

    enough = _manager(installed.cls, free_blocks=MILLION_TOKEN_PAGES + WATERMARK, live_requests=[])
    assert _import(enough.manager, MILLION_TOKEN_PAGES) == 0


def test_hold_ignores_pages_that_live_requests_lost(core_manager: Any) -> None:
    installed = core_manager(_CoreHiSparseSourceManager.get_num_blocks_to_allocate)
    evicted = _manager(
        installed.cls,
        free_blocks=MILLION_TOKEN_PAGES + WATERMARK + 1,
        live_requests=[1],
        null_pages=MILLION_TOKEN_PAGES,
    )
    # The live request keeps one page and lost the others, so the pool has to
    # keep that page and the watermark. Counting the lost pages would reject.
    assert _import(evicted.manager, MILLION_TOKEN_PAGES) == 0
    assert _import(evicted.manager, MILLION_TOKEN_PAGES + 1) == ADMISSION_SENTINEL


def test_disabled_hold_keeps_core_admission(core_manager: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    installed = core_manager(_CoreHiSparseSourceManager.get_num_blocks_to_allocate)
    monkeypatch.setenv(ENV_NAME, "0")
    held = _manager(
        installed.cls,
        free_blocks=MILLION_TOKEN_PAGES,
        live_requests=[MILLION_TOKEN_PAGES] * 3,
    )
    assert _import(held.manager, MILLION_TOKEN_PAGES) == 0


def test_hold_leaves_local_allocation_untouched(core_manager: Any) -> None:
    installed = core_manager(_CoreHiSparseSourceManager.get_num_blocks_to_allocate)
    held = _manager(
        installed.cls,
        free_blocks=4,
        live_requests=[MILLION_TOKEN_PAGES] * 3,
    )
    # Without the admission cap the method only checks the free pages.
    assert held.manager.get_num_blocks_to_allocate("new", 4 * BLOCK_SIZE, [], 0, 0, 1) == 0
    assert held.sized == []


def test_import_larger_than_the_pool_is_admitted_like_core(core_manager: Any) -> None:
    installed = core_manager(_CoreHiSparseSourceManager.get_num_blocks_to_allocate)
    pages = POOL_BLOCKS - WATERMARK + 1
    held = _manager(installed.cls, free_blocks=pages, live_requests=[MILLION_TOKEN_PAGES] * 3)
    # The request never fits next to the watermark, so the hold is skipped.
    assert _import(held.manager, pages) == 0


def test_hold_keeps_the_import_size(core_manager: Any) -> None:
    installed = core_manager(_CoreHiSparseSourceManager.get_num_blocks_to_allocate)
    held = _manager(
        installed.cls,
        free_blocks=MILLION_TOKEN_PAGES,
        live_requests=[MILLION_TOKEN_PAGES] * 3,
    )
    _import(held.manager, MILLION_TOKEN_PAGES)
    assert held.sized == [("new", MILLION_TOKEN_PAGES)]


def test_changed_core_method_is_left_untouched(core_manager: Any) -> None:
    installed = core_manager(_ChangedManager.get_num_blocks_to_allocate)
    assert installed.cls.get_num_blocks_to_allocate is _ChangedManager.get_num_blocks_to_allocate
    assert any("admission hold" in message for message in installed.logger.warnings)
