# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for patch_watchdog.py.

The patch module is loaded through the real import chain whenever vLLM is
available.  That matters because the CI collects coverage with
``python -m slipcover``, which instruments code only at import time, through
its import hooks.  Loading the file any other way (``runpy.run_path``, or
``spec_from_file_location`` + ``exec_module``) bypasses those hooks, so the
executed function body gets zero coverage even though every test passes.  In
CI the real module is importable and is in fact already imported at session
start by ``tests/ut/conftest.py`` (``adapt_patch`` imports
``vllm_ascend.patch.worker``).

When vLLM is not installed, the tests fall back to loading the file in
isolation (mocked ``vllm.utils.watch_dog``) so they remain runnable on a
CPU-only machine without the full vLLM import chain.

Why ``importlib`` instead of ``runpy`` in the fallback:
    ``runpy.run_path`` executes the file in a throw-away namespace and never
    registers it under its real dotted name in ``sys.modules``. Coverage and
    test-selection tooling that maps executed lines back to a module therefore
    cannot attribute the executed statements to
    ``vllm_ascend.patch.worker.patch_watchdog`` and reports a misleadingly low
    coverage ratio. Loading the file with
    ``importlib.util.spec_from_file_location`` under the canonical module name
    (and inserting it into ``sys.modules``) keeps the same isolation while
    preserving the module identity required for accurate coverage accounting.
"""

import importlib.machinery
import importlib.util
import logging
import os
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, mock_open, patch

import pytest

PATCH_PATH = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_watchdog.py"
MODULE_NAME = "vllm_ascend.patch.worker.patch_watchdog"


def _make_package(name: str) -> types.ModuleType:
    """Create a minimal package-like module for sys.modules stubbing."""
    module: Any = types.ModuleType(name)
    module.__path__ = []
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    return module


def _make_mock_watchdog_module() -> tuple[Any, Any]:
    """Build the mocked ``vllm.utils.watch_dog`` module and its class."""

    class MockThreadedWatchDog:
        """Standalone copy of the real class so the patch can be applied."""

        lock = threading.RLock()
        handler = None

        def __init__(self, name, watchdog_config, logger):
            self.name = name
            self.timeout = watchdog_config.timeout
            self.check_interval = watchdog_config.check_interval
            self.dump_dir = watchdog_config.dump_dir
            self.dump_file = os.path.join(self.dump_dir, f"VLLM_STACK_DUMP_for_{name}_{os.getpid()}.log")
            self.dump_seq = 1
            self.logger = logger
            self.last_feed_time = 0.0
            self.last_timeout_log = 0.0
            self.active = True
            self.stop_event = threading.Event()
            self.thread = None
            self.main_thread_id = 0

        def dump_stack(self, reason: str) -> None:
            """Original dump_stack – replaced by the patch."""
            raise AssertionError(
                "MockThreadedWatchDog.dump_stack should have been replaced by patched_watchdog_dump_stack"
            )

    wd_module: Any = types.ModuleType("vllm.utils.watch_dog")
    wd_module.ThreadedWatchDog = MockThreadedWatchDog
    wd_module.__spec__ = importlib.machinery.ModuleSpec("vllm.utils.watch_dog", loader=None)
    return MockThreadedWatchDog, wd_module


def _load_patch_watchdog_in_isolation() -> tuple[Any, Any, Any]:
    """Load the patch module under its canonical name with mocked vllm modules."""
    MockTWD, wd_module = _make_mock_watchdog_module()

    vllm_mod: Any = _make_package("vllm")
    vllm_utils_mod: Any = _make_package("vllm.utils")
    vllm_mod.utils = vllm_utils_mod
    vllm_utils_mod.watch_dog = wd_module

    spec = importlib.util.spec_from_file_location(MODULE_NAME, str(PATCH_PATH))
    assert spec is not None and spec.loader is not None, "failed to build module spec for patch_watchdog"
    module = importlib.util.module_from_spec(spec)

    stubbed_modules = {
        "vllm": vllm_mod,
        "vllm.utils": vllm_utils_mod,
        "vllm.utils.watch_dog": wd_module,
        "vllm_ascend": _make_package("vllm_ascend"),
        "vllm_ascend.patch": _make_package("vllm_ascend.patch"),
        "vllm_ascend.patch.worker": _make_package("vllm_ascend.patch.worker"),
        MODULE_NAME: module,
    }
    with patch.dict(sys.modules, stubbed_modules):
        spec.loader.exec_module(module)

    return module, MockTWD, wd_module


def _load_patch_watchdog() -> tuple[Any, Any, Any]:
    """Load the patch module under test.

    The real import chain is preferred: it is the only path import-time
    coverage tools (the CI runs ``python -m slipcover``) instrument, so the
    executed function body is attributed to this file.  When vLLM is not
    installed, fall back to loading the file in isolation with a mocked
    ``vllm.utils.watch_dog``.
    """
    try:
        import vllm.utils.watch_dog as wd_module

        module = importlib.import_module(MODULE_NAME)
    except ImportError:
        return _load_patch_watchdog_in_isolation()

    return module, wd_module.ThreadedWatchDog, wd_module


@pytest.fixture(scope="module")
def patch_scope():
    """Load the patch module once for all tests in this module."""
    return _load_patch_watchdog()


def _make_watchdog_instance(
    tmp_dir: str,
    main_thread_id: int = 1234,
    logger: Any = None,
) -> SimpleNamespace:
    """Build a minimal object exposing the attributes the patched method reads."""
    dump_dir = os.path.join(tmp_dir, "watchdog_dumps")
    dump_file = os.path.join(dump_dir, "VLLM_STACK_DUMP_for_test_99999.log")
    return SimpleNamespace(
        dump_dir=dump_dir,
        dump_file=dump_file,
        dump_seq=1,
        main_thread_id=main_thread_id,
        logger=logger if logger is not None else logging.getLogger("test.watchdog"),
    )


class TestPatchedWatchdogDumpStack:
    """Tests for the ``patched_watchdog_dump_stack`` function."""

    def test_module_identity_preserved(self, patch_scope):
        """The loader must register the module under its canonical dotted name
        so coverage/test-selection tooling can attribute the executed lines."""
        module, _, _ = patch_scope
        assert module.__name__ == MODULE_NAME
        assert module.__file__ is not None
        assert os.path.abspath(module.__file__) == os.path.abspath(str(PATCH_PATH))

    def test_patch_applied_to_class(self, patch_scope):
        """The module-level side effect must replace the class method."""
        module, WatchDogCls, wd_module = patch_scope
        assert WatchDogCls.dump_stack is module.patched_watchdog_dump_stack
        assert wd_module.ThreadedWatchDog.dump_stack is module.patched_watchdog_dump_stack

    def test_happy_path_writes_dump_file(self, patch_scope, tmp_path):
        """On success: directory is created, file contains expected content,
        ``dump_seq`` is incremented, and the logger records an info message."""
        module, _, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=1234)

        with patch("time.ctime") as mock_ctime:
            mock_ctime.return_value = "Thu Dec  3 12:00:00 2026"
            module.patched_watchdog_dump_stack(wd, "feed timeout")

        assert wd.dump_seq == 2, "dump_seq must be incremented after a successful dump"
        assert os.path.isdir(wd.dump_dir), "dump directory must exist"
        assert os.path.isfile(wd.dump_file), "dump file must exist"

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        assert "#1" in content, "dump sequence number must appear in header"
        assert "due to feed timeout" in content, "reason must appear in header"
        assert "Thu Dec  3 12:00:00 2026" in content, "timestamp must appear in header"
        assert "=" * 64 in content, "trailing separator must be present"
        assert "thread" in content, "thread header must be present"

    def test_makedirs_and_open_called_with_expected_args(self, patch_scope, tmp_path):
        """``os.makedirs`` must be idempotent and the file opened in append mode."""
        module, _, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path))

        with (
            patch("os.makedirs") as mock_makedirs,
            patch("builtins.open", mock_open()) as mock_file,
            patch("sys._current_frames", return_value={}),
            patch("time.ctime", return_value="ts"),
        ):
            module.patched_watchdog_dump_stack(wd, "reason")

        mock_makedirs.assert_called_once_with(wd.dump_dir, exist_ok=True)
        mock_file.assert_called_once_with(wd.dump_file, "a", encoding="utf-8")

    def test_logger_info_reports_dump_path_and_reason(self, patch_scope, tmp_path):
        """A successful dump must emit exactly one info log with path + reason."""
        module, _, _ = patch_scope
        logger = MagicMock()
        wd = _make_watchdog_instance(str(tmp_path), logger=logger)

        with patch("time.ctime", return_value="ts"):
            module.patched_watchdog_dump_stack(wd, "feed timeout")

        logger.info.assert_called_once_with("[Watchdog]Dumped stack to %s due to %s", wd.dump_file, "feed timeout")
        logger.warning.assert_not_called()

    def test_main_thread_labelled(self, patch_scope, tmp_path):
        """The thread whose id matches ``main_thread_id`` must be tagged
        with ``(Main)`` in the dump."""
        module, _, _ = patch_scope
        main_id = threading.get_ident()
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=main_id)

        with patch("time.ctime", return_value="Mon Jan  1 00:00:00 2026"):
            module.patched_watchdog_dump_stack(wd, "test reason")

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        assert f"(Main)thread {main_id}" in content, "main thread must be labelled (Main)"

    def test_non_main_thread_not_labelled(self, patch_scope, tmp_path):
        """A thread id that does NOT match ``main_thread_id`` must not carry
        the ``(Main)`` prefix."""
        module, _, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=999_999)

        with patch("time.ctime", return_value="Mon Jan  1 00:00:00 2026"):
            module.patched_watchdog_dump_stack(wd, "test reason")

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        assert "(Main)thread" not in content, "non-main threads must not be labelled (Main)"

    def test_missing_main_thread_id_uses_zero_default(self, patch_scope, tmp_path):
        """When ``main_thread_id`` is absent, ``getattr(..., 0)`` makes thread
        id 0 the main thread instead of raising ``AttributeError``."""
        module, _, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path))
        del wd.main_thread_id
        fake_frame = object()

        with (
            patch("sys._current_frames", return_value={0: fake_frame}),
            patch("traceback.print_stack"),
            patch("time.ctime", return_value="ts"),
        ):
            module.patched_watchdog_dump_stack(wd, "reason")

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        assert "(Main)thread 0" in content, "missing main_thread_id must default to 0"

    def test_all_frames_dumped_and_print_stack_called_per_frame(self, patch_scope, tmp_path):
        """Every frame returned by ``sys._current_frames`` must be written and
        dumped through ``traceback.print_stack`` with the output file handle."""
        module, _, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=999_999)
        frames = {101: object(), 202: object()}

        with (
            patch("sys._current_frames", return_value=frames),
            patch("traceback.print_stack") as mock_print_stack,
            patch("time.ctime", return_value="ts"),
        ):
            module.patched_watchdog_dump_stack(wd, "reason")

        assert mock_print_stack.call_count == 2, "print_stack must run once per thread frame"
        dumped_frames = {call.args[0] for call in mock_print_stack.call_args_list}
        assert dumped_frames == set(frames.values()), "print_stack must receive every frame"
        for call in mock_print_stack.call_args_list:
            assert call.kwargs["file"] is not None, "print_stack must write into the dump file"

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        assert "thread 101" in content, "first thread header must be present"
        assert "thread 202" in content, "second thread header must be present"

    def test_frames_dumped_in_reverse_order(self, patch_scope, tmp_path):
        """Frames must be dumped newest-first (``reversed`` over the mapping)."""
        module, _, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=999_999)
        frames = {11: object(), 22: object(), 33: object()}

        with (
            patch("sys._current_frames", return_value=frames),
            patch("traceback.print_stack"),
            patch("time.ctime", return_value="ts"),
        ):
            module.patched_watchdog_dump_stack(wd, "reason")

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        positions = [content.index(f"thread {tid}") for tid in (33, 22, 11)]
        assert positions == sorted(positions), "frames must be written in reverse insertion order"

    def test_exception_makedirs_logs_warning(self, patch_scope, tmp_path):
        """When ``os.makedirs`` raises, the method must log a warning and
        not propagate the exception.  ``dump_seq`` must NOT be incremented."""
        module, _, _ = patch_scope
        logger = MagicMock()
        wd = _make_watchdog_instance(str(tmp_path), logger=logger)
        original_seq = wd.dump_seq = 1
        error = PermissionError("denied")

        with patch("os.makedirs", side_effect=error):
            # Must not raise.
            module.patched_watchdog_dump_stack(wd, "some reason")

        assert wd.dump_seq == original_seq, "dump_seq must NOT be incremented on failure"
        assert not os.path.exists(wd.dump_dir), "directory must not exist after failed makedirs"
        logger.warning.assert_called_once_with("[Watchdog]Failed to dump stack trace to %s: %s", wd.dump_file, error)
        logger.info.assert_not_called()

    def test_exception_open_logs_warning(self, patch_scope, tmp_path):
        """When ``open`` raises (e.g. read-only filesystem), the method must
        log a warning and not propagate.  ``dump_seq`` must NOT be incremented."""
        module, _, _ = patch_scope
        logger = MagicMock()
        wd = _make_watchdog_instance(str(tmp_path), logger=logger)
        original_seq = wd.dump_seq = 5

        with patch("os.makedirs"), patch("builtins.open", side_effect=IsADirectoryError("err")):
            module.patched_watchdog_dump_stack(wd, "some reason")

        assert wd.dump_seq == original_seq, "dump_seq must NOT be incremented on failure"
        logger.info.assert_not_called()

    def test_exception_during_write_keeps_sequence(self, patch_scope, tmp_path):
        """A failure while writing frames (after the file is opened) must be
        swallowed by the warning branch and must not bump ``dump_seq``."""
        module, _, _ = patch_scope
        logger = MagicMock()
        wd = _make_watchdog_instance(str(tmp_path), logger=logger)
        original_seq = wd.dump_seq = 3
        write_error = OSError("disk full")
        file_mock = mock_open()
        file_mock.return_value.__enter__.return_value.write.side_effect = write_error

        with (
            patch("os.makedirs"),
            patch("builtins.open", file_mock),
            patch("time.ctime", return_value="ts"),
        ):
            module.patched_watchdog_dump_stack(wd, "reason")

        assert wd.dump_seq == original_seq, "dump_seq must NOT be incremented when writing fails"
        logger.warning.assert_called_once_with(
            "[Watchdog]Failed to dump stack trace to %s: %s", wd.dump_file, write_error
        )

    def test_multiple_dump_seq_incremented_correctly(self, patch_scope, tmp_path):
        """Repeating dumps must increment the sequence number each time."""
        module, _, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=999_999)

        for expected_seq in range(1, 5):
            with patch("time.ctime", return_value=f"t{expected_seq}"):
                module.patched_watchdog_dump_stack(wd, f"reason {expected_seq}")
            assert wd.dump_seq == expected_seq + 1, (
                f"dump_seq should be {expected_seq + 1} after {expected_seq} dump(s), got {wd.dump_seq}"
            )

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        for seq in range(1, 5):
            assert f"#{seq}" in content, f"dump #{seq} must appear in the file"

    def test_dump_file_appends_not_overwrites(self, patch_scope, tmp_path):
        """Multiple dumps must append to the same file (mode='a')."""
        module, _, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=999_999)

        with patch("time.ctime", return_value="t1"):
            module.patched_watchdog_dump_stack(wd, "reason1")
        with patch("time.ctime", return_value="t2"):
            module.patched_watchdog_dump_stack(wd, "reason2")

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        assert "reason1" in content, "first dump content must be preserved"
        assert "reason2" in content, "second dump content must be appended"
        assert content.count(">>> Call stack dump") == 2, "both stack dump headers must be present"


class TestPatchImportSideEffect:
    """Verify the import-time side effect of the patch module."""

    def test_module_exposes_patched_function(self, patch_scope):
        """The module must define ``patched_watchdog_dump_stack``."""
        module, _, _ = patch_scope
        assert callable(module.patched_watchdog_dump_stack)

    def test_original_dump_stack_replaced(self, patch_scope):
        """After the module is loaded, ``ThreadedWatchDog.dump_stack`` must
        point to the patched implementation, not the original."""
        module, _, wd_module = patch_scope
        assert wd_module.ThreadedWatchDog.dump_stack.__name__ == "patched_watchdog_dump_stack"

    def test_patched_function_is_not_original(self, patch_scope):
        """The patched dump_stack must NOT be the original mock implementation."""
        module, _, wd_module = patch_scope
        assert wd_module.ThreadedWatchDog.dump_stack is module.patched_watchdog_dump_stack


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
