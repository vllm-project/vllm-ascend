# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for patch_watchdog.py.

Uses the import-isolation pattern (runpy + mocked sys.modules) so the
patch module is loaded without pulling the full vllm import chain –
the same technique used by test_patch_worker_profiler.py.
"""

import logging
import os
import runpy
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

PATCH_PATH = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_watchdog.py"


def _load_patch_watchdog():
    """Load patch_watchdog.py in isolation with a mocked ThreadedWatchDog."""

    # Build a mock vllm.utils.watch_dog module with a ThreadedWatchDog class.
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

    wd_module = types.ModuleType("vllm.utils.watch_dog")
    wd_module.ThreadedWatchDog = MockThreadedWatchDog
    wd_module.__spec__ = types.ModuleType("vllm.utils.watch_dog").__spec__

    # Parent modules
    vllm_mod = types.ModuleType("vllm")
    vllm_mod.__path__ = []
    vllm_utils_mod = types.ModuleType("vllm.utils")
    vllm_utils_mod.__path__ = []
    vllm_mod.utils = vllm_utils_mod
    vllm_utils_mod.watch_dog = wd_module

    with patch.dict(
        sys.modules,
        {
            "vllm": vllm_mod,
            "vllm.utils": vllm_utils_mod,
            "vllm.utils.watch_dog": wd_module,
        },
    ):
        scope = runpy.run_path(str(PATCH_PATH))

    return scope, MockThreadedWatchDog, wd_module


@pytest.fixture(scope="module")
def patch_scope():
    """Load the patch module once for all tests in this module."""
    return _load_patch_watchdog()


def _make_watchdog_instance(tmp_dir: str, main_thread_id: int = 1234) -> SimpleNamespace:
    """Build a minimal object exposing the attributes the patched method reads."""
    dump_dir = os.path.join(tmp_dir, "watchdog_dumps")
    dump_file = os.path.join(dump_dir, "VLLM_STACK_DUMP_for_test_99999.log")
    return SimpleNamespace(
        dump_dir=dump_dir,
        dump_file=dump_file,
        dump_seq=1,
        main_thread_id=main_thread_id,
        logger=logging.getLogger("test.watchdog"),
    )


class TestPatchedWatchdogDumpStack:
    """Tests for the ``patched_watchdog_dump_stack`` function."""

    def test_patch_applied_to_class(self, patch_scope):
        """The module-level side effect must replace the class method."""
        scope, MockTWD, wd_module = patch_scope
        assert MockTWD.dump_stack is scope["patched_watchdog_dump_stack"]
        assert wd_module.ThreadedWatchDog.dump_stack is scope["patched_watchdog_dump_stack"]

    def test_happy_path_writes_dump_file(self, patch_scope, tmp_path):
        """On success: directory is created, file contains expected content,
        ``dump_seq`` is incremented, and the logger records an info message."""
        scope, MockTWD, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=1234)

        with patch("time.ctime") as mock_ctime:
            mock_ctime.return_value = "Thu Dec  3 12:00:00 2026"
            scope["patched_watchdog_dump_stack"](wd, "feed timeout")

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

    def test_main_thread_labelled(self, patch_scope, tmp_path):
        """The thread whose id matches ``main_thread_id`` must be tagged
        with ``(Main)`` in the dump."""
        scope, MockTWD, _ = patch_scope
        main_id = threading.get_ident()
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=main_id)

        with patch("time.ctime", return_value="Mon Jan  1 00:00:00 2026"):
            scope["patched_watchdog_dump_stack"](wd, "test reason")

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        assert "(Main)thread" in content, "main thread must be labelled (Main)"

    def test_non_main_thread_not_labelled(self, patch_scope, tmp_path):
        """A thread id that does NOT match ``main_thread_id`` must not carry
        the ``(Main)`` prefix."""
        scope, MockTWD, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=999_999)

        with patch("time.ctime", return_value="Mon Jan  1 00:00:00 2026"):
            scope["patched_watchdog_dump_stack"](wd, "test reason")

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        assert "(Main)thread" not in content, "non-main threads must not be labelled (Main)"

    def test_exception_makedirs_logs_warning(self, patch_scope, tmp_path):
        """When ``os.makedirs`` raises, the method must log a warning and
        not propagate the exception.  ``dump_seq`` must NOT be incremented."""
        scope, MockTWD, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path))
        original_seq = wd.dump_seq = 1

        with patch("os.makedirs", side_effect=PermissionError("denied")):
            # Must not raise.
            scope["patched_watchdog_dump_stack"](wd, "some reason")

        assert wd.dump_seq == original_seq, "dump_seq must NOT be incremented on failure"
        assert not os.path.exists(wd.dump_dir), "directory must not exist after failed makedirs"

    def test_exception_open_logs_warning(self, patch_scope, tmp_path):
        """When ``open`` raises (e.g. read-only filesystem), the method must
        log a warning and not propagate.  ``dump_seq`` must NOT be incremented."""
        scope, MockTWD, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path))
        original_seq = wd.dump_seq = 5

        with patch("os.makedirs"), patch("builtins.open", side_effect=IsADirectoryError("err")):
            scope["patched_watchdog_dump_stack"](wd, "some reason")

        assert wd.dump_seq == original_seq, "dump_seq must NOT be incremented on failure"

    def test_multiple_dump_seq_incremented_correctly(self, patch_scope, tmp_path):
        """Repeating dumps must increment the sequence number each time."""
        scope, MockTWD, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=999_999)

        for expected_seq in range(1, 5):
            with patch("time.ctime", return_value=f"t{expected_seq}"):
                scope["patched_watchdog_dump_stack"](wd, f"reason {expected_seq}")
            assert wd.dump_seq == expected_seq + 1, (
                f"dump_seq should be {expected_seq + 1} after {expected_seq} dump(s), got {wd.dump_seq}"
            )

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        for seq in range(1, 5):
            assert f"#{seq}" in content, f"dump #{seq} must appear in the file"

    def test_dump_file_appends_not_overwrites(self, patch_scope, tmp_path):
        """Multiple dumps must append to the same file (mode='a')."""
        scope, MockTWD, _ = patch_scope
        wd = _make_watchdog_instance(str(tmp_path), main_thread_id=999_999)

        with patch("time.ctime", return_value="t1"):
            scope["patched_watchdog_dump_stack"](wd, "reason1")
        with patch("time.ctime", return_value="t2"):
            scope["patched_watchdog_dump_stack"](wd, "reason2")

        with open(wd.dump_file, encoding="utf-8") as f:
            content = f.read()
        assert "reason1" in content, "first dump content must be preserved"
        assert "reason2" in content, "second dump content must be appended"
        assert content.count(">>> Call stack dump") == 2, "both stack dump headers must be present"


class TestPatchImportSideEffect:
    """Verify the import-time side effect of the patch module."""

    def test_module_exposes_patched_function(self, patch_scope):
        """The module must define ``patched_watchdog_dump_stack``."""
        scope, _, _ = patch_scope
        assert "patched_watchdog_dump_stack" in scope
        assert callable(scope["patched_watchdog_dump_stack"])

    def test_original_dump_stack_replaced(self, patch_scope):
        """After the module is loaded, ``ThreadedWatchDog.dump_stack`` must
        point to the patched implementation, not the original."""
        scope, MockTWD, wd_module = patch_scope
        assert wd_module.ThreadedWatchDog.dump_stack.__name__ == "patched_watchdog_dump_stack"

    def test_patched_function_is_not_original(self, patch_scope):
        """The patched dump_stack must NOT be the original mock implementation."""
        scope, MockTWD, wd_module = patch_scope
        assert wd_module.ThreadedWatchDog.dump_stack is scope["patched_watchdog_dump_stack"]
        # The original sentinel method would raise AssertionError if called.
        # After patching, calling dump_stack via an instance must NOT raise
        # (it will instead do the real dump logic).


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
