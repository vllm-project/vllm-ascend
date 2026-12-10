#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

import logging
from pathlib import Path

from tests.ut.base import TestBase


class TestLoggerModule(TestBase):
    def test_is_ascend_module_with_ascend_path(self):
        from vllm_ascend.logger import _is_ascend_module

        self.assertTrue(_is_ascend_module("/path/to/vllm_ascend/platform.py"))
        self.assertTrue(_is_ascend_module("\\path\\to\\vllm_ascend\\compilation\\acl_graph.py"))

    def test_is_ascend_module_with_vllm_path(self):
        from vllm_ascend.logger import _is_ascend_module

        self.assertFalse(_is_ascend_module("/path/to/vllm/model.py"))
        self.assertFalse(_is_ascend_module(""))

    def test_infer_module_name_root_file(self):
        from vllm_ascend.logger import _infer_module_name

        self.assertEqual(
            _infer_module_name("/vllm_ascend/platform.py"),
            "platform",
        )
        self.assertEqual(
            _infer_module_name("/vllm_ascend/utils.py"),
            "utils",
        )

    def test_infer_module_name_nested_file(self):
        from vllm_ascend.logger import _infer_module_name

        self.assertEqual(
            _infer_module_name("/vllm_ascend/compilation/acl_graph.py"),
            "compilation",
        )
        self.assertEqual(
            _infer_module_name("/vllm_ascend/worker/worker.py"),
            "worker",
        )

    def test_infer_module_name_edge_cases(self):
        from vllm_ascend.logger import _infer_module_name

        self.assertEqual(_infer_module_name(""), "core")
        self.assertEqual(
            _infer_module_name("/vllm/model.py"),
            "core",
        )

    def test_extract_pid(self):
        import os

        from vllm_ascend.logger import _extract_pid

        # vllm_ascend series with sequence suffix
        self.assertEqual(_extract_pid("vllm_ascend_20261204_103219_8321_193.log"), 8321)
        # vllm_ascend series without sequence suffix
        self.assertEqual(_extract_pid("vllm_ascend_20261204_103237_8302.log"), 8302)
        # VLLM_STACK_DUMP for engine
        self.assertEqual(_extract_pid("VLLM_STACK_DUMP_for_engine_0_292.log"), 292)
        # VLLM_STACK_DUMP for worker with sequence 0
        self.assertEqual(_extract_pid("VLLM_STACK_DUMP_for_worker_0_4703.log"), 4703)
        # VLLM_STACK_DUMP for worker with sequence 1
        self.assertEqual(_extract_pid("VLLM_STACK_DUMP_for_worker_1_311.log"), 311)
        # Own-pid protection: stack dump file for this process returns None
        self.assertIsNone(_extract_pid(f"VLLM_STACK_DUMP_for_engine_0_{os.getpid()}.log"))
        # Unrecognized file name
        self.assertIsNone(_extract_pid("unrelated_file.log"))

    def test_ascend_formatter_adds_prefix_root_file(self):
        from vllm_ascend.logger import _DATE_FORMAT, _FORMAT, AscendFormatter

        fmt = AscendFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT)
        record = logging.LogRecord(
            name="vllm.logger",
            level=logging.INFO,
            pathname="/vllm_ascend/ascend_config.py",
            lineno=42,
            msg="test message",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        self.assertIn("[vllm-ascend]", result)
        self.assertNotIn("[vllm-ascend] [ascend_config]", result)
        self.assertIn("test message", result)

    def test_ascend_formatter_adds_prefix_nested_file(self):
        from vllm_ascend.logger import _DATE_FORMAT, _FORMAT, AscendFormatter

        fmt = AscendFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT)
        record = logging.LogRecord(
            name="vllm.logger",
            level=logging.INFO,
            pathname="/vllm_ascend/compilation/acl_graph.py",
            lineno=42,
            msg="test message",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        self.assertIn("[vllm-ascend] [compilation]", result)
        self.assertIn("test message", result)

    def test_ascend_formatter_pass_through_vllm_logs(self):
        from vllm_ascend.logger import _DATE_FORMAT, _FORMAT, AscendFormatter

        fmt = AscendFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT)
        record = logging.LogRecord(
            name="vllm.logger",
            level=logging.INFO,
            pathname="/vllm/model.py",
            lineno=42,
            msg="vllm message",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        self.assertNotIn("[vllm-ascend]", result)
        self.assertIn("vllm message", result)

    def test_ascend_colored_formatter_adds_prefix(self):
        from vllm_ascend.logger import _DATE_FORMAT, _FORMAT, AscendColoredFormatter

        fmt = AscendColoredFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT)
        record = logging.LogRecord(
            name="vllm.logger",
            level=logging.INFO,
            pathname="/vllm_ascend/compilation/acl_graph.py",
            lineno=42,
            msg="colored test",
            args=(),
            exc_info=None,
        )
        result = fmt.format(record)
        self.assertIn("[vllm-ascend] [compilation]", result)
        self.assertIn("colored test", result)

    def test_log_dir_constant(self):
        from vllm_ascend.logger import _LOG_DIR

        self.assertIn("ascend", _LOG_DIR)
        self.assertIn("vllm_ascend", _LOG_DIR)

    def test_setup_file_logging_creates_handler(self):
        import os
        import tempfile

        import regex as re

        import vllm_ascend.logger as logger_module
        from vllm_ascend.logger import RotatingAscendFileHandler, _setup_file_logging

        logger_module._file_logging_configured = False
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                log_dir = os.path.join(tmpdir, "ascend", "log", "vllm_ascend")
                vllm_logger = logging.getLogger("vllm")
                if not vllm_logger.handlers:
                    vllm_logger.addHandler(logging.StreamHandler())
                expected_level = vllm_logger.handlers[0].level
                handler_count_before = len(vllm_logger.handlers)

                _setup_file_logging(log_dir)

                handler_count_after = len(vllm_logger.handlers)
                self.assertEqual(handler_count_after, handler_count_before + 1)

                new_handler = vllm_logger.handlers[-1]
                self.assertIsInstance(new_handler, RotatingAscendFileHandler)
                self.assertEqual(new_handler.level, expected_level)
                self.assertTrue(os.path.exists(log_dir))

                base = os.path.basename(new_handler.baseFilename)  # type: ignore[attr-defined]
                pattern = r"^vllm_ascend_\d{8}_\d{6}_\d+\.log$"
                self.assertTrue(re.match(pattern, base), f"Filename '{base}' does not match pattern")

                vllm_logger.removeHandler(new_handler)
        finally:
            logger_module._file_logging_configured = False

    def test_rotating_handler_rotates_on_size(self):
        import os
        import tempfile
        from datetime import datetime
        from unittest.mock import patch

        from vllm_ascend.logger import RotatingAscendFileHandler

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = datetime(2026, 8, 6, 0, 27, 15)
                handler = RotatingAscendFileHandler(tmpdir, max_bytes=100, max_files=0, max_total_bytes=0)
            base_filename = os.path.basename(handler.baseFilename)
            rotated_filename = f"{base_filename.removesuffix('.log')}_002.log"
            self.assertIn("_002715_", base_filename)
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger = logging.getLogger("test_rotate")
            logger.addHandler(handler)
            logger.setLevel(logging.DEBUG)

            for i in range(200):
                logger.info("line %04d padding to fill size", i)

            handler.close()
            logger.removeHandler(handler)

            files = sorted(os.listdir(tmpdir))
            self.assertGreaterEqual(len(files), 2)
            self.assertIn(base_filename, files)
            self.assertIn(rotated_filename, files)

    def test_disabled_file_logging_creates_no_directory(self):
        import os
        import tempfile

        import vllm_ascend.logger as logger_module
        from vllm_ascend.logger import configure_ascend_file_logging

        logger_module._file_logging_configured = False
        logger_module._file_handler = None
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                log_dir = os.path.join(tmpdir, "vllm_ascend")
                configure_ascend_file_logging(log_dir, {"enabled": False})
                self.assertFalse(os.path.exists(log_dir))
                self.assertIsNone(logger_module._file_handler)
        finally:
            logger_module._file_logging_configured = False
            logger_module._file_handler = None

    def test_explicit_file_level_survives_debug_apply(self):
        import tempfile

        import vllm_ascend.logger as logger_module
        from vllm_ascend.logger import RotatingAscendFileHandler, _setup_file_logging, apply_ascend_log_level

        root_level = logging.root.level
        vllm_logger = logging.getLogger("vllm")
        ascend_logger = logging.getLogger("vllm_ascend")
        vllm_level = vllm_logger.level
        ascend_level = ascend_logger.level
        before_vllm = list(vllm_logger.handlers)
        before_ascend = list(ascend_logger.handlers)
        logger_module._file_logging_configured = False
        logger_module._file_handler = None
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                _setup_file_logging(
                    tmpdir,
                    {"level": "WARNING", "max_files": 0, "max_total_bytes": 0},
                )
                handler = logger_module._file_handler
                assert isinstance(handler, RotatingAscendFileHandler)
                self.assertEqual(handler.level, logging.WARNING)
                apply_ascend_log_level("DEBUG")
                self.assertEqual(handler.level, logging.WARNING)
                self.assertTrue(handler._keeps_own_level)
        finally:
            if logger_module._file_handler is not None:
                logger_module._file_handler.close()
            for handler in list(vllm_logger.handlers):
                if handler not in before_vllm:
                    vllm_logger.removeHandler(handler)
            for handler in list(ascend_logger.handlers):
                if handler not in before_ascend:
                    ascend_logger.removeHandler(handler)
            logger_module._file_handler = None
            logger_module._file_logging_configured = False
            logging.root.setLevel(root_level)
            vllm_logger.setLevel(vllm_level)
            ascend_logger.setLevel(ascend_level)

    def test_file_debug_reaches_file_while_console_stays_info(self):
        import io
        import tempfile
        from pathlib import Path

        import vllm_ascend.logger as logger_module
        from vllm_ascend.logger import apply_ascend_log_level, configure_ascend_file_logging

        vllm_logger = logging.getLogger("vllm")
        ascend_logger = logging.getLogger("vllm_ascend")
        root_level = logging.root.level
        saved_levels = {
            name: logging.getLogger(name).level
            for name in set(logger_module._iter_logger_names("vllm"))
            | set(logger_module._iter_logger_names("vllm_ascend"))
            | {"vllm", "vllm_ascend"}
        }
        before_vllm = list(vllm_logger.handlers)
        before_ascend = list(ascend_logger.handlers)
        ascend_propagate = ascend_logger.propagate
        previous_applied = logger_module._last_applied_ascend_log
        logger_module._file_logging_configured = False
        logger_module._file_handler = None
        console = io.StringIO()
        console_handler = logging.StreamHandler(console)
        console_handler.setLevel(logging.INFO)
        try:
            vllm_logger.setLevel(logging.INFO)
            ascend_logger.setLevel(logging.INFO)
            ascend_logger.propagate = False
            vllm_logger.addHandler(console_handler)
            ascend_logger.addHandler(console_handler)
            with tempfile.TemporaryDirectory() as tmpdir:
                try:
                    configure_ascend_file_logging(tmpdir, {"level": "DEBUG"})

                    def emit_and_check(debug_name: str) -> None:
                        vllm_logger.debug("%s", debug_name)
                        vllm_logger.info("console-keeps-info")
                        ascend_logger.debug("ascend-%s", debug_name)
                        shown = console.getvalue()
                        self.assertNotIn(debug_name, shown)
                        self.assertIn("console-keeps-info", shown)
                        logged = next(Path(tmpdir).glob("*.log")).read_text(encoding="utf-8")
                        self.assertIn(debug_name, logged)
                        self.assertIn(f"ascend-{debug_name}", logged)
                        self.assertEqual(console_handler.level, logging.INFO)

                    emit_and_check("file-only-debug")
                    console.seek(0)
                    console.truncate(0)
                    apply_ascend_log_level("INFO")
                    emit_and_check("after-apply-debug")
                finally:
                    if logger_module._file_handler is not None:
                        logger_module._file_handler.close()
                        logger_module._file_handler = None
        finally:
            logger_module._file_handler = None
            logger_module._file_logging_configured = False
            logger_module._last_applied_ascend_log = previous_applied
            for handler in list(vllm_logger.handlers):
                if handler not in before_vllm:
                    vllm_logger.removeHandler(handler)
            for handler in list(ascend_logger.handlers):
                if handler not in before_ascend:
                    ascend_logger.removeHandler(handler)
            ascend_logger.propagate = ascend_propagate
            logging.root.setLevel(root_level)
            current_names = (
                set(logger_module._iter_logger_names("vllm"))
                | set(logger_module._iter_logger_names("vllm_ascend"))
                | {"vllm", "vllm_ascend"}
            )
            for name in current_names:
                logging.getLogger(name).setLevel(saved_levels.get(name, logging.NOTSET))

    def test_max_files_keeps_only_newest_segments(self):
        import os
        import tempfile

        from vllm_ascend.logger import RotatingAscendFileHandler

        with tempfile.TemporaryDirectory() as tmpdir:
            handler = RotatingAscendFileHandler(tmpdir, max_bytes=80, max_files=2, max_total_bytes=0)
            first_name = os.path.basename(handler.baseFilename)
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger = logging.getLogger("test_rotate_keep_two")
            logger.addHandler(handler)
            logger.setLevel(logging.DEBUG)
            try:
                for i in range(40):
                    logger.info("line %04d padding to fill size", i)
                current_name = os.path.basename(handler.baseFilename)
            finally:
                handler.close()
                logger.removeHandler(handler)

            files = sorted(name for name in os.listdir(tmpdir) if name.endswith(".log"))
            self.assertEqual(len(files), 2)
            self.assertNotIn(first_name, files)
            self.assertIn(current_name, files)

    def test_directory_budget_drops_old_logs_but_not_the_open_file(self):
        import os
        import tempfile
        import time

        from vllm_ascend.logger import RotatingAscendFileHandler

        with tempfile.TemporaryDirectory() as tmpdir:
            old = os.path.join(tmpdir, "vllm_ascend_20000101_000000_2147483647.log")
            with open(old, "w", encoding="utf-8") as fh:
                fh.write("x" * 50)
            stale = time.time() - 3600
            os.utime(old, (stale, stale))

            handler = RotatingAscendFileHandler(tmpdir, max_bytes=10**9, max_files=0, max_total_bytes=40)
            try:
                # Another process's file is not deleted, even when it is stale.
                self.assertTrue(os.path.isfile(old))
                self.assertTrue(os.path.isfile(handler.baseFilename))
            finally:
                handler.close()

    def test_directory_budget_keeps_newest_segment_of_a_live_process(self):
        import os
        import tempfile
        import time
        from unittest.mock import patch

        from vllm_ascend.logger import RotatingAscendFileHandler

        other_pid = 424242

        def alive(pid):
            return pid == other_pid or pid == os.getpid()

        with tempfile.TemporaryDirectory() as tmpdir:
            closed = os.path.join(tmpdir, f"vllm_ascend_20000101_000000_{other_pid}.log")
            active = os.path.join(tmpdir, f"vllm_ascend_20000101_000000_{other_pid}_002.log")
            with open(closed, "w", encoding="utf-8") as fh:
                fh.write("x" * 50)
            with open(active, "w", encoding="utf-8") as fh:
                fh.write("y" * 50)
            stale = time.time() - 3600
            os.utime(closed, (stale, stale))
            with patch("vllm_ascend.logger._pid_alive", side_effect=alive):
                handler = RotatingAscendFileHandler(tmpdir, max_bytes=10**9, max_files=0, max_total_bytes=40)
            try:
                # Older segments of another live process stay on disk too.
                self.assertTrue(os.path.isfile(closed))
                self.assertTrue(os.path.isfile(active))
                self.assertTrue(os.path.isfile(handler.baseFilename))
            finally:
                handler.close()

    def test_directory_budget_keeps_unrotated_file_of_a_live_process(self):
        import os
        import tempfile
        from unittest.mock import patch

        from vllm_ascend.logger import RotatingAscendFileHandler

        other_pid = 424242
        with tempfile.TemporaryDirectory() as tmpdir:
            active = os.path.join(tmpdir, f"vllm_ascend_20000101_000000_{other_pid}.log")
            with open(active, "w", encoding="utf-8") as fh:
                fh.write("x" * 80)
            with patch("vllm_ascend.logger._pid_alive", return_value=True):
                handler = RotatingAscendFileHandler(tmpdir, max_bytes=10**9, max_files=0, max_total_bytes=40)
            try:
                self.assertTrue(os.path.isfile(active))
                self.assertTrue(os.path.isfile(handler.baseFilename))
            finally:
                handler.close()

    def test_directory_budget_treats_eperm_as_alive(self):
        import os
        import tempfile
        from unittest.mock import patch

        from vllm_ascend.logger import RotatingAscendFileHandler

        other_pid = 424242

        def kill(pid, _sig):
            if pid == os.getpid():
                return None
            if pid == other_pid:
                raise PermissionError(pid)
            raise ProcessLookupError(pid)

        with tempfile.TemporaryDirectory() as tmpdir:
            active = os.path.join(tmpdir, f"vllm_ascend_20000101_000000_{other_pid}.log")
            with open(active, "w", encoding="utf-8") as fh:
                fh.write("x" * 80)
            with patch("vllm_ascend.logger.os.kill", side_effect=kill):
                handler = RotatingAscendFileHandler(tmpdir, max_bytes=10**9, max_files=0, max_total_bytes=40)
            try:
                self.assertTrue(os.path.isfile(active))
            finally:
                handler.close()

    def test_directory_budget_keeps_segment_opened_after_the_snapshot(self):
        import os
        import tempfile
        from unittest.mock import patch

        from vllm_ascend.logger import RotatingAscendFileHandler

        other_pid = 424242
        peer_name = f"vllm_ascend_20000101_000000_{other_pid}_002.log"
        real_fn = RotatingAscendFileHandler._live_active_pids
        with tempfile.TemporaryDirectory() as tmpdir:

            def _live_after_open(self, directory):
                live_pids = real_fn(self, directory)
                with open(os.path.join(self._log_dir, peer_name), "w", encoding="utf-8") as fh:
                    fh.write("z" * 80)
                return live_pids

            with patch.object(RotatingAscendFileHandler, "_live_active_pids", _live_after_open):
                handler = RotatingAscendFileHandler(
                    tmpdir,
                    max_bytes=10**9,
                    max_files=0,
                    max_total_bytes=40,
                )
            try:
                self.assertTrue(os.path.isfile(os.path.join(tmpdir, peer_name)))
                self.assertTrue(os.path.isfile(handler.baseFilename))
            finally:
                handler.close()

    def test_directory_budget_counts_files_already_removed_for_max_files(self):
        import os
        import tempfile

        from vllm_ascend.logger import RotatingAscendFileHandler

        with tempfile.TemporaryDirectory() as tmpdir:
            handler = RotatingAscendFileHandler(tmpdir, max_bytes=10**9, max_files=0, max_total_bytes=0)
            try:
                first = handler.baseFilename
                with open(first, "w", encoding="utf-8") as fh:
                    fh.write("a" * 10)
                handler._rotate()
                with open(handler.baseFilename, "w", encoding="utf-8") as fh:
                    fh.write("b" * 10)
                handler._rotate()
                with open(handler.baseFilename, "w", encoding="utf-8") as fh:
                    fh.write("c" * 10)
                current = handler.baseFilename
                handler._max_files = 2
                handler._max_total_bytes = 20
                handler._prune()
                remaining = [os.path.join(tmpdir, name) for name in os.listdir(tmpdir) if name.endswith(".log")]
                self.assertFalse(os.path.exists(first))
                self.assertTrue(os.path.isfile(current))
                self.assertEqual(len(remaining), 2)
                self.assertEqual(sum(os.path.getsize(path) for path in remaining), 20)
            finally:
                handler.close()

    def test_file_log_section_reads_additional_config(self):
        from vllm_ascend.logger import file_log_section

        file_cfg = {"enabled": False}
        # None or a non-dict → {}
        self.assertEqual(file_log_section(None), {})
        self.assertEqual(file_log_section("off"), {})
        # additional_config.ascend_log.file → that file object
        self.assertIs(file_log_section({"ascend_log": {"file": file_cfg}}), file_cfg)
        # missing ascend_log, or an explicit null section → {}
        self.assertEqual(file_log_section({}), {})
        self.assertEqual(file_log_section({"ascend_log": None}), {})
        self.assertEqual(file_log_section({"ascend_log": {"file": None}}), {})
        # ascend_log or file is not an object → raise
        with self.assertRaises(ValueError):
            file_log_section({"ascend_log": "off"})
        with self.assertRaises(ValueError):
            file_log_section({"ascend_log": ["off"]})
        with self.assertRaises(ValueError):
            file_log_section({"ascend_log": {"file": False}})
        with self.assertRaises(ValueError):
            file_log_section({"ascend_log": {"file": "off"}})

    def test_clearing_stays_off_unless_enable_prune(self):
        from vllm_ascend.logger import resolve_file_log_settings

        kept = resolve_file_log_settings({})
        self.assertTrue(kept.enabled)
        self.assertFalse(kept.enable_prune)
        self.assertEqual(kept.max_files, 0)
        self.assertEqual(kept.max_total_bytes, 0)

        still_kept = resolve_file_log_settings({"max_files": 2, "max_total_bytes": 100})
        self.assertFalse(still_kept.enable_prune)
        self.assertEqual(still_kept.max_files, 0)
        self.assertEqual(still_kept.max_total_bytes, 0)

        cleared = resolve_file_log_settings({"enable_prune": True})
        self.assertTrue(cleared.enable_prune)
        self.assertEqual(cleared.max_files, 4)
        self.assertEqual(cleared.max_total_bytes, 256 * 1024 * 1024)
        custom = resolve_file_log_settings({"enable_prune": True, "max_files": 2, "max_total_bytes": 100})
        self.assertEqual(custom.max_files, 2)
        self.assertEqual(custom.max_total_bytes, 100)

        with self.assertRaises(ValueError):
            resolve_file_log_settings({"retention_days": 7})
        with self.assertRaises(ValueError):
            resolve_file_log_settings({"enabled": []})
        self.assertTrue(resolve_file_log_settings({"enabled": None}).enabled)

    def test_oversize_or_non_ascii_pid_does_not_crash_startup(self):
        import os
        import tempfile

        from vllm_ascend.logger import RotatingAscendFileHandler, _pid_alive

        self.assertTrue(_pid_alive(os.getpid()))
        self.assertFalse(_pid_alive(0))
        self.assertFalse(_pid_alive(2**31))
        with tempfile.TemporaryDirectory() as tmpdir:
            for name in ("log_2026_12_02_99999999999.log", "log_2026_12_02_\u00b2.log"):
                with open(os.path.join(tmpdir, name), "w", encoding="utf-8") as fh:
                    fh.write("x")
            # A positive limit forces the directory scan. The default
            # constructor returns before listing files.
            handler = RotatingAscendFileHandler(tmpdir, max_total_bytes=10**9)
            try:
                self.assertTrue(os.path.isfile(handler.baseFilename))
                for name in ("log_2026_12_02_99999999999.log", "log_2026_12_02_\u00b2.log"):
                    self.assertTrue(os.path.isfile(os.path.join(tmpdir, name)))
            finally:
                handler.close()

    def test_prune_does_not_scan_when_both_limits_are_off(self):
        import os
        import tempfile
        from unittest.mock import patch

        from vllm_ascend.logger import RotatingAscendFileHandler

        with tempfile.TemporaryDirectory() as tmpdir:
            stray = os.path.join(tmpdir, "vllm_ascend_20000101_000000_1.log")
            with open(stray, "w", encoding="utf-8") as fh:
                fh.write("keep")
            with (
                patch.object(RotatingAscendFileHandler, "_series_segments", side_effect=AssertionError("scanned")),
                patch.object(RotatingAscendFileHandler, "_directory_logs", side_effect=AssertionError("scanned")),
            ):
                handler = RotatingAscendFileHandler(tmpdir)
            try:
                self.assertTrue(os.path.isfile(handler.baseFilename))
                self.assertEqual(os.path.getsize(stray), 4)
            finally:
                handler.close()


def test_configure_console_after_file_logging(tmp_path, monkeypatch, capsys):
    from vllm_ascend import logger as logger_module

    ascend_logger = logging.getLogger("vllm_ascend")
    vllm_logger = logging.getLogger("vllm")
    original_level = ascend_logger.level
    monkeypatch.setattr(ascend_logger, "handlers", [])
    monkeypatch.setattr(ascend_logger, "propagate", True)
    monkeypatch.setattr(vllm_logger, "handlers", [logging.StreamHandler()])
    monkeypatch.setattr(logger_module, "_file_logging_configured", False)
    monkeypatch.setattr(logger_module, "_file_handler", None)
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "INFO")

    logger_module.configure_ascend_file_logging(str(tmp_path))
    try:
        logger_module.configure_ascend_logging()
        logger_module.configure_ascend_logging()
        ascend_logger.info("startup message reaches both sinks")

        captured = capsys.readouterr()
        assert (captured.out + captured.err).count("startup message reaches both sinks") == 1
        log_file = next(tmp_path.glob("*.log"))
        assert log_file.read_text(encoding="utf-8").count("startup message reaches both sinks") == 1
        assert len(ascend_logger.handlers) == 2
    finally:
        for handler in ascend_logger.handlers:
            handler.close()
        ascend_logger.setLevel(original_level)


def test_rotating_handler_keeps_current_file_on_open_failure(tmp_path):
    from vllm_ascend.logger import RotatingAscendFileHandler

    handler = RotatingAscendFileHandler(str(tmp_path), max_bytes=1)
    base_file = Path(handler.baseFilename)
    next_file = base_file.with_name(f"{base_file.stem}_002.log")

    def emit(message):
        handler.handle(logging.LogRecord("test_rotate", logging.INFO, __file__, 1, message, (), None))

    try:
        emit("before rotation")
        next_file.mkdir()
        emit("while rotation is blocked")

        assert base_file.read_text(encoding="utf-8").splitlines() == [
            "before rotation",
            "while rotation is blocked",
        ]
        next_file.rmdir()
        emit("after rotation recovers")
        assert next_file.read_text(encoding="utf-8").splitlines() == ["after rotation recovers"]
    finally:
        handler.close()
