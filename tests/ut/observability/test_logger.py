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
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import vllm_ascend.logger as logger_module
from tests.ut.base import PytestBase, TestBase
from vllm_ascend.ascend_config import AscendLogConfig
from vllm_ascend.logger import AscendRotatingFileHandler, RotatingAscendFileHandler


class TestLoggerModule(TestBase):
    def test_is_ascend_module(self):
        from vllm_ascend.logger import _is_ascend_module

        cases = [
            ("/path/to/vllm_ascend/platform.py", True),
            ("\\path\\to\\vllm_ascend\\compilation\\acl_graph.py", True),
            ("/path/to/vllm/model.py", False),
            ("", False),
        ]
        for path, expected in cases:
            with self.subTest(path=path):
                self.assertEqual(_is_ascend_module(path), expected)

    def test_infer_module_name(self):
        from vllm_ascend.logger import _infer_module_name

        # A root-level file maps to its stem, a nested file to its first
        # package segment; anything outside vllm_ascend falls back to "core".
        cases = [
            ("/vllm_ascend/platform.py", "platform"),
            ("/vllm_ascend/utils.py", "utils"),
            ("/vllm_ascend/compilation/acl_graph.py", "compilation"),
            ("/vllm_ascend/worker/worker.py", "worker"),
            ("", "core"),
            ("/vllm/model.py", "core"),
        ]
        for path, expected in cases:
            with self.subTest(path=path):
                self.assertEqual(_infer_module_name(path), expected)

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

    def test_setup_file_logging_creates_handler(self):
        import tempfile

        import regex as re

        from vllm_ascend.logger import _setup_file_logging

        logger_module._file_logging_dir = False
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                log_dir = os.path.join(tmpdir, "ascend", "log", "vllm_ascend")
                os.makedirs(log_dir, exist_ok=True)
                vllm_logger = logging.getLogger("vllm")
                if not vllm_logger.handlers:
                    vllm_logger.addHandler(logging.StreamHandler())
                expected_level = vllm_logger.handlers[0].level

                new_handler = _setup_file_logging(log_dir)

                self.assertIsInstance(new_handler, RotatingAscendFileHandler)
                self.assertEqual(new_handler.level, expected_level)
                self.assertTrue(os.path.exists(log_dir))

                base = os.path.basename(new_handler.baseFilename)  # type: ignore[attr-defined]
                pattern = r"^vllm_ascend_\d{8}_\d{6}_\d+\.log$"
                self.assertTrue(re.match(pattern, base), f"Filename '{base}' does not match pattern")

                new_handler.close()
        finally:
            logger_module._file_logging_dir = False

    def test_rotating_handler_rotates_on_size(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = datetime(2026, 8, 6, 0, 27, 15)
                handler = RotatingAscendFileHandler(tmpdir, max_bytes=100)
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

    def test_ascend_rotating_handler_keeps_stem_and_suffix(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = datetime(2026, 12, 22, 6, 55, 0)
                plain_handler = AscendRotatingFileHandler(os.path.join(tmpdir, "custom"))
                suffixed_handler = AscendRotatingFileHandler(os.path.join(tmpdir, "custom.txt"))
            try:
                prefix = f"custom_20261222_065500_{os.getpid()}"
                self.assertEqual(os.path.basename(plain_handler.baseFilename), f"{prefix}.log")
                self.assertEqual(os.path.basename(suffixed_handler.baseFilename), f"{prefix}.txt")
            finally:
                plain_handler.close()
                suffixed_handler.close()


class TestConfigureLogging(PytestBase):
    @staticmethod
    def _close_file_handler():
        handler = logger_module._file_handler
        if handler is not None:
            logging.getLogger("vllm").removeHandler(handler)
            logging.getLogger("vllm_ascend").removeHandler(handler)
            handler.close()
        logger_module._file_handler = None
        logger_module._file_logging_dir = ""

    def _check_file_handler_v1(self, dt: datetime) -> str:
        handler = logger_module._file_handler
        assert isinstance(handler, RotatingAscendFileHandler)
        return self._check_file_handler_name_and_mounted(dt, handler)

    def _check_file_handler_v2(self, dt: datetime, max_bytes: int, backup_count: int) -> str:
        handler = logger_module._file_handler
        assert isinstance(handler, AscendRotatingFileHandler)
        assert handler.maxBytes == max_bytes
        assert handler.backupCount == backup_count
        return self._check_file_handler_name_and_mounted(dt, handler)

    @staticmethod
    def _check_file_handler_name_and_mounted(dt: datetime, handler) -> str:
        assert isinstance(handler.baseFilename, str)
        active = os.path.basename(handler.baseFilename)
        expected = (
            f"vllm_ascend_{dt.year:04d}{dt.month:02d}{dt.day:02d}_"
            f"{dt.hour:02d}{dt.minute:02d}{dt.second:02d}_{os.getpid()}.log"
        )
        assert active == expected
        assert logging.getLogger("vllm").handlers.count(handler) == 1
        assert logging.getLogger("vllm_ascend").handlers.count(handler) == 1
        return expected

    def test_configure_console_after_file_logging(self, tmp_path, monkeypatch, capsys):
        ascend_logger = logging.getLogger("vllm_ascend")
        vllm_logger = logging.getLogger("vllm")
        original_level = ascend_logger.level
        monkeypatch.setattr(ascend_logger, "handlers", [])
        monkeypatch.setattr(ascend_logger, "propagate", True)
        monkeypatch.setattr(vllm_logger, "handlers", [logging.StreamHandler()])
        monkeypatch.setattr(logger_module, "_file_logging_dir", "")
        monkeypatch.setattr(logger_module, "_file_handler", None)
        monkeypatch.setenv("VLLM_LOGGING_LEVEL", "INFO")

        logger_module.configure_ascend_file_logging(
            SimpleNamespace(config_enabled=False, file=None),
            str(tmp_path),
        )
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

    def test_v1_file_logging_keeps_the_original_handler(self, tmp_path):
        other = tmp_path / "vllm_ascend_other.log"
        other.write_text("keep\n", encoding="utf-8")
        self._close_file_handler()
        try:
            logger_module.configure_ascend_file_logging(
                SimpleNamespace(config_enabled=False, file=None),
                str(tmp_path),
            )
            handler = logger_module._file_handler
            assert isinstance(handler, RotatingAscendFileHandler)
            assert handler.baseFilename.endswith(".log")
            assert other.read_text(encoding="utf-8") == "keep\n"
        finally:
            self._close_file_handler()

    def test_v2_rotates_only_its_own_backups(self, tmp_path):
        other = tmp_path / "vllm_ascend_other.log"
        other.write_text("keep\n", encoding="utf-8")
        file_cfg = SimpleNamespace(
            enable=True,
            path=str(tmp_path),
            level=logging.INFO,
            max_bytes=64,
            backup_count=1,
        )
        self._close_file_handler()
        try:
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = datetime(2026, 8, 6, 0, 27, 15)
                logger_module.configure_ascend_file_logging(
                    SimpleNamespace(config_enabled=True, file=file_cfg),
                    str(tmp_path),
                )
            handler = logger_module._file_handler
            assert isinstance(handler, AscendRotatingFileHandler)
            assert isinstance(handler.baseFilename, str)
            active = os.path.basename(handler.baseFilename)
            assert active == f"vllm_ascend_20260806_002715_{os.getpid()}.log"
            assert handler.maxBytes == 64
            assert handler.backupCount == 1
            handler.setFormatter(logging.Formatter("%(message)s"))
            for i in range(40):
                handler.handle(
                    logging.LogRecord(
                        "vllm_ascend",
                        logging.INFO,
                        __file__,
                        1,
                        f"line {i:04d} padding-padding-padding",
                        (),
                        None,
                    )
                )
            names = {path.name for path in tmp_path.iterdir()}
            assert active in names
            assert active + ".1" in names
            assert active + ".2" not in names
            assert other.read_text(encoding="utf-8") == "keep\n"
        finally:
            self._close_file_handler()

    def test_configure_ascend_file_logging_v1(self, tmp_path):
        vllm_logger = logging.getLogger("vllm")
        ascend_logger = logging.getLogger("vllm_ascend")
        original_levels = (vllm_logger.level, ascend_logger.level)
        vllm_logger.setLevel(logging.INFO)
        ascend_logger.setLevel(logging.INFO)
        cfg = AscendLogConfig()
        cfg.config_enabled = False
        self._close_file_handler()
        try:
            # 1: test v1 with a custom directory
            dt1 = datetime(2026, 12, 21, 1, 1, 1)
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = dt1
                logger_module.configure_ascend_file_logging(cfg, str(tmp_path))
            filename1 = self._check_file_handler_v1(dt1)
            filepath1 = tmp_path / filename1
            handler1 = logger_module._file_handler
            vllm_logger.info("message-1-1")
            assert filepath1.read_text(encoding="utf-8").count("message-1-1") == 1
            ascend_logger.info("message-1-2")
            assert filepath1.read_text(encoding="utf-8").count("message-1-2") == 1

            # 2: test v1 with the same directory; the original handler is reused
            dt2 = datetime(2026, 12, 21, 1, 1, 2)
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = dt2
                logger_module.configure_ascend_file_logging(cfg, str(tmp_path))
            assert logger_module._file_handler is handler1
            self._check_file_handler_v1(dt1)
            vllm_logger.info("message-2-1")
            assert filepath1.read_text(encoding="utf-8").count("message-2-1") == 1
            ascend_logger.info("message-2-2")
            assert filepath1.read_text(encoding="utf-8").count("message-2-2") == 1
            assert not (tmp_path / f"vllm_ascend_20261221_010102_{os.getpid()}.log").exists()

            # 3: test v1 with a different directory; the old handler is removed
            # from both loggers and closed, then a new one is created
            new_dir = tmp_path / "001"
            dt3 = datetime(2026, 12, 21, 1, 1, 3)
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = dt3
                logger_module.configure_ascend_file_logging(cfg, str(new_dir))
            assert new_dir.is_dir()
            filename3 = self._check_file_handler_v1(dt3)
            filepath3 = new_dir / filename3
            assert handler1 not in vllm_logger.handlers
            assert handler1 not in ascend_logger.handlers
            vllm_logger.info("message-3-1")
            assert filepath3.read_text(encoding="utf-8").count("message-3-1") == 1
            ascend_logger.info("message-3-2")
            assert filepath3.read_text(encoding="utf-8").count("message-3-2") == 1
        finally:
            self._close_file_handler()
            vllm_logger.setLevel(original_levels[0])
            ascend_logger.setLevel(original_levels[1])

    def test_configure_ascend_file_logging_v1_not_dir(self, tmp_path):
        vllm_logger = logging.getLogger("vllm")
        ascend_logger = logging.getLogger("vllm_ascend")
        cfg = AscendLogConfig()
        cfg.config_enabled = False
        self._close_file_handler()
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory\n", encoding="utf-8")
        log_dir = blocker / "log"
        handler_count = (len(vllm_logger.handlers), len(ascend_logger.handlers))
        try:
            with pytest.raises(OSError):
                logger_module.configure_ascend_file_logging(cfg, str(log_dir))

            assert logger_module._file_handler is None
            assert logger_module._file_logging_dir == ""
            assert not log_dir.exists()
            assert blocker.read_text(encoding="utf-8") == "not a directory\n"
            assert (len(vllm_logger.handlers), len(ascend_logger.handlers)) == handler_count
        finally:
            self._close_file_handler()

    def test_configure_ascend_file_logging_v2_disabled(self, tmp_path):
        vllm_logger = logging.getLogger("vllm")
        ascend_logger = logging.getLogger("vllm_ascend")
        log_dir = tmp_path / "log"
        self._close_file_handler()
        handler_count = (len(vllm_logger.handlers), len(ascend_logger.handlers))
        cfg = AscendLogConfig()
        cfg.config_enabled = True
        cfg.file.enable = False
        try:
            logger_module.configure_ascend_file_logging(cfg, "")
            assert logger_module._file_handler is None
            assert logger_module._file_logging_dir == ""
            assert not log_dir.exists()
            assert (len(vllm_logger.handlers), len(ascend_logger.handlers)) == handler_count
        finally:
            self._close_file_handler()

    def test_configure_ascend_file_logging_v2(self, tmp_path):
        vllm_logger = logging.getLogger("vllm")
        ascend_logger = logging.getLogger("vllm_ascend")
        original_levels = (vllm_logger.level, ascend_logger.level)
        vllm_logger.setLevel(logging.INFO)
        ascend_logger.setLevel(logging.INFO)
        self._close_file_handler()

        cfg = AscendLogConfig()
        cfg.config_enabled = True
        cfg.file.enable = True
        cfg.file.level = "INFO"
        cfg.file.max_bytes = 1024
        cfg.file.backup_count = 1

        try:
            # 1: v2 with a valid custom directory
            cfg.file.path = str(tmp_path)
            dt1 = datetime(2026, 12, 21, 2, 1, 1)
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = dt1
                logger_module.configure_ascend_file_logging(cfg, ".")
            filename1 = self._check_file_handler_v2(dt1, 1024, 1)
            filepath1 = tmp_path / filename1
            handler1 = logger_module._file_handler
            assert logger_module._file_logging_dir == str(tmp_path)
            vllm_logger.info("message-1-1")
            assert filepath1.read_text(encoding="utf-8").count("message-1-1") == 1
            ascend_logger.info("message-1-2")
            assert filepath1.read_text(encoding="utf-8").count("message-1-2") == 1

            # 2: v2 with a nonexistent directory; it must be created
            new_dir = tmp_path / "001"
            cfg.file.path = str(new_dir)
            dt2 = datetime(2026, 12, 21, 2, 1, 2)
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = dt2
                logger_module.configure_ascend_file_logging(cfg, str(tmp_path))
            assert new_dir.is_dir()
            filename2 = self._check_file_handler_v2(dt2, 1024, 1)
            filepath2 = new_dir / filename2
            assert handler1 not in vllm_logger.handlers
            assert handler1 not in ascend_logger.handlers
            vllm_logger.info("message-2-1")
            assert filepath1.read_text(encoding="utf-8").count("message-2-1") == 0
            assert filepath2.read_text(encoding="utf-8").count("message-2-1") == 1
            ascend_logger.info("message-2-2")
            assert filepath2.read_text(encoding="utf-8").count("message-2-2") == 1

            # 3: v2 with the same directory; the original handler is reused
            handler2 = logger_module._file_handler
            dt3 = datetime(2026, 12, 21, 2, 1, 3)
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = dt3
                logger_module.configure_ascend_file_logging(cfg, str(tmp_path))
            assert logger_module._file_handler is handler2
            self._check_file_handler_v2(dt2, 1024, 1)
            vllm_logger.info("message-3-1")
            assert filepath2.read_text(encoding="utf-8").count("message-3-1") == 1
            assert not (new_dir / f"vllm_ascend_20261221_020103_{os.getpid()}.log").exists()

            # 4: v2 with a different directory; the old handler is removed
            other_dir = tmp_path / "002"
            cfg.file.path = str(other_dir)
            dt4 = datetime(2026, 12, 21, 2, 1, 4)
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = dt4
                logger_module.configure_ascend_file_logging(cfg, str(tmp_path))
            assert other_dir.is_dir()
            filename4 = self._check_file_handler_v2(dt4, 1024, 1)
            filepath4 = other_dir / filename4
            assert handler2 not in vllm_logger.handlers
            assert handler2 not in ascend_logger.handlers
            vllm_logger.info("message-4-1")
            assert filepath2.read_text(encoding="utf-8").count("message-4-1") == 0
            assert filepath4.read_text(encoding="utf-8").count("message-4-1") == 1
            ascend_logger.info("message-4-2")
            assert filepath4.read_text(encoding="utf-8").count("message-4-2") == 1
        finally:
            self._close_file_handler()
            vllm_logger.setLevel(original_levels[0])
            ascend_logger.setLevel(original_levels[1])

    def test_configure_ascend_file_logging_v2_not_dir(self, tmp_path):
        vllm_logger = logging.getLogger("vllm")
        ascend_logger = logging.getLogger("vllm_ascend")
        self._close_file_handler()
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory\n", encoding="utf-8")
        log_dir = blocker / "log"
        handler_count = (len(vllm_logger.handlers), len(ascend_logger.handlers))
        cfg = AscendLogConfig()
        cfg.config_enabled = True
        cfg.file.enable = True
        cfg.file.path = str(log_dir)
        try:
            with pytest.raises(OSError):
                logger_module.configure_ascend_file_logging(cfg, ".")

            assert logger_module._file_handler is None
            assert logger_module._file_logging_dir == ""
            assert not log_dir.exists()
            assert blocker.read_text(encoding="utf-8") == "not a directory\n"
            assert (len(vllm_logger.handlers), len(ascend_logger.handlers)) == handler_count
        finally:
            self._close_file_handler()

    @pytest.mark.parametrize(("backup_count", "message_count"), [(1, 3), (5, 8)])
    def test_configure_ascend_file_logging_v2_rotation(self, tmp_path, backup_count, message_count):
        vllm_logger = logging.getLogger("vllm")
        original_level = vllm_logger.level
        vllm_logger.setLevel(logging.INFO)
        self._close_file_handler()
        cfg = AscendLogConfig()
        cfg.config_enabled = True
        cfg.file.enable = True
        cfg.file.level = "INFO"
        cfg.file.path = str(tmp_path)
        cfg.file.max_bytes = 1
        cfg.file.backup_count = backup_count
        try:
            dt = datetime(2026, 12, 21, 3, 1, 1)
            with patch("vllm_ascend.logger.datetime") as mock_datetime:
                mock_datetime.now.return_value = dt
                logger_module.configure_ascend_file_logging(cfg, ".")
            filename = self._check_file_handler_v2(dt, 1, backup_count)
            for i in range(1, message_count + 1):
                vllm_logger.info("message-%d", i)

            for offset in range(backup_count + 1):
                suffix = "" if offset == 0 else f".{offset}"
                log_file = tmp_path / f"{filename}{suffix}"
                assert log_file.exists()
                assert log_file.read_text(encoding="utf-8").count(f"message-{message_count - offset}") == 1
            assert not (tmp_path / f"{filename}.{backup_count + 1}").exists()
        finally:
            self._close_file_handler()
            vllm_logger.setLevel(original_level)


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


def test_apply_ascend_log_level_leaves_root_and_vllm_levels_alone(monkeypatch):
    import vllm_ascend.logger as logger_module

    monkeypatch.setattr(logger_module, "configure_ascend_logging", lambda: None)
    root = logging.getLogger()
    vllm_logger = logging.getLogger("vllm")
    vllm_child = logging.getLogger("vllm.worker")
    ascend_child = logging.getLogger("vllm_ascend.some.module")
    for logger, level in (
        (root, logging.WARNING),
        (vllm_logger, logging.ERROR),
        (vllm_child, logging.ERROR),
        (ascend_child, logging.ERROR),
    ):
        monkeypatch.setattr(logger, "level", level)
    vllm_handler = logging.StreamHandler()
    vllm_handler.setLevel(logging.WARNING)
    monkeypatch.setattr(vllm_logger, "handlers", [vllm_handler])

    logger_module.apply_ascend_log_level("INFO")

    assert root.level == logging.WARNING
    assert vllm_logger.level == logging.ERROR
    assert vllm_child.level == logging.ERROR
    assert vllm_handler.level == logging.WARNING
    assert ascend_child.level == logging.INFO


def test_apply_ascend_log_level_honours_explicit_vllm_override(monkeypatch):
    import vllm_ascend.logger as logger_module

    monkeypatch.setattr(logger_module, "configure_ascend_logging", lambda: None)
    vllm_logger = logging.getLogger("vllm")
    vllm_child = logging.getLogger("vllm.worker")
    vllm_handler = logging.StreamHandler()
    vllm_handler.setLevel(logging.INFO)
    monkeypatch.setattr(vllm_logger, "handlers", [vllm_handler])
    monkeypatch.setattr(vllm_child, "level", logging.ERROR)

    logger_module.apply_ascend_log_level("INFO", module_levels={"vllm.worker": "DEBUG"})

    assert vllm_child.level == logging.DEBUG
    # Lowered too, otherwise the handler would drop the DEBUG records.
    assert vllm_handler.level == logging.DEBUG


def test_resolve_log_level_none_follows_vllm_logging_level(monkeypatch):
    from vllm_ascend.logger import _resolve_log_level

    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "ERROR")
    assert _resolve_log_level(None) == logging.ERROR
    # An explicit level wins, whatever its case.
    assert _resolve_log_level("debug") == logging.DEBUG

    monkeypatch.delenv("VLLM_LOGGING_LEVEL", raising=False)
    assert _resolve_log_level(None) == logging.INFO


def test_apply_ascend_log_level_without_level_follows_vllm_logging_level(monkeypatch):
    monkeypatch.setattr(logger_module, "configure_ascend_logging", lambda: None)
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "WARNING")
    root = logging.getLogger()
    vllm_logger = logging.getLogger("vllm")
    ascend_logger = logging.getLogger("vllm_ascend")
    ascend_child = logging.getLogger("vllm_ascend.some.module")
    for logger, level in (
        (root, logging.ERROR),
        (vllm_logger, logging.ERROR),
        (ascend_logger, ascend_logger.level),
        (ascend_child, ascend_child.level),
    ):
        monkeypatch.setattr(logger, "level", level)

    # No argument and an explicit None both mean "follow VLLM_LOGGING_LEVEL".
    for call in (logger_module.apply_ascend_log_level, lambda: logger_module.apply_ascend_log_level(None)):
        call()
        assert ascend_logger.level == logging.WARNING
        assert ascend_child.level == logging.WARNING

    # Still only the vllm_ascend tree takes that level.
    assert root.level == logging.ERROR
    assert vllm_logger.level == logging.ERROR


def test_apply_ascend_log_level_reports_unknown_level_names(monkeypatch):
    monkeypatch.setattr(logger_module, "configure_ascend_logging", lambda: None)
    ascend_logger = logging.getLogger("vllm_ascend")
    vllm_child = logging.getLogger("vllm.worker")
    for logger in (ascend_logger, vllm_child):
        monkeypatch.setattr(logger, "level", logger.level)
    warning = Mock()
    monkeypatch.setattr(logging.getLogger("vllm_ascend.logger"), "warning", warning)

    # An unknown name falls back to INFO instead of raising, and is reported once.
    logger_module.apply_ascend_log_level("NOT_A_LEVEL", module_levels={"vllm.worker": "ALSO_UNKNOWN"})

    assert ascend_logger.level == logging.INFO
    assert vllm_child.level == logging.INFO
    assert [call.args for call in warning.call_args_list] == [
        ("[ascend_log] unknown log level %r, using INFO", "NOT_A_LEVEL"),
        ("[ascend_log] unknown log level %r, using INFO", "ALSO_UNKNOWN"),
    ]


def test_console_setup_installs_own_handler_next_to_foreign_one(monkeypatch):
    import vllm_ascend.logger as logger_module

    ascend_logger = logging.getLogger("vllm_ascend")
    foreign = logging.StreamHandler()
    monkeypatch.setattr(ascend_logger, "handlers", [foreign])
    monkeypatch.setattr(ascend_logger, "propagate", ascend_logger.propagate)
    monkeypatch.setattr(ascend_logger, "level", ascend_logger.level)
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "INFO")

    logger_module.configure_ascend_logging()
    ours = [h for h in ascend_logger.handlers if isinstance(h, logger_module.AscendConsoleHandler)]
    try:
        # A handler from another component is not "already configured".
        assert len(ours) == 1
        assert foreign in ascend_logger.handlers

        logger_module.configure_ascend_logging()
        assert [h for h in ascend_logger.handlers if isinstance(h, logger_module.AscendConsoleHandler)] == ours
    finally:
        for handler in ours:
            ascend_logger.removeHandler(handler)
            handler.close()


def _record(name, pathname, msg="message"):
    return logging.LogRecord(name, logging.INFO, pathname, 42, msg, (), None)


def test_module_tag_uses_dotted_name_of_ascend_loggers():
    from vllm_ascend.logger import _ascend_module_tag

    assert _ascend_module_tag(
        _record("vllm_ascend.observability.runtime_guard.dump", "/vllm_ascend/observability/runtime_guard/dump.py")
    ) == ("observability.runtime_guard")
    assert (
        _ascend_module_tag(_record("vllm_ascend.worker.v2.model_runner", "/vllm_ascend/worker/v2/model_runner.py"))
        == "worker.v2"
    )
    assert _ascend_module_tag(_record("vllm_ascend.worker.worker", "/vllm_ascend/worker/worker.py")) == "worker"
    # Top-level modules: %(fileinfo)s already names the file.
    assert _ascend_module_tag(_record("vllm_ascend.platform", "/vllm_ascend/platform.py")) is None
    assert _ascend_module_tag(_record("vllm_ascend", "/vllm_ascend/__init__.py")) is None
    # vLLM's shared logger object carries no Ascend module name: fall back to the file path.
    assert _ascend_module_tag(_record("vllm.logger", "/vllm_ascend/worker/v2/model_runner.py")) == "worker"
    assert _ascend_module_tag(_record("vllm.logger", "/vllm_ascend/platform.py")) is None


def test_console_format_names_process_and_dotted_module():
    import os

    from vllm_ascend.logger import _DATE_FORMAT, _FORMAT, AscendFormatter

    fmt = AscendFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT)
    record = _record(
        "vllm_ascend.observability.runtime_guard.dump", "/vllm_ascend/observability/runtime_guard/dump.py", "hello"
    )
    out = fmt.format(record)
    assert f"[{record.processName} pid={os.getpid()}]" in out
    assert "[vllm-ascend] [observability.runtime_guard] - hello" in out

    # vLLM's process name (EngineCore, Worker, ...) wins when its record factory is active.
    record = _record("vllm_ascend.platform", "/vllm_ascend/platform.py", "hello")
    record.vllm_process_name = "EngineCore_0"
    out = fmt.format(record)
    assert "[EngineCore_0 pid=" in out
    assert "[vllm-ascend] - hello" in out
