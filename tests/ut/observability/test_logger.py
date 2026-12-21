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


def test_configure_file_logging_degrades_gracefully_on_unwritable_dir(tmp_path, monkeypatch, capsys):
    import warnings

    from vllm_ascend import logger as logger_module

    ascend_logger = logging.getLogger("vllm_ascend")
    vllm_logger = logging.getLogger("vllm")
    monkeypatch.setattr(ascend_logger, "handlers", [])
    monkeypatch.setattr(ascend_logger, "propagate", True)
    monkeypatch.setattr(vllm_logger, "handlers", [logging.StreamHandler()])
    monkeypatch.setattr(logger_module, "_file_logging_configured", False)
    monkeypatch.setattr(logger_module, "_file_handler", None)
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "INFO")

    blocked_dir = tmp_path / "ro_ascend" / "log"
    monkeypatch.setattr(
        logger_module.os,
        "makedirs",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError("read-only home")),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        logger_module.configure_ascend_file_logging(str(blocked_dir))

    assert logger_module._file_handler is None
    assert logger_module._file_logging_configured is False
    assert any("Failed to configure Ascend file logging" in str(w.message) for w in caught)

    logger_module.configure_ascend_logging()
    ascend_logger.info("console survives unwritable file dir")
    captured = capsys.readouterr()
    assert "console survives unwritable file dir" in (captured.out + captured.err)


def test_configure_file_logging_expands_tilde_path(tmp_path, monkeypatch):
    from vllm_ascend import logger as logger_module

    ascend_logger = logging.getLogger("vllm_ascend")
    vllm_logger = logging.getLogger("vllm")
    monkeypatch.setattr(ascend_logger, "handlers", [])
    monkeypatch.setattr(vllm_logger, "handlers", [logging.StreamHandler()])
    monkeypatch.setattr(logger_module, "_file_logging_configured", False)
    monkeypatch.setattr(logger_module, "_file_handler", None)
    monkeypatch.setenv("HOME", str(tmp_path))

    try:
        logger_module.configure_ascend_file_logging("~/custom_logs")
        expected_dir = tmp_path / "custom_logs"
        assert expected_dir.is_dir()
        assert len(list(expected_dir.glob("vllm_ascend_*.log"))) == 1
    finally:
        if logger_module._file_handler is not None:
            logger_module._file_handler.close()


def test_configure_file_logging_idempotent_on_same_custom_path(tmp_path, monkeypatch):
    from vllm_ascend import logger as logger_module

    ascend_logger = logging.getLogger("vllm_ascend")
    vllm_logger = logging.getLogger("vllm")
    monkeypatch.setattr(ascend_logger, "handlers", [])
    monkeypatch.setattr(vllm_logger, "handlers", [logging.StreamHandler()])
    monkeypatch.setattr(logger_module, "_file_logging_configured", False)
    monkeypatch.setattr(logger_module, "_file_handler", None)

    custom_dir = tmp_path / "logs"
    try:
        logger_module.configure_ascend_file_logging(str(custom_dir))
        first_handler = logger_module._file_handler
        assert first_handler is not None

        logger_module.configure_ascend_file_logging(str(custom_dir))
        assert logger_module._file_handler is first_handler
        assert len(list(custom_dir.glob("vllm_ascend_*.log"))) == 1
    finally:
        if logger_module._file_handler is not None:
            logger_module._file_handler.close()


def test_configure_file_logging_keeps_existing_handler_when_reconfigure_fails(tmp_path, monkeypatch):
    from vllm_ascend import logger as logger_module

    ascend_logger = logging.getLogger("vllm_ascend")
    vllm_logger = logging.getLogger("vllm")
    monkeypatch.setattr(ascend_logger, "handlers", [])
    monkeypatch.setattr(vllm_logger, "handlers", [logging.StreamHandler()])
    monkeypatch.setattr(logger_module, "_file_logging_configured", False)
    monkeypatch.setattr(logger_module, "_file_handler", None)

    dir_a = tmp_path / "logs_a"
    dir_b = tmp_path / "logs_b"
    real_makedirs = logger_module.os.makedirs

    def _fail_on_b(path, *args, **kwargs):
        if str(path) == str(dir_b):
            raise PermissionError("denied")
        return real_makedirs(path, *args, **kwargs)

    try:
        logger_module.configure_ascend_file_logging(str(dir_a))
        handler_a = logger_module._file_handler
        assert handler_a is not None

        monkeypatch.setattr(logger_module.os, "makedirs", _fail_on_b)
        logger_module.configure_ascend_file_logging(str(dir_b))

        assert logger_module._file_handler is handler_a
        assert logger_module._file_logging_configured is True
        ascend_logger.info("still writes to logs_a")
        log_file = next(dir_a.glob("vllm_ascend_*.log"))
        assert "still writes to logs_a" in log_file.read_text(encoding="utf-8")
    finally:
        if logger_module._file_handler is not None:
            logger_module._file_handler.close()
