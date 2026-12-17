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


def _restore_file_logging_state(module_state):
    logger_module, (saved_configured, saved_handler) = module_state
    if logger_module._file_handler is not None and logger_module._file_handler is not saved_handler:
        logging.getLogger("vllm").removeHandler(logger_module._file_handler)
        logging.getLogger("vllm_ascend").removeHandler(logger_module._file_handler)
        logger_module._file_handler.close()
    logger_module._file_logging_configured = saved_configured
    logger_module._file_handler = saved_handler


def test_file_logging_disabled_env_skips_setup(monkeypatch, tmp_path):
    import vllm_ascend.logger as logger_module

    monkeypatch.setenv("VLLM_ASCEND_FILE_LOGGING", "0")
    monkeypatch.delenv("VLLM_ASCEND_FILE_LOGGING_LEVEL", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_FILE_LOGGING_MAX_FILES", raising=False)
    monkeypatch.setattr(logger_module, "_file_logging_configured", False)
    monkeypatch.setattr(logger_module, "_file_handler", None)

    before = len(logging.getLogger("vllm").handlers)
    logger_module.configure_ascend_file_logging(str(tmp_path))

    assert len(logging.getLogger("vllm").handlers) == before
    assert not logger_module._file_logging_configured
    assert logger_module._file_handler is None
    assert not list(tmp_path.glob("*.log"))


def test_disable_removes_previously_installed_handler(monkeypatch, tmp_path):
    import vllm_ascend.logger as logger_module

    monkeypatch.setenv("VLLM_ASCEND_FILE_LOGGING", "1")
    monkeypatch.delenv("VLLM_ASCEND_FILE_LOGGING_LEVEL", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_FILE_LOGGING_MAX_FILES", raising=False)
    monkeypatch.setattr(logger_module, "_file_logging_configured", False)
    monkeypatch.setattr(logger_module, "_file_handler", None)

    vllm_logger = logging.getLogger("vllm")
    ascend_logger = logging.getLogger("vllm_ascend")
    logger_module.configure_ascend_file_logging(str(tmp_path))
    handler = logger_module._file_handler
    assert handler is not None
    assert handler in vllm_logger.handlers
    assert handler in ascend_logger.handlers

    monkeypatch.setenv("VLLM_ASCEND_FILE_LOGGING", "0")
    logger_module.configure_ascend_file_logging(str(tmp_path))

    assert logger_module._file_handler is None
    assert not logger_module._file_logging_configured
    assert handler not in vllm_logger.handlers
    assert handler not in ascend_logger.handlers
    handler.close()


def test_env_level_is_independent_of_console_level(monkeypatch, tmp_path):
    import vllm_ascend.logger as logger_module

    vllm_logger = logging.getLogger("vllm")
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    monkeypatch.setattr(vllm_logger, "handlers", [console_handler])
    monkeypatch.setenv("VLLM_ASCEND_FILE_LOGGING_LEVEL", "DEBUG")
    monkeypatch.delenv("VLLM_ASCEND_FILE_LOGGING_MAX_FILES", raising=False)
    monkeypatch.setattr(logger_module, "_file_logging_configured", False)
    monkeypatch.setattr(logger_module, "_file_handler", None)
    saved = (logger_module._file_logging_configured, logger_module._file_handler)
    try:
        logger_module._setup_file_logging(str(tmp_path))
        file_handler = vllm_logger.handlers[-1]
        assert file_handler.level == logging.DEBUG
        # The console handler level must be untouched.
        assert console_handler.level == logging.WARNING
    finally:
        _restore_file_logging_state((logger_module, saved))


def test_level_follows_console_when_env_unset(monkeypatch, tmp_path):
    import vllm_ascend.logger as logger_module

    vllm_logger = logging.getLogger("vllm")
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    monkeypatch.setattr(vllm_logger, "handlers", [console_handler])
    monkeypatch.setenv("VLLM_ASCEND_FILE_LOGGING_LEVEL", "")
    monkeypatch.delenv("VLLM_ASCEND_FILE_LOGGING_MAX_FILES", raising=False)
    monkeypatch.setattr(logger_module, "_file_logging_configured", False)
    monkeypatch.setattr(logger_module, "_file_handler", None)
    saved = (logger_module._file_logging_configured, logger_module._file_handler)
    try:
        logger_module._setup_file_logging(str(tmp_path))
        file_handler = vllm_logger.handlers[-1]
        assert file_handler.level == logging.WARNING
    finally:
        _restore_file_logging_state((logger_module, saved))


def test_prune_keeps_newest_and_protects_open_file(tmp_path):
    from vllm_ascend.logger import _prune_old_log_files

    protected = tmp_path / "vllm_ascend_20250101_000000_1.log"
    # The protected file has the *oldest* mtime: retention must still keep it.
    for i, name in enumerate(
        [
            "vllm_ascend_20250101_000000_1.log",
            "vllm_ascend_20250102_000000_1.log",
            "vllm_ascend_20250103_000000_1.log",
            "vllm_ascend_20250104_000000_1.log",
        ]
    ):
        path = tmp_path / name
        path.write_text(f"content {i}", encoding="utf-8")
        os.utime(path, (1_000_000 + i, 1_000_000 + i))
    # A foreign file must never be considered for pruning.
    (tmp_path / "unrelated.log").write_text("keep", encoding="utf-8")

    _prune_old_log_files(str(tmp_path), keep=2, protect=str(protected))

    remaining = sorted(p.name for p in tmp_path.iterdir())
    assert protected.name in remaining
    assert "vllm_ascend_20250103_000000_1.log" in remaining
    assert "vllm_ascend_20250104_000000_1.log" in remaining
    assert "vllm_ascend_20250102_000000_1.log" not in remaining
    assert "unrelated.log" in remaining


def test_prune_noop_below_limit(tmp_path):
    from vllm_ascend.logger import _prune_old_log_files

    for i in range(3):
        path = tmp_path / f"vllm_ascend_2025010{i + 1}_000000_1.log"
        path.write_text("x", encoding="utf-8")
        os.utime(path, (1_000_000 + i, 1_000_000 + i))

    _prune_old_log_files(str(tmp_path), keep=3)

    assert len(list(tmp_path.iterdir())) == 3


def test_rotate_prunes_old_segments(tmp_path):
    from vllm_ascend.logger import RotatingAscendFileHandler

    handler = RotatingAscendFileHandler(str(tmp_path), max_bytes=100, max_files=3)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("test_retention_rotate")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        for i in range(300):
            logger.info("line %04d padding to fill the segment", i)
    finally:
        logger.removeHandler(handler)
        handler.close()

    files = sorted(p.name for p in tmp_path.glob("*.log"))
    assert len(files) <= 3
    assert files[-1] == os.path.basename(handler.baseFilename)


def test_rotate_without_retention_keeps_all_segments(tmp_path):
    from vllm_ascend.logger import RotatingAscendFileHandler

    handler = RotatingAscendFileHandler(str(tmp_path), max_bytes=100)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("test_retention_off")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        for i in range(200):
            logger.info("line %04d padding to fill the segment", i)
    finally:
        logger.removeHandler(handler)
        handler.close()

    assert len(list(tmp_path.glob("*.log"))) >= 2


def test_positive_int_env_round_trip():
    import vllm_ascend.envs as envs_ascend

    var = "VLLM_ASCEND_FILE_LOGGING_MAX_FILES"
    original = os.environ.get(var)
    try:
        os.environ.pop(var, None)
        assert getattr(envs_ascend, var) is None
        for value in ("1", "456"):
            os.environ[var] = value
            assert getattr(envs_ascend, var) == int(value)
    finally:
        if original is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = original


def test_positive_int_env_rejects_invalid_values():
    import vllm_ascend.envs as envs_ascend

    var = "VLLM_ASCEND_FILE_LOGGING_MAX_FILES"
    original = os.environ.get(var)
    try:
        for value in ("0", "-1", "abc", "1.5"):
            os.environ[var] = value
            try:
                getattr(envs_ascend, var)
                raise AssertionError(f"{value!r} should have been rejected")
            except ValueError as ctx:
                assert var in str(ctx)
    finally:
        if original is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = original


def test_max_files_default_is_builtin(monkeypatch):
    import vllm_ascend.logger as logger_module

    monkeypatch.delenv("VLLM_ASCEND_FILE_LOGGING_MAX_FILES", raising=False)
    assert logger_module._resolve_max_log_files() == logger_module._DEFAULT_MAX_LOG_FILES
    monkeypatch.setenv("VLLM_ASCEND_FILE_LOGGING_MAX_FILES", "4")
    assert logger_module._resolve_max_log_files() == 4
