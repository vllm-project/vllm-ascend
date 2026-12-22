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


def _reset_file_logging(monkeypatch):
    import vllm_ascend.logger as logger_module

    monkeypatch.setattr(logger_module, "_file_logging_configured", False)
    monkeypatch.setattr(logger_module, "_file_handler", None)
    return logger_module


def _close_file_handler(logger_module) -> None:
    handler = logger_module._file_handler
    if handler is not None:
        logging.getLogger("vllm").removeHandler(handler)
        logging.getLogger("vllm_ascend").removeHandler(handler)
        handler.close()
    logger_module._file_handler = None
    logger_module._file_logging_configured = False


def test_file_logging_keeps_handler_when_called_again_for_same_dir(tmp_path, monkeypatch):
    logger_module = _reset_file_logging(monkeypatch)
    try:
        logger_module.configure_ascend_file_logging(str(tmp_path))
        first = logger_module._file_handler
        assert first is not None

        # Platform setup and the worker both call this with the same path.
        logger_module.configure_ascend_file_logging(str(tmp_path))

        assert logger_module._file_handler is first
        assert len(list(tmp_path.glob("*.log"))) == 1
    finally:
        _close_file_handler(logger_module)


def test_file_logging_moves_handler_when_dir_changes(tmp_path, monkeypatch):
    logger_module = _reset_file_logging(monkeypatch)
    try:
        logger_module.configure_ascend_file_logging(str(tmp_path / "a"))
        first = logger_module._file_handler

        logger_module.configure_ascend_file_logging(str(tmp_path / "b"))

        assert logger_module._file_handler is not first
        assert list((tmp_path / "b").glob("*.log"))
        assert first not in logging.getLogger("vllm").handlers
    finally:
        _close_file_handler(logger_module)


def test_file_logging_survives_unusable_log_dir(tmp_path, monkeypatch):
    logger_module = _reset_file_logging(monkeypatch)
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")

    logger_module.configure_ascend_file_logging(str(blocker / "log"))

    assert logger_module._file_handler is None
    assert logger_module._file_logging_configured is False
    try:
        # A later call with a usable directory still configures the file.
        logger_module.configure_ascend_file_logging(str(tmp_path / "ok"))
        assert logger_module._file_handler is not None
    finally:
        _close_file_handler(logger_module)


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
