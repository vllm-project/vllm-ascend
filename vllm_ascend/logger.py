# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Logging configuration for vLLM-Ascend.

Provides two logging mechanisms:
1. Console: A dedicated handler on the vllm_ascend logger with
   [vllm-ascend] [module] prefix. No modification to vLLM's global
   logging state — safe for upstream tests and multiprocessing.
2. File: A rotating file handler on both vllm and vllm_ascend loggers,
   capturing all logs with Ascend formatting.
"""

import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from types import MethodType
from typing import TYPE_CHECKING, cast

from vllm import envs
from vllm.logger import _METHODS_TO_PATCH, _VllmLogger
from vllm.logging_utils import ColoredFormatter, NewLineFormatter

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import AscendLogConfig, LogFileConfig

# ``ascend_process`` is stamped by ``_format_with_ascend_prefix`` so a line can
# be attributed to its process when API server, engine core and workers share
# one console (same idea as vLLM's ``(EngineCore pid=...)`` prefix).
_FORMAT = "%(levelname)s %(asctime)s [%(ascend_process)s pid=%(process)d] [%(fileinfo)s:%(lineno)d] %(message)s"
_DATE_FORMAT = "%m-%d %H:%M:%S"

_LOG_DIR = os.path.join(os.path.expanduser("~"), "ascend", "log", "vllm_ascend")
_LOG_MAX_BYTES = 20 * 1024 * 1024
_LOG_MAX_COUNT = 10


def init_logger_ascend(name: str) -> _VllmLogger:
    """Return a stdlib logger for Ascend / runtime_guard modules.

    Uses ``logging.getLogger`` directly (plus vLLM's once-method patching)
    instead of delegating to ``vllm.logger.init_logger``. The Ascend logging
    framework (UCM) monkey-patches ``vllm.logger.init_logger`` to return a UCM
    logger whose level/format live in a C extension and bypass Python
    ``setLevel``/``Formatter``. Bypassing that patch keeps Ascend loggers on
    the stdlib tree, so they stay controllable via ``setLevel`` and
    ``VLLM_LOGGING_LEVEL``.
    """
    logger = logging.getLogger(name)
    for method_name, method in _METHODS_TO_PATCH.items():
        setattr(logger, method_name, MethodType(method, logger))
    return cast(_VllmLogger, logger)


def _resolve_log_level(level: str | None) -> int:
    """Numeric value of a level name; ``None`` follows ``VLLM_LOGGING_LEVEL``.

    A name that is not a logging level falls back to INFO and is reported, so a
    typo in a config is not silently ignored.
    """
    if level is None:
        level = getattr(envs, "VLLM_LOGGING_LEVEL", None) or "INFO"
    resolved = getattr(logging, str(level).upper(), None)
    if isinstance(resolved, int):
        return resolved
    logging.getLogger("vllm_ascend.logger").warning("[ascend_log] unknown log level %r, using INFO", level)
    return logging.INFO


def _normalize_module_logger(entry: str) -> str:
    name = str(entry).strip().strip(".")
    if not name:
        return ""
    if name == "vllm_ascend" or name.startswith("vllm_ascend.") or name.startswith("vllm."):
        return name
    return f"vllm_ascend.{name}"


def _iter_logger_names(prefix: str | None = None) -> list[str]:
    names: list[str] = []
    for name in list(logging.Logger.manager.loggerDict):
        if not isinstance(name, str):
            continue
        if prefix is None:
            names.append(name)
            continue
        if name == prefix or name.startswith(prefix + "."):
            names.append(name)
    return names


def _set_logger_tree_level(prefix: str, level: int) -> None:
    logging.getLogger(prefix).setLevel(level)
    dotted = prefix + "."
    for name in _iter_logger_names():
        if name == prefix or name.startswith(dotted):
            logging.getLogger(name).setLevel(level)


def _merge_module_level_overrides(
    debug_modules: list[str] | None,
    module_levels: dict[str, str] | None,
) -> dict[str, str]:
    merged: dict[str, str] = {}
    for entry in debug_modules or ():
        prefix = _normalize_module_logger(entry)
        if prefix:
            merged[prefix] = "DEBUG"
    for raw_name, raw_level in (module_levels or {}).items():
        prefix = _normalize_module_logger(str(raw_name))
        if prefix:
            merged[prefix] = str(raw_level).strip().upper()
    return merged


_last_applied_ascend_log: tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]] | None = None


def apply_ascend_log_level(
    level: str | None = None,
    debug_modules: list[str] | None = None,
    module_levels: dict[str, str] | None = None,
) -> None:
    """Apply the Ascend log level and optional per-module overrides for hot-reload / actions.

    ``level`` names the level of the ``vllm_ascend`` logger tree. ``None``, the
    default, follows ``VLLM_LOGGING_LEVEL`` like an unset ``ascend_log.level``.
    A level name that is not recognised, here or in ``module_levels``, falls
    back to INFO with a warning.

    vLLM's own loggers and the root logger keep the level ``VLLM_LOGGING_LEVEL``
    or the embedding application gave them, unless an explicit ``module_levels``
    entry names them (e.g. ``{"vllm.worker": "WARNING"}``).
    """
    global _last_applied_ascend_log

    if logging.root.manager.disable:
        stuck_at = logging.getLevelName(logging.root.manager.disable)
        logging.disable(logging.NOTSET)
        logging.getLogger("vllm_ascend.logger").warning(
            "[ascend_log] cleared a stuck global logging.disable(%s)",
            stuck_at,
        )

    configure_ascend_logging()
    default_level = _resolve_log_level(level)
    debug_list = list(debug_modules or ())
    overrides = _merge_module_level_overrides(debug_list, module_levels)
    level_key = logging.getLevelName(default_level)
    debug_key = tuple(debug_list)
    modules_key = tuple(sorted(overrides.items()))
    announce = _last_applied_ascend_log != (level_key, debug_key, modules_key)

    ascend = logging.getLogger("vllm_ascend")
    ascend.setLevel(default_level)
    ascend.propagate = False
    for h in ascend.handlers:
        if h.level > logging.DEBUG:
            h.setLevel(logging.DEBUG)
    for name in _iter_logger_names("vllm_ascend"):
        logging.getLogger(name).setLevel(default_level)

    # Resolve each override once, so an unknown name is reported once as well.
    resolved_overrides = {prefix: _resolve_log_level(level_name) for prefix, level_name in overrides.items()}
    for prefix, resolved in resolved_overrides.items():
        _set_logger_tree_level(prefix, resolved)

    # A vLLM-side override below vLLM's handler level would be dropped by that
    # handler, so lower vLLM's own handlers only when such an override asks for it.
    vllm_debug_override = any(
        resolved <= logging.DEBUG
        for prefix, resolved in resolved_overrides.items()
        if prefix == "vllm" or prefix.startswith("vllm.")
    )
    if vllm_debug_override:
        for h in logging.getLogger("vllm").handlers:
            if h.level > logging.DEBUG:
                h.setLevel(logging.DEBUG)

    _last_applied_ascend_log = (level_key, debug_key, modules_key)
    if announce:
        logging.getLogger("vllm_ascend.logger").info(
            "[ascend_log] applied level=%s debug=%s modules=%s",
            level_key,
            debug_list,
            dict(overrides),
        )


def _use_color() -> bool:
    """Determine if colored output should be used."""
    if envs.NO_COLOR or envs.VLLM_LOGGING_COLOR == "0":
        return False
    if envs.VLLM_LOGGING_COLOR == "1" or getattr(envs, "FORCE_COLOR", False):
        return True
    if envs.VLLM_LOGGING_STREAM == "ext://sys.stdout":
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    elif envs.VLLM_LOGGING_STREAM == "ext://sys.stderr":
        return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    return False


def _is_ascend_module(pathname: str) -> bool:
    if not pathname:
        return False
    return "vllm_ascend" in pathname.replace("\\", "/")


def _infer_module_name(pathname: str) -> str:
    """Infer module name from the file path of the log caller."""
    if not pathname:
        return "core"
    parts = pathname.replace("\\", "/").split("/")
    try:
        idx = parts.index("vllm_ascend")
        if idx + 1 >= len(parts):
            return "core"
        item = parts[idx + 1]
        if idx + 2 >= len(parts):
            return item[:-3] if item.endswith(".py") else item
        return item
    except ValueError:
        return "core"


def _ascend_module_tag(record) -> str | None:
    """Module tag for an Ascend record, or ``None`` when ``%(fileinfo)s`` already names the file.

    Loggers from ``init_logger_ascend(__name__)`` carry their dotted path, so
    ``vllm_ascend.observability.runtime_guard.dump`` is tagged
    ``observability.runtime_guard``. Modules that log through vLLM's shared
    ``vllm.logger`` object are recognised by file path only and keep the
    coarse first-segment tag.
    """
    name = getattr(record, "name", "") or ""
    if name == "vllm_ascend" or name.startswith("vllm_ascend."):
        return ".".join(name.split(".")[1:-1]) or None
    module = _infer_module_name(record.pathname)
    return None if record.filename == module + ".py" else module


def _format_with_ascend_prefix(self, record, super_format):
    record.ascend_process = getattr(record, "vllm_process_name", None) or record.processName
    if not _is_ascend_module(record.pathname):
        return super_format(record)
    tag = _ascend_module_tag(record)
    prefix = "[vllm-ascend]" if tag is None else f"[vllm-ascend] [{tag}]"
    orig_msg = record.msg
    orig_args = record.args
    try:
        record.msg = f"{prefix} - {record.getMessage()}"
        record.args = ()
        return super_format(record)
    finally:
        record.msg = orig_msg
        record.args = orig_args


class AscendFormatter(NewLineFormatter):
    """Extends NewLineFormatter with [vllm-ascend] prefix and module name."""

    def format(self, record):
        return _format_with_ascend_prefix(self, record, super().format)


class AscendColoredFormatter(ColoredFormatter):
    """Extends ColoredFormatter with [vllm-ascend] prefix and module name."""

    def format(self, record):
        return _format_with_ascend_prefix(self, record, super().format)


def generate_log_filename(base_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_name = f"{base_name}_{timestamp}_{os.getpid()}"
    return file_name


class RotatingAscendFileHandler(logging.FileHandler):
    """FileHandler that rotates log files when they exceed a size limit.

    Naming convention:
        vllm_ascend_{timestamp}_{pid}.log          <- first file
        vllm_ascend_{timestamp}_{pid}_002.log       <- second file
        vllm_ascend_{timestamp}_{pid}_003.log       <- third file
    """

    def __init__(self, log_dir: str, max_bytes: int = _LOG_MAX_BYTES) -> None:
        self._log_dir = log_dir
        self._max_bytes = max_bytes
        self._sequence = 1
        self._base_name = generate_log_filename("vllm_ascend")
        log_file = os.path.join(log_dir, f"{self._base_name}.log")
        super().__init__(log_file, encoding="utf-8")

    def emit(self, record) -> None:
        try:
            if self.stream is not None and os.path.isfile(self.baseFilename):
                if os.path.getsize(self.baseFilename) >= self._max_bytes:
                    self._rotate()
        except OSError:
            pass
        super().emit(record)

    def _rotate(self) -> None:
        next_sequence = self._sequence + 1
        new_file = os.path.join(self._log_dir, f"{self._base_name}_{next_sequence:03d}.log")
        previous_stream = self.stream
        previous_base_filename = self.baseFilename
        self.baseFilename = new_file
        try:
            self.stream = self._open()
        except Exception:
            self.baseFilename = previous_base_filename
            raise
        self._sequence = next_sequence
        previous_stream.close()


class AscendRotatingFileHandler(RotatingFileHandler):
    def __init__(self, basename, mode="a", max_bytes=0, backup_count=0, encoding=None, delay=False, errors=None):
        log_dir, file_name = os.path.split(basename)
        file_base, suffix = os.path.splitext(file_name)
        if not suffix:
            suffix = ".log"
        file_name = generate_log_filename(file_base)
        full_name = os.path.join(log_dir, f"{file_name}{suffix}")
        super().__init__(
            full_name,
            mode=mode,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding=encoding,
            delay=delay,
            errors=errors,
        )


class AscendConsoleHandler(logging.StreamHandler):
    """Marks the console handler ``configure_ascend_logging`` installs.

    Lets the setup recognise its own handler (and skip a second install)
    without mistaking a handler another component attached to ``vllm_ascend``
    for "already configured".
    """


_file_logging_dir = ""
_file_handler: logging.Handler | None = None


def _setup_file_logging(log_dir: str) -> logging.Handler:
    file_handler = RotatingAscendFileHandler(log_dir)
    log_level = logging.INFO
    vllm_logger = logging.getLogger("vllm")
    if vllm_logger.handlers:
        log_level = vllm_logger.handlers[0].level
    file_handler.setLevel(log_level)
    return file_handler


def _setup_file_logging_by_cfg(log_cfg: "LogFileConfig") -> logging.Handler:
    log_path = os.path.join(log_cfg.path, "vllm_ascend")
    file_handler = AscendRotatingFileHandler(
        log_path,
        max_bytes=log_cfg.max_bytes,
        backup_count=log_cfg.backup_count,
        encoding="utf-8",
        delay=True,
    )
    file_handler.setLevel(_resolve_log_level(log_cfg.level))
    return file_handler


def configure_ascend_file_logging(log_cfg: "AscendLogConfig", log_dir: str) -> None:
    """Configure file logging in the supplied directory, or the default for None."""
    global _file_logging_dir, _file_handler
    log_enable = True
    if log_cfg.config_enabled:
        log_dir = log_cfg.file.path
        log_enable = log_cfg.file.enable
    if not log_enable or not log_dir:
        return

    os.makedirs(log_dir, exist_ok=True)

    vllm_logger = logging.getLogger("vllm")
    ascend_logger = logging.getLogger("vllm_ascend")
    if _file_logging_dir == log_dir and _file_handler is not None:
        return
    if _file_logging_dir and _file_handler is not None:
        vllm_logger.removeHandler(_file_handler)
        ascend_logger.removeHandler(_file_handler)
        _file_handler.close()
        _file_handler = None
        _file_logging_dir = ""

    if log_cfg.config_enabled:
        file_handler = _setup_file_logging_by_cfg(log_cfg.file)
    else:
        file_handler = _setup_file_logging(log_dir)

    file_handler.setFormatter(AscendFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT))
    vllm_logger.addHandler(file_handler)
    ascend_logger.addHandler(file_handler)
    _file_handler = file_handler
    _file_logging_dir = log_dir


def configure_ascend_logging() -> None:
    """Configure vllm_ascend logger with Ascend formatters.

    Creates a dedicated handler for the vllm_ascend logger namespace,
    avoiding any modification to vLLM's global logging state.
    This approach is safe for upstream tests and multiprocessing.
    """
    ascend_logger = logging.getLogger("vllm_ascend")
    if any(isinstance(handler, AscendConsoleHandler) for handler in ascend_logger.handlers):
        return

    # Parse stream parameter
    if envs.VLLM_LOGGING_STREAM == "ext://sys.stdout":
        stream = sys.stdout
    elif envs.VLLM_LOGGING_STREAM == "ext://sys.stderr":
        stream = sys.stderr
    else:
        stream = sys.stderr

    handler = AscendConsoleHandler(stream)
    handler.setLevel(envs.VLLM_LOGGING_LEVEL)

    if _use_color():
        handler.setFormatter(AscendColoredFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT))
    else:
        handler.setFormatter(AscendFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT))

    ascend_logger.addHandler(handler)
    ascend_logger.setLevel(envs.VLLM_LOGGING_LEVEL)
    ascend_logger.propagate = False
