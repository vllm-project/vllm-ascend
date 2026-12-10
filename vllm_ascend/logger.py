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
import stat
import sys
from datetime import datetime
from types import MethodType
from typing import Any, cast

from vllm import envs
from vllm.logger import _METHODS_TO_PATCH, _VllmLogger
from vllm.logging_utils import ColoredFormatter, NewLineFormatter

_FORMAT = "%(levelname)s %(asctime)s [%(fileinfo)s:%(lineno)d] %(message)s"
_DATE_FORMAT = "%m-%d %H:%M:%S"

_LOG_DIR = os.path.join(os.path.expanduser("~"), "ascend", "log", "vllm_ascend")
_LOG_MAX_BYTES = 20 * 1024 * 1024
# Used only when ``ascend_log.file.enable_prune`` is true. 0 means unlimited.
# Per-process series (the unsuffixed file plus ``_NNN``). Other ranks share the
# directory, so this count must not be global.
_DEFAULT_MAX_FILES = 4
# Directory budget for every ``vllm_ascend_*.log``.
_DEFAULT_MAX_TOTAL_BYTES = 256 * 1024 * 1024
_FILE_LOG_KEYS = frozenset({"enabled", "level", "enable_prune", "max_files", "max_bytes", "max_total_bytes"})
_DISABLED_STRINGS = {"0", "false", "no", "off"}


class FileLogSettings:
    """Resolved file-log options. ``level is None`` inherits the console handler.

    ``enable_prune`` defaults to false, so rotated segments stay on disk unless
    ``additional_config.ascend_log.file.enable_prune`` is set. While it is false,
    ``max_files`` and ``max_total_bytes`` are not applied.
    """

    def __init__(
        self,
        enabled: bool,
        level: int | None,
        enable_prune: bool,
        max_files: int,
        max_bytes: int,
        max_total_bytes: int,
    ) -> None:
        self.enabled = enabled
        self.level = level
        self.enable_prune = enable_prune
        self.max_files = max_files
        self.max_bytes = max_bytes
        self.max_total_bytes = max_total_bytes


def _as_bool(value: Any, default: bool = True, field: str = "value") -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() not in _DISABLED_STRINGS
    raise ValueError(f"{field} must be a boolean, number, or string, got {type(value).__name__}")


def _non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an int >= 0 (0 means unlimited)")
    if value < 0:
        raise ValueError(f"{field} must be >= 0 (0 means unlimited)")
    return value


def file_log_section(additional_config: dict | None) -> dict:
    """File-log options from ``--additional-config``.

    Only ``additional_config.ascend_log.file`` is read. The file sink is created
    in ``NPUPlatform.check_and_update_config``.
    """
    if not isinstance(additional_config, dict):
        return {}
    section = additional_config.get("ascend_log")
    if section is None:
        return {}
    elif not isinstance(section, dict):
        raise ValueError('ascend_log must be a JSON object, e.g. \'{"ascend_log":{"file":{"enabled":true}}}\'')
    file_cfg = section.get("file", {})
    if file_cfg is None:
        return {}
    if not isinstance(file_cfg, dict):
        raise ValueError('ascend_log.file must be a JSON object, e.g. \'{"ascend_log":{"file":{"enabled":true}}}\'')
    return file_cfg


def resolve_file_log_settings(file_cfg: dict | None) -> FileLogSettings:
    """Resolve ``additional_config.ascend_log.file``.

    The sink stays on unless ``enabled`` is false. Rotated segments are kept
    unless ``enable_prune`` is true; the count and byte limits apply only then.
    """
    cfg = dict(file_cfg or {})
    unknown = sorted(set(cfg) - _FILE_LOG_KEYS)
    if unknown:
        raise ValueError(f"ascend_log.file has unknown key(s) {unknown}; allowed={sorted(_FILE_LOG_KEYS)}")
    enabled = _as_bool(cfg.get("enabled", True), default=True, field="ascend_log.file.enabled")
    enable_prune = _as_bool(cfg.get("enable_prune", False), default=False, field="ascend_log.file.enable_prune")

    level_name = cfg.get("level")
    level: int | None = None
    if level_name not in (None, ""):
        if not isinstance(level_name, str):
            raise ValueError("ascend_log.file.level must be a string or null")
        level = _resolve_log_level(level_name.strip())

    max_files = _configured_limit(cfg, "max_files", _DEFAULT_MAX_FILES)
    max_bytes = _configured_limit(cfg, "max_bytes", _LOG_MAX_BYTES)
    max_total = _configured_limit(cfg, "max_total_bytes", _DEFAULT_MAX_TOTAL_BYTES)
    if not enable_prune:
        max_files = 0
        max_total = 0
        max_bytes = _LOG_MAX_BYTES
    return FileLogSettings(enabled, level, enable_prune, max_files, max_bytes, max_total)


def _configured_limit(cfg: dict, key: str, default: int) -> int:
    if key not in cfg or cfg[key] is None:
        return default
    return _non_negative_int(cfg[key], f"ascend_log.file.{key}")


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


def _resolve_log_level(level: str) -> int:
    return getattr(logging, str(level).upper(), logging.INFO)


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


def _explicit_file_level() -> int | None:
    """Return the file sink level when the user set one.

    ``None`` means the file handler inherits the console handler. A level
    that only lives on the handler does not admit records: the logger drops
    them before any handler runs.
    """
    handler = _file_handler
    if handler is None or not getattr(handler, "_keeps_own_level", False):
        return None
    return handler.level


def _console_threshold(*loggers: logging.Logger) -> int:
    """Lowest console-handler level, else an explicit logger level, else INFO."""
    handler_levels: list[int] = []
    logger_levels: list[int] = []
    for logger in loggers:
        if logger.level > logging.NOTSET:
            logger_levels.append(logger.level)
        for handler in logger.handlers:
            if handler is _file_handler or getattr(handler, "_keeps_own_level", False):
                continue
            if handler.level > logging.NOTSET:
                handler_levels.append(handler.level)
    if handler_levels:
        return min(handler_levels)
    if logger_levels:
        return min(logger_levels)
    return logging.INFO


def _set_logger_admission(level: int) -> None:
    """Let ``vllm`` and ``vllm_ascend`` create records at ``level``.

    Child loggers with their own level still reject anything below it, so
    the whole tree has to move together. Console handlers are left alone.
    """
    logging.getLogger("vllm").setLevel(level)
    logging.getLogger("vllm_ascend").setLevel(level)
    for name in _iter_logger_names("vllm_ascend"):
        logging.getLogger(name).setLevel(level)
    for name in _iter_logger_names("vllm"):
        if name != "vllm":
            logging.getLogger(name).setLevel(level)


def _set_console_handlers(logger: logging.Logger, level: int) -> None:
    """Put console handlers back at the runtime level. The file sink is skipped."""
    for handler in logger.handlers:
        if handler is _file_handler or getattr(handler, "_keeps_own_level", False):
            continue
        handler.setLevel(level)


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
    level: str = "INFO",
    debug_modules: list[str] | None = None,
    module_levels: dict[str, str] | None = None,
) -> None:
    """Apply default level and optional per-module overrides for hot-reload / actions."""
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
    level_key = str(level).upper()
    debug_key = tuple(debug_list)
    modules_key = tuple(sorted(overrides.items()))
    needs_debug = default_level <= logging.DEBUG or any(
        _resolve_log_level(lvl) <= logging.DEBUG for lvl in overrides.values()
    )
    announce = _last_applied_ascend_log != (level_key, debug_key, modules_key)

    logging.root.setLevel(default_level)
    ascend = logging.getLogger("vllm_ascend")
    ascend.propagate = False
    vllm_logger = logging.getLogger("vllm")
    # A file sink below the console level must open the logger gate, or the
    # record is discarded before the file handler can accept it. Console
    # handlers stay at the runtime level so the terminal does not follow.
    file_level = _explicit_file_level()
    file_is_more_verbose = file_level is not None and file_level < default_level
    if file_level is not None and file_is_more_verbose:
        _set_logger_admission(file_level)
    else:
        _set_logger_admission(default_level)

    for prefix, level_name in overrides.items():
        _set_logger_tree_level(prefix, _resolve_log_level(level_name))

    if file_is_more_verbose:
        _set_console_handlers(ascend, default_level)
        _set_console_handlers(vllm_logger, default_level)
    else:
        for h in ascend.handlers:
            if h.level > logging.DEBUG and not getattr(h, "_keeps_own_level", False):
                h.setLevel(logging.DEBUG)

        if needs_debug:
            for h in logging.root.handlers:
                if h.level > logging.DEBUG and not getattr(h, "_keeps_own_level", False):
                    h.setLevel(logging.DEBUG)
            for h in vllm_logger.handlers:
                if h.level > logging.DEBUG and not getattr(h, "_keeps_own_level", False):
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
    if envs.VLLM_LOGGING_COLOR == "1":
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


def _format_with_ascend_prefix(self, record, super_format):
    if not _is_ascend_module(record.pathname):
        return super_format(record)
    module = _infer_module_name(record.pathname)
    if record.filename == module + ".py":
        prefix = "[vllm-ascend]"
    else:
        prefix = f"[vllm-ascend] [{module}]"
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


def _ascii_int(text: str) -> int | None:
    """Parse an ASCII digit string. Non-ASCII digits are not integers here.

    ``str.isdigit`` accepts characters such as superscript two, and ``int``
    then raises ``ValueError``. A pid outside ``pid_t`` is still returned;
    ``_pid_alive`` rejects it before ``os.kill`` can raise ``OverflowError``.
    """
    if not text.isascii() or not text.isdigit():
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _log_series(name: str) -> tuple[str, int] | None:
    """Return ``(series_key, sequence)`` for a ``vllm_ascend_*.log`` name.

    ``series_key`` is ``vllm_ascend_{date}_{time}_{pid}``. The unsuffixed file
    is sequence 1. ``_002`` is sequence 2, which is the open file after the
    first rotation.
    """
    if not name.endswith(".log"):
        return None
    parts = name[:-4].split("_")
    if len(parts) == 5 and _ascii_int(parts[4]) is not None:
        return name[:-4], 1
    if len(parts) == 6:
        seq = _ascii_int(parts[5])
        if _ascii_int(parts[4]) is None or seq is None:
            return None
        return "_".join(parts[:5]), seq
    return None


def _extract_pid(name: str) -> int | None:
    """Extract the PID from a log or stack-dump filename.

    Supported formats:
        vllm_ascend_{date}_{time}_{pid}[_NNN].log  -> pid
        VLLM_STACK_DUMP_for_{engine|worker}_{n}_{pid}.log -> pid
    """
    if name.startswith("vllm_ascend_") and name.endswith(".log"):
        parts = name[:-4].split("_")
        if len(parts) in (5, 6):
            return _ascii_int(parts[4])
    if name.startswith("VLLM_STACK_DUMP_for_") and name.endswith(".log"):
        parts = name[:-4].split("_")
        if len(parts) == 7:
            pid = _ascii_int(parts[6])
            if pid is not None and pid == os.getpid():
                return None
            return pid
    return None


def _pid_alive(pid: int) -> bool:
    """True when ``pid`` still exists. Signal 0 does not deliver a signal.

    ``EPERM`` means the process exists but is owned by another user, so it
    counts as alive. A missing pid (``ESRCH``) does not.
    """
    if pid <= 0 or pid > 2**31 - 1:
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class RotatingAscendFileHandler(logging.FileHandler):
    """FileHandler that rotates log files when they exceed a size limit.

    Naming convention:
        vllm_ascend_{timestamp}_{pid}.log          <- first file
        vllm_ascend_{timestamp}_{pid}_002.log       <- second file
        vllm_ascend_{timestamp}_{pid}_003.log       <- third file

    ``max_files`` counts only this process's series. ``max_total_bytes`` is the
    directory budget, but deletion is limited to this process's own closed
    segments: another process's files, including a dead process's leftovers and
    a symlink, are left in place. The file this process is writing is never
    removed. Both limits default to 0, which keeps every segment. Zero or a
    negative limit disables that dimension.
    """

    def __init__(
        self,
        log_dir: str,
        max_bytes: int = _LOG_MAX_BYTES,
        max_files: int = 0,
        max_total_bytes: int = 0,
    ) -> None:
        self._log_dir = log_dir
        self._max_bytes = max_bytes
        self._max_files = max_files
        self._max_total_bytes = max_total_bytes
        self._sequence = 1
        self._keeps_own_level = False
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._base_name = f"vllm_ascend_{timestamp}_{os.getpid()}"
        log_file = os.path.join(log_dir, f"{self._base_name}.log")
        super().__init__(log_file, encoding="utf-8")
        self._prune()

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
        self._prune()

    def _series_segments(self) -> list[tuple[int, str]]:
        """This process's files, oldest sequence first."""
        found: list[tuple[int, str]] = []
        prefix = self._base_name
        try:
            names = os.listdir(self._log_dir)
        except OSError:
            return found
        for name in names:
            if not name.endswith(".log"):
                continue
            path = os.path.join(self._log_dir, name)
            if name == f"{prefix}.log":
                found.append((1, path))
            elif name.startswith(prefix + "_"):
                seq = _ascii_int(name[len(prefix) + 1 : -4])
                if seq is not None:
                    found.append((seq, path))
        found.sort()
        return found

    def _directory_logs(self) -> list[tuple[float, int, str, int]]:
        """Every service log in the directory, oldest mtime first."""
        found: list[tuple[float, int, str, int]] = []
        try:
            names = os.listdir(self._log_dir)
        except OSError:
            return found
        for name in names:
            file_pid = _extract_pid(name)
            if file_pid is None:
                continue
            path = os.path.join(self._log_dir, name)
            try:
                # lstat does not follow a symlink named like a log file.
                st = os.lstat(path)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            found.append((st.st_mtime, st.st_size, path, file_pid))
        found.sort()
        return found

    def _live_active_pids(self, directory: list[tuple[float, int, str, int]]) -> set[int]:
        """PIDs from the directory snapshot whose processes are still alive.

        This call is the live-path snapshot. The directory budget protects
        only the newest segment of each of these processes.
        """
        my_pid = os.getpid()
        pids: set[int] = set()
        for _mtime, _size, _path, pid in directory:
            if pid is not None and pid != my_pid:
                pids.add(pid)
        return {pid for pid in pids if _pid_alive(pid)}

    def _protected_live_paths(
        self,
        directory: list[tuple[float, int, str, int]],
        live_pids: set[int],
    ) -> set[str]:
        """Newest service-log segment of each other live process.

        Each PID can own one rotation series, so keeping the highest sequence
        per series protects exactly the file a live peer may still be writing.
        Older rotated segments of that process stay eligible for the directory
        budget. A stack dump is not a segment, so a live process keeps every
        one of its own.
        """
        newest: dict[str, tuple[int, str]] = {}
        protected: set[str] = set()
        # ``live_pids`` already excludes the current process: its open file is
        # protected by ``_unlink_closed``, and its older segments stay prunable.
        for _mtime, _size, path, pid in directory:
            if pid is None or pid not in live_pids:
                continue
            abspath = os.path.abspath(path)
            series = _log_series(os.path.basename(path))
            if series is None:
                protected.add(abspath)
                continue
            series_key, seq = series
            current = newest.get(series_key)
            if current is None or seq > current[0]:
                newest[series_key] = (seq, abspath)
        protected.update(path for _seq, path in newest.values())
        return protected

    def _unlink_closed(self, path: str) -> bool:
        """Unlink one of this process's own closed segments.

        Other processes' files stay on disk. ``os.remove`` is not used: it
        follows a symlink, so a log-shaped link could delete a file outside
        this directory. The directory entry is unlinked only after ``lstat``
        shows a regular file whose name belongs to this process and still
        sits in the log directory.
        """
        name = os.path.basename(path)
        if _extract_pid(name) != os.getpid():
            return False
        directory = os.path.abspath(self._log_dir)
        candidate = os.path.join(directory, name)
        if os.path.abspath(candidate) == os.path.abspath(self.baseFilename):
            return False
        if os.path.dirname(os.path.abspath(candidate)) != directory:
            return False
        try:
            st = os.lstat(candidate)
        except OSError:
            return False
        if not stat.S_ISREG(st.st_mode):
            return False
        try:
            os.unlink(candidate)
        except OSError:
            return False
        return True

    def _prune(self) -> None:
        """Drop closed segments. Called at init and after every rotation.

        Candidate lists are captured before the live-path snapshot. A peer
        that opens a segment after the snapshot is absent from those lists,
        so this pass cannot unlink a file the snapshot never protected.
        Files removed for ``max_files`` remain in that frozen list; their
        sizes are subtracted from the directory total. Scanning again after
        the snapshot could include a segment a peer opened in between.
        When both limits are off, return before any directory scan.
        """
        if self._max_files <= 0 and self._max_total_bytes <= 0:
            return
        owned = self._series_segments() if self._max_files > 0 else []
        directory = self._directory_logs() if self._max_total_bytes > 0 else []
        # The live-pid snapshot runs after the candidate list is frozen. A
        # peer segment opened inside that call is absent from ``directory``.
        protected: set[str] = set()
        if directory:
            live_pids = self._live_active_pids(directory)
            protected = self._protected_live_paths(directory, live_pids)
        removed: set[str] = set()
        freed = 0
        if self._max_files > 0:
            overflow = len(owned) - self._max_files
            if overflow > 0:
                sizes = {os.path.abspath(path): size for _, size, path, _ in directory}
                for _, path in owned[:overflow]:
                    if not self._unlink_closed(path):
                        continue
                    abspath = os.path.abspath(path)
                    removed.add(abspath)
                    freed += sizes.get(abspath, 0)
        if self._max_total_bytes > 0:
            total = sum(size for _, size, _, _ in directory) - freed
            for _, size, path, _ in directory:
                if os.path.abspath(path) in protected:
                    continue
                if total <= self._max_total_bytes:
                    break
                if os.path.abspath(path) in removed:
                    continue
                if self._unlink_closed(path):
                    total -= size


_file_logging_configured = False
_file_handler: logging.Handler | None = None


def _detach_file_handler() -> None:
    global _file_handler
    if _file_handler is None:
        return
    for name in ("vllm", "vllm_ascend"):
        logging.getLogger(name).removeHandler(_file_handler)
    _file_handler.close()
    _file_handler = None


def _setup_file_logging(log_dir: str | None = None, file_cfg: dict | FileLogSettings | None = None) -> None:
    global _file_logging_configured, _file_handler
    if _file_logging_configured:
        return
    settings = file_cfg if isinstance(file_cfg, FileLogSettings) else resolve_file_log_settings(file_cfg)
    if not settings.enabled:
        _file_logging_configured = True
        return
    target_dir = log_dir or _LOG_DIR
    os.makedirs(target_dir, exist_ok=True)
    file_handler = RotatingAscendFileHandler(
        target_dir,
        max_files=settings.max_files,
        max_bytes=settings.max_bytes,
        max_total_bytes=settings.max_total_bytes,
    )
    vllm_logger = logging.getLogger("vllm")
    ascend_logger = logging.getLogger("vllm_ascend")
    if settings.level is not None:
        file_handler.setLevel(settings.level)
        file_handler._keeps_own_level = True
    else:
        log_level = logging.INFO
        if vllm_logger.handlers:
            log_level = vllm_logger.handlers[0].level
        file_handler.setLevel(log_level)
    file_handler.setFormatter(AscendFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT))
    vllm_logger.addHandler(file_handler)
    ascend_logger.addHandler(file_handler)
    _file_handler = file_handler
    _file_logging_configured = True
    if settings.level is not None:
        # Lower the logger gates only when the file sink is more verbose than
        # the active logger level. Console handlers keep their own level, so
        # this does not make the terminal follow the file sink.
        current_gate = min(vllm_logger.getEffectiveLevel(), ascend_logger.getEffectiveLevel())
        if settings.level < current_gate:
            _set_logger_admission(settings.level)


def configure_ascend_file_logging(log_dir: str | None, file_cfg: dict | None = None) -> None:
    """Configure file logging, or skip it when the file sink is disabled.

    ``log_dir`` is ``additional_config.ascend_log_path`` (``None`` uses
    ``~/ascend/log/vllm_ascend``). ``file_cfg`` is ``additional_config``'s
    ``ascend_log.file``. ``enabled: false`` skips the sink before any directory
    is created. An explicit ``file.level`` below the console level also lowers
    the ``vllm`` and ``vllm_ascend`` logger gates, so those records are created.
    Console handlers stay at the console level, including after
    ``apply_ascend_log_level``. An omitted level still inherits the console
    handler. Segments are deleted only when ``enable_prune`` is true.
    """
    global _file_logging_configured
    settings = resolve_file_log_settings(file_cfg)
    if not settings.enabled:
        _detach_file_handler()
        _file_logging_configured = True
        return
    # A previous disable in this process must not block a later enable, and a
    # non-default directory replaces the handler that was already attached.
    if _file_handler is None or (log_dir and log_dir != _LOG_DIR):
        _detach_file_handler()
        _file_logging_configured = False
    _setup_file_logging(log_dir, settings)


def configure_ascend_logging() -> None:
    """Configure vllm_ascend logger with Ascend formatters.

    Creates a dedicated handler for the vllm_ascend logger namespace,
    avoiding any modification to vLLM's global logging state.
    This approach is safe for upstream tests and multiprocessing.
    """
    ascend_logger = logging.getLogger("vllm_ascend")
    if any(handler is not _file_handler for handler in ascend_logger.handlers):
        return

    # Parse stream parameter
    if envs.VLLM_LOGGING_STREAM == "ext://sys.stdout":
        stream = sys.stdout
    elif envs.VLLM_LOGGING_STREAM == "ext://sys.stderr":
        stream = sys.stderr
    else:
        stream = sys.stderr

    handler = logging.StreamHandler(stream)
    handler.setLevel(envs.VLLM_LOGGING_LEVEL)

    if _use_color():
        handler.setFormatter(AscendColoredFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT))
    else:
        handler.setFormatter(AscendFormatter(fmt=_FORMAT, datefmt=_DATE_FORMAT))

    ascend_logger.addHandler(handler)
    console_level = handler.level
    file_level = _explicit_file_level()
    if file_level is not None and file_level < console_level:
        ascend_logger.setLevel(file_level)
    else:
        ascend_logger.setLevel(console_level)
    ascend_logger.propagate = False
