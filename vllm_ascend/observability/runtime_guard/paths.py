#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Path-segment sanitization and root-containment helpers for Runtime Guard outputs."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import stat
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import regex as re

MAX_PATH_SEGMENT_LEN = 128
MAX_LAYER_SEGMENT_LEN = 96
MAX_STAMP_SEGMENT_LEN = 32
PATH_SEGMENT_HASH_LEN = 16

_DIRECTORY_MODE = 0o777
_FILE_MODE = 0o666
_PRIVATE_FILE_MODE = 0o600
_MAX_FILENAME_BYTES = 255
_DIRECTORY_OPEN_FLAGS = (os.O_PATH | os.O_DIRECTORY) if hasattr(os, "O_PATH") else (os.O_RDONLY | os.O_DIRECTORY)
_SAFE_SEGMENT_RE = re.compile(r"[A-Za-z0-9._-]+", re.ASCII)
_SAFE_LAYER_RE = re.compile(r"[A-Za-z0-9._-]+(?:\[\d+\])?", re.ASCII)
_UNSAFE_RUN_RE = re.compile(r"[^A-Za-z0-9._-]+", re.ASCII)
_MULTI_DOT_RE = re.compile(r"\.{2,}")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
# Match dump_rank_tag() output, where pp rank falls back to '?' when the PP group is unavailable.
_RANK_TAG_RE = re.compile(r"dp-?\d+_tp-?\d+_pp(?:-?\d+|\?)_pcp-?\d+_dcp-?\d+", re.ASCII)


def sanitize_path_segment(value: str | None, *, default: str = "unknown", max_len: int = MAX_PATH_SEGMENT_LEN) -> str:
    """Return a single safe ASCII path segment for ``value``.

    Segments matching ``[A-Za-z0-9._-]+`` without a leading dot, without ``..``,
    and within ``max_len`` are returned unchanged. All other values are
    normalized and suffixed with ``~<16-hex SHA-256>`` (disjoint from the
    unchanged character set) to avoid collisions and filename length errors.
    """
    if max_len < PATH_SEGMENT_HASH_LEN + 2:
        raise ValueError(f"max_len must be at least {PATH_SEGMENT_HASH_LEN + 2}")
    safe_default = "unknown"
    if default and not default.startswith(".") and ".." not in default and _SAFE_SEGMENT_RE.fullmatch(default):
        safe_default = default

    raw = "" if value is None else str(value)
    if raw and len(raw) <= max_len and not raw.startswith(".") and ".." not in raw and _SAFE_SEGMENT_RE.fullmatch(raw):
        return raw

    digest = hashlib.sha256(raw.encode("utf-8", errors="surrogatepass")).hexdigest()[:PATH_SEGMENT_HASH_LEN]
    prefix = _UNSAFE_RUN_RE.sub("_", raw)
    prefix = _MULTI_DOT_RE.sub("_", prefix)
    prefix = _MULTI_UNDERSCORE_RE.sub("_", prefix).strip("._")
    max_prefix_len = max_len - PATH_SEGMENT_HASH_LEN - 1
    prefix = (prefix or safe_default)[:max_prefix_len].rstrip("._")
    return f"{prefix or safe_default[:max_prefix_len]}~{digest}"


def _resolve_allow_missing(path: Path) -> Path:
    try:
        return path.resolve(strict=True)
    except FileNotFoundError:
        return path.resolve()


def resolve_contained_path(root: str | Path, *segments: str, expect_dir: bool = False) -> Path:
    """Join ``segments`` under ``root`` and verify the resolved path stays inside ``root``.

    Raises ``ValueError`` if any segment is empty, contains separators or NUL,
    refers to ``.`` or ``..``, is absolute, traverses a symlink or non-directory
    parent inside ``root``, resolves to or outside ``root``, or cannot be
    resolved. When ``expect_dir`` is True, an existing final segment must also
    be a regular directory. Returns a path anchored at ``root``.
    """
    if not segments:
        raise ValueError("expected at least one path segment")
    for seg in segments:
        if not seg or seg in (".", "..") or "/" in seg or "\\" in seg or "\x00" in seg or Path(seg).is_absolute():
            raise ValueError(f"invalid path segment: {seg!r}")

    root_path = Path(root)
    candidate = root_path.joinpath(*segments)
    try:
        root_resolved = _resolve_allow_missing(root_path)
        candidate_resolved = _resolve_allow_missing(candidate)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"failed to resolve path {candidate} within {root_path}: {exc}") from exc
    if candidate_resolved == root_resolved or not candidate_resolved.is_relative_to(root_resolved):
        raise ValueError(f"path {candidate} is not contained in {root_path}")

    cur = root_path
    for i, seg in enumerate(segments):
        cur = cur / seg
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        except OSError as exc:
            raise ValueError(f"failed to inspect path {cur}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"symlink component is not allowed inside {root_path}: {cur}")
        if (expect_dir or i < len(segments) - 1) and not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"non-directory component inside {root_path}: {cur}")
    return candidate


def require_directory_identity(root: str | Path) -> tuple[int, int]:
    """Return ``(st_dev, st_ino)`` for an existing directory ``root``, raising ``OSError`` otherwise."""
    dir_fd = os.open(Path(root), _DIRECTORY_OPEN_FLAGS)
    try:
        st = os.fstat(dir_fd)
        return int(st.st_dev), int(st.st_ino)
    finally:
        os.close(dir_fd)


@contextlib.contextmanager
def _open_contained_dir(
    root: str | Path, segments: tuple[str, ...], *, expected_root_id: tuple[int, int] | None = None
) -> Iterator[tuple[int, tuple[int, int]]]:
    root_path = Path(root)
    if expected_root_id is None:
        root_path.mkdir(parents=True, exist_ok=True)
    dir_fd = os.open(root_path, _DIRECTORY_OPEN_FLAGS)
    try:
        st = os.fstat(dir_fd)
        root_id = (int(st.st_dev), int(st.st_ino))
        if expected_root_id is not None and root_id != expected_root_id:
            raise ValueError(f"root directory identity changed: {root_path}")
        for seg in segments:
            with contextlib.suppress(FileExistsError):
                os.mkdir(seg, _DIRECTORY_MODE, dir_fd=dir_fd)
            parent_fd = dir_fd
            dir_fd = os.open(seg, _DIRECTORY_OPEN_FLAGS | os.O_NOFOLLOW, dir_fd=parent_fd)
            os.close(parent_fd)
        yield dir_fd, root_id
    finally:
        os.close(dir_fd)


def ensure_contained_dir_with_root_id(root: str | Path, *segments: str) -> tuple[Path, tuple[int, int]]:
    """Create ``segments`` under ``root`` via ``O_NOFOLLOW`` and return ``(path, root_id)``."""
    target = resolve_contained_path(root, *segments, expect_dir=True)
    with _open_contained_dir(root, segments) as (_dir_fd, root_id):
        return target, root_id


def ensure_contained_dir(root: str | Path, *segments: str) -> Path:
    """Create ``segments`` under ``root`` using ``dir_fd`` traversal with ``O_NOFOLLOW``."""
    return ensure_contained_dir_with_root_id(root, *segments)[0]


@contextlib.contextmanager
def open_contained_write(
    root: str | Path,
    *segments: str,
    mode: str = "w",
    encoding: str | None = "utf-8",
    expected_root_id: tuple[int, int] | None = None,
) -> Iterator[IO[Any]]:
    """Atomically write a regular file under ``root`` via ``dir_fd`` without following symlinks."""
    if not segments:
        raise ValueError("expected at least one path segment")
    if mode not in ("w", "wb"):
        raise ValueError(f"unsupported write mode: {mode!r}")

    resolve_contained_path(root, *segments)
    leaf = segments[-1]
    with _open_contained_dir(root, segments[:-1], expected_root_id=expected_root_id) as (dir_fd, _root_id):
        existing_mode: int | None = None
        with contextlib.suppress(FileNotFoundError):
            st = os.lstat(leaf, dir_fd=dir_fd)
            if not stat.S_ISREG(st.st_mode):
                error = errno.ELOOP if stat.S_ISLNK(st.st_mode) else errno.EINVAL
                raise OSError(error, f"unsafe target leaf: {leaf}")
            existing_mode = stat.S_IMODE(st.st_mode)

        tmp_suffix = f".{os.getpid()}.{uuid.uuid4().hex}.tmp"
        tmp_name = f".{leaf}{tmp_suffix}"
        if len(os.fsencode(tmp_name)) > _MAX_FILENAME_BYTES:
            tmp_name = f".runtime_guard{tmp_suffix}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        file_mode = _PRIVATE_FILE_MODE if existing_mode is not None else _FILE_MODE
        file_fd = os.open(tmp_name, flags, file_mode, dir_fd=dir_fd)
        try:
            try:
                with open(file_fd, mode, encoding=encoding if "b" not in mode else None, closefd=False) as fh:
                    yield fh
                if existing_mode is not None:
                    os.fchmod(file_fd, existing_mode)
            finally:
                os.close(file_fd)
            os.replace(tmp_name, leaf, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
            raise


def escape_json_surrogates(text: str) -> str:
    """Escape lone UTF-16 surrogates as ``\\uXXXX`` so JSON text is valid UTF-8."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return "".join(f"\\u{ord(ch):04x}" if "\ud800" <= ch <= "\udfff" else ch for ch in text)
    return text


def kv_dump_wave_dirname(wave: int | None) -> str:
    return "wave_unknown" if wave is None else f"wave_{int(wave)}"


def kv_dump_type_parts(*, incident_type: str | None) -> tuple[str, ...]:
    return (sanitize_path_segment(incident_type or "unknown", default="unknown"),)


def kv_dump_req_parts(*, incident_type: str | None, req_id: str | None) -> tuple[str, ...]:
    safe_req = sanitize_path_segment(req_id or "unknown", default="req")
    return (*kv_dump_type_parts(incident_type=incident_type), safe_req)


def kv_dump_wave_parts(
    *, incident_type: str | None, req_id: str | None, wave: int | None, rank_tag: str = ""
) -> tuple[str, ...]:
    parts = (*kv_dump_req_parts(incident_type=incident_type, req_id=req_id), kv_dump_wave_dirname(wave))
    if not rank_tag:
        return parts
    if len(rank_tag) <= MAX_PATH_SEGMENT_LEN and _RANK_TAG_RE.fullmatch(rank_tag):
        return (*parts, rank_tag)
    return (*parts, sanitize_path_segment(rank_tag, default="rank"))


def kv_dump_snapshot_filename(*, req_id: str, layer_name: str) -> str:
    safe_req = sanitize_path_segment(req_id, default="req", max_len=MAX_PATH_SEGMENT_LEN)
    if (
        layer_name
        and len(layer_name) <= MAX_LAYER_SEGMENT_LEN
        and not layer_name.startswith(".")
        and ".." not in layer_name
        and _SAFE_LAYER_RE.fullmatch(layer_name)
    ):
        safe_layer = layer_name
    else:
        safe_layer = sanitize_path_segment(layer_name, default="layer", max_len=MAX_LAYER_SEGMENT_LEN)
    return f"{safe_req}_{safe_layer}_req.pt"


def report_file_parts(*, incident_type: str | None, stamp: str, req_id: str | None, pid: int) -> tuple[str, str]:
    (safe_type,) = kv_dump_type_parts(incident_type=incident_type)
    safe_stamp = sanitize_path_segment(stamp, default="ts", max_len=MAX_STAMP_SEGMENT_LEN)
    req_tag = f"_{sanitize_path_segment(req_id, default='req')}" if req_id else ""
    return safe_type, f"report_{safe_stamp}{req_tag}_pid{int(pid)}.json"


def kv_dump_type_dir(dump_root: str | Path, *, incident_type: str | None) -> Path:
    return resolve_contained_path(dump_root, *kv_dump_type_parts(incident_type=incident_type), expect_dir=True)


def kv_dump_req_dir(dump_root: str | Path, *, incident_type: str | None, req_id: str | None) -> Path:
    return resolve_contained_path(
        dump_root, *kv_dump_req_parts(incident_type=incident_type, req_id=req_id), expect_dir=True
    )


def kv_dump_wave_dir(
    dump_root: str | Path, *, incident_type: str | None, req_id: str | None, wave: int | None, rank_tag: str = ""
) -> Path:
    return resolve_contained_path(
        dump_root,
        *kv_dump_wave_parts(incident_type=incident_type, req_id=req_id, wave=wave, rank_tag=rank_tag),
        expect_dir=True,
    )


def kv_dump_snapshot_path(out_dir: str | Path, *, req_id: str, layer_name: str) -> Path:
    return resolve_contained_path(out_dir, kv_dump_snapshot_filename(req_id=req_id, layer_name=layer_name))


def report_file_path(
    report_dir: str | Path, *, incident_type: str | None, stamp: str, req_id: str | None, pid: int
) -> Path:
    return resolve_contained_path(
        report_dir, *report_file_parts(incident_type=incident_type, stamp=stamp, req_id=req_id, pid=pid)
    )
