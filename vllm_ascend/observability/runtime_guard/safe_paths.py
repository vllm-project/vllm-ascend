#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Sanitizing filesystem path components for client-controlled ``req_id``.

Runtime Guard joins ``req_id`` straight into directory and file paths (KV
dumps, skip markers, ``request_info.json`` and report files). Request ids can
carry client-controlled strings verbatim (e.g. the OpenAI ``X-Request-Id``
header becomes ``chatcmpl-<id>``), so a value containing ``/`` or ``..``
escapes the configured ``dump_root`` / ``report_dir``. The helpers here turn
any raw value into a single safe path component and verify that a resolved
path stays inside its root.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

# ``req_id`` is used as one path component; cap the component so pathological
# ids cannot exceed filesystem name limits even after the ``req_`` prefix.
_MAX_REQ_SEGMENT_CHARS = 120
# Trailing length for a digest-extended segment when the sanitized id is
# already longer than half the cap.
_DIGEST_SEGMENT_LENGTH = 40

_WINDOWS_RESERVED = (
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
)
# ASCII and CJK ranges that remain valid on Windows paths (no extra cleanup).
_ALLOWED_CHARS_RE = re.compile(
    r"^[\x20-\x7e\u4e00-\u9fff\uf900-\ufaff]+$",
    re.UNICODE,
)
# Any byte that would split the segment into a directory or file name.
_PATH_SEPARATORS_RE = re.compile(r"[/\\]")
# Filename characters that are illegal on Windows (beyond the separators) and
# the control range; Linux-legal ids may still carry them from client input.
_WINDOWS_FILENAME_ILLEGAL_RE = re.compile(r"[\x00-\x1f<>:\"|?*]")


def _digest_suffix(raw: str, length: int = _DIGEST_SEGMENT_LENGTH) -> str:
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:length]


def safe_req_segment(raw: str) -> str:
    """Reduce a raw ``req_id`` to a single safe filesystem path component.

    The result is never empty, never contains a path separator, never equals a
    Windows reserved device name, and never resolves outside its parent. Long
    values keep a stable, readable prefix followed by a content digest so two
    ids that differ only past the cap do not collide on one directory.
    """
    value = str(raw or "")
    if not value:
        return "unknown"
    # Collapse the whole separator / parent-segment surface first.
    value = _PATH_SEPARATORS_RE.sub("_", value)
    value = value.replace("\x00", "")
    # Windows-illegal filename characters and the control range fold to ``_``.
    value = _WINDOWS_FILENAME_ILLEGAL_RE.sub("_", value)
    value = value.strip().strip(".")
    if not value:
        return "unknown"
    if not _ALLOWED_CHARS_RE.match(value):
        value = re.sub(r"[^\x20-\x7e\u4e00-\u9fff\uf900-\ufaff]", "_", value)
        value = value.strip().strip(".")
    if not value:
        value = "unknown"
    # ``..`` can only survive as a full token after the separator collapse;
    # fold any residual leading dots that would climb to the parent.
    while value.startswith("."):
        value = value[1:]
    if not value:
        value = "unknown"
    # Defuse Windows device names ("CON", "NUL", ... and their ".LOG" forms).
    head = value.split(".", 1)[0].upper()
    if head in _WINDOWS_RESERVED:
        value = "_" + value
    if len(value) <= _MAX_REQ_SEGMENT_CHARS:
        return value
    # Long ids: keep a readable head plus a digest tail for uniqueness.
    prefix_len = _MAX_REQ_SEGMENT_CHARS - _DIGEST_SEGMENT_LENGTH - 1
    head = value[:prefix_len].rstrip()
    return f"{head}-{_digest_suffix(raw)}"


def safe_subdir(root: str | Path, *components: str) -> Path:
    """Resolve ``root/components`` and prove it stays inside ``root``.

    Each component is passed through :func:`safe_req_segment`. A relative
    ``root`` resolves against the current directory; the containment check is
    always performed against the normalized absolute root.
    """
    root_path = Path(root)
    base = (root_path if root_path.is_absolute() else Path.cwd() / root_path)
    base = base.resolve()
    resolved = base
    for comp in components:
        resolved = resolved / safe_req_segment(comp)
    # ``resolve()`` without strict mode: the target may not exist yet, but the
    # parent must. Fall back to lexical normalization if a parent is missing.
    try:
        probe = resolved.resolve()
    except OSError:
        probe = Path(os.path.normpath(str(resolved)))
    if probe != base and base not in probe.parents:
        raise ValueError(f"unsafe dump path escapes root {base}: {resolved}")
    return probe


def safe_filename(root: str | Path, name: str, *, suffix: str = "") -> Path:
    """Build ``root/safe_name`` and verify it stays inside ``root``."""
    root_path = Path(root)
    base = (root_path if root_path.is_absolute() else Path.cwd() / root_path)
    base = base.resolve()
    candidate = base / (safe_req_segment(name) + suffix)
    try:
        probe = candidate.resolve()
    except OSError:
        probe = Path(os.path.normpath(str(candidate)))
    if probe != base and base not in probe.parents:
        raise ValueError(f"unsafe report file escapes root {base}: {candidate}")
    return probe
