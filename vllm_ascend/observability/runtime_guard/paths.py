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

"""Path-segment sanitization helpers for Runtime Guard report and KV dump outputs."""

from __future__ import annotations

import hashlib
from pathlib import Path

import regex as re

MAX_PATH_SEGMENT_LEN = 128
MAX_LAYER_SEGMENT_LEN = 96
MAX_STAMP_SEGMENT_LEN = 32
PATH_SEGMENT_HASH_LEN = 16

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
    unchanged character set) to avoid path traversal, collisions, and filename
    length errors.
    """
    if max_len < PATH_SEGMENT_HASH_LEN + 2:
        raise ValueError(f"max_len must be at least {PATH_SEGMENT_HASH_LEN + 2}")
    raw = "" if value is None else str(value)
    if raw and len(raw) <= max_len and not raw.startswith(".") and ".." not in raw and _SAFE_SEGMENT_RE.fullmatch(raw):
        return raw

    if not _SAFE_SEGMENT_RE.fullmatch(default) or default.startswith(".") or ".." in default:
        default = "unknown"
    digest = hashlib.sha256(raw.encode("utf-8", errors="surrogatepass")).hexdigest()[:PATH_SEGMENT_HASH_LEN]
    prefix = _UNSAFE_RUN_RE.sub("_", raw)
    prefix = _MULTI_UNDERSCORE_RE.sub("_", _MULTI_DOT_RE.sub("_", prefix)).strip("._")
    prefix_len = max_len - PATH_SEGMENT_HASH_LEN - 1
    prefix = (prefix or default)[:prefix_len].rstrip("._")
    return f"{prefix or default[:prefix_len]}~{digest}"


def kv_dump_wave_dirname(wave: int | None) -> str:
    """Subdir under ``{type}/{req_id}/`` separating dumps across steps."""
    return "wave_unknown" if wave is None else f"wave_{int(wave)}"


def _ensure_within(root: str | Path, candidate: Path) -> Path:
    try:
        root_resolved = Path(root).resolve()
        candidate_resolved = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"failed to resolve path {candidate} within {root}: {exc}") from exc
    if candidate_resolved == root_resolved or not candidate_resolved.is_relative_to(root_resolved):
        raise ValueError(f"path {candidate} escapes root {root}")
    return candidate


def kv_dump_type_dir(dump_root: str | Path, *, incident_type: str | None) -> Path:
    return _ensure_within(dump_root, Path(dump_root) / sanitize_path_segment(incident_type or "unknown"))


def kv_dump_req_dir(dump_root: str | Path, *, incident_type: str | None, req_id: str | None) -> Path:
    safe_req = sanitize_path_segment(req_id or "unknown", default="req")
    return _ensure_within(dump_root, kv_dump_type_dir(dump_root, incident_type=incident_type) / safe_req)


def kv_dump_wave_dir(
    dump_root: str | Path, *, incident_type: str | None, req_id: str | None, wave: int | None, rank_tag: str = ""
) -> Path:
    wave_dir = kv_dump_req_dir(dump_root, incident_type=incident_type, req_id=req_id) / kv_dump_wave_dirname(wave)
    if not rank_tag:
        return _ensure_within(dump_root, wave_dir)
    if len(rank_tag) > MAX_PATH_SEGMENT_LEN or not _RANK_TAG_RE.fullmatch(rank_tag):
        rank_tag = sanitize_path_segment(rank_tag, default="rank")
    return _ensure_within(dump_root, wave_dir / rank_tag)


def kv_dump_snapshot_filename(*, req_id: str, layer_name: str) -> str:
    safe_req = sanitize_path_segment(req_id, default="req")
    safe_layer = layer_name
    matches_layer = len(layer_name) <= MAX_LAYER_SEGMENT_LEN and _SAFE_LAYER_RE.fullmatch(layer_name)
    if not matches_layer or layer_name.startswith(".") or ".." in layer_name:
        safe_layer = sanitize_path_segment(layer_name, default="layer", max_len=MAX_LAYER_SEGMENT_LEN)
    return f"{safe_req}_{safe_layer}_req.pt"


def report_file_path(
    report_dir: str | Path, *, incident_type: str | None, stamp: str, req_id: str | None, pid: int
) -> Path:
    safe_stamp = sanitize_path_segment(stamp, default="ts", max_len=MAX_STAMP_SEGMENT_LEN)
    req_tag = f"_{sanitize_path_segment(req_id, default='req')}" if req_id else ""
    return _ensure_within(
        report_dir,
        kv_dump_type_dir(report_dir, incident_type=incident_type) / f"report_{safe_stamp}{req_tag}_pid{int(pid)}.json",
    )
