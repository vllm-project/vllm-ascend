#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Patch CANN ascendc_library auto-generated host_stub.cpp for graph-safe launches.

Transformations applied (idempotent and fail-closed):
1. Strip per-launch AllocAscendMemDevice / FreeAscendMemDevice declarations and calls,
   setting ``__ascendc_args.__ascendc_overflow = nullptr;`` (unused in Release builds),
   so ACLGraph capture never invokes device malloc/free during kernel enqueue.
2. Change the null-handle guard in ``launch_and_profiling_*`` from ``return 0;`` to
   ``return 1;`` so a missing/incompatible binary never fails silently.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_ALLOC_DECL_RE = re.compile(
    r"^[ \t]*uint32_t[ \t]+AllocAscendMemDevice\(void[ \t]*\*\*[ \t]*devMem,[ \t]*uint64_t[ \t]+size\);[ \t]*\n",
    re.MULTILINE,
)
_FREE_DECL_RE = re.compile(
    r"^[ \t]*uint32_t[ \t]+FreeAscendMemDevice\(void[ \t]*\*[ \t]*devMem\);[ \t]*\n",
    re.MULTILINE,
)
_ALLOC_CALL_RE = re.compile(
    r"([ \t]*)AllocAscendMemDevice\(&\(__ascendc_args\.__ascendc_overflow\),[ \t]*__ascendc_overflow_status_size\);"
)
_FREE_CALL_RE = re.compile(
    r"^[ \t]*FreeAscendMemDevice\(__ascendc_args\.__ascendc_overflow\);[ \t]*\n",
    re.MULTILINE,
)
_NULL_GUARD_HEADER_RE = re.compile(r"\bif\s*\(\s*g_kernel_handle(?:_aiv)?\s*==\s*nullptr\s*\)")
_NULL_GUARD_BLOCK_RE = re.compile(
    r"(if\s*\(\s*g_kernel_handle(?:_aiv)?\s*==\s*nullptr\s*\)\s*\{)([^{}]*)(\})",
    re.DOTALL,
)
_LAUNCH_FN_DEF_RE = re.compile(r"\buint32_t\s+launch_and_profiling_\w+\s*\(")
_CPP_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_RETURN_ZERO_RE = re.compile(r"\breturn\s+0\s*;")
_RETURN_NONZERO_RE = re.compile(r"\breturn\s+(?:0[xX][0-9a-fA-F]*[1-9a-fA-F][0-9a-fA-F]*|-?[1-9][0-9]*)\s*;")


def _patch_null_guard_blocks(src: str, path: Path) -> str:
    headers = list(_NULL_GUARD_HEADER_RE.finditer(_CPP_COMMENT_RE.sub("", src)))
    matches = list(_NULL_GUARD_BLOCK_RE.finditer(src))
    if not headers or len(matches) != len(headers):
        raise RuntimeError(f"Missing or unrecognized kernel null-handle guard in {path}")

    def _patch_block(match: re.Match[str]) -> str:
        header, body, footer = match.group(1), match.group(2), match.group(3)
        # Rewrite return 0; outside comments, preserving comments and log statements intact.
        parts: list[str] = []
        pos = 0
        for cm in _CPP_COMMENT_RE.finditer(body):
            parts.append(_RETURN_ZERO_RE.sub("return 1;", body[pos : cm.start()]))
            parts.append(cm.group(0))
            pos = cm.end()
        parts.append(_RETURN_ZERO_RE.sub("return 1;", body[pos:]))
        patched_body = "".join(parts)
        stripped = _CPP_COMMENT_RE.sub("", patched_body)
        if _RETURN_ZERO_RE.search(stripped) or not _RETURN_NONZERO_RE.search(stripped):
            raise RuntimeError(f"Unrecognized null-handle guard body in {path}")
        return f"{header}{patched_body}{footer}"

    return _NULL_GUARD_BLOCK_RE.sub(_patch_block, src)


def patch_host_stub(path: Path) -> None:
    raw = path.read_text(encoding="utf-8")
    src = raw.replace("\r\n", "\n")

    # 1. Strip AllocAscendMemDevice / FreeAscendMemDevice declarations and calls (idempotent).
    src = _ALLOC_DECL_RE.sub("", src)
    src = _FREE_DECL_RE.sub("", src)
    if "__ascendc_args.__ascendc_overflow = nullptr;" not in src:
        src, n_alloc = _ALLOC_CALL_RE.subn(r"\1__ascendc_args.__ascendc_overflow = nullptr;", src)
        if n_alloc < 1:
            raise RuntimeError(f"Missing AllocAscendMemDevice call in {path}")
    src = _FREE_CALL_RE.sub("", src)

    # 2. Enforce non-zero return in every null-handle guard block (idempotent and comment-safe).
    src = _patch_null_guard_blocks(src, path)

    # Fail-closed postconditions.
    if "AllocAscendMemDevice" in src or "FreeAscendMemDevice" in src:
        raise RuntimeError(f"Device alloc/free references remain in {path}")
    if "__ascendc_args.__ascendc_overflow = nullptr;" not in src:
        raise RuntimeError(f"Missing null overflow assignment in {path}")
    stripped_src = _CPP_COMMENT_RE.sub("", src)
    guard_headers = list(_NULL_GUARD_HEADER_RE.finditer(stripped_src))
    guard_blocks = list(_NULL_GUARD_BLOCK_RE.finditer(src))
    launch_fns = list(_LAUNCH_FN_DEF_RE.finditer(stripped_src))
    if not guard_headers or len(guard_blocks) != len(guard_headers):
        raise RuntimeError(f"Null-handle guard count postcondition failed in {path}")
    if launch_fns and len(guard_blocks) < len(launch_fns):
        raise RuntimeError(
            f"Expected at least {len(launch_fns)} null-handle guards for launch_and_profiling_* in {path}, "
            f"found {len(guard_blocks)}"
        )
    for m in guard_blocks:
        stripped = _CPP_COMMENT_RE.sub("", m.group(2))
        if _RETURN_ZERO_RE.search(stripped) or not _RETURN_NONZERO_RE.search(stripped):
            raise RuntimeError(f"Null-handle guard postcondition failed in {path}")

    if src != raw:
        path.write_text(src, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Patch ascendc_library generated host_stub.cpp")
    parser.add_argument("host_stub", type=Path, help="Path to generated host_stub.cpp")
    args = parser.parse_args(argv)
    patch_host_stub(args.host_stub)
    return 0


if __name__ == "__main__":
    sys.exit(main())
