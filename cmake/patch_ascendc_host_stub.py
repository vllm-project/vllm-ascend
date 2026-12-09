#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Patch CANN ascendc_library auto-generated host_stub.cpp for graph-safe launches.

Transformations applied (idempotent and fail-closed):
1. Strip per-launch AllocAscendMemDevice / FreeAscendMemDevice declarations and calls,
   setting `__ascendc_args.__ascendc_overflow = nullptr;` (unused in Release builds),
   so ACLGraph capture never invokes device malloc/free during kernel enqueue.
2. Change the null-handle guard in `launch_and_profiling_*` from `return 0;` to
   `return 1;` so a missing/incompatible binary never fails silently.
3. Optional `--schem-mode-1` (for mixed AIC/AIV kernels): prepend `#include <acl/acl_rt.h>`,
   strip the legacy `LaunchAscendKernel` declaration, and replace `LaunchAscendKernel(...)`
   with `aclrtBinaryGetFunctionByEntry` + `aclrtLaunchKernelWithHostArgs` passing
   `ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE` (`schemMode = 1`).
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
_LAUNCH_DECL_RE = re.compile(
    r"^[ \t]*uint32_t[ \t]+LaunchAscendKernel\([^;]*\);[ \t]*\n",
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

_LAUNCH_CALL_RE = re.compile(
    r"uint32_t[ \t]+ret[ \t]*=[ \t]*LaunchAscendKernel\("
    r"(g_kernel_handle(?:_aiv)?),[ \t]*func_key,[ \t]*numBlocks,[ \t]*args,[ \t]*size,[ \t]*stream\);"
)

_SCHEM_MODE_1_RE = re.compile(
    r"\b(\w+)\.id\s*=\s*ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE\s*;\s*"
    r"\1\.value\.schemMode\s*=\s*1\s*;"
)

_SCHEM_MODE_1_TEMPLATE = """aclrtFuncHandle __glm5next_func_hdl = nullptr;
    aclError __glm5next_acl_err = aclrtBinaryGetFunctionByEntry(
        static_cast<aclrtBinHandle>({handle}), func_key, &__glm5next_func_hdl);
    uint32_t ret = static_cast<uint32_t>(__glm5next_acl_err);
    if (__glm5next_acl_err == ACL_ERROR_NONE) {{
        aclrtLaunchKernelAttr __glm5next_sched_attr{{}};
        __glm5next_sched_attr.id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
        __glm5next_sched_attr.value.schemMode = 1;
        aclrtLaunchKernelCfg __glm5next_cfg{{&__glm5next_sched_attr, 1}};
        __glm5next_acl_err = aclrtLaunchKernelWithHostArgs(
            __glm5next_func_hdl, numBlocks, static_cast<aclrtStream>(stream),
            &__glm5next_cfg, args, static_cast<size_t>(size), nullptr, 0);
        ret = static_cast<uint32_t>(__glm5next_acl_err);
    }}"""


def _patch_null_guard_blocks(src: str, path: Path) -> str:
    stripped_src = _CPP_COMMENT_RE.sub("", src)
    headers = list(_NULL_GUARD_HEADER_RE.finditer(stripped_src))
    matches = list(_NULL_GUARD_BLOCK_RE.finditer(src))
    if not headers or len(matches) != len(headers):
        raise RuntimeError(f"Missing or unrecognized kernel null-handle guard in {path}")
    launch_fns = list(_LAUNCH_FN_DEF_RE.finditer(stripped_src))
    if launch_fns and len(matches) < len(launch_fns):
        raise RuntimeError(
            f"Expected at least {len(launch_fns)} null-handle guards for launch_and_profiling_* in {path}, "
            f"found {len(matches)}"
        )

    def _patch_block(match: re.Match[str]) -> str:
        header, body, footer = match.group(1), match.group(2), match.group(3)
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


def patch_host_stub(path: Path, *, schem_mode_1: bool = False) -> None:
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

    # Fail-closed postconditions for alloc/free removal (null-handle guards verified in _patch_null_guard_blocks).
    if "AllocAscendMemDevice" in src or "FreeAscendMemDevice" in src:
        raise RuntimeError(f"Device alloc/free references remain in {path}")
    if "__ascendc_args.__ascendc_overflow = nullptr;" not in src:
        raise RuntimeError(f"Missing null overflow assignment in {path}")

    if schem_mode_1:
        include = "#include <acl/acl_rt.h>"
        if include not in src:
            src = include + "\n" + src
        src = _LAUNCH_DECL_RE.sub("", src)
        src = _LAUNCH_CALL_RE.sub(lambda match: _SCHEM_MODE_1_TEMPLATE.format(handle=match[1]), src)
        code = _CPP_COMMENT_RE.sub("", src)
        launches = code.count("aclrtLaunchKernelWithHostArgs(")
        if (
            "LaunchAscendKernel(" in code
            or not launches
            or code.count("ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE") != launches
            or len(_SCHEM_MODE_1_RE.findall(code)) != launches
        ):
            raise RuntimeError(f"Unrecognized mixed-core launch in {path}")

    if src != raw:
        path.write_text(src, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Patch ascendc_library generated host_stub.cpp")
    parser.add_argument("host_stub", type=Path, help="Path to generated host_stub.cpp")
    parser.add_argument("--schem-mode-1", action="store_true", help="Enable mixed-core batch scheduling")
    args = parser.parse_args(argv)
    patch_host_stub(args.host_stub, schem_mode_1=args.schem_mode_1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
