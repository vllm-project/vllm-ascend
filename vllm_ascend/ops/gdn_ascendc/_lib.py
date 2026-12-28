# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def load_ops():
    """Only enable the pair for an explicit local build on Ascend 950."""
    from vllm_ascend.device.device_config import is_950

    if not is_950():
        return None
    root = Path(__file__).parent
    paths = [root / f"libgdn_{op}.so" for op in ("verify", "commit")]
    if not all(p.is_file() for p in paths):
        return None
    # Fail at load time on an incompatible explicit build, before any cache mutation.
    verify = ctypes.CDLL(str(paths[0])).gdn_recoverssm_verify_launch
    commit = ctypes.CDLL(str(paths[1])).gdn_recoverssm_commit_launch
    ptr, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    verify.argtypes = [ptr] * 13 + [i32, i64, i64, i32, ptr] + [i32] * 12
    commit.argtypes = [ptr] * 5 + [i64] * 2 + [i32] * 3
    verify.restype = commit.restype = None
    return verify, commit
