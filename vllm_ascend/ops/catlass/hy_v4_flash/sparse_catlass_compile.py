# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serialize CATLASS cache misses across workers sharing a filesystem."""

import fcntl
import os
import tempfile
from pathlib import Path


def compile_kernel(compiler, *args, **kwargs):
    # CATLASS 2.3.0 compiles through shared, subsequently removed LLVM files.
    # Lock only cache misses; graph replay and cached executors never enter here.
    # Per-user locking also protects bitcode templates shared by different kernels.
    lock_path = Path(tempfile.gettempdir()) / f"vllm-ascend-catlass-{os.getuid()}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            return compiler(*args, **kwargs)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
