# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compile or fast-load CATLASS QLI kernels with per-signature locking."""

from vllm_ascend.ops.catlass.compile_cache import compile_catlass_kernel


def compile_kernel(kernel, *args, options):
    return compile_catlass_kernel(kernel, *args, options=options, log_prefix="CATLASS_QLI")
