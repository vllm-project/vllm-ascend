# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Serialize cold CATLASS compilation across local PCP workers."""

import os
import time

import catlass.tla as tla
from catlass.execution import compile_option_for_launch, compile_option_from_kwargs
from filelock import FileLock
from vllm.logger import init_logger


def compile_kernel(kernel, *args, options):
    logger = init_logger(__name__)
    name = getattr(kernel, "__name__", type(kernel).__name__)
    started = time.perf_counter()
    logger.info("CATLASS_QLI_COMPILE_START pid=%d kernel=%s", os.getpid(), name)
    compile_options = compile_option_for_launch(compile_option_from_kwargs({"options": options}))
    compile_options.cache_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(compile_options.cache_dir / "vllm-ascend-qli.lock")):
        artifact = tla.compile(kernel, *args, options=options)
    logger.info(
        "CATLASS_QLI_COMPILE_END pid=%d kernel=%s elapsed_s=%.6f", os.getpid(), name, time.perf_counter() - started
    )
    return artifact
