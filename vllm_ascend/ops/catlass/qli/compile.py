# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Serialize cold CATLASS compilation across local PCP workers."""

import catlass.tla as tla
from catlass.execution import compile_option_for_launch, compile_option_from_kwargs
from filelock import FileLock


def compile_kernel(kernel, *args, options):
    compile_options = compile_option_for_launch(compile_option_from_kwargs({"options": options}))
    compile_options.cache_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(compile_options.cache_dir / "vllm-ascend-qli.lock")):
        return tla.compile(kernel, *args, options=options)
