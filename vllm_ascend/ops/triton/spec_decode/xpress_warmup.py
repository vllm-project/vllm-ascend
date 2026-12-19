# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Share XPress launch arguments between JIT warmup and execution."""

from typing import Any

from vllm.model_executor.warmup.jit_warmup import kernel_launcher

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel


class XPressJitKernel(AscendTritonJitKernel[tuple[Any, ...]]):
    bind_launch_inputs = False

    def __init__(self, kernel, **options):
        self.kernel = kernel
        self.options = options
        super().__init__()

    def get_warmup_keys(self, cases):
        # Expand device-dependent layouts only when the worker runs warmup.
        return list(cases() if callable(cases) else cases)

    def warmup_inputs(self, compile_key):
        return {"args": compile_key}

    @kernel_launcher
    def __call__(self, args, grid=(1,)):
        kwargs = dict(zip(self._kernel_arg_names, args, strict=True))
        return grid, kwargs | self.options
