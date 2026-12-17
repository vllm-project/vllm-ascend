# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile-only owners for the Qwen4Exp Triton kernels.

Every owner reuses the JITFunction the runtime launches, so a warmup key
compiles exactly the specialization the production launch produces. The
runtime launch path stays untouched: the owners only exist to compile
variants before the first request.
"""

from dataclasses import dataclass
from typing import Any

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    triton_scalar_specialization_rep,
)

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel


class Qwen4ExpJitKernel(AscendTritonJitKernel["Qwen4ExpJitKernel.CompileKey"]):
    """Warm the same JITFunction used at runtime, without real payloads.

    Instances belong to the fixed Qwen4Exp kernel inventory. Only the runner
    registry retains registrations; no request registers new variants.
    """

    @dataclass(frozen=True)
    class CompileKey:
        inputs: tuple[tuple[str, Any], ...]

    def __init__(self, kernel, dynamic_scalars=()):
        self.kernel = kernel
        self.dynamic_scalars = dynamic_scalars
        super().__init__()

    def key_from_launch(self, *args, **kwargs):
        inputs = dict(zip(self.kernel.arg_names, args))
        inputs.update(kwargs)
        for name, value in inputs.items():
            if isinstance(value, TritonWarmupTensor):
                # Pointer dtype and alignment specialize Triton; the shape is
                # expressed by the explicit scalar launch arguments instead.
                inputs[name] = TritonWarmupTensor(value.dtype, aligned=value.aligned)
            # The Qwen4Exp kernels spell their constexpr parameters in
            # uppercase; every other integer is a runtime scalar.
            elif type(value) is int and not name.isupper():
                representative = triton_scalar_specialization_rep(value)
                if name in self.dynamic_scalars:
                    # do_not_specialize keeps the integer type, not the
                    # exact-one or divisibility classes.
                    representative = 2 if representative < (1 << 31) else (1 << 31) + 1
                inputs[name] = representative
        return self.CompileKey(tuple(inputs.items()))

    def get_warmup_keys(self, keys):
        return list(keys)

    def warmup_inputs(self, compile_key):
        return {"launch_kwargs": dict(compile_key.inputs)}

    def __call__(self, launch_kwargs):
        # AscendTritonJitKernel.compile sets _warming, so the launch calls the
        # native kernel.warmup(grid=(1,)) and never executes the kernel.
        return self.launch(((1,), launch_kwargs), {})
