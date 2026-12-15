# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from collections.abc import Callable
from functools import wraps
from typing import Concatenate, ParamSpec

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CreateForwardFn, CudaGraphManager

from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.aclgraph_utils import AscendGraphManagerMixin

P = ParamSpec("P")


def _wrap_capture(
    capture: Callable[Concatenate[CudaGraphManager, CreateForwardFn, P], None],
) -> Callable[Concatenate[CudaGraphManager, CreateForwardFn, P], None]:
    @wraps(capture)
    def capture_with_static_kernels(
        self: CudaGraphManager, create_forward_fn: CreateForwardFn, *args: P.args, **kwargs: P.kwargs
    ) -> None:
        if not isinstance(self, AscendGraphManagerMixin):
            return capture(self, create_forward_fn, *args, **kwargs)

        def create_prepared_forward(desc: BatchExecutionDescriptor, warmup: bool) -> Callable[[CUDAGraphMode], None]:
            forward_fn = create_forward_fn(desc, warmup=warmup)
            if not warmup:
                return forward_fn

            def forward(mode: CUDAGraphMode) -> None:
                if mode == CUDAGraphMode.NONE:
                    self._warmup_for_capture(forward_fn)
                else:
                    forward_fn(mode)

            return forward

        return capture(self, create_prepared_forward, *args, **kwargs)

    return capture_with_static_kernels


if vllm_version_is("0.34.0"):
    CudaGraphManager.capture = _wrap_capture(CudaGraphManager.capture)
