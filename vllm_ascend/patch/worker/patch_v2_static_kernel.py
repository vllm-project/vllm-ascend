# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from collections.abc import Callable
from functools import wraps

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config


def _wrap_end_segment(
    end_segment: Callable[[BreakableCUDAGraphCapture], None],
) -> Callable[[BreakableCUDAGraphCapture], None]:
    @wraps(end_segment)
    def end_segment_with_super_kernel(self: BreakableCUDAGraphCapture) -> None:
        graph = self._current_graph if self._capturing else None
        end_segment(self)
        # TODO: Use sys.exception() once our minimum Python version matches upstream (3.11+).
        if graph is not None and sys.exc_info()[1] is None:
            if get_ascend_config().ascend_compilation_config.enable_super_kernel:
                graph.super_kernel_optimize(optimize_options={"dcci_after_kernel_end": [".*"]})
                logger.info_once("Super kernel optimization is enabled for Breakable ACL graph segments.")

    return end_segment_with_super_kernel


BreakableCUDAGraphCapture._end_segment = _wrap_end_segment(BreakableCUDAGraphCapture._end_segment)
