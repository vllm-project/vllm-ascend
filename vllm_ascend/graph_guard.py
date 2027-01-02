#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Graph-safety guard for Python-only custom ops on Ascend.

A Python-only custom op (registered with a Python function as its dispatch
implementation) whose device work does not land on the capture stream is
silently zero-filled during CUDAGraph replay: the Python body only runs once
during graph capture, so kernels it launches outside the capture stream are
never recorded and its in-place output buffer keeps its initialization. See
https://github.com/vllm-project/vllm-ascend/issues/23792.

To make this failure loud instead of silent, ops registered through
:func:`register_python_only_custom_op` are tracked here, and
:func:`verify_python_only_ops_graph_safe` raises at startup when such an op
would be captured into a piecewise graph instead of being an FX split point.
"""

from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op


class PythonOnlyOpsRegistry:
    """Registry of ops registered as Python-only through the guarded helper below."""

    _ops: set[str] = set()

    @classmethod
    def add(cls, op_name: str) -> None:
        cls._ops.add(op_name)

    @classmethod
    def get_ops(cls) -> set[str]:
        return cls._ops


def register_python_only_custom_op(
    op_name: str,
    op_func,
    mutates_args=None,
    fake_impl=None,
    dispatch_key=None,
    target_lib=None,
):
    """Register a Python-only custom op and mark it for the graph-safety check.

    Thin wrapper around ``vllm.utils.torch_utils.direct_register_custom_op``
    (the op is registered under the ``vllm`` namespace unless ``target_lib``
    selects a different library). Use this helper for ops implemented purely
    in Python that cannot be replayed from a captured graph (e.g. host-side
    control flow, stream/event plumbing), so that PIECEWISE compilation fails
    loud at startup instead of silently dropping the op's contribution. Ops
    registered with a native (C++/AscendC) implementation do not need this
    guard.
    """
    direct_register_custom_op(
        op_name,
        op_func,
        mutates_args=mutates_args,
        fake_impl=fake_impl,
        dispatch_key=dispatch_key,
        target_lib=target_lib,
    )
    # Track the effective namespace: a custom target_lib registers the op under
    # its own namespace, so splitting_ops must be matched against that name.
    namespace = target_lib.ns if target_lib is not None else "vllm"
    qualified_name = f"{namespace}::{op_name}"
    PythonOnlyOpsRegistry.add(qualified_name)
    logger.debug("Registered Python-only custom op %s for graph guard.", qualified_name)
    return qualified_name


def verify_python_only_ops_graph_safe(compilation_config) -> None:
    """Fail loud if a guarded Python-only op would be captured into a piecewise graph.

    Called from the PIECEWISE branch of the Ascend platform config check,
    once per process after ``splitting_ops`` is finalized. A Python-only op
    that is not an FX split point gets captured into a graph piece; its
    Python body is not dispatched during replay and its in-place output
    buffer silently keeps its initialization (issue #23792).
    """
    # Imported lazily: importing vllm.config.compilation at module scope
    # creates a circular import while the vllm platform is being resolved.
    from vllm.config.compilation import CompilationMode

    ops = PythonOnlyOpsRegistry.get_ops()
    if not ops:
        return
    if compilation_config.mode != CompilationMode.VLLM_COMPILE:
        return
    graph_mode = compilation_config.cudagraph_mode
    if graph_mode is None or not graph_mode.requires_piecewise_compilation():
        return
    splitting_ops = set(compilation_config.splitting_ops or [])
    unsafe = sorted(ops - splitting_ops)
    if unsafe:
        raise RuntimeError(
            f"Python-only custom ops {unsafe} are not registered as FX split "
            "points and would be captured into a piecewise graph, where their "
            "Python implementation is not dispatched during replay and their "
            "in-place output buffers are silently zero-filled (see "
            "https://github.com/vllm-project/vllm-ascend/issues/23792). Fix "
            "one of three ways: (1) add the op(s) to `compilation_config."
            "splitting_ops` so they run eagerly as split points; (2) provide "
            "a native (C++/AscendC) implementation; or (3) run with "
            "`VLLM_USE_BREAKABLE_CUDAGRAPH=1` so capture breaks to eager."
        )
