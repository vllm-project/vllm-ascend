# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/batch_invariant.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
import os
from importlib import import_module
from inspect import Parameter, signature
from types import MappingProxyType

import torch
import torch_npu
import vllm.envs as envs
from vllm.logger import logger
from vllm.triton_utils import HAS_TRITON

# in case recursive call in reduce_sum.
torch_sum = torch.sum


if HAS_TRITON:
    from vllm_ascend.ops.batch_invariant.softmax import softmax_batch_invariant
    from vllm_ascend.ops.batch_invariant.triton.matmul import (
        addmm_batch_invariant,
        bmm_batch_invariant,
        linear_batch_invariant,
        matmul_batch_invariant,
        mm_batch_invariant,
    )
    from vllm_ascend.ops.batch_invariant.triton.mean import mean_batch_invariant


try:
    import batch_invariant_ops  # type: ignore[import-not-found] # noqa

    HAS_ASCENDC_BATCH_INVARIANT = True
    # Workspace query of the batch-invariant FIA kernel. Resolved together with the
    # package so that builds without it (older batch_invariant_ops) keep working.
    _BI_FIA_MAX_WORKSPACE = getattr(
        batch_invariant_ops,
        "_npu_fused_infer_attention_score_batch_invariant_get_max_workspace",
        None,
    )
except ImportError:
    HAS_ASCENDC_BATCH_INVARIANT = False
    _BI_FIA_MAX_WORKSPACE = None


def _missing_bi_fia_workspace_query(*args, **kwargs):
    """Stand-in for the BI FIA workspace query on older batch_invariant_ops builds.

    Binding it keeps initialization working, because the query is only reached from graph
    capture, and makes a captured FIA fail loudly instead of silently sizing the workspace
    with the non-batch-invariant query.
    """
    raise RuntimeError(
        "Batch-invariant FIA graph capture requires "
        "_npu_fused_infer_attention_score_batch_invariant_get_max_workspace, which is not "
        "available in the installed batch_invariant_ops package. Upgrade batch_invariant_ops, "
        "or keep FIA out of the graph: eager or pure PIECEWISE decoding alone is not enough, "
        "because multimodal encoder attention is captured by cudagraph_mm_encoder, which is "
        "independent of cudagraph_mode, so set cudagraph_mm_encoder=False as well."
    )


def add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
):
    """AclnnAddRmsNorm can't ensure batch invariant,
    so we need to split it into add and rms_norm.
    """
    x_ = x + residual
    residual_ = x_
    x_, _ = torch_npu.npu_rms_norm(x_, weight, eps)
    return x_, None, residual_


_SUPPORTED_DTYPES = (torch.float16, torch.float32, torch.bfloat16)


def reduce_sum(
    x: torch.Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    *,
    axis: int | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """npu_reduce_sum_batch_invariant requires dim to be specified, but torch.sum
    doesn't require it, so we set dim to -1 by default if dim is None and x.dim()==1.

    Mirrors ``torch.Tensor.sum``, which also accepts the NumPy-style ``axis``
    alias and an output ``dtype``. ``axis`` is mapped to ``dim`` and ``dtype``
    forces the native fallback so the returned type keeps the caller's intent.
    """
    if axis is not None:
        if dim is not None:
            raise TypeError("reduce_sum() received both 'dim' and 'axis'")
        dim = axis
    dim = -1 if dim is None and x.dim() == 1 else dim
    # aclnnReduceSumBatchInvariant only supports reducing the last dimension and
    # raises AclNN_Parameter_Error(EZ1001, "Provided dim only support last dim")
    # for any other dim. The last dim can only be spelled as -1 or x.dim() - 1, so
    # only those take the batch-invariant path, and the caller's dim is forwarded
    # unchanged. Everything else (non-last-dim, tuple dim, full reduction when dim
    # is None, CPU tensors, unsupported dtypes, explicit dtype) falls back to the
    # saved native torch.sum.
    if dtype is None and x.device.type == "npu" and (dim == -1 or dim == x.dim() - 1) and x.dtype in _SUPPORTED_DTYPES:
        # ReduceSum expects int[] instead of int in the PyTorch 2.13 extension.
        # Use the package-provided Python wrapper for compatibility with both parameter types.
        return batch_invariant_ops.npu_reduce_sum_batch_invariant(x, dim, keepdim)
    if dtype is None:
        return torch_sum(x, dim, keepdim)
    return torch_sum(x, dim, keepdim, dtype=dtype)


def override_envs_for_invariance():
    from vllm_ascend.ascend_config import get_ascend_config

    ascend_config = get_ascend_config()
    ascend_config.weight_nz_mode = 0

    os.environ["HCCL_DETERMINISTIC"] = "strict"
    os.environ["LCCL_DETERMINISTIC"] = "1"

    # NOTE: To enable the batch invariance calculation of operators:
    # 1) The strict environment requirement for ensuring batch invariance of operators
    # with deterministic level 3 is that torch-npu must be 2.10.0.post7 or later and CANN
    # must be 9.2.0 or later (The current main branch already meets this requirement.).
    # 2) Do not use `torch.use_deterministic_algorithms` after `torch_npu.npu.set_deterministic_level`.
    # Otherwise, unknown errors may occur. This is mentioned in the `set_deterministic_level` API.
    torch_npu.npu.set_deterministic_level(3)

    logger.debug(
        "Batch-invariant env override: weight_nz_mode=0, HCCL_DETERMINISTIC=strict, "
        "LCCL_DETERMINISTIC=1, deterministic_level=3",
    )


_batch_invariant_LIB = None


def enable_batch_invariant_mode():
    global _batch_invariant_LIB
    _batch_invariant_LIB = torch.library.Library("aten", "IMPL")
    logger.debug(
        "Batch-invariant op registration: Triton=%s, AscendC=%s",
        HAS_TRITON,
        HAS_ASCENDC_BATCH_INVARIANT,
    )

    # patch npu_add_rms_norm to ensure batch invariance.
    torch_npu.npu_add_rms_norm = add_rms_norm

    # Register operators only implemented in triton.
    if HAS_TRITON:
        _batch_invariant_LIB.impl("aten::addmm", addmm_batch_invariant, "NPU")
        _batch_invariant_LIB.impl("aten::bmm", bmm_batch_invariant, "NPU")
        _batch_invariant_LIB.impl("aten::mean.dim", mean_batch_invariant, "NPU")
        _batch_invariant_LIB.impl("aten::softmax", softmax_batch_invariant, "NPU")
        _batch_invariant_LIB.impl("aten::_softmax", softmax_batch_invariant, "NPU")

    # Register operators implemented in Ascend batch-invariant ops in priority.
    if HAS_ASCENDC_BATCH_INVARIANT:
        _batch_invariant_LIB.impl("aten::mm", torch.ops.batch_invariant_ops.npu_mm_batch_invariant, "NPU")
        _batch_invariant_LIB.impl("aten::matmul", torch.ops.batch_invariant_ops.npu_matmul_batch_invariant, "NPU")
        # torch_npu.npu_fused_infer_attention_score is a function of torch_npu, not a torch.ops.Operator,
        # so we need to patch it directly.
        torch_npu.npu_fused_infer_attention_score = (
            torch.ops.batch_invariant_ops.npu_fused_infer_attention_score_batch_invariant
        )
        # full_graph_fia() sizes the FIA workspace with this query and then registers the task
        # for the batch-invariant kernel above, so both must come from the same kernel. The
        # non-BI query under-reports and capture fails with EZ1010 (A3 on CANN 9.2.0:
        # 235,274,240 B vs 820,904,960 B required; Ascend 950: 203,456,512 B vs 487,327,744 B).
        torch_npu._npu_fused_infer_attention_score_get_max_workspace = (
            _BI_FIA_MAX_WORKSPACE if _BI_FIA_MAX_WORKSPACE is not None else _missing_bi_fia_workspace_query
        )
        # torch.sum can't be replaced by dispatch logic, so we patch it directly.
        torch.sum = reduce_sum
        # Tensor.sum uses the same batch-invariant reduce_sum implementation.
        torch.Tensor.sum = reduce_sum

    # register triton implementations if ascendc is not available.
    elif HAS_TRITON:
        _batch_invariant_LIB.impl("aten::mm", mm_batch_invariant, "NPU")
        _batch_invariant_LIB.impl("aten::matmul", matmul_batch_invariant, "NPU")

        # linear call matmul internally, so register linear only when ascendc
        # is not available. it will get better performance with ascendc.
        _batch_invariant_LIB.impl("aten::linear", linear_batch_invariant, "NPU")


def init_batch_invariance():
    """
    Initialize batch-invariant mode for vLLM on Ascend NPU.

    This function:
    1. Sets environment variables for deterministic computation
    2. Registers batch-invariant implementations for torch operators
    3. Enables batch-invariant flash attention

    Call this function early in your application, or set VLLM_BATCH_INVARIANT=1
    environment variable to enable automatically.
    """
    if not envs.VLLM_BATCH_INVARIANT:
        return
    if not (HAS_TRITON or HAS_ASCENDC_BATCH_INVARIANT):
        raise RuntimeError("Batch invariance requires Triton or AscendC batch-invariant operators")
    logger.info("Enabling batch-invariant mode for vLLM on Ascend NPU.")
    override_envs_for_invariance()
    enable_batch_invariant_mode()


def bind_batch_invariant(provider: str, **native):
    """Resolve a complete group once, before publishing any replacement.

    Each provider exposes register(use_batch_invariant_impl). A provider
    imports only the implementations for its own group. Neither the provider
    nor this resolver writes to the caller's globals or wraps forward.
    """
    if not envs.VLLM_BATCH_INVARIANT:
        return MappingProxyType(native)

    selected = {}

    def use_batch_invariant_impl(name: str):
        def register(impl):
            if name not in native:
                raise KeyError(f"Unexpected batch-invariant implementation: {name}")
            if name in selected:
                raise ValueError(f"Duplicate batch-invariant implementation: {name}")
            _check_binding(name, native[name], impl)
            selected[name] = impl
            return impl

        return register

    import_module(provider).register(use_batch_invariant_impl)
    missing = native.keys() - selected.keys()
    if missing:
        raise ValueError(f"Missing batch-invariant implementations: {sorted(missing)}")
    return MappingProxyType(selected.copy())


def _check_binding(name, native, impl):
    """Check layer identity or the public Python call contract at binding time."""
    if isinstance(native, type):
        if not isinstance(impl, type) or not issubclass(impl, native):
            raise TypeError(f"{name} requires a subclass of {native.__name__}")
        return
    original = signature(native).parameters
    replacement = signature(impl).parameters
    expected = [(p.name, p.kind, p.default) for p in original.values()]
    # Internal tuning options may add optional keyword-only arguments.
    actual = [
        (p.name, p.kind, p.default)
        for p in replacement.values()
        if p.name in original or p.kind != Parameter.KEYWORD_ONLY or p.default is Parameter.empty
    ]
    if actual != expected:
        raise TypeError(f"Incompatible batch-invariant call signature for {name}")
