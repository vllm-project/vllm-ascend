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
from functools import cache, wraps
from types import MethodType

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
        return torch.ops.batch_invariant_ops.npu_reduce_sum_batch_invariant(x, dim, keepdim)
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

    # Preserve the existing registration set when Triton is available.
    if HAS_TRITON:
        _batch_invariant_LIB.impl("aten::addmm", addmm_batch_invariant, "NPU")
        _batch_invariant_LIB.impl("aten::bmm", bmm_batch_invariant, "NPU")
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
    if envs.VLLM_BATCH_INVARIANT:
        if HAS_TRITON or HAS_ASCENDC_BATCH_INVARIANT:
            logger.info(
                "Enabling batch-invariant mode for vLLM on Ascend NPU.",
            )
            override_envs_for_invariance()
            enable_batch_invariant_mode()
        else:
            logger.warning(
                "Batch-invariant mode requested but Triton or AscendC batch-invariant "
                "ops is not available.skipping batch-invariant initialization."
            )


def _supports_qwen4_bi(config) -> bool:
    """Keep QSA and GDN on the same scheduling-independent path."""
    from vllm_ascend.device.device_config import is_950

    if not is_950():
        return False
    model = config.model_config
    return (
        "Qwen4MoeForConditionalGeneration" in (model.hf_config.architectures or ())
        and model.hf_text_config.num_hidden_layers == 40
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and config.cache_config.cache_dtype in ("auto", "bfloat16")
        and config.speculative_config is None
        and config.parallel_config.prefill_context_parallel_size == 1
        and config.parallel_config.decode_context_parallel_size == 1
        and config.attention_config.hisparse_config is None
    )


@cache
def _bi_cache_backend(base):
    """Keep a stable backend class per cache layout without patching the base."""

    class BatchInvariantCacheBackend(base):
        @classmethod
        def supports_batch_invariance(cls) -> bool:
            return True

    # vLLM groups cache backends by qualified name as well as by cache spec.
    BatchInvariantCacheBackend.__name__ = f"BatchInvariant{base.__name__}"
    BatchInvariantCacheBackend.__qualname__ = BatchInvariantCacheBackend.__name__
    return BatchInvariantCacheBackend


def _index_backend(layer):
    from vllm_ascend.models.qwen4_exp import qsa

    # Preserve compressed-key page negotiation which happens after __init__.
    backend = type(layer).get_attn_backend(layer)
    if backend in (qsa.QSAIndexerBackend, qsa.AscendQSACompressedKeyBackend):
        return _bi_cache_backend(backend)
    return backend


def _ple_backend(layer):
    from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend

    return _bi_cache_backend(AscendPLEBackend)


def _install_qwen4_ops(model, config):
    if not _supports_qwen4_bi(config):
        return

    from vllm_ascend.models.qwen4_exp import ple, qsa
    from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual
    from vllm_ascend.ops.batch_invariant.gbsa import BatchInvariantQSABackend, dispatch_qsa
    from vllm_ascend.ops.batch_invariant.gdn import prefill_core

    # Some vLLM versions patch the upstream GDN class in place. Use the
    # decoder's actual attention owner rather than testing its subclass.
    for block in model.layers[model.start_layer : model.end_layer]:
        if hasattr(block, "linear_attn"):
            layer = block.linear_attn
            if getattr(layer, "_ascend_internal_checkpoint_enabled", False):
                raise ValueError("Qwen4 batch invariance requires gdn_internal_prefill_checkpoints=False")
            layer._forward_core = MethodType(prefill_core, layer)
    for layer in model.modules():
        if isinstance(layer, qsa.AscendQwen4ExpQSAAttention):
            if layer.qsa_kv_format is not qsa.QSAKVCacheFormat.BF16:
                raise ValueError("Qwen4 batch invariance requires BF16 QSA cache pages")
            layer.attn_backend = BatchInvariantQSABackend
            layer.impl._dispatch_qsa = MethodType(dispatch_qsa, layer.impl)
            for cache in (layer.indexer.raw_key_cache, layer.indexer.compressed_key_cache):
                cache.get_attn_backend = MethodType(_index_backend, cache)
        elif isinstance(layer, ple.Qwen4ExpPLELayer):
            layer.get_attn_backend = MethodType(_ple_backend, layer)
        elif isinstance(layer, AscendTextGatedResidual):
            # Both mix and combine must use upstream injection logits.
            layer._textgr_enabled = False


_MODEL_OPS = {"qwen4": _install_qwen4_ops}


def batch_invariant(model_name: str):
    """Select model-specific operators once, before the first forward.

    The disabled path returns the exact original constructor. No per-token
    checks or model-specific operator imports are needed on that path.
    """
    install = _MODEL_OPS[model_name]

    def decorate(init):
        if not envs.VLLM_BATCH_INVARIANT:
            return init

        @wraps(init)
        def initialize(self, *, vllm_config, **kwargs):
            init(self, vllm_config=vllm_config, **kwargs)
            install(self, vllm_config)

        return initialize

    return decorate
