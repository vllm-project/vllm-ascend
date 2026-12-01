# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Dtype-aware RMSNorm dispatch for vLLM-Ascend.

The default ``auto`` policy keeps the upstream FP16/BF16 fused operator
(``torch_npu.npu_rms_norm``) untouched and routes FP32 activations to the
custom ``npu_rms_norm_cast`` fast path.  ``VLLM_ASCEND_RMSNORM_PATH`` can
override it:

* ``auto``   -- FP32 uses the custom op; FP16/BF16 use the fused NPU operator.
* ``native`` -- every dtype uses the fused NPU operator (rollback/kill switch).
* ``custom`` -- every dtype uses the custom operator (for validation; the FP32
  fast path is the supported configuration).

``fp32`` and ``fp16`` are accepted as aliases of ``custom`` and ``native``
respectively.  Invalid values fail loudly instead of silently changing the
numerical path.
"""

from __future__ import annotations

import torch

import vllm_ascend.envs as envs_ascend

PATH_AUTO = "auto"
PATH_NATIVE = "native"
PATH_CUSTOM = "custom"
VALID_PATHS = (PATH_AUTO, PATH_NATIVE, PATH_CUSTOM)
ENV_NAME = "VLLM_ASCEND_RMSNORM_PATH"

_ALIASES = {"fp32": PATH_CUSTOM, "fp16": PATH_NATIVE}


def rms_norm_path() -> str:
    """Return the effective RMSNorm path policy.

    An empty value is treated as unset so ``export VAR=`` cannot break
    inference.  Reading the registered ``VLLM_ASCEND_RMSNORM_PATH`` through
    ``vllm_ascend.envs`` keeps a single source of truth; the envs-side
    ``or`` chain preserves the empty-means-unset contract.
    """
    raw = getattr(envs_ascend, ENV_NAME, PATH_AUTO)
    mode = _ALIASES.get(raw.strip().lower(), raw.strip().lower())
    if mode not in VALID_PATHS:
        raise ValueError(f"Invalid {ENV_NAME}={raw!r}; expected one of {', '.join(VALID_PATHS)} (aliases: fp32, fp16)")
    return mode


def use_custom_rms_norm(x: torch.Tensor) -> bool:
    """Whether ``x`` should enter the custom RMSNormCast operator."""
    mode = rms_norm_path()
    if mode == PATH_NATIVE:
        return False
    if mode == PATH_CUSTOM:
        return True
    # auto: the patch only changes FP32; low precision stays on the fused op.
    return x.dtype == torch.float32


def _custom_op():
    """Return the registered custom op, or ``None`` on an older wheel."""
    namespace = getattr(torch.ops, "_C_ascend", None)
    if namespace is None:
        return None
    return getattr(namespace, "npu_rms_norm_cast", None)


def native_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Upstream fused RMSNorm, used for FP16/BF16 and as a fallback.

    ``torch_npu`` is imported lazily so CPU-only unit tests can import this
    module and patch ``sys.modules["torch_npu"]`` without an NPU runtime.
    """
    import torch_npu  # lazy: see docstring

    return torch_npu.npu_rms_norm(x, weight, eps)[0]


def rms_norm_cast_pair(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Custom-op ``(y, y_fp32)`` outputs, or ``None`` when policy disables it.

    FP32 uses correctly-rounded rsqrt with a single output buffer; low
    precision keeps the legacy operator semantics so the existing fused
    FP16/BF16 path remains numerically unchanged when explicitly selected.
    """
    if not use_custom_rms_norm(x):
        return None
    op = _custom_op()
    if op is None:
        return None
    if x.dtype == torch.float32:
        # write_y_fp32=1 keeps the pair contract: both returned tensors are
        # written by the kernel, so callers may read either output.
        return op(x, weight, float(eps), 1, 0, 1)
    return op(x, weight, float(eps), 0)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Return RMSNorm(x, weight, eps) in the input dtype.

    This is the public entry point for callers that want one tensor back.
    A missing custom op (older wheel, disabled kernels) transparently falls
    back to the upstream fused operator.
    """
    pair = rms_norm_cast_pair(x, weight, eps)
    if pair is not None:
        return pair[0]
    return native_rms_norm(x, weight, eps)
