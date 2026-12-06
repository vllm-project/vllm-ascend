# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""FP32 compute support for the vllm-ascend RMSNorm operator.

Two decisions are involved, and keeping them apart is what the naming in this
repository reflects.

**1. Does the vllm-ascend operator run at all?**  Decided in
``vllm_ascend.device.device_op`` with the historical gate: the device must
advertise ``RMS_NORM_CAST`` and ``enable_custom_op()`` must be true.  That gate
is the regular custom-op registration entry point, so when
``VLLM_BATCH_INVARIANT=1`` is set at process start, ``enable_custom_op()`` caches
``_CUSTOM_OP_ENABLED = False`` before importing ``vllm_ascend.vllm_ascend_C``, the
adaptor returns ``None``, and the caller keeps its ordinary RMSNorm path.  It does
not unload the NPU operator library, so ``torch_npu.npu_rms_norm`` stays
available on that path.

**2. Which compute dtype does the operator use?**  Chosen automatically from
``x.dtype``, with one opt-in switch for the case FP32 data cannot express:

=======================================  ==========  =======================
input                                    compute     scenario name
=======================================  ==========  =======================
float32                                  float32     ``patched_fp32``
float16 / bfloat16                       input dtype ``patched_fp16``
float16 / bfloat16,                      float32     ``fp16_in_fp32_out``
``VLLM_ASCEND_RMS_NORM_COMPUTE_FP32=1``
=======================================  ==========  =======================

These three names -- ``patched_fp32``, ``patched_fp16``, ``fp16_in_fp32_out`` --
are the ones used in the PR description, the validation record, the reproduce
guide and the tests.  Anything else (a forced FP16 compute dtype on float32
input, for instance) is deliberately unsupported: it has no production use and
would put a Python-side cast back on the decode hot path.

The third row is the reason the patch exists.  A half-precision model layer
cannot ask for FP32 accuracy by changing its dtype, because its activations are
float16 for reasons of bandwidth and memory, so the precision has to be a kernel
switch: the row is widened, squared, reduced, normalised and scaled by gamma
entirely in FP32, and only the final ``y`` is rounded back to float16.  The switch
is read at process start -- the numerical path must be decided before the engine
and its workers are built -- and has no effect on float32 input, which already
computes in FP32.

``y`` is always returned in the caller's dtype.  ``y_fp32`` carries the
compute-precision result: the unrounded FP32 value when the FP32 kernel ran, and
the widened ``y`` on ``patched_fp16``, so that a caller reading it sees the same
values as RMSNorm followed by ``Tensor.float()``.

The gain is not cosmetic.  The historical float16 kernel rounds ``(x*rstd)`` to
float16 *before* multiplying by gamma, so it rounds twice; on a 16x5120 tensor
that misrounds 20768 of 81920 elements against a correctly rounded FP64
reference, and ``fp16_in_fp32_out`` reduces that to 2.  bfloat16 never had the
problem (its branch already widened gamma), which is why it is quoted as the
control that the measurement is sound.
"""

from __future__ import annotations

import torch

import vllm_ascend.envs as envs_ascend

ENV_NAME = "VLLM_ASCEND_RMS_NORM_COMPUTE_FP32"
# The switch is a process-start-up decision -- the numerical path must be fixed
# before the engine and its workers are built -- so it is resolved once instead of
# on every call. `os.environ` lookup plus `_bool_env` parsing is ~5 us, which is
# real money on a decode-path operator that runs in ~90 us.
_CONFIGURED = None


def compute_fp32_enabled() -> bool:
    """Whether a half-precision input computes in FP32 (``...=1``; default off).

    Resolved on first use and then cached, matching the start-up contract of the
    other engine-level switches. Read through ``vllm_ascend.envs`` so the variable
    is registered and documented in one place; the envs-side parser accepts
    ``1``/``0``, treats an exported empty value as unset, and rejects anything else
    by naming the variable.
    """
    global _CONFIGURED
    if _CONFIGURED is None:
        _CONFIGURED = bool(getattr(envs_ascend, ENV_NAME))
    return _CONFIGURED


def reset_configured_for_tests() -> None:
    """Clear the cached switch so the next call re-reads the environment.

    The tests are the only caller: in a real process the switch never changes
    after start-up, which is the point of caching it.
    """
    global _CONFIGURED
    _CONFIGURED = None


def compute_dtype(x: torch.Tensor) -> torch.dtype:
    """Return the dtype the RMSNorm arithmetic runs in for ``x``.

    Automatic selection: float32 input always computes in float32 (that is the
    gap this patch fills), and a half-precision input follows its own dtype unless
    the FP32-compute switch is on.
    """
    if x.dtype == torch.float32:
        return torch.float32
    return torch.float32 if compute_fp32_enabled() else x.dtype


def _custom_op():
    """Return the registered custom op, or ``None`` on an older wheel."""
    namespace = getattr(torch.ops, "_C_ascend", None)
    if namespace is None:
        return None
    return getattr(namespace, "npu_rms_norm_cast", None)


def native_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Upstream fused RMSNorm, used when the custom operator is unavailable.

    Kept byte-for-byte equivalent to the historical call: no dtype conversion, no
    attribute overrides.  ``torch_npu`` is imported lazily so CPU-only unit tests
    can import this module and patch ``sys.modules["torch_npu"]`` without an NPU
    runtime.
    """
    import torch_npu  # lazy: see docstring

    return torch_npu.npu_rms_norm(x, weight, eps)[0]


def rms_norm_cast_pair(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused ``(y, y_fp32)`` outputs, or ``None`` when the operator is unavailable.

    ``y`` is always in ``x.dtype``.  ``None`` means "use the ordinary RMSNorm
    path", which is what the historical adaptor returned and what the caller
    already handles.

    The three supported scenarios and their operator arguments:

    * ``patched_fp32`` -- float32 input:
      ``(x, gamma, eps, rsqrt_mode=1, tiled=0, write_y_fp32=1)``.  The FP32
      kernel always uses the correctly-rounded rsqrt.
    * ``patched_fp16`` -- half input, switch off: ``(x, gamma, eps)``, the
      historical call.  Host tiling picks the low-precision whole-row kernel,
      Sqrt/Div rsqrt, both outputs written by default.  Bit-identical to the
      pre-patch tree.
    * ``fp16_in_fp32_out`` -- half input, switch on:
      ``(x, gamma, eps, 1, 0, 1, compute_fp32=1)``.  The tensors are still the
      caller's; only the arithmetic widens.

    This function is on the decode hot path, so it is written as a straight line
    with no helper indirection beyond the op lookup.
    """
    op = _custom_op()
    if op is None:
        return None
    eps = float(eps)
    if x.dtype == torch.float32:
        return op(x, weight, eps, 1, 0, 1)
    if compute_fp32_enabled():
        return op(x, weight, eps, 1, 0, 1, 1)
    return op(x, weight, eps)


def _fp32_compute_native(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Upstream fused operator with FP32 arithmetic around it.

    Used when the FP32-compute switch is on but the custom operator is not
    registered (older wheel, or custom ops disabled at start-up).  The configured
    precision is preserved instead of degrading silently to the input dtype.
    """
    import torch_npu  # lazy: fallback path only

    y = torch_npu.npu_rms_norm(x.to(torch.float32), weight.to(torch.float32), eps)[0]
    return y.to(x.dtype)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Return RMSNorm(x, weight, eps) in the input dtype.

    Public entry point for callers that want one tensor back, and the path the
    vLLM adapter takes once the device adaptor's gate has allowed the custom
    operator.
    """
    pair = rms_norm_cast_pair(x, weight, eps)
    if pair is not None:
        return pair[0]
    if x.dtype != torch.float32 and compute_fp32_enabled():
        return _fp32_compute_native(x, weight, eps)
    return native_rms_norm(x, weight, eps)
