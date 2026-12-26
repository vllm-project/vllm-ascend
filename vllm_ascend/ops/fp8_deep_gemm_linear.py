# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online-quantized FP8 linear layer on Ascend, matmul by DeepGEMM.

vLLM's FP8 kernel tables are keyed by ``PlatformEnum`` and have no entry for the
out-of-tree Ascend platform, so ``--speculative-config
'{"draft_lm_head_quantization":"fp8"}'`` fails on Ascend in
``init_fp8_linear_kernel`` with::

    ValueError: Failed to find a kernel that can implement the ScaledMM linear layer

This module registers one for ``PlatformEnum.OOT``. It targets the recipe that
``draft_lm_head_quantization`` produces (per-output-channel weight scale plus a
dynamic per-token activation scale) and runs the matmul with DeepGEMM-Ascend's
``fp8_gemm_nt``, which is bundled with the image since #24151.

Two details are specific to DeepGEMM-Ascend:

* Scales are UE8M0 exponents: the packing kernel asserts a zero mantissa on the
  device. The kernel therefore declares ``wants_ue8m0_weight_scale`` so the
  online method rounds the weight scale up to a power of two *before*
  quantizing, which keeps the lm_head copy a single quantization. Activations
  are quantized here for the same reason; rounding up only gives up range
  headroom and never clips a value.
* ``fp8_gemm_nt`` re-packs a ``float32`` weight scale into its ``int16``
  MN-major layout on every call. The weight never changes after loading, so the
  pack is done once in ``process_weights_after_loading`` with DeepGEMM's own
  ``transform_sf_into_required_layout``; the result is bitwise identical to the
  per-call pack.

The kernel is opt-in through ``VLLM_ASCEND_FP8_DEEP_GEMM=1`` so the default
Ascend path is unchanged. It requires a vLLM build containing the UE8M0
weight-scale hook (vllm-project/vllm#73352); without it ``is_supported()``
rejects the kernel. ``VLLM_BATCH_INVARIANT`` is also rejected by
``can_implement`` because the DeepGEMM kernel does not provide batch-invariant
results.
"""

from __future__ import annotations

from functools import cache
from importlib import import_module

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import register_linear_kernel
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.platforms.interface import PlatformEnum

import vllm_ascend.envs as envs

logger = init_logger(__name__)

# DeepGEMM-Ascend's fp8 kernels assert this block size (csrc/apis/layout.hpp).
_GRAN_K = 32
_FP8_MAX = 448.0

ENV_ENABLE = "VLLM_ASCEND_FP8_DEEP_GEMM"

_OP_NAME = "fp8_deep_gemm_linear"
# Holds the torch Library so its registrations outlive the register call.
_LIB = None


@cache
def _deep_gemm():
    """Return the DeepGEMM-Ascend module, or ``None`` when it is unavailable."""
    try:
        return import_module("deep_gemm")
    except (ImportError, OSError, RuntimeError):
        return None


def is_enabled() -> bool:
    return bool(envs.VLLM_ASCEND_FP8_DEEP_GEMM)


def _vllm_supports_ue8m0_scale() -> bool:
    """Whether the installed vLLM has the UE8M0 weight-scale hook (vllm#73352)."""
    try:
        if getattr(_Fp8LinearKernel, "wants_ue8m0_weight_scale", None) is None:
            return False
        from vllm.model_executor.layers.quantization.online import fp8 as online_fp8

        return hasattr(online_fp8, "_fp8_channel_scale_ue8m0")
    except Exception:
        return False


def _batch_invariant_enabled() -> bool:
    from vllm import envs as vllm_envs

    return bool(vllm_envs.VLLM_BATCH_INVARIANT)


def _ue8m0_scale(amax: torch.Tensor) -> torch.Tensor:
    """Scale ``amax`` down to fp8 range, rounded up to a power of two."""
    # Divide by a Python scalar, not a device tensor: building a tensor on the
    # device is a host-to-device copy, which ACL graph capture rejects.
    ratio = (amax.to(torch.float32) / _FP8_MAX).clamp_min(1.0 / (_FP8_MAX * 512))
    return 2.0 ** torch.ceil(torch.log2(ratio))


def _quantize_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token FP8 cast. Returns ``[M, K]`` fp8 and ``[M, K/32]`` fp32."""
    m, k = x.shape
    xf = x.float()
    scale = _ue8m0_scale(xf.abs().amax(dim=1, keepdim=True))
    q = (xf / scale).to(current_platform.fp8_dtype())
    return q, scale.expand(m, k // _GRAN_K).contiguous()


def _fp8_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, out_dtype
) -> torch.Tensor:
    a, a_scale = _quantize_activation(x)
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=out_dtype, device=x.device)
    _deep_gemm().fp8_gemm_nt((a, a_scale), (weight, weight_scale), out, recipe=(1, 1, _GRAN_K))
    return out


def _fp8_linear_fake(x, weight, weight_scale, out_dtype) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0]), dtype=out_dtype, device=x.device)


def try_import_base():
    """Return ``(Fp8LinearKernel, Fp8LinearLayerConfig)`` across vLLM versions.

    vLLM renamed ``FP8ScaledMMLinearKernel``/``FP8ScaledMMLinearLayerConfig`` to
    ``Fp8LinearKernel``/``Fp8LinearLayerConfig`` when the scaled-mm kernels moved
    under ``linear/fp8``. Both expose the same contract.
    """
    try:
        from vllm.model_executor.kernels.linear.fp8.base import (  # type: ignore
            Fp8LinearKernel,
            Fp8LinearLayerConfig,
        )

        return Fp8LinearKernel, Fp8LinearLayerConfig
    except ImportError:
        from vllm.model_executor.kernels.linear.scaled_mm import (  # type: ignore
            FP8ScaledMMLinearLayerConfig,
            FP8ScaledMMLinearKernel,
        )

        return FP8ScaledMMLinearKernel, FP8ScaledMMLinearLayerConfig


_Fp8LinearKernel, _Fp8LinearLayerConfig = try_import_base()


class AscendDeepGemmFp8LinearKernel(_Fp8LinearKernel):  # type: ignore[misc,valid-type]
    """Per-token activation x per-output-channel weight FP8 GEMM via DeepGEMM."""

    # DeepGEMM encodes scales as UE8M0 exponents and asserts a zero mantissa on
    # the device. The online method rounds the weight scale up to a power of two
    # before quantizing, which keeps the lm_head copy a single quantization.
    wants_ue8m0_weight_scale = True

    @classmethod
    def is_supported(cls, compute_capability=None):
        if current_platform._enum is not PlatformEnum.OOT:
            return False, "AscendDeepGemmFp8LinearKernel is only supported on Ascend NPU"
        if not is_enabled():
            return False, f"{ENV_ENABLE} is not set"
        if _deep_gemm() is None:
            return False, "deep_gemm module is not importable"
        if not _vllm_supports_ue8m0_scale():
            return False, "vLLM lacks the UE8M0 weight-scale hook (vllm#73352)"
        return True, None

    @classmethod
    def can_implement(cls, c):
        if _batch_invariant_enabled():
            return False, "VLLM_BATCH_INVARIANT is not supported"
        if c.out_dtype != torch.bfloat16:
            return False, "AscendDeepGemmFp8LinearKernel supports only bfloat16 output"
        if c.activation_quant_key.scale.group_shape != GroupShape(1, -1):
            return False, "supports only dynamic per-token activation quantization"
        if c.weight_quant_key.scale.group_shape != GroupShape(-1, 1):
            return False, "supports only per-output-channel weight quantization"
        if c.weight_shape[1] % _GRAN_K != 0:
            return False, f"K must be a multiple of {_GRAN_K}"
        if c.input_dtype not in (torch.bfloat16, torch.float16):
            return False, "supports only bf16/fp16 activations"
        return True, None

    def __init__(self, c, layer_param_names=None):
        if layer_param_names is None:
            layer_param_names = ("weight", "weight_scale", "input_scale", "input_scale_ub")
        super().__init__(c, layer_param_names)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Lay the online method's FP8 weight out for DeepGEMM.

        The method already quantized the weight with a power-of-two per-row
        scale and stored it as ``[K, N]`` plus a ``[N, 1]`` ``float32`` scale.
        DeepGEMM wants ``[N, K]`` with the scale packed once into its ``int16``
        MN-major layout; packing here with DeepGEMM's own helper is bitwise
        identical to the per-call pack it would otherwise launch every step.
        """
        weight, weight_scale, _, _ = self._get_layer_params(layer)
        n, k = weight.shape[-1], weight.shape[-2]
        replace_parameter(layer, self.layer_param_names[0], weight.t().contiguous())

        scale_blk = weight_scale.reshape(n, 1).expand(n, k // _GRAN_K).contiguous()
        packed = _deep_gemm().transform_sf_into_required_layout(
            scale_blk, n, k, (1, 1, _GRAN_K), None, False, False, None
        )
        replace_parameter(layer, self.layer_param_names[1], packed)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Override the base class: its QuantFP8 emits a non-UE8M0 per-token scale
        # that DeepGEMM rejects, and the lm_head copy carries no static input
        # scale. Quantize inside the op with a power-of-two scale instead.
        weight, weight_scale, _, _ = self._get_layer_params(layer)
        hidden = x.data if hasattr(x, "data") and hasattr(x, "scale") else x
        orig_shape = tuple(hidden.shape)
        out_dtype = self.config.out_dtype or hidden.dtype
        out = torch.ops.vllm_ascend.fp8_deep_gemm_linear(
            hidden.reshape(-1, hidden.shape[-1]), weight, weight_scale, out_dtype
        )
        if bias is not None:
            out = out + bias
        return out.view(*orig_shape[:-1], weight.shape[0])

    def apply_scaled_mm(self, **kwargs) -> torch.Tensor:
        # Kept abstract in the base class; apply_weights never routes here.
        raise NotImplementedError("AscendDeepGemmFp8LinearKernel quantizes in apply_weights")


def register_fp8_deep_gemm_linear() -> None:
    """Register the DeepGEMM FP8 linear kernel for the Ascend platform.

    No-op unless ``VLLM_ASCEND_FP8_DEEP_GEMM=1`` is set and ``deep_gemm`` imports.
    Called from the platform plugin so it runs in every engine process.
    """
    if not is_enabled():
        return
    if _deep_gemm() is None:
        logger.warning_once(
            "%s=1 but the deep_gemm module is not importable; "
            "FP8 linear layers keep the default Ascend path.",
            ENV_ENABLE,
        )
        return

    if not hasattr(torch.ops.vllm_ascend, _OP_NAME):
        # Module-level: registrations die with their Library object.
        global _LIB
        _LIB = torch.library.Library("vllm_ascend", "FRAGMENT")
        _LIB.define(
            f"{_OP_NAME}(Tensor x, Tensor weight, Tensor weight_scale, "
            "ScalarType out_dtype) -> Tensor"
        )
        # The low-level impl() takes the device type positionally, and torch_npu
        # registers the NPU backend under PrivateUse1 ("npu" is not a dispatch
        # key) -- the same key every vllm-ascend custom op uses.
        _LIB.impl(_OP_NAME, _fp8_linear, "PrivateUse1")
        _LIB._register_fake(_OP_NAME, _fp8_linear_fake)

    register_linear_kernel(AscendDeepGemmFp8LinearKernel, PlatformEnum.OOT, "fp8")
    logger.info_once("Registered DeepGEMM FP8 linear kernel for Ascend.")
