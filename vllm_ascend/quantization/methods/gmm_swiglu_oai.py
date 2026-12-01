# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Eligibility helpers shared by A5 GMM-SwiGLU-OAI-MX-Quant callers."""

import math

import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import enable_custom_op

_MX_GROUP_SIZE = 32
# SwiGLU halves the combined gate+up width N, and MX scales are stored in pairs of 32-element groups.
# Align N and logical K (2 * packed_k for FP4) to 128.
_NK_ALIGNMENT = 128
_MAX_LOCAL_EXPERTS = 1024


def has_gmm_swiglu_oai_mx_quant() -> bool:
    return (
        get_current_hardware_profile().supports(HardwareCapability.SWIGLU_OAI_MX_QUANT)
        and enable_custom_op()
        and hasattr(torch.ops._C_ascend, "gmm_swiglu_oai_mx_quant")
    )


def supports_gmm_swiglu_oai_weight_shape(*, group_size: int, experts: int, n: int, k: int) -> bool:
    return (
        group_size == _MX_GROUP_SIZE
        and 1 <= experts <= _MAX_LOCAL_EXPERTS
        and n > 0
        and k > 0
        and n % _NK_ALIGNMENT == 0
        and k % _NK_ALIGNMENT == 0
    )


def supports_gmm_swiglu_oai_attrs(*, limit: float, alpha: float, beta: float) -> bool:
    limit_f = float(limit)
    alpha_f = float(alpha)
    beta_f = float(beta)
    return math.isfinite(limit_f) and limit_f > 0.0 and math.isfinite(alpha_f) and math.isfinite(beta_f)


def get_layer_swiglu_oai_attrs(layer: torch.nn.Module) -> tuple[float, float, float]:
    moe_config = getattr(layer, "moe_config", None)
    if moe_config is None:
        return (0.0, 1.0, 0.0)
    limit = getattr(moe_config, "swiglu_limit", 0.0) or 0.0
    alpha = getattr(moe_config, "swiglu_alpha", 1.0) or 1.0
    beta = getattr(moe_config, "swiglu_beta", 0.0) or 0.0
    return float(limit), float(alpha), float(beta)
