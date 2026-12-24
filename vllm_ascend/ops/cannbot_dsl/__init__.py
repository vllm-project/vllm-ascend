# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional A5 kernels. A miss returns None so callers keep their exact stock path."""

import torch

from vllm_ascend import envs
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

from .loader import OPS, clear_cbd_cache, is_capturing, lookup, preload_all

__all__ = [
    "preload_available_cbd_kernels",
    "clear_cbd_cache",
    "clipped_swiglu_bf16",
    "clipped_swiglu_mxquant",
    "rmsnorm_mxquant",
]


def accepts_mx(layer):
    method = getattr(layer, "quant_method", None)
    # The raw DS scheme itself has a string quant_method checkpoint tag.
    scheme = method if hasattr(method, "accepts_cbd_mx") else getattr(method, "quant_method", None)
    return (
        getattr(scheme, "accepts_cbd_mx", False) is True
        and getattr(layer, "tp_size", 1) == 1
        and not any(getattr(layer, "mxfp8_tp_padding", ()))
        and not hasattr(layer, "lora_a_stacked")
    )


def _supported(x):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] > 0
        and x.is_contiguous()
        and not torch.compiler.is_compiling()
        and (envs.VLLM_ASCEND_CBD_EAGER or is_capturing())
        and get_current_hardware_profile().supports(HardwareCapability.DYNAMIC_MX_QUANT_FUSION)
    )


def outputs(op, x, width):
    shape = (x.shape[0], width)
    result = ()
    if op != "clipped_swiglu_mxquant":
        result = (x.new_empty(shape),)
    if op != "clipped_swiglu_bf16":
        result += (
            x.new_empty(shape, dtype=torch.float8_e4m3fn),
            x.new_empty((x.shape[0], width // 64, 2), dtype=torch.uint8),
        )
    return result


def _warmup(op, width, fn):
    # Use the active device and stream, bypassing the capture-only runtime gate.
    norm = op == "rmsnorm_mxquant"
    x = torch.zeros((1, width if norm else 2 * width), device="npu", dtype=torch.bfloat16)
    args = (x.new_ones((width,)), 1e-6) if norm else (7.0, 1.0, 0.0)
    fn(x, *args, *outputs(op, x, width))


def preload_available_cbd_kernels():
    """Prime the device binaries before recording the first target graph."""
    if get_current_hardware_profile().supports(HardwareCapability.DYNAMIC_MX_QUANT_FUSION):
        preload_all(warmup=_warmup)


def _clipped(op, x, limit, alpha, beta):
    if not envs.VLLM_ASCEND_CBD_CLIPPED_SWIGLU or not _supported(x) or x.shape[1] != 4608:
        return None
    if not all(isinstance(v, (float, int)) for v in (limit, alpha, beta)) or limit <= 0:
        return None
    fn = lookup(op, 2304)
    if fn is None:
        return None
    out = outputs(op, x, 2304)
    fn(x, float(limit), float(alpha), float(beta), *out)
    return out


def clipped_swiglu_bf16(x, limit, alpha, beta):
    out = _clipped("clipped_swiglu_bf16", x, limit, alpha, beta)
    return None if out is None else out[0]


def clipped_swiglu_mxquant(x, limit, alpha, beta):
    return _clipped("clipped_swiglu_mxquant", x, limit, alpha, beta)


def down_input(x, activation, down_proj):
    limit = getattr(activation, "swiglu_limit", None)
    if not isinstance(limit, (int, float)) or limit <= 0 or not accepts_mx(down_proj):
        return None
    return clipped_swiglu_mxquant(x, limit, activation.alpha, activation.beta)


def rmsnorm_mxquant(x, weight, eps):
    if not envs.VLLM_ASCEND_CBD_RMSNORM_MXQUANT or not _supported(x):
        return None
    width = x.shape[1]
    if (
        width not in OPS["rmsnorm_mxquant"]
        or weight is None
        or weight.shape != (width,)
        or weight.dtype != x.dtype
        or weight.device != x.device
        or not weight.is_contiguous()
        or not isinstance(eps, (float, int))
    ):
        return None
    fn = lookup("rmsnorm_mxquant", width)
    if fn is None:
        return None
    out = outputs("rmsnorm_mxquant", x, width)
    fn(x, weight, float(eps), *out)
    return out


def norm_input(norm, x, *consumers):
    """Return the BF16 stream plus an optional group-32 pair for compatible projections."""
    if (
        consumers
        and not getattr(norm, "bias_loaded", False)
        and hasattr(norm, "variance_epsilon")
        and all(accepts_mx(layer) for layer in consumers)
    ):
        out = rmsnorm_mxquant(x, getattr(norm, "weight", None), norm.variance_epsilon)
        if out is not None:
            return out[0], out[1:]
    return norm(x), None
