# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional A5 kernels. A miss returns None so callers keep their exact stock path."""

import torch

from vllm_ascend import envs
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

from .loader import HC_OP, KV_OP, OPS, clear_cbd_cache, is_capturing, lookup, preload_all

__all__ = [
    "preload_available_cbd_kernels",
    "clear_cbd_cache",
    "clipped_swiglu_bf16",
    "clipped_swiglu_mxquant",
    "rmsnorm_mxquant",
    "hc_post_norm",
    "kv_norm_rope",
]


def _as_base_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if type(tensor) is torch.Tensor:
        return tensor
    return tensor.as_subclass(torch.Tensor)


def _invoke(fn, *args):
    # ABI101 pins each DLPack provider's exact Python type at warmup.
    # Alias subclass storage for both input and output arguments.
    fn(*(_as_base_tensor(arg) if isinstance(arg, torch.Tensor) else arg for arg in args))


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
    result = (x.new_empty((x.shape[0], 4, width)),) if op == HC_OP else ()
    if op != "clipped_swiglu_mxquant":
        result += (x.new_empty(shape),)
    if op not in ("clipped_swiglu_bf16", KV_OP):
        result += (
            x.new_empty(shape, dtype=torch.float8_e4m3fn),
            x.new_empty((x.shape[0], width // 64, 2), dtype=torch.uint8),
        )
    return result


_ACTIVE_ROWS = {}


def _active_rows(x):
    # One persistent, immutable all-live mask per device, primed outside capture.
    key = x.device.index
    if key not in _ACTIVE_ROWS:
        _ACTIVE_ROWS[key] = torch.ones((65536, 8), device=x.device, dtype=torch.float32)
    return _ACTIVE_ROWS[key][: x.shape[0]]


def pack_hc_controls(pre, post, active):
    """Alias even-length mixes as aligned pairs. Pad only the odd tail."""
    n = pre.shape[0]
    if n % 2:
        pre = torch.nn.functional.pad(pre, (0, 0, 0, 1))
        post = torch.nn.functional.pad(post, (0, 0, 0, 1))
    if active is None:
        flags = _active_rows(pre)[:n]
    else:
        # One aligned FP32 block per row, including short MC2 batches.
        flags = active[:, None].expand(-1, 8).to(dtype=torch.float32, memory_format=torch.contiguous_format)
    return pre.view(-1, 8), post.view(-1, 8), flags


def _warmup(op, width, fn):
    # Use the active device and stream, bypassing the capture-only runtime gate.
    if op == KV_OP:
        x = torch.zeros((1, width), device="npu", dtype=torch.bfloat16)
        rope = torch.zeros((1, 64), device="npu", dtype=torch.float32)
        _invoke(fn, x, x.new_ones((width,)), rope, rope, 1e-6, x.new_empty(x.shape))
        return
    if op == HC_OP:
        x = torch.zeros((1, width), device="npu", dtype=torch.bfloat16)
        residual = torch.zeros((1, 4, width), device="npu", dtype=x.dtype)
        mix = torch.zeros((1, 4), device="npu", dtype=torch.float32)
        comb = torch.zeros((1, 4, 4), device="npu", dtype=torch.float32)
        _invoke(
            fn,
            x,
            residual,
            *pack_hc_controls(mix, mix, None),
            comb,
            x.new_ones((width,)),
            1e-6,
            *outputs(op, x, width),
        )
        return
    norm = op == "rmsnorm_mxquant"
    x = torch.zeros((1, width if norm else 2 * width), device="npu", dtype=torch.bfloat16)
    args = (x.new_ones((width,)), 1e-6) if norm else (7.0, 1.0, 0.0)
    _invoke(fn, x, *args, *outputs(op, x, width))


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
    _invoke(fn, x, float(limit), float(alpha), float(beta), *out)
    return out


def clipped_swiglu_bf16(x, limit, alpha, beta):
    out = _clipped("clipped_swiglu_bf16", x, limit, alpha, beta)
    return None if out is None else out[0]


def clipped_swiglu_mxquant(x, limit, alpha, beta):
    return _clipped("clipped_swiglu_mxquant", x, limit, alpha, beta)


# Importing the compiler submodules replaces their names on this package.
maybe_clipped_swiglu_mxquant = clipped_swiglu_mxquant


def down_input(x, activation, down_proj):
    limit = getattr(activation, "swiglu_limit", None)
    if not isinstance(limit, (int, float)) or limit <= 0 or not accepts_mx(down_proj):
        return None
    return maybe_clipped_swiglu_mxquant(x, limit, activation.alpha, activation.beta)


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
    _invoke(fn, x, weight, float(eps), *out)
    return out


maybe_rmsnorm_mxquant = rmsnorm_mxquant


def _native_rmsnorm_mxquant(x, weight, eps):
    """Bit-exact A5 native fallback for shared multi-consumer RMSNorm + MXFP8 quant."""
    if (
        not getattr(envs, "VLLM_ASCEND_A5_NATIVE_NORM_MX", True)
        or not _supported(x)
        or x.shape[1] not in OPS["rmsnorm_mxquant"]
        or weight is None
        or not isinstance(weight, torch.Tensor)
        or weight.shape != (x.shape[1],)
        or weight.dtype != x.dtype
        or weight.device != x.device
        or not weight.is_contiguous()
        or not isinstance(eps, (float, int))
    ):
        return None
    try:
        import torch_npu
    except ImportError:
        return None
    fn = getattr(torch_npu, "npu_rms_norm_dynamic_mx_quant", None)
    if fn is None:
        return None
    q, scale, _ = fn(
        x,
        weight,
        epsilon=float(eps),
        dst_type=torch.float8_e4m3fn,
        round_mode="rint",
        scale_alg=0,
    )
    return q, scale


def norm_input(norm, x, *consumers):
    """Return the BF16 stream plus an optional group-32 pair for compatible projections."""
    if (
        consumers
        and not getattr(norm, "bias_loaded", False)
        and hasattr(norm, "variance_epsilon")
        and all(accepts_mx(layer) for layer in consumers)
    ):
        weight = getattr(norm, "weight", None)
        out = maybe_rmsnorm_mxquant(x, weight, norm.variance_epsilon)
        if out is not None:
            return out[0], out[1:]
        if len(consumers) >= 2:
            pair = _native_rmsnorm_mxquant(x, weight, norm.variance_epsilon)
            if pair is not None:
                return norm(x), pair
    return norm(x), None


def hc_post_norm(x, residual, mixes, norm, mc2_mask=None):
    """Replace post and norm only. The caller still computes next-layer mixes."""
    if not envs.VLLM_ASCEND_CBD_HC_POST_NORM or not _supported(x) or x.shape[1] != 5120:
        return None
    n, width = x.shape
    eps = getattr(norm, "variance_epsilon", None)
    if n > 65536 or not isinstance(eps, (int, float)) or getattr(norm, "bias_loaded", False):
        return None
    fn = lookup(HC_OP, width)
    if fn is None:
        return None
    tensors = (
        (residual, (n, 4, width), x.dtype),
        (mixes.pre, (n, 4), torch.float32),
        (mixes.post, (n, 4), torch.float32),
        (mixes.comb, (n, 4, 4), torch.float32),
        (getattr(norm, "weight", None), (width,), x.dtype),
    )
    if mc2_mask is not None:
        tensors += ((mc2_mask, (n,), torch.bool),)
    if any(
        t is None or t.shape != shape or t.dtype != dtype or t.device != x.device or not t.is_contiguous()
        for t, shape, dtype in tensors
    ):
        return None
    out = outputs(HC_OP, x, width)
    _invoke(
        fn, x, residual, *pack_hc_controls(mixes.pre, mixes.post, mc2_mask), mixes.comb, norm.weight, float(eps), *out
    )
    return out


def kv_norm_rope(x, norm, cos, sin):
    if not envs.VLLM_ASCEND_CBD_KV_NORM_ROPE or not _supported(x) or x.shape[1] != 512:
        return None
    weight = getattr(norm, "weight", None)
    eps = getattr(norm, "variance_epsilon", None)
    if (
        getattr(norm, "bias_loaded", False)
        or not isinstance(eps, (float, int))
        or weight is None
        or weight.shape != (512,)
        or weight.dtype != x.dtype
        or weight.device != x.device
        or not weight.is_contiguous()
    ):
        return None
    n = x.shape[0]
    for t in (cos, sin):
        if (
            t is None
            or t.shape not in ((n, 64), (n, 1, 1, 64))
            or t.dtype != torch.float32
            or t.device != x.device
            or not t.is_contiguous()
        ):
            return None
    fn = lookup(KV_OP, 512)
    if fn is None:
        return None
    y = x.new_empty(x.shape)
    _invoke(fn, x, weight, cos.view(n, 64), sin.view(n, 64), float(eps), y)
    return y
