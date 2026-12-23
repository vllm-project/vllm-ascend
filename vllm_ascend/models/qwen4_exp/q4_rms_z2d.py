"""Load from disk and bind make_hot(original) to the worker's actual call site."""
import inspect
import os
from functools import wraps

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _q4_rms_z2d(X, Z, W, Y, R, eps, TOKENS: tl.constexpr, BT: tl.constexpr):
    c = tl.arange(0, 128)
    h = tl.arange(0, 32)
    offsets = h[:, None] * 128 + c[None, :]
    w = tl.load(W + c).to(tl.float32)
    for j in tl.static_range(BT):
        t = tl.program_id(0) * BT + j
        if t < TOKENS:
            # Each pointer spans one dense 32x128 tile. Only the base skips the gap.
            x = tl.load(X + t * 4096 + offsets).to(tl.float32)
            z = tl.load(Z + t * 12288 + offsets).to(tl.float32)
            r = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + eps)
            y = (x * r[:, None]) * w[None, :]
            tl.store(Y + t * 4096 + offsets, y * tl.sigmoid(z))
            tl.store(R + t * 32 + h, r)


def try_z2d(x, weight, bias, eps, z=None, out=None, group_size=None, norm_before_gate=True,
            is_rms_norm=False, activation="swish", *, bt=1, warps=4):
    if not (activation == "sigmoid" and norm_before_gate and is_rms_norm and bias is None
            and group_size in (None, 128) and z is not None and z.ndim == 3
            and z.shape[0] in (8191, 8192) and z.shape[1:] == (32, 128)
            and z.stride() == (12288, 128, 1) and x.shape == (z.shape[0] * 32, 128)
            and x.stride() == (128, 1) and weight.shape == (128,) and weight.stride() == (1,)
            and x.device.type == "npu" and z.device == weight.device == x.device
            and x.dtype == z.dtype == weight.dtype == torch.bfloat16
            and (out is None or (out.shape == x.shape and out.stride() == (128, 1)
                                 and out.dtype == x.dtype and out.device == x.device))):
        return None
    if bt not in (1, 2, 4) or warps not in (1, 2, 4, 8):
        raise ValueError("unsupported launch configuration")
    if out is None:
        out = torch.empty_like(x)
    r = torch.empty((x.shape[0],), dtype=torch.float32, device=x.device)
    tokens = z.shape[0]
    _pair = os.getenv("Q4_Z_PAIR")
    if _pair in ("1", "2", "4"):
        _q4_z_pair[(triton.cdiv(tokens, 2),)](x, z, weight, out, r, eps, tokens, num_warps=int(_pair))
        return out, None, r
    _q4_rms_z2d[(triton.cdiv(tokens, bt),)](x, z, weight, out, r, eps, tokens, bt, num_warps=warps)
    return out, None, r


def make_hot(original, bt=1, warps=4):
    """Bind once. Keep the original callable for rollback. Never flatten Z."""
    signature = inspect.signature(original)

    @wraps(original)
    def hot(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        if a.get("activation") == "sigmoid" and a.get("is_rms_norm") and a.get("norm_before_gate"):
            result = try_z2d(a["x"], a["weight"], a["bias"], a["eps"], a.get("z"),
                             a.get("out"), a.get("group_size"), True, True, "sigmoid", bt=bt, warps=warps)
            if result is not None:
                hot.hits += 1
                return result
        return original(*args, **kwargs)

    hot.hits = 0
    return hot


@triton.jit
def _q4_z_pair(X, Z, W, Y, R, eps, N: tl.constexpr):
    t = tl.program_id(0) * 2 + tl.arange(0, 2)
    lane = tl.arange(0, 4096)
    mask = (t[:, None] < N) & (lane[None, :] < 4096)
    off = t[:, None] * 4096 + lane[None, :]
    x = tl.load(X + off, mask, 0).reshape(64, 128).to(tl.float32)
    z = tl.load(Z + t[:, None] * 12288 + lane[None, :], mask, 0).reshape(64, 128).to(tl.float32)
    w = tl.load(W + tl.arange(0, 128)).to(tl.float32)
    r = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / 128 + eps)
    y = (x * r[:, None]) * w[None, :]
    tl.store(Y + off, (y * tl.sigmoid(z)).reshape(2, 4096), mask)
    h = tl.program_id(0) * 64 + tl.arange(0, 64)
    tl.store(R + h, r, h < N * 32)
