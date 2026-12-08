"""A3 AscendC adapters for QFA quantization and metadata preparation."""

import torch

from vllm_ascend.utils import enable_custom_op


def _available(x, name):
    return x.device.type == "npu" and enable_custom_op() and hasattr(torch.ops._C_ascend, name)


def real_div(x, y):
    if (
        x.dtype == torch.float32
        and y.dtype == torch.float32
        and x.device == y.device
        and x.dim() == 3
        and y.shape == (1, x.shape[1], 1)
        and 0 < x.shape[2] <= 4096
        and _available(x, "custom_a3_real_div")
    ):
        return torch.ops._C_ascend.custom_a3_real_div(x.contiguous(), y.contiguous())
    return x / y


def round_even(x):
    if x.dtype == torch.float32 and x.dim() <= 8 and _available(x, "custom_a3_round"):
        return torch.ops._C_ascend.custom_a3_round(x.contiguous())
    return torch.round(x)


def clip(x, min=None, max=None):
    if min is None and max is None:
        return torch.clamp(x, min=min, max=max)
    integer = x.dtype in (torch.int32, torch.int64)
    if (
        x.dtype in (torch.float32, torch.int32, torch.int64)
        and x.dim() <= 8
        and (not integer or all(v is None or isinstance(v, int) for v in (min, max)))
        and _available(x, "custom_a3_clip")
    ):
        if integer:
            info = torch.iinfo(x.dtype)
            lo = info.min if min is None else min
            hi = info.max if max is None else max
            if lo < info.min or lo > info.max or hi < info.min or hi > info.max:
                return torch.clamp(x, min=min, max=max)
            return torch.ops._C_ascend.custom_a3_clip(x.contiguous(), 0.0, 0.0, lo, hi)
        return torch.ops._C_ascend.custom_a3_clip(
            x.contiguous(),
            -float("inf") if min is None else float(min),
            float("inf") if max is None else float(max),
            0,
            0,
        )
    return torch.clamp(x, min=min, max=max)


def transpose_descale(x):
    if x.dtype == torch.float32 and x.dim() == 2 and x.shape[1] == 16 and _available(x, "custom_a3_transpose"):
        return torch.ops._C_ascend.custom_a3_transpose(x.contiguous())
    return x.t().contiguous()
