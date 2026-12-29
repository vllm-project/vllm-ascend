# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense MX verify kernel, A5 28-Cube r402 experiment."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _entry():
    lib = ct.CDLL(str(Path(__file__).with_name("submit29.so")))
    call = lib.call29
    call.argtypes = [ct.c_void_p] * 14 + [ct.c_uint32] * 3
    call.restype = ct.c_int
    return call


_pool = {}


def run(q, k, v, qs, ks, vs, tab, cu, lens, mask, md):
    if q.device.type != "npu" or any(t is None for t in (cu, lens, tab, mask, md, qs, ks, vs)):
        return None
    b = lens.numel()
    pitch = k.stride(0)
    if mask is None or md is None or any(t.device != q.device for t in (k, v, qs, ks, vs, tab, cu, lens, mask, md)):
        return None
    if not (
        qs.dtype == ks.dtype == vs.dtype == torch.float8_e8m0fnu
        and md.dtype == torch.int32
        and md.ndim == 2
        and md.size(0) == 2
        and md.size(1) >= 20480 * b
    ):
        return None
    ok = (
        1 <= b <= 35
        and q.shape == (6 * b, 16, 256)
        and q.is_contiguous()
        and q.dtype == torch.float8_e4m3fn
        and qs.shape == (1, 6 * b, 16, 4, 2)
        and qs.is_contiguous()
        and k.size(0) > 0
        and ks.size(0) == vs.size(0) == k.size(0)
        and k.shape[1:] == (1, 8, 512, 32)
        and v.shape == k.shape
        and k.dtype == v.dtype == q.dtype
        and ks.shape[1:] == (1, 32, 4, 16, 2)
        and vs.shape[1:] == (1, 16, 8, 16, 2)
        and all(z.stride(0) == pitch and z[0].is_contiguous() for z in (k, v, ks, vs))
        and pitch in (270336, 278528)
        and tab.ndim == 2
        and tab.shape == (b, 260)
        and tab.is_contiguous()
        and cu.numel() == b + 1
        and all(t.dtype == torch.int32 and t.is_contiguous() for t in (cu, lens, tab))
        and mask is not None
        and mask.dtype == torch.int8
        and mask.shape[-2:] == (2048, 2048)
        and mask.is_contiguous()
        and md.is_contiguous()
    )
    if not ok:
        return None
    stream = torch.npu.current_stream(q.device).npu_stream
    if stream not in _pool:
        _pool[stream] = torch.empty(48 << 20, device=q.device, dtype=torch.uint8)
    y = torch.empty_like(q, dtype=torch.bfloat16)
    rc = _entry()(
        stream,
        *(t.data_ptr() for t in (q, k, v, qs, ks, vs, tab, cu, lens, mask, md, y, _pool[stream])),
        pitch,
        tab.size(1),
        b,
    )
    if rc:
        raise RuntimeError("Dense MX submission failed")
    return y


def pad_verify(cache, cu, lens, tokens):
    # Fixed-width capture only. Every inactive request uses the reserved dummy page.
    key = ("dense_verify_padding", tokens)
    if key not in cache:
        end = torch.arange(cu.numel(), dtype=torch.int32, device=cu.device) * 6
        padded = cu[1:] == cu[:-1]
        cache[key] = (torch.where(end > cu[-1:], end, cu), torch.where(padded | (lens <= 1), 6, lens))
    return cache[key]
