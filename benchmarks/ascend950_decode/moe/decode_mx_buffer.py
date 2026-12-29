# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write CANN MX data and exponent pairs into the current EP workspace."""

import ctypes as ct
from pathlib import Path

import torch
import torch_npu

_lib = ct.CDLL(str(Path(__file__).with_name("queued.so")))
_write = _lib.queued
_write.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2 + [ct.c_void_p, ct.c_uint64]
_write.restype = ct.c_int


def project(x, buf):
    m, k = x.shape
    y, sf = buf.x[:m], buf.x_sf[:m]
    if not m:
        return
    if (
        k % 64
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or y.shape != x.shape
        or sf.shape != (m, k // 64)
        or y.dtype != torch.float8_e4m3fn
        or sf.dtype != torch.int16
        or not y.is_contiguous()
        or not sf.is_contiguous()
        or torch_npu.get_npu_format(x) not in (0, 2)
        or m > 300
        or k > 4096
    ):
        q, s = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
        y.view(torch.uint8).copy_(q.view(torch.uint8))
        sf.view(torch.uint8).copy_(s.view(torch.uint8).reshape(m, -1))
        return
    stream = torch.npu.current_stream(x.device).npu_stream
    if not hasattr(buf, "_mx_workspaces"):
        buf._mx_workspaces = {}
    ws = buf._mx_workspaces.get(stream)
    if ws is None:
        ws = buf._mx_workspaces[stream] = torch.empty(16 << 20, dtype=torch.uint8, device=x.device)
    rc = _write(x.data_ptr(), y.data_ptr(), sf.data_ptr(), m, k, stream, ws.data_ptr(), ws.numel())
    if rc:
        raise RuntimeError(f"MX direct submission failed: {rc}")
