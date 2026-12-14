# SPDX-License-Identifier: Apache-2.0
import ctypes as c
from pathlib import Path

import torch


def _load(name):
    return c.CDLL(str(Path(__file__).resolve().parents[4] / f"libminimax_m3_{name}.so"))


q = _load("submit")
g = _load("gbsa")
m = _load("msa_c8")
bf16 = _load("msa_bf16")
f = _load("fc3")
f8 = _load("fc8")
P = c.c_void_p
q.submit_g.argtypes = [P, P, P] + 3 * [c.c_uint32]
q.submit_m.argtypes = [P, P, P, c.c_uint32]
q.submit_g.restype = q.submit_m.restype = None
q.submit_f.argtypes = q.submit_i.argtypes = [P, P, P]
q.submit_f.restype = q.submit_i.restype = None


def gbsa(ptrs, batch, width, consistent):
    assert len(ptrs) == 15
    q.submit_g(g.m31_launch, torch.npu.current_stream().npu_stream, (P * 15)(*ptrs), batch, width, consistent)


def msa(ptrs, chunks):
    assert len(ptrs) == 11
    q.submit_m(m.launch_msa, torch.npu.current_stream().npu_stream, (P * 11)(*ptrs), chunks)


def msa_bf16(ptrs, chunks):
    assert len(ptrs) == 11
    q.submit_m(bf16.launch_msa, torch.npu.current_stream().npu_stream, (P * 11)(*ptrs), chunks)


def fc3(ptrs):
    assert len(ptrs) == 19
    q.submit_f(f.m31_fc3, torch.npu.current_stream().npu_stream, (P * 19)(*ptrs))


def fc3_info(ptrs):
    assert len(ptrs) == 2
    q.submit_i(f.m31_info, torch.npu.current_stream().npu_stream, (P * 2)(*ptrs))


def fc8(ptrs):
    assert len(ptrs) == 19
    q.submit_f(f8.m31_fc3, torch.npu.current_stream().npu_stream, (P * 19)(*ptrs))
