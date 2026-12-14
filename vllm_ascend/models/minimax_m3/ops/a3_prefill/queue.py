# SPDX-License-Identifier: Apache-2.0
import ctypes as c
from pathlib import Path

import torch

root = Path(__file__).resolve().parent
q = c.CDLL(str(root / "submit.so"))
g = c.CDLL(str(root / "m31_gbsa_padded.so"))
m = c.CDLL(str(root / "cursor.so"))
P = c.c_void_p
q.submit_g.argtypes = [P, P, P] + 3 * [c.c_uint32]
q.submit_m.argtypes = [P, P, P, c.c_uint32]
q.submit_g.restype = q.submit_m.restype = None


def gbsa(ptrs, batch, width, consistent):
    assert len(ptrs) == 15
    q.submit_g(g.m31_launch, torch.npu.current_stream().npu_stream, (P * 15)(*ptrs), batch, width, consistent)


def msa(ptrs, chunks):
    assert len(ptrs) == 11
    q.submit_m(m.launch_msa, torch.npu.current_stream().npu_stream, (P * 11)(*ptrs), chunks)


f = c.CDLL(str(root / "fc3.so"))
q.submit_f.argtypes = q.submit_i.argtypes = [P, P, P]
q.submit_f.restype = q.submit_i.restype = None


def fc3(ptrs):
    assert len(ptrs) == 19
    q.submit_f(f.m31_fc3, torch.npu.current_stream().npu_stream, (P * 19)(*ptrs))


def fc3_info(ptrs):
    assert len(ptrs) == 2
    q.submit_i(f.m31_info, torch.npu.current_stream().npu_stream, (P * 2)(*ptrs))


f8 = c.CDLL(str(root / "fc8.so"))


def fc8(ptrs):
    assert len(ptrs) == 19
    q.submit_f(f8.m31_fc3, torch.npu.current_stream().npu_stream, (P * 19)(*ptrs))
