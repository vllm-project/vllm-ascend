# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib.util as iu
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest


def test_fused_strided_decode():
    if iu.find_spec("triton") is None:
        pytest.skip("Triton is required for CPU interpreter tests")
    cmd = [sys.executable, "-c", f"import runpy; runpy.run_path({__file__!r})['_run']()"]
    subprocess.run(cmd, check=True, env={**os.environ, "TRITON_INTERPRET": "1", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"})


def _run():
    import torch
    import triton.language as tl  # type: ignore[import-untyped]
    from triton.runtime.interpreter import TensorHandle  # type: ignore[import-untyped]

    def _slice(x, o, s, _, v=None):
        sl = (slice(o[0], o[0] + s[0]), slice(o[1], o[1] + s[1]))
        if v is None:
            return tl.tensor(TensorHandle(x.handle.data[sl].copy(), x.dtype), tl.block_type(x.dtype, list(s)))
        r = x.handle.clone()
        r.data[sl] = v.handle.data
        return tl.tensor(r, x.type)

    sys.modules["vllm.triton_utils"] = NS(tl=tl, triton=sys.modules["triton"])
    sys.modules["vllm_ascend.device.device_config"] = NS(is_950=bool)
    p0 = os.path.dirname(os.path.abspath(__file__)) + "/../../../vllm_ascend/ops/triton/"
    sp = [iu.spec_from_file_location(p, p0 + p) for p in ("gdn/fused_strided_conv1d.py", "mamba/compact_conv_state.py")]
    o, compact = [iu.module_from_spec(s) for s in sp]
    [s.loader.exec_module(m) for s, m in zip(sp, (o, compact))]
    o.cann = NS(extract_slice=_slice, insert_slice=lambda x, v, o, s, st: _slice(x, o, s, st, v))
    d, fn = {}, o._decode_conv_kernel
    o._decode_conv_kernel = type("K", (), {"__getitem__": lambda _, g: lambda *a, **k: (d.update(k), fn[g](*a, **k))})()
    c, w = 256, torch.tensor([2, -1, 1, 2]).bfloat16().expand(256, 4).T.contiguous()
    cases = [("spec4", [4, 4], [1, 2], 8), ("mixed", [1, 2, 3, 4], [1, 2, 3, 4], 10)]
    cases += [("padding", [1, 2, 1, 0], [1, 0, -1, 2], 16), ("compact", [4] * 4, [1, 2, 3, 4], 16)]
    for name, lengths, ids, cap in cases:
        live, starts = sum(lengths), torch.tensor([0, *lengths]).cumsum(0)
        qkv = (torch.arange(cap * (c + 128)) % 13).bfloat16().view(cap, -1)[:, :c]
        state = (torch.arange(10 * 6 * c) % 7).bfloat16().view(10, 6, c)
        exp_s, exp_o, v = state.clone(), torch.zeros_like(qkv), qkv.new_full((1, cap, 1, 128), 37)
        slots = torch.tensor([[9, i, 9] for i in ids], dtype=torch.int32)[:, 1:]
        for s, slot, n in zip(starts.tolist(), ids, lengths):
            if slot > 0 and n:
                seq = torch.cat((state[slot, :3], qkv[s : s + n]))
                exp_o[s : s + n] = torch.nn.functional.silu((seq.unfold(0, 4, 1).float() * w.T).sum(-1))
                exp_s[slot, : 2 + n] = seq[1:]
        out = o.fused_strided_conv1d(qkv, state, w, slots, starts, v, 4, True)
        assert d["UNIFORM_FOUR"] == (name != "mixed") and torch.equal(state, exp_s) and (v[:, :live] == 37).all()
        assert (out[:live].view(torch.int16).int() - exp_o[:live].view(torch.int16).int()).abs().max() <= 1
        assert (out[:live][exp_o[:live] == 0] == 0).all() and (out[live:] == 0).all() and (v[:, live:] == 0).all()
    idx, meta = torch.tensor(ids), [torch.tensor([x]) for x in (state.data_ptr(), state.stride(0), 1, c)]
    kw = dict(conv_history_len=3, align_mode=False, dim_stride=1, null_block_id=0)
    compact.compact_conv_state(state.transpose(1, 2), *meta, idx, idx, idx + 4, idx * 0, idx * 0, **kw)
    assert all(torch.equal(state[t, :3], exp_s[a, a - 1 : a + 2]) for a, t in zip(ids, idx + 4))
