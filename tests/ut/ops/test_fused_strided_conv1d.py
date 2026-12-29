# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util as iu
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest

_TRITON_ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton"


def test_fused_strided_decode():
    if iu.find_spec("triton") is None:
        pytest.skip("Triton is required for CPU interpreter tests")
    cmd = [sys.executable, "-c", f"import runpy; runpy.run_path({__file__!r})['_run']()"]
    subprocess.run(cmd, check=True, env={**os.environ, "TRITON_INTERPRET": "1", "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"})


def _load_module(rel_path: str) -> Any:
    spec = iu.spec_from_file_location(Path(rel_path).stem, _TRITON_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = iu.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run():
    import torch
    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]
    from triton.runtime.interpreter import TensorHandle  # type: ignore[import-untyped]

    def _extract(x, off, sz, _):
        data = x.handle.data[off[0] : off[0] + sz[0], off[1] : off[1] + sz[1]].copy()
        return tl.tensor(TensorHandle(data, x.dtype), tl.block_type(x.dtype, list(sz)))

    def _insert(x, val, off, sz, _):
        res = x.handle.clone()
        res.data[off[0] : off[0] + sz[0], off[1] : off[1] + sz[1]] = val.handle.data
        return tl.tensor(res, x.type)

    stubs = {"vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton)}
    stubs["vllm_ascend.device.device_config"] = SimpleNamespace(is_950=lambda: False)
    with patch.dict(sys.modules, stubs):
        op, compact = _load_module("gdn/fused_strided_conv1d.py"), _load_module("mamba/compact_conv_state.py")
    cann = SimpleNamespace(extract_slice=_extract, insert_slice=_insert)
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
        run = Mock(wraps=op._decode_conv_kernel[(len(ids), 1)])
        with patch.object(op, "cann", cann), patch.object(op, "_decode_conv_kernel", {(len(ids), 1): run}):
            out = op.fused_strided_conv1d(qkv, state, w, slots, starts, v, 4, True)
        assert run.call_args.kwargs["UNIFORM_FOUR"] == (name != "mixed") and torch.equal(state, exp_s)
        assert (out[:live].view(torch.int16).int() - exp_o[:live].view(torch.int16).int()).abs().max() <= 1
        assert (out[:live][exp_o[:live] == 0] == 0).all() and (out[live:] == 0).all()
        assert (v[:, :live] == 37).all() and (v[:, live:] == 0).all()
    idx, meta = torch.tensor(ids), [torch.tensor([x]) for x in (state.data_ptr(), state.stride(0), 1, c)]
    kw = dict(conv_history_len=3, align_mode=False, dim_stride=1, null_block_id=0)
    compact.compact_conv_state(state.transpose(1, 2), *meta, idx, idx, idx + 4, idx * 0, idx * 0, **kw)
    assert all(torch.equal(state[t, :3], exp_s[a, a - 1 : a + 2]) for a, t in zip(ids, idx + 4))
