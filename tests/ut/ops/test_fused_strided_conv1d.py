# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
import sys
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


@pytest.mark.parametrize("case", ["spec4", "mixed", "padding", "compact"])
def test_fused_strided_decode(case):
    if find_spec("triton") is None:
        pytest.skip("The CPU kernel interpreter requires Triton")
    # The shared UT conftest replaces triton.runtime. Run the interpreter in a
    # fresh process so these tests neither depend on nor modify global mocks.
    env = dict(os.environ, TRITON_INTERPRET="1", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    subprocess.run([sys.executable, __file__, case], check=True, env=env)


def _check_case(case):
    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]
    from triton.runtime.interpreter import TensorHandle  # type: ignore[import-untyped]

    # The CPU interpreter implements the Triton instructions. Only the two
    # CANN intrinsics need host equivalents; preserve the handle's BF16 bits.
    def extract(x, offset, size, strides):
        row, col = offset
        data = x.handle.data[row : row + size[0], col : col + size[1]]
        return tl.tensor(TensorHandle(data.copy(), x.dtype), tl.block_type(x.dtype, list(size)))

    def insert(x, values, offset, size, strides):
        result = x.handle.clone()
        row, col = offset
        result.data[row : row + size[0], col : col + size[1]] = values.handle.data
        return tl.tensor(result, x.type)

    def load_op(path):
        root = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton"
        spec = spec_from_file_location(Path(path).stem, root / path)
        assert spec is not None and spec.loader is not None
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # Load the two real wrappers without the plugin's hardware discovery.
    with patch.dict(
        sys.modules,
        {
            "vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton),
            "vllm_ascend.device.device_config": SimpleNamespace(is_950=lambda: False),
        },
    ):
        op = load_op("gdn/fused_strided_conv1d.py")
        compact = load_op("mamba/compact_conv_state.py")

    lengths, ids, capacity = {
        "spec4": ([4, 4], [1, 2], 8),
        "mixed": ([1, 2, 3, 4], [1, 2, 3, 4], 10),
        "padding": ([1, 2, 1, 0], [1, 0, -1, 2], 16),
        "compact": ([4] * 4, [1, 2, 3, 4], 16),
    }[case]
    channels = 256
    packed = (torch.arange(capacity * (channels + 128)) % 13).bfloat16().view(capacity, -1)
    qkv = packed[:, :channels]
    state = (torch.arange(10 * 6 * channels) % 7).bfloat16().view(10, 6, channels)
    weights = torch.tensor([2, -1, 1, 2]).bfloat16().expand(channels, 4).T.contiguous()
    expected_state = state.clone()
    expected_out = torch.zeros_like(qkv)
    starts = torch.tensor([0, *lengths]).cumsum(0)
    # A non-unit slot stride and a storage offset must survive dispatch.
    slots = torch.full((len(ids), 3), 9, dtype=torch.int32)
    slots[:, 1] = torch.tensor(ids)
    verify = torch.full((1, capacity, 1, 128), 37, dtype=torch.bfloat16)
    for i, (slot, length) in enumerate(zip(ids, lengths)):
        if slot > 0 and length:
            start = int(starts[i])
            sequence = torch.cat((state[slot, :3], qkv[start : start + length]))
            values = (sequence.unfold(0, 4, 1).float() * weights.T).sum(-1)
            expected_out[start : start + length] = torch.nn.functional.silu(values)
            expected_state[slot, : 2 + length] = sequence[1:]
    kernel = op._decode_conv_kernel
    launch = kernel[(len(ids), 1)]
    run = Mock(wraps=launch)
    with (
        patch.object(op, "cann", SimpleNamespace(extract_slice=extract, insert_slice=insert)),
        patch.object(op, "_decode_conv_kernel", {(len(ids), 1): run}),
    ):
        out = op.fused_strided_conv1d(qkv, state, weights, slots[:, 1:], starts, verify, 4, True)
    assert run.call_args.kwargs["UNIFORM_FOUR"] == (case != "mixed")
    live = slice(0, sum(lengths))
    # The interpreter and PyTorch may round FP32 SiLU to adjacent BF16 values.
    ulps = out[live].view(torch.int16).int() - expected_out[live].view(torch.int16).int()
    assert ulps.abs().max() <= 1
    assert (out[live][expected_out[live] == 0] == 0).all()
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)
    assert (out[sum(lengths) :] == 0).all()
    assert (verify[:, : sum(lengths)] == 37).all() and (verify[:, sum(lengths) :] == 0).all()
    if case == "compact":
        indices = torch.tensor(ids)
        dest = indices + 4
        compact.compact_conv_state(
            state.transpose(1, 2),
            torch.tensor([state.data_ptr()]),
            torch.tensor([state.stride(0)]),
            torch.tensor([1]),
            torch.tensor([channels]),
            indices,
            indices,
            dest,
            dest * 0,
            dest * 0,
            conv_history_len=3,
            align_mode=False,
            dim_stride=1,
            null_block_id=0,
        )
        for accept, dst in zip(ids, dest):
            torch.testing.assert_close(state[dst, :3], expected_state[accept, accept - 1 : accept + 2])


if __name__ == "__main__":
    _check_case(sys.argv[1])
