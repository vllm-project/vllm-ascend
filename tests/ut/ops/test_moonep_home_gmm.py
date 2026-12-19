# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu

from vllm_ascend.moonep.home_gmm import HomeGmmRange


@pytest.mark.parametrize("mxfp4", [False, True], ids=["bf16", "mxfp4"])
def test_home_gmm_passes_real_activation_dtype_and_range(monkeypatch, mxfp4):
    runner = object.__new__(HomeGmmRange)
    runner.cores = 12
    # The wrapper validates the remaining layouts using CPU stand-ins.
    monkeypatch.setattr(runner, "_check_inputs", lambda *args: None)
    op = Mock()
    monkeypatch.setattr(torch.ops._C_ascend, "moonep_home_gmm", op, raising=False)

    groups, rows, k, n = 3, 5, 128, 256
    counts = torch.tensor([2, 1, 2], dtype=torch.int64)
    out = torch.empty(rows, n, dtype=torch.bfloat16)
    if mxfp4:
        monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: 50)
        x = torch.empty(rows, k, dtype=torch.float8_e4m3fn)
        weight = torch.empty(groups, n, k // 2, dtype=torch.uint8)
        weight_scale = torch.empty(groups, n, k // 64, 2, dtype=torch.uint8).transpose(1, 2)
        x_scale = torch.empty(rows, k // 64, 2, dtype=torch.uint8)
        runner.mxfp4(x, weight, weight_scale, x_scale, counts, out, 1, 3)
        flags = False, False
    else:
        monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: 29)
        x = torch.empty(rows, k, dtype=torch.bfloat16)
        weight = torch.empty(groups, n, k, dtype=torch.bfloat16).transpose(1, 2)
        weight_scale = x_scale = None
        runner.bf16(x, weight, counts, out, 1, 3)
        flags = True, True

    op.assert_called_once()
    args = op.call_args.args
    assert args[0] is x and args[1] is weight
    assert args[2] is weight_scale and args[3] is x_scale
    assert args[4] is counts and args[5] == (k, n, groups, 1, 3, runner.cores)
    assert args[6:8] == flags and args[8] is out


@pytest.mark.parametrize("mxfp4", [False, True], ids=["bf16", "mxfp4"])
def test_gmm2_without_symmetric_destination_uses_the_layer_quant_hook(mxfp4):
    from vllm_ascend.ops.fused_moe.moonep_mlp import _apply_gmm2
    from vllm_ascend.quantization.quant_type import QuantType

    hidden = torch.empty(4, 64, dtype=torch.float8_e4m3fn if mxfp4 else torch.bfloat16)
    scale = torch.empty(4, 2, dtype=torch.uint8) if mxfp4 else None
    mci = SimpleNamespace(quant=SimpleNamespace(quant_type=QuantType.W4A8MXFP if mxfp4 else None, is_quant=mxfp4))
    method = Mock()
    assert _apply_gmm2(mci, method, hidden, scale, None) is method.apply_gmm2.return_value
    method.apply_gmm2.assert_called_once_with(mci, hidden, scale)


@pytest.mark.parametrize("mxfp4", [False, True], ids=["bf16", "mxfp4"])
def test_gmm2_uses_the_symmetric_destination(monkeypatch, mxfp4):
    from vllm_ascend.ops.fused_moe.moonep_mlp import _apply_gmm2
    from vllm_ascend.quantization.quant_type import QuantType

    groups, rows, k, n = 2, 4, 64, 128
    x = torch.empty(rows, k, dtype=torch.float8_e4m3fn if mxfp4 else torch.bfloat16)
    w = torch.empty(groups, n, k // 2 if mxfp4 else k, dtype=torch.uint8 if mxfp4 else torch.bfloat16)
    ws = torch.empty(groups, n, 2, dtype=torch.uint8) if mxfp4 else None
    xs = torch.empty(rows, 2, dtype=torch.uint8) if mxfp4 else None
    out = torch.empty(rows, n, dtype=torch.bfloat16)
    mci = SimpleNamespace(
        group_list=torch.tensor([1, 3], dtype=torch.int32),
        group_list_type=1,
        need_trans=not mxfp4,
        quant=SimpleNamespace(quant_type=QuantType.W4A8MXFP if mxfp4 else None, is_quant=mxfp4),
        weights=SimpleNamespace(w2=w.transpose(1, 2) if mxfp4 else w, w2_scale=ws, w2_bias=None),
    )
    op = Mock()
    monkeypatch.setattr(torch.ops._C_ascend, "moonep_gmm2_out", op, raising=False)
    method = Mock()
    assert _apply_gmm2(mci, method, x, xs, out) is out
    src, weight, weight_scale, act_scale, bias, counts, destination = op.call_args.args
    assert src is x and destination is out and weight.data_ptr() == w.data_ptr()
    assert weight.shape == (groups, k // 2 if mxfp4 else k, n)
    assert weight_scale is ws and act_scale is xs and bias is None
    torch.testing.assert_close(counts, mci.group_list.long())
    method.apply_gmm2.assert_not_called()
