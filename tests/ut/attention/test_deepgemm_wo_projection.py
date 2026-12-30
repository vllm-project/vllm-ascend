# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_ascend.attention import dsa_v41_flashmla as wo
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DSDynamicLinearMethod
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD


@pytest.mark.parametrize(
    ("name", "rows", "cols", "shape", "scale_stride"),
    [
        ("wo_a", 8192, 4096, (8, 1024, 4096), (65536, 1, 1024)),
        ("wo_b", 5120, 8192, (5120, 8192), (1, 5120)),
    ],
)
@pytest.mark.parametrize(("block_size", "rowwise"), [(128, False), (32, False), (32, True)])
def test_fused_wo_keeps_one_weight_storage(name, rows, cols, shape, scale_stride, block_size, rowwise):
    scale_rows = rows if rowwise else rows // block_size
    layer = SimpleNamespace(
        prefix=f"layer.{name}",
        bias=None,
        weight=nn.Parameter(torch.empty((rows, cols), dtype=torch.float8_e4m3fn), requires_grad=False),
        weight_scale=nn.Parameter(torch.full((scale_rows, cols // block_size), 2.0), requires_grad=False),
    )
    scheme = object.__new__(AscendW8A8MXFP8DSDynamicLinearMethod)
    scheme.group_size = 32
    scheme.block_size = block_size
    scheme.quant_method = ASCEND_QUANTIZATION_METHOD if rowwise else None
    method = wo._FlashMLAWoLinearMethod(scheme)
    weight_ptr = layer.weight.data_ptr()
    method.process_weights_after_loading(layer)
    scale_ptr = layer.weight_scale.data_ptr()
    method.process_weights_after_loading(layer)

    assert layer.weight.shape == shape
    assert layer.weight.data_ptr() == weight_ptr
    assert layer.weight_scale.data_ptr() == scale_ptr
    assert layer.weight_scale.stride() == scale_stride
    assert layer.weight_scale.reshape(-1)[0].item() == 0x8080 - 65536


@pytest.mark.parametrize("shape", [(8, 4, 128), (4, 128)])
def test_prefill_recovers_native_wo_layout_without_repacking_decode_weights(shape):
    weight = torch.arange(torch.Size(shape).numel()).reshape(shape).to(torch.uint8)
    scale = torch.arange(weight.numel() // 32).to(torch.uint8).reshape(*shape[:-1], 4)
    packed = scale.view(torch.int16).transpose(-1, -2).contiguous().transpose(-1, -2)
    layer = SimpleNamespace(weight=weight, weight_scale=packed)
    native = wo._unpack_wo_for_prefill(layer)
    torch.testing.assert_close(native.weight, weight.transpose(-1, -2), check_stride=False)
    torch.testing.assert_close(native.weight_scale, scale.unflatten(-1, (2, 2)).transpose(-2, -3))
    assert native.weight.is_contiguous() and native.weight_scale.is_contiguous()
    assert layer.weight is weight and layer.weight_scale is packed


def test_fused_wo_submits_all_rows_in_one_call(monkeypatch):
    rows = 257
    dg = Mock()
    monkeypatch.setattr(wo, "load_deepgemm", lambda: dg)
    values = torch.empty((rows, 8, 4096), dtype=torch.float8_e4m3fn, device="meta")
    scale = torch.empty((8, 64, rows + 7), dtype=torch.int16, device="meta").permute(2, 0, 1)[:rows]
    output = torch.empty((rows, 5120), dtype=torch.bfloat16, device="meta")
    projector = SimpleNamespace(
        wo_a=SimpleNamespace(weight=object(), weight_scale=object()),
        wo_b=SimpleNamespace(weight=object(), weight_scale=object()),
    )

    wo.project_wo(projector, values, scale, output)

    dg.experimental.v41f_wv_o_proj.assert_called_once()
    (x, sf), wa, wb, out = dg.experimental.v41f_wv_o_proj.call_args.args
    assert x is values and sf is scale and out is output
    assert wa == (projector.wo_a.weight, projector.wo_a.weight_scale)
    assert wb == (projector.wo_b.weight, projector.wo_b.weight_scale)
