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


@pytest.mark.parametrize(
    ("cube_core_num", "supported_cores", "expected"),
    [
        (32, None, True),
        (36, None, True),
        (28, (28, 32, 36), True),
        (28, (32, 36), False),
        (28, None, False),
        (24, (28, 32, 36), False),
    ],
)
def test_supports_flashmla_fused_wo_28core_gating(monkeypatch, cube_core_num, supported_cores, expected):
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            current_device=lambda: 0,
            get_device_properties=lambda _: SimpleNamespace(cube_core_num=cube_core_num),
        ),
        raising=False,
    )
    exp = SimpleNamespace()
    if supported_cores is not None:
        exp._wv_o_supported_ai_cores = supported_cores
    dg = SimpleNamespace(_C=SimpleNamespace(experimental=exp))
    monkeypatch.setattr(wo, "load_deepgemm", lambda: dg)
    assert wo._supports_flashmla_fused_wo() is expected
