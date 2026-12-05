# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_ascend.attention import dsa_v41_flashmla as wo
from vllm_ascend.models.deepseek_v41.input_projections import scan_projection_kernels
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DSDynamicLinearMethod
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD


def test_wo_build_and_lookup_use_the_same_single_tile_keys(monkeypatch):
    native = Mock()
    native.get_num_sms.return_value = 32
    native.get_dry_run.return_value = False
    dg = Mock(_C=native)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=lambda _: nullcontext()), raising=False)

    for cache_only in (False, True):
        scan_projection_kernels(dg, 0, cache_only=cache_only, c2_rows=0, qkv_rows=0, wo=True)

    calls = dg.experimental.v41f_wv_o_proj.call_args_list
    rows = list(range(16, 257, 16))
    assert [call.args[0][0].shape[0] for call in calls] == rows + rows
    for call in calls:
        (_, scale), wa, wb, out = call.args
        assert scale.stride(0) == 1 and out.device.type == "meta"
        assert wa[1].stride() == (64 * 1024, 1, 1024)
        assert wb[1].stride() == (1, 5120)
    assert [call.args for call in native.set_projection_cache_only.call_args_list] == [
        (False,),
        (False,),
        (True,),
        (False,),
    ]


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


@pytest.mark.parametrize(("rows", "chunks"), [(256, [256]), (257, [256, 1]), (8193, [256] * 32 + [1])])
def test_fused_wo_decode_chunks_stay_within_precompiled_rows(monkeypatch, rows, chunks):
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

    calls = dg.experimental.v41f_wv_o_proj.call_args_list
    assert len(calls) == len(chunks)
    for index, (call, size) in enumerate(zip(calls, chunks, strict=True)):
        (x, sf), wa, wb, out = call.args
        start = index * 256
        assert x.shape[0] == sf.shape[0] == out.shape[0] == size
        assert sf.stride() == scale.stride() and sf.storage_offset() == start
        assert out.storage_offset() == start * 5120
        assert wa == (projector.wo_a.weight, projector.wo_a.weight_scale)
        assert wb == (projector.wo_b.weight, projector.wo_b.weight_scale)


@pytest.mark.parametrize("cores", [24, 32])
def test_fused_wo_warmup_failure_stops_startup(monkeypatch, cores):
    device = torch.device("meta")
    native = SimpleNamespace(get_num_sms=lambda: cores)
    monkeypatch.setattr(wo, "load_deepgemm", lambda: SimpleNamespace(_C=native))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=lambda _: nullcontext()), raising=False)
    scan = Mock(side_effect=RuntimeError("compiler failed"))
    monkeypatch.setattr(wo, "scan_projection_kernels", scan)

    with pytest.raises(RuntimeError, match="32 Cube cores" if cores == 24 else "warmup failed"):
        wo.warmup_wo(device)

    if cores == 32:
        scan.assert_called_once_with(wo.load_deepgemm(), device, cache_only=False, c2_rows=0, qkv_rows=0, wo=True)
    else:
        scan.assert_not_called()


def test_fused_wo_warmup_scans_once_per_device(monkeypatch):
    dg = Mock()
    dg._C.get_num_sms.return_value = 32
    monkeypatch.setattr(wo, "load_deepgemm", lambda: dg)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=lambda _: nullcontext()), raising=False)
    scan = Mock()
    monkeypatch.setattr(wo, "scan_projection_kernels", scan)
    device = torch.device("meta:0")
    wo.warmup_wo.cache_clear()
    try:
        wo.warmup_wo(device)
        wo.warmup_wo(device)
        scan.assert_called_once_with(dg, device, cache_only=False, c2_rows=0, qkv_rows=0, wo=True)
    finally:
        wo.warmup_wo.cache_clear()
