# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.deepgemm_wo_projection import _warmup_wo_kernels, pack_activation_scale, try_project_wo
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl


def test_packed_scale_preserves_bytes_and_token_order():
    raw = torch.arange(6 * 8 * 64 * 2).to(torch.uint8).view(6, 8, 64, 2)
    packed = pack_activation_scale(raw)
    assert packed.dtype == torch.int16
    assert packed.stride() == (1, 64 * 6, 6)
    assert torch.equal(packed.contiguous().view(torch.uint8).reshape_as(raw), raw)


@pytest.mark.parametrize("rows", [0, 1, 64, 191, 193, 255, 257])
def test_ineligible_cpu_input_does_not_touch_output(rows):
    out = torch.full((rows, 4), 3.0)
    assert not try_project_wo(None, torch.empty(rows, 1), out)
    assert torch.all(out == 3.0)


def test_warmup_prepares_each_vendor_tile_once(monkeypatch, tmp_path):
    vendor = Mock()
    vendor._C.get_dry_run.return_value = False
    monkeypatch.setenv("DG_JIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "vllm_ascend.third_party.deepgemm", SimpleNamespace(load_deepgemm=lambda: vendor))
    monkeypatch.setattr(torch.npu, "device", lambda _device: nullcontext())
    _warmup_wo_kernels.cache_clear()
    try:
        for _ in range(2):
            _warmup_wo_kernels(torch.device("cpu"))
        inputs = [call.args[0] for call in vendor.experimental.v41f_wv_o_proj.call_args_list]
        assert [data.shape[0] for data, _ in inputs] == list(range(16, 257, 16))
        for data, words in inputs:
            rows = data.shape[0]
            assert data.device.type == "meta" and data.dtype == torch.float8_e4m3fn
            assert words.shape == (rows, 8, 64) and words.stride() == (1, 64 * rows, rows)
        assert [call.args for call in vendor._C.set_dry_run.call_args_list] == [(True,), (False,)]
    finally:
        _warmup_wo_kernels.cache_clear()


@pytest.mark.parametrize("enabled,eligible", [(False, False), (True, False), (True, True)])
def test_project_output_consumes_padded_input_and_writes_destination(monkeypatch, enabled, eligible):
    calls = []

    def fused(projector, x, out, *, packed_scale=None):
        assert packed_scale is None
        calls.append("fused")
        if eligible:
            out.copy_(x.flatten(1))
        return eligible

    def fallback(x, out):
        calls.append("fallback")
        out.copy_(x.flatten(1))

    monkeypatch.setattr("vllm_ascend.attention.deepgemm_wo_projection.try_project_wo", fused)
    projector = SimpleNamespace(_forward_o_proj=fallback)
    attn = SimpleNamespace(dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=projector)))
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    impl.use_deepgemm_wo_projection = enabled
    in_rows = torch.arange(4).view(2, 1, 2)
    dest = torch.empty((3, 2), dtype=in_rows.dtype)
    assert impl._project_output(attn, in_rows, dest, projected=dest) is dest
    assert calls == (["fused"] if eligible else ["fused", "fallback"] if enabled else ["fallback"])
    assert dest.tolist() == [[0, 1], [2, 3], [0, 0]]


@pytest.mark.parametrize("enabled, eligible", [(False, False), (True, False), (True, True)])
def test_packed_attention_output_passes_scales_to_fused_projection(monkeypatch, enabled, eligible):
    values = torch.empty((2, 8, 4096), dtype=torch.float8_e4m3fn)
    scale = torch.empty((8, 64, 2), dtype=torch.int16).permute(2, 0, 1)
    output = torch.empty((2, 5120), dtype=torch.bfloat16)
    projector = object()

    def fused(projector_arg, values_arg, output_arg, *, packed_scale):
        assert projector_arg is projector
        assert values_arg is values
        assert output_arg is output
        assert packed_scale is scale
        if eligible:
            output_arg.fill_(3)
        return eligible

    dispatch = Mock(side_effect=fused)
    monkeypatch.setattr("vllm_ascend.attention.deepgemm_wo_projection.try_project_wo", dispatch)
    impl = AscendDSAV41Impl.__new__(AscendDSAV41Impl)
    impl.use_deepgemm_wo_projection = enabled
    assert impl._try_project_output(projector, values, output, packed_scale=scale) is eligible
    assert dispatch.call_count == int(enabled)
    if eligible:
        assert torch.all(output == 3)
