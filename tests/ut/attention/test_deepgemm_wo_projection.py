# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.deepgemm_wo_projection import pack_activation_scale, try_project_wo
from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl


def test_packed_scale_preserves_bytes_and_token_order():
    raw = torch.arange(6 * 8 * 64 * 2).to(torch.uint8).view(6, 8, 64, 2)
    packed = pack_activation_scale(raw)
    assert packed.dtype == torch.int16
    assert packed.stride() == (1, 64 * 6, 6)
    assert torch.equal(packed.contiguous().view(torch.uint8).reshape_as(raw), raw)


@pytest.mark.parametrize("rows", [0, 1, 64, 191, 193, 255, 257])
def test_unsupported_graph_does_not_touch_output(rows):
    out = torch.full((rows, 4), 3.0)
    assert not try_project_wo(None, torch.empty(rows, 1), out)
    assert torch.all(out == 3.0)


@pytest.mark.parametrize("enabled,eligible", [(False, False), (True, False), (True, True)])
def test_project_output_consumes_padded_input_and_writes_destination(monkeypatch, enabled, eligible):
    calls = []

    def fused(projector, x, out):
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
    impl.enable_deepgemm_wo_projection = enabled
    in_rows = torch.arange(4).view(2, 1, 2)
    dest = torch.empty((3, 2), dtype=in_rows.dtype)
    assert impl._project_output(attn, in_rows, dest, projected=dest) is dest
    assert calls == (["fused"] if eligible else ["fused", "fallback"] if enabled else ["fallback"])
    assert dest.tolist() == [[0, 1], [2, 3], [0, 0]]
