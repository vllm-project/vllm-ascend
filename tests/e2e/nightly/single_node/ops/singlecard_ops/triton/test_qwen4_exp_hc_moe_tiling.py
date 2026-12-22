# SPDX-License-Identifier: Apache-2.0
"""Exercise measured Qwen HC/MoE tiling and fallback contracts."""

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _get_hc_combine_tla_kernel,
    _hc_combine_final,
    _hc_combine_final_rowpair,
    combine_final,
    try_hc_combine_mix,
)


@pytest.mark.parametrize(
    "rows,dtype",
    [(rows, dtype) for dtype in (torch.bfloat16, torch.float16, torch.float32) for rows in (15, 16, 17)]
    + [(rows, torch.bfloat16) for rows in (0, 1, 1792)],
)
@torch.inference_mode()
def test_hc_channels_and_fallback(rows, dtype):
    r = torch.randn(rows, 10256, device="npu", dtype=dtype)[:, :10240]
    x = torch.randn(rows, 2576, device="npu", dtype=dtype)[:, :2560]
    g = torch.randn(rows, 6, device="npu", dtype=dtype)[:, 1:5]
    expected = (
        (r.reshape(rows, 4, 2560).float() + x.float()[:, None, :] * g.float()[:, :, None])
        .reshape(rows, 10240)
        .to(dtype)
    )
    torch.testing.assert_close(_hc_combine_final(r, x, g, 4), expected, rtol=1e-5, atol=1e-5)
    expected = (r.reshape(rows, 4, 2560).float() + x.float()[:, None, :]).reshape(rows, 10240).to(dtype)
    torch.testing.assert_close(_hc_combine_final(r, x, None, 4), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("rows", [2048, 2049, 4096])
@torch.inference_mode()
def test_a3_tla_combine_final(rows):
    if _get_hc_combine_tla_kernel() is None:
        pytest.skip("Requires the A3 TLA vector backend")
    kwargs = dict(device="npu", dtype=torch.bfloat16)
    residual = torch.randn(rows, 8192, **kwargs)
    block = torch.randn(rows, 2048, **kwargs)
    weights = torch.randn(rows, 4, **kwargs)
    weights[-1] = torch.tensor([0, 0.5, -1, 2], **kwargs)
    reference = residual.view(rows, 4, 2048).float() + block[:, None].float() * weights[:, :, None].float()
    baseline = _hc_combine_final_rowpair(residual, block, weights, 4, rows, 2048)
    result = combine_final(residual, block, weights, 4)
    assert torch.equal(result.view(torch.int16), reference.bfloat16().view_as(result).view(torch.int16))
    assert torch.equal(result.view(torch.int16), baseline.view(torch.int16))


@pytest.mark.parametrize("rows", [16, 2048])
@pytest.mark.parametrize("blocked", [0, 1, 2], ids=["residual", "block", "injection"])
@torch.inference_mode()
def test_hc_combine_blocked_input(rows, blocked):
    import torch_npu

    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    original = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        torch.npu.config.allow_internal_format = True
        inputs = [torch.randn(rows, width, device="npu", dtype=torch.bfloat16) for width in (8192, 2048, 4)]
        expected = combine_final(inputs[0], inputs[1], inputs[2], hc_count=4)
        inputs[blocked] = torch_npu.npu_format_cast(inputs[blocked], ACL_FORMAT_FRACTAL_NZ)
        assert torch_npu.get_npu_format(inputs[blocked]) == ACL_FORMAT_FRACTAL_NZ
        result = combine_final(inputs[0], inputs[1], inputs[2], hc_count=4)
        assert torch.equal(expected.view(torch.int16), result.view(torch.int16))
    finally:
        torch.npu.config.allow_internal_format = original


@pytest.mark.parametrize("rows", [3072, 3073, 3076, 3105, 4095, 4096])
@torch.inference_mode()
def test_hc_mix_prefill_matches_rowpair_and_textgr(rows):
    if _get_hc_combine_tla_kernel() is None:
        pytest.skip("Requires the A3 TLA mixed backend")
    pytest.importorskip("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")
    opts = dict(device="npu", dtype=torch.bfloat16)
    x = torch.randn(rows, 8192, **opts)
    block = torch.randn(rows, 2048, **opts)
    weights = torch.rand(rows, 4, **opts) * 2
    gamma = torch.randn(8192, device="npu") * 0.1
    down = torch.randn(272, 8192, **opts) * 0.01
    up = torch.randn(8192, 256, **opts) * 0.04
    x[:32].zero_()
    block[:32].zero_()
    weights[-1] = torch.tensor([0, 0.5, -1, 2], **opts)
    inputs = (x, block, weights, gamma, down, up)

    def check(result):
        assert result is not None
        combined = _hc_combine_final_rowpair(x, block, weights, 4, rows, 2048)
        ref = torch.ops.cann_ops_transformer.text_gated_residual(
            combined.unsqueeze(0),
            down[:256],
            up,
            w_gate=down[256:260],
            channels=4,
            gamma=gamma,
            eps=1e-6,
            need_backward=False,
        )
        for actual, expected in zip(result, (combined, ref[0].squeeze(0), ref[1].squeeze(0)), strict=True):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    check(try_hc_combine_mix(*inputs))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = try_hc_combine_mix(*inputs)
    # Exercise gate-slot reuse and the final partial tile across replays.
    down[260:].fill_(float("nan"))
    for tile in sorted({0, min(48, (rows - 1) // 64), (rows - 1) // 64}):
        block[tile * 64 : (tile + 1) * 64].neg_()
        graph.replay()
        check(result)
