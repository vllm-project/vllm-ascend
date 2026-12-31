# SPDX-License-Identifier: Apache-2.0
"""Exercise measured Qwen HC/MoE tiling and fallback contracts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
from vllm.utils.math_utils import round_up

from tests.e2e.pull_request.ops.singlecard_ops.triton.dcp_test_utils import assert_dcp_close
from vllm_ascend.device.device_config import check_ascend_device_type
from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual
from vllm_ascend.ops.triton.qwen4_exp import hc, hc_prefill

_STREAMS = 4
_HIDDEN_SIZE = 2048
_RANK = 256
_WIDTH = _STREAMS * _HIDDEN_SIZE
_DOWN_COLS = round_up(_RANK + _STREAMS, 16)
_EPS = 1e-6
_COMBINE_MIN_ROWS = hc_prefill.COMBINE_MIN_ROWS


@pytest.fixture(scope="module")
def hc_prefill_tuning():
    check_ascend_device_type()
    if not hc._hc_prefill_supported():
        pytest.skip("Requires HC prefill support on A3 or A5")
    return hc_prefill.TUNING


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
    torch.testing.assert_close(hc._hc_combine_final(r, x, g, 4), expected, rtol=1e-5, atol=1e-5)
    expected = (r.reshape(rows, 4, 2560).float() + x.float()[:, None, :]).reshape(rows, 10240).to(dtype)
    torch.testing.assert_close(hc._hc_combine_final(r, x, None, 4), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("rows", [_COMBINE_MIN_ROWS - 1, _COMBINE_MIN_ROWS, _COMBINE_MIN_ROWS + 1])
@torch.inference_mode()
def test_hc_prefill_combine_final(rows, hc_prefill_tuning):
    torch.manual_seed(rows)
    opts = dict(device="npu", dtype=torch.bfloat16)
    residual = torch.randn(rows, _WIDTH, **opts)
    block = torch.randn(rows, _HIDDEN_SIZE, **opts)
    weights = torch.randn(rows, _STREAMS, **opts)
    weights[-1] = torch.tensor([0, 0.5, -1, 2], **opts)
    expected = (
        residual.view(rows, _STREAMS, _HIDDEN_SIZE).float() + block[:, None].float() * weights[:, :, None].float()
    )
    with patch.object(hc_prefill, "_launch_combine", wraps=hc_prefill._launch_combine) as launch:
        result = hc.combine_final(residual, block, weights, _STREAMS)
        assert launch.call_count == int(rows >= _COMBINE_MIN_ROWS)
    assert torch.equal(result.view(torch.int16), expected.bfloat16().view_as(result).view(torch.int16))


def _mix_inputs(rows, use_combine):
    torch.manual_seed(rows)
    opts = dict(device="npu", dtype=torch.bfloat16)
    # A padded SP shard on the second TP rank is a contiguous view with a nonzero offset.
    x = torch.randn(rows, _WIDTH, **opts) if use_combine else torch.randn(2 * rows, _WIDTH, **opts)[rows:]
    block = torch.randn(rows, _HIDDEN_SIZE, **opts)
    weights = torch.rand(rows, _STREAMS, **opts) * 2
    gamma = torch.randn(_WIDTH, device="npu") * 0.1
    down = torch.randn(_DOWN_COLS if use_combine else _RANK, _WIDTH, **opts) * 0.01
    up = torch.randn(_WIDTH, _RANK, **opts) * 0.04
    tile_rows = hc_prefill.PROJECTION_TILE[0]
    x[:tile_rows].zero_()
    block[:tile_rows].zero_()
    weights[-1] = torch.tensor([0, 0.5, -1, 2], **opts)
    return x, block, weights, gamma, down, up


def _mix_cases():
    if hc_prefill.TUNING is None:
        return []
    minimum = hc_prefill.TUNING.mix_min_rows
    tile_rows = hc_prefill.PROJECTION_TILE[0]
    rows = [minimum, minimum + 1, 3076, 4095, 4096]
    if hc_prefill.TUNING.recompute_norm:
        try:
            from vllm_ascend.ops.triton.triton_utils import get_aicore_num, init_device_properties_triton

            init_device_properties_triton()
            wave = get_aicore_num() * tile_rows
            wave_rows = max(2, minimum // wave + 1) * wave
            rows.extend((wave_rows, wave_rows + 1))
        except (AssertionError, AttributeError, ImportError, RuntimeError):
            rows.extend((3584, 3585))
    return [(n, True) for n in dict.fromkeys(n for n in rows if n >= minimum)] + [(minimum, False), (3073, False)]


@pytest.mark.parametrize("rows,use_combine", _mix_cases())
@torch.inference_mode()
def test_hc_mix_prefill_matches_rowpair_and_textgr(rows, use_combine, hc_prefill_tuning):
    x, block, weights, gamma, down, up = _mix_inputs(rows, use_combine)
    tile_rows = hc_prefill.PROJECTION_TILE[0]
    # Bind the test tensors directly, without distributed Linear initialization.
    module = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
    torch.nn.Module.__init__(module)
    module.config = HyperConnectionConfig(
        hc_count=_STREAMS,
        hidden_size=_HIDDEN_SIZE,
        hc_lowrank=_RANK,
        rms_norm_eps=_EPS,
        hc_per_branch_norm=True,
    )
    module.hc_count, module.hidden_size = module.config.hc_count, module.config.hidden_size
    module.use_combine = use_combine
    module._textgr_enabled = True
    module._textgr_nz_down = module._textgr_nz_up = None
    module.hc_norm = SimpleNamespace(weight=gamma)
    if use_combine:
        module.input_mix_weight_down_block_inject = SimpleNamespace(weight=down)
    else:
        module.input_mix_weight_down = SimpleNamespace(weight=down)
    module.input_mix_weight_up = SimpleNamespace(weight=up)
    module.prepare_textgr_weights()
    if not module._textgr_enabled:
        pytest.skip("CANN TextGatedResidual is unavailable for the mixed-output reference")

    names = ("combined", "mixed", "next_injection") if use_combine else ("combined", "mixed")

    def live_outputs(result):
        if not use_combine:
            assert result[2] is None
        return result[: len(names)]

    def check(result, phase):
        combined = hc._hc_combine_final_rowpair(x, block, weights, _STREAMS, rows, _HIDDEN_SIZE)
        for name, actual, expected in zip(names, live_outputs(result), live_outputs(module.mix(combined)), strict=True):
            context = f"{phase} {name} at {rows} rows"
            assert actual.shape == expected.shape and actual.dtype == expected.dtype, context
            if name == "combined":
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), context
            else:
                assert_dcp_close(actual, expected)

    with patch.object(hc_prefill, "_launch_mix", wraps=hc_prefill._launch_mix) as launch:
        check(module.combine_and_mix(x, block, weights), "eager")
        launch.assert_called_once()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = module.combine_and_mix(x, block, weights)
    if hc_prefill_tuning.recompute_norm:
        # Compare the same projection tiles with and without recomputation.
        with patch.object(hc_prefill, "TUNING", hc_prefill_tuning._replace(recompute_norm=False)):
            reference = module.combine_and_mix(x, block, weights)
        graph.replay()
        for name, actual, expected in zip(names, live_outputs(result), live_outputs(reference), strict=True):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (name, rows)
    # Exercise the first, middle and last tiles with NaNs in the unused gate rows.
    if use_combine:
        down[module.config.hc_lowrank + module.hc_count :].fill_(float("nan"))
    last_tile = (rows - 1) // tile_rows
    for tile in sorted({0, last_tile // 2, last_tile}):
        block[tile * tile_rows : (tile + 1) * tile_rows].add_(0.25)
        graph.replay()
        check(result, f"replay after updating tile {tile}")
        eager = module.combine_and_mix(x, block, weights)
        for name, actual, expected in zip(names, live_outputs(result), live_outputs(eager), strict=True):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (
                f"replay differs from eager for {name} after updating tile {tile} at {rows} rows"
            )
