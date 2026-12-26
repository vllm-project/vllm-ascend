# SPDX-License-Identifier: Apache-2.0
"""Exercise measured Qwen HC/MoE tiling and fallback contracts."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
from vllm.utils.math_utils import round_up

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.dcp_test_utils import assert_dcp_close
from vllm_ascend.device.device_config import check_ascend_device_type
from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual
from vllm_ascend.ops.triton.qwen4_exp import hc, hc_prefill
from vllm_ascend.ops.triton.triton_utils import get_aicore_num
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

_STREAMS = 4
_HIDDEN_SIZE = 2048
_RANK = 256
_WIDTH = _STREAMS * _HIDDEN_SIZE
_DOWN_COLS = round_up(_RANK + _STREAMS, 16)
_EPS = 1e-6


@pytest.fixture(scope="module")
def hc_prefill_enabled():
    check_ascend_device_type()
    return hc._hc_prefill_supported()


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


@pytest.mark.parametrize("rows", [2048, 2049, 4096, 4097])
@torch.inference_mode()
def test_hc_prefill_combine_final(rows, hc_prefill_enabled):
    if not hc_prefill_enabled:
        pytest.skip("Requires HC prefill support")

    torch.manual_seed(rows)
    kwargs = dict(device="npu", dtype=torch.bfloat16)
    residual = torch.randn(rows, _WIDTH, **kwargs)
    block = torch.randn(rows, _HIDDEN_SIZE, **kwargs)
    weights = torch.randn(rows, _STREAMS, **kwargs)
    weights[-1] = torch.tensor([0, 0.5, -1, 2], **kwargs)
    reference = (
        residual.view(rows, _STREAMS, _HIDDEN_SIZE).float() + block[:, None].float() * weights[:, :, None].float()
    )
    baseline = hc._hc_combine_final_rowpair(residual, block, weights, _STREAMS, rows, _HIDDEN_SIZE)
    kernel = hc_prefill._hc_prefill_combine_kernel
    with patch.object(hc_prefill, "_hc_prefill_combine_kernel") as launch:
        launch.__getitem__.side_effect = kernel.__getitem__
        result = hc.combine_final(residual, block, weights, _STREAMS)
        launch.__getitem__.assert_called_once_with((rows,))
    assert torch.equal(result.view(torch.int16), reference.bfloat16().view_as(result).view(torch.int16))
    assert torch.equal(result.view(torch.int16), baseline.view(torch.int16))


@contextmanager
def _nz_activation(tensor):
    original = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        torch.npu.config.allow_internal_format = True
        nz = torch_npu.npu_format_cast(tensor, ACL_FORMAT_FRACTAL_NZ)
        assert torch_npu.get_npu_format(nz) == ACL_FORMAT_FRACTAL_NZ
        yield nz
    finally:
        torch.npu.config.allow_internal_format = original


@pytest.mark.parametrize("rows", [16, 2048])
@pytest.mark.parametrize("blocked", [0, 1, 2], ids=["residual", "block", "injection"])
@torch.inference_mode()
def test_hc_combine_blocked_input(rows, blocked):
    widths = (_WIDTH, _HIDDEN_SIZE, _STREAMS)
    inputs = [torch.randn(rows, width, device="npu", dtype=torch.bfloat16) for width in widths]
    expected = hc.combine_final(*inputs, _STREAMS)
    with _nz_activation(inputs[blocked]) as nz:
        inputs[blocked] = nz
        result = hc.combine_final(*inputs, _STREAMS)
    assert torch.equal(expected.view(torch.int16), result.view(torch.int16))


@pytest.mark.parametrize(
    "rows,use_combine",
    [(n, True) for n in (None, 3072, 3073, 3076, 3105, 3456, 3457, 3584, 3585, 3840, 3841, 4095, 4096, 6144)]
    + [(None, False), (3073, False)],
)
@torch.inference_mode()
def test_hc_mix_prefill_matches_rowpair_and_textgr(rows, use_combine, hc_prefill_enabled):
    if not hc_prefill_enabled:
        pytest.skip("Requires HC prefill support")
    if rows is None:
        rows = get_current_hardware_profile().qwen4exp_hc_prefill_mix_min_rows

    torch.manual_seed(rows)
    opts = dict(device="npu", dtype=torch.bfloat16)
    # A padded SP shard on the second TP rank is a contiguous view with a nonzero offset.
    x = torch.randn(rows, _WIDTH, **opts) if use_combine else torch.randn(2 * rows, _WIDTH, **opts)[rows:]
    block = torch.randn(rows, _HIDDEN_SIZE, **opts)
    weights = torch.rand(rows, _STREAMS, **opts) * 2
    gamma = torch.randn(_WIDTH, device="npu") * 0.1
    down = torch.randn(_DOWN_COLS if use_combine else _RANK, _WIDTH, **opts) * 0.01
    up = torch.randn(_WIDTH, _RANK, **opts) * 0.04
    profile = get_current_hardware_profile()
    tile_rows = profile.qwen4exp_hc_prefill_tile[0]
    x[:tile_rows].zero_()
    block[:tile_rows].zero_()
    weights[-1] = torch.tensor([0, 0.5, -1, 2], **opts)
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
                try:
                    assert_dcp_close(actual, expected)
                except AssertionError as exc:
                    error = (actual.float() - expected.float()).abs().max().item()
                    raise AssertionError(f"{context}, max absolute error {error}") from exc

    with ExitStack() as stack:
        launches = []
        for name in ("_hc_prefill_combine_kernel", "_hc_down_project_kernel", "_hc_up_mix_kernel"):
            kernel = getattr(hc_prefill, name)
            wrapped = stack.enter_context(patch.object(hc_prefill, name))
            wrapped.__getitem__.side_effect = kernel.__getitem__
            launches.append(wrapped.__getitem__)
        if rows == 3076:
            with _nz_activation(block) as nz_block:
                check(module.combine_and_mix(x, nz_block, weights), "eager NZ")
        else:
            check(module.combine_and_mix(x, block, weights), "eager")
        assert all(op.call_count == 1 for op in launches)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            result = module.combine_and_mix(x, block, weights)
        group_rows = tile_rows * get_aicore_num() if profile.qwen4exp_hc_recompute_norm else rows
        expected_rows = [min(group_rows, rows - start) for start in range(0, rows, group_rows)]
        assert [call.args[0][0] for call in launches[0].call_args_list[1:]] == expected_rows
        assert all(op.call_count == 1 + len(expected_rows) for op in launches)
    if profile.qwen4exp_hc_recompute_norm:
        # Compare the same projection tiles with and without recomputation.
        materialized = replace(profile, qwen4exp_hc_recompute_norm=False)
        with patch.object(hc_prefill, "get_current_hardware_profile", return_value=materialized):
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


@torch.inference_mode()
def test_hc_mix_prefill_generalized_geometry(hc_prefill_enabled):
    """Verify non-default power-of-two HC dimensions and custom epsilon without hardcoded constants."""
    if not hc_prefill_enabled:
        pytest.skip("Requires HC prefill support")
    rows = get_current_hardware_profile().qwen4exp_hc_prefill_mix_min_rows
    streams, hidden, rank, down_cols, eps = 2, 1024, 128, 144, 1e-5
    width = streams * hidden
    torch.manual_seed(950)
    opts = dict(device="npu", dtype=torch.bfloat16)
    x = torch.randn(rows, width, **opts)
    block = torch.randn(rows, hidden, **opts)
    weights = torch.rand(rows, streams, **opts) * 2
    gamma = torch.randn(width, device="npu", dtype=torch.float32) * 0.1
    down = torch.randn(down_cols, width, **opts) * 0.01
    down[rank + streams :].fill_(float("nan"))
    up = torch.randn(width, rank, **opts) * 0.04

    out = hc.try_hc_combine_mix(x, block, weights, gamma, down, up, eps=eps)
    assert out is not None
    combined, mixed, next_injection = out
    ref_combined = hc._hc_combine_final_rowpair(x, block, weights, streams, rows, hidden)
    assert torch.equal(combined.view(torch.int16), ref_combined.view(torch.int16))
    norm = ref_combined.float().view(rows, streams, hidden)
    inv = torch.rsqrt(norm.square().mean(-1, keepdim=True) + eps)
    x_norm = ((norm * inv).flatten(1) * (1.0 + gamma)).bfloat16().float()
    proj = (x_norm @ down[: rank + streams].float().T).bfloat16().float() / streams
    low = torch.nn.functional.silu(proj[:, :rank]).bfloat16().float()
    gates = (low @ up.float().T).bfloat16().float().sigmoid()
    ref_mixed = (x_norm * gates).view(rows, streams, hidden).mean(1).bfloat16()
    ref_inj = (2.0 * proj[:, rank:].sigmoid()).bfloat16()
    assert_dcp_close(mixed, ref_mixed)
    assert_dcp_close(next_injection, ref_inj)
