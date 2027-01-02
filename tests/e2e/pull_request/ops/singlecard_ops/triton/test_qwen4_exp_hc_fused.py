# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import torch_npu
from torch import nn

from tests.e2e.pull_request.ops.singlecard_ops.triton.dcp_test_utils import assert_dcp_close
from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.qwen4_exp import hc_fused
from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual
from vllm_ascend.ops.triton.qwen4_exp import hc_decode, hc_prefill
from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final

pytest.importorskip("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")


def _assert_accuracy(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert_dcp_close(actual, expected)


def make_hc(use_combine, hc_per_branch_norm=True, *, hidden=2560, rank=320):
    # Exercise the checkpoint-facing weight preparation without distributed
    # Linear initialization; the operator consumes these ordinary ND tensors.
    module = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
    nn.Module.__init__(module)
    module.config = SimpleNamespace(hc_lowrank=rank, rms_norm_eps=1e-6, hc_per_branch_norm=hc_per_branch_norm)
    module.hc_count = 4
    module.hidden_size = hidden
    width = module.hc_count * hidden
    module.use_combine = use_combine
    module._textgr_enabled = hc_per_branch_norm
    module._textgr_gamma = None
    module._textgr_nz_down = module._textgr_nz_up = None
    module.hc_norm = nn.Linear(width, 1, bias=False, dtype=torch.bfloat16, device="npu")
    module.hc_norm.weight.data = torch.randn(width, device="npu", dtype=torch.bfloat16) * 0.1
    down = nn.Linear(width, rank + 16 if use_combine else rank, bias=False, dtype=torch.bfloat16, device="npu")
    if use_combine:
        module.input_mix_weight_down_block_inject = down
    else:
        module.input_mix_weight_down = down
    module.input_mix_weight_up = nn.Linear(rank, width, bias=False, dtype=torch.bfloat16, device="npu")
    module.prepare_textgr_weights()
    return module


def reference_mix(module, x):
    groups = x.float().reshape(-1, 4, module.hidden_size)
    norm = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + module.config.rms_norm_eps)
    norm = (norm.flatten(1) * (1 + module.hc_norm.weight.float())).to(x.dtype)
    down = module.input_mix_weight_down_block_inject if module.use_combine else module.input_mix_weight_down
    w_down = down.weight[: module.config.hc_lowrank] if module.use_combine else down.weight
    lowrank = F.linear(norm, w_down)
    lowrank = F.silu(lowrank.float() / 4).to(x.dtype)
    gates = F.linear(lowrank, module.input_mix_weight_up.weight)
    mixed = (norm.float() * gates.float().sigmoid()).reshape(-1, 4, module.hidden_size).mean(1).to(x.dtype)
    injection = None
    if module.use_combine:
        w_gate = down.weight[module.config.hc_lowrank : module.config.hc_lowrank + module.hc_count]
        injection = (2 * torch.sigmoid(F.linear(norm, w_gate).float() / 4)).to(x.dtype)
    return mixed, injection


@pytest.mark.parametrize("tokens", [1, 4, 512, 4096])
@pytest.mark.parametrize("use_combine", [False, True])
@torch.inference_mode()
def test_mix_and_pending_combine(tokens, use_combine):
    torch.manual_seed(21794)
    module = make_hc(use_combine)
    x = torch.randn(tokens, 10240, device="npu", dtype=torch.bfloat16)
    expected, expected_injection = reference_mix(module, x)
    residual, mixed, injection = module.mix(x)
    assert residual is x
    _assert_accuracy(mixed, expected)
    if use_combine:
        _assert_accuracy(injection, expected_injection)
    else:
        assert injection is None

    block = torch.randn(tokens, 2560, device="npu", dtype=torch.bfloat16)
    final_injection = torch.rand(tokens, 4, device="npu", dtype=torch.bfloat16) * 2
    combined = x.float().reshape(-1, 4, 2560) + block.float()[:, None] * final_injection.float()[:, :, None]
    combined = combined.flatten(1).to(x.dtype)
    actual_residual, actual_mixed, _ = module.combine_and_mix(x, block, final_injection)
    torch.testing.assert_close(actual_residual, combined, atol=0, rtol=0)
    _assert_accuracy(actual_mixed, reference_mix(module, combined)[0])


@pytest.mark.parametrize(
    "rows,hidden,rank,inject,with_combine",
    [
        (1, 2048, 256, True, False),
        (28, 2048, 256, True, True),
        (32, 2048, 256, False, True),
        (32, 2048, 256, True, False),
        (17, 2560, 320, True, True),
        (32, 2560, 320, False, False),
    ],
)
@torch.inference_mode()
def test_compiled_nd_decode_replay(rows, hidden, rank, inject, with_combine):
    """Trace the ND path at prefill size, warm a decode bucket, then capture and replay it."""
    torch.manual_seed(21794)
    module = make_hc(inject, hidden=hidden, rank=rank)
    if inject:
        module.input_mix_weight_down_block_inject.weight[rank + module.hc_count :].fill_(float("nan"))
    width = module.hc_count * hidden
    sample = torch.randn(512, width, device="npu", dtype=torch.bfloat16)
    block_sample = torch.randn(512, hidden, device="npu", dtype=torch.bfloat16)
    inj_sample = torch.rand(512, module.hc_count, device="npu", dtype=torch.bfloat16) * 2
    # Use a nonzero row slice on the 28-row case to exercise HC SP shard offsets.
    x = sample[rows : 2 * rows] if rows == 28 else sample[:rows].clone()
    block = block_sample[:rows].clone()
    prev_inj = inj_sample[:rows].clone()
    fn = module.combine_and_mix if with_combine else module.mix
    run = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)

    def call(res, blk=None, inj=None):
        return run(res, blk, inj) if with_combine else run(res)

    def expected_for(res, blk, inj):
        if with_combine:
            comb = (res.float().reshape(-1, 4, hidden) + blk.float()[:, None] * inj.float()[:, :, None]).flatten(1)
            comb = comb.to(res.dtype)
        else:
            comb = res
        exp_mix, exp_gate = reference_mix(module, comb)
        return comb, exp_mix, exp_gate

    with patch.object(hc_decode, "_run_decode", wraps=hc_decode._run_decode) as launch:
        _, large, _ = call(sample, block_sample, inj_sample)
        launch.assert_not_called()
        _assert_accuracy(large, expected_for(sample, block_sample, inj_sample)[1])
        expect_decode = not (is_950() and rank == 320)
        call(x, block, prev_inj)
        assert launch.call_count == int(expect_decode)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            combined_out, mixed, gate = call(x, block, prev_inj)
        assert launch.call_count == 2 * int(expect_decode)
        expect_fused_norm = with_combine and hc_prefill.TUNING is not None
        for invocation in launch.call_args_list:
            assert (invocation.kwargs.get("normalized") is not None) == expect_fused_norm

    for start in (0, 512 - rows, 0):
        x.copy_(sample[start : start + rows])
        if with_combine:
            block.copy_(block_sample[start : start + rows])
            prev_inj.copy_(inj_sample[start : start + rows])
        graph.replay()
        torch.npu.synchronize()
        exp_comb, expected, expected_gate = expected_for(x, block, prev_inj)
        if with_combine:
            torch.testing.assert_close(combined_out, exp_comb, atol=0, rtol=0)
        _assert_accuracy(mixed, expected)
        if inject:
            _assert_accuracy(gate, expected_gate)
        else:
            assert gate is None


@pytest.fixture
def nz_enabled():
    if not hc_fused._textgr_decomposed_nz_supported():
        pytest.skip("TextGR NZ is unavailable on this device")
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        torch.npu.config.allow_internal_format = True
        yield
    finally:
        torch.npu.config.allow_internal_format = previous


@pytest.mark.parametrize("rows,norm", [(79, "_hc_combine_final_norm"), (80, "_hc_combine_final_norm_segmented")])
@torch.inference_mode()
def test_nz_combine_and_mix_graph(rows, norm, nz_enabled):
    torch.manual_seed(21794)
    module = make_hc(True)
    assert module.prepare_textgr_nz_weights()
    x = torch.randn(rows, 10240, device="npu", dtype=torch.bfloat16)
    block = torch.randn(rows, 2560, device="npu", dtype=x.dtype)
    injection = torch.rand(rows, 4, device="npu", dtype=x.dtype) * 2
    # Warm the real NZ kernels before capture. Let capture select the path itself.
    with patch.object(hc_fused, "_hc_decomposed_scope_active", return_value=True):
        module.combine_and_mix(x, block, injection)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with patch.object(hc_fused, norm, wraps=getattr(hc_fused, norm)) as selected:
        with torch.npu.graph(graph):
            residual, mixed, gate = module.combine_and_mix(x, block, injection)
        selected.assert_called_once()
    block.normal_()
    graph.replay()
    torch.npu.synchronize()
    combined = x.float().reshape(rows, 4, 2560) + block.float()[:, None] * injection.float()[:, :, None]
    combined = combined.flatten(1).to(x.dtype)
    expected_mix, expected_gate = reference_mix(module, combined)
    torch.testing.assert_close(residual, combined, atol=0, rtol=0)
    _assert_accuracy(mixed, expected_mix)
    _assert_accuracy(gate, expected_gate)


@pytest.mark.parametrize("tokens", [0, 1, 7])
@pytest.mark.parametrize("with_injection", [False, True])
@torch.inference_mode()
def test_combine_uses_final_weights(tokens, with_injection):
    x = torch.randn(tokens, 10240, device="npu", dtype=torch.bfloat16)
    block = torch.randn(tokens, 2560, device="npu", dtype=torch.bfloat16)
    # Zero weights distinguish final weights from logits (sigmoid(0) != 0).
    injection = torch.zeros(tokens, 4, device="npu", dtype=x.dtype) if with_injection else None
    expected = x if with_injection else (x.float().reshape(-1, 4, 2560) + block.float()[:, None]).flatten(1).to(x.dtype)
    torch.testing.assert_close(combine_final(x, block, injection, 4), expected, atol=0, rtol=0)


def test_shared_hc_norm_uses_upstream_implementation():
    module = make_hc(True, hc_per_branch_norm=False)
    module.prepare_textgr_weights()
    assert module._textgr_enabled is False
    assert module._textgr_gamma is None


@torch.inference_mode()
def test_reject_incompatible_inputs():
    module = make_hc(True)
    x = torch.zeros(1, 10240, device="npu", dtype=torch.bfloat16)
    block = torch.zeros(1, 2560, device="npu", dtype=x.dtype)
    with pytest.raises(ValueError, match="model input"):
        module.mix(x.unsqueeze(0))
    with pytest.raises(ValueError, match="block output"):
        combine_final(x, block[:, :-1], None, 4)
    with pytest.raises(ValueError, match="final injection"):
        combine_final(x, block, torch.zeros(1, 3, device="npu"), 4)
    with pytest.raises(ValueError, match="divisible"):
        combine_final(torch.zeros(1, 10242, device="npu"), block, None, 4)
    with pytest.raises(ValueError, match="inner strides"):
        combine_final(x, block, torch.zeros(1, 8, device="npu")[:, ::2], 4)
    with pytest.raises(ValueError, match="inner strides"):
        combine_final(torch.zeros(1, 20480, device="npu")[:, ::2], block, None, 4)
    cpu_residual = torch.zeros(1, 10240)
    cpu_block = torch.ones(1, 2560)
    expected = cpu_residual.reshape(1, 4, 2560) + cpu_block[:, None]
    torch.testing.assert_close(combine_final(cpu_residual, cpu_block, None, 4), expected.flatten(1))
