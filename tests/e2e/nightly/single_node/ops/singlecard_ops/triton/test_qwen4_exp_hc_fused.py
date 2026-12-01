# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from torch import nn

from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual
from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final

pytest.importorskip("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")


def make_hc(use_combine, hc_per_branch_norm=True):
    # Exercise the checkpoint-facing weight preparation without distributed
    # Linear initialization; the operator consumes these ordinary ND tensors.
    module = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
    nn.Module.__init__(module)
    module.config = SimpleNamespace(hc_lowrank=320, rms_norm_eps=1e-6, hc_per_branch_norm=hc_per_branch_norm)
    module.hc_count = 4
    module.hidden_size = 2560
    module.use_combine = use_combine
    module._textgr_enabled = hc_per_branch_norm
    for name in ("_textgr_gamma", "_textgr_down", "_textgr_up", "_textgr_gate", "_textgr_nz_down", "_textgr_nz_up"):
        module.register_buffer(name, None, persistent=False)
    module.hc_norm = nn.Linear(10240, 1, bias=False, dtype=torch.bfloat16, device="npu")
    module.hc_norm.weight.data = torch.randn(10240, device="npu", dtype=torch.bfloat16) * 0.1
    down = nn.Linear(10240, 336 if use_combine else 320, bias=False, dtype=torch.bfloat16, device="npu")
    if use_combine:
        module.input_mix_weight_down_block_inject = down
    else:
        module.input_mix_weight_down = down
    module.input_mix_weight_up = nn.Linear(320, 10240, bias=False, dtype=torch.bfloat16, device="npu")
    module.prepare_textgr_weights()
    return module


def reference_mix(module, x):
    groups = x.float().reshape(-1, 4, 2560)
    norm = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + module.config.rms_norm_eps)
    norm = (norm.flatten(1) * (1 + module.hc_norm.weight.float())).to(x.dtype)
    lowrank = F.linear(norm, module._textgr_down)
    lowrank = F.silu(lowrank.float() / 4).to(x.dtype)
    gates = F.linear(lowrank, module._textgr_up)
    mixed = (norm.float() * gates.float().sigmoid()).reshape(-1, 4, 2560).mean(1).to(x.dtype)
    injection = None
    if module.use_combine:
        injection = (2 * torch.sigmoid(F.linear(norm, module._textgr_gate).float() / 4)).to(x.dtype)
    return mixed, injection


@pytest.mark.parametrize("tokens", [1, 4, 512, 1024, 4096])
@pytest.mark.parametrize("use_combine", [False, True])
@torch.inference_mode()
def test_mix_and_pending_combine(tokens, use_combine):
    torch.manual_seed(21794)
    module = make_hc(use_combine)
    x = torch.randn(tokens, 10240, device="npu", dtype=torch.bfloat16)
    expected, expected_injection = reference_mix(module, x)
    residual, mixed, injection = module.mix(x)
    assert residual is x
    torch.testing.assert_close(mixed, expected, atol=0.02, rtol=0.02)
    if use_combine:
        torch.testing.assert_close(injection, expected_injection, atol=0.02, rtol=0.02)
    else:
        assert injection is None

    block = torch.randn(tokens, 2560, device="npu", dtype=torch.bfloat16)
    final_injection = torch.rand(tokens, 4, device="npu", dtype=torch.bfloat16) * 2
    combined = x.float().reshape(-1, 4, 2560) + block.float()[:, None] * final_injection.float()[:, :, None]
    combined = combined.flatten(1).to(x.dtype)
    actual_residual, actual_mixed, _ = module.combine_and_mix(x, block, final_injection)
    torch.testing.assert_close(actual_residual, combined, atol=0, rtol=0)
    torch.testing.assert_close(actual_mixed, reference_mix(module, combined)[0], atol=0.02, rtol=0.02)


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


@pytest.mark.parametrize("tokens", [0, 1, 4, 40, 64, 80, 128, 160, 512, 1024])
@pytest.mark.parametrize("use_combine", [False, True])
@torch.inference_mode()
def test_single_op_nz_matches_stock_and_captures_npu_graph(tokens, use_combine):
    try:
        import vllm_ascend.vllm_ascend_C  # noqa: F401
    except Exception:
        pytest.skip("vllm_ascend_C extension is unavailable")
    c_ascend = getattr(torch.ops, "_C_ascend", None)
    if c_ascend is None or not hasattr(c_ascend, "npu_hc_gated_residual_nz"):
        pytest.skip("npu_hc_gated_residual_nz custom op is not built")
    if not torch._C._dispatch_has_kernel_for_dispatch_key("_C_ascend::npu_hc_gated_residual_nz", "PrivateUse1"):
        pytest.skip("npu_hc_gated_residual_nz custom op has no PrivateUse1 kernel")
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(20261201 + tokens * 2 + int(use_combine))
    stock_mod = make_hc(use_combine)
    nz_mod = make_hc(use_combine)
    nz_mod._SINGLE_OP_NZ_MIN_ROWS = 1
    nz_mod._down_linear().weight.data.copy_(stock_mod._down_linear().weight.data)
    nz_mod.input_mix_weight_up.weight.data.copy_(stock_mod.input_mix_weight_up.weight.data)
    nz_mod.hc_norm.weight.data = stock_mod.hc_norm.weight.data.clone()
    nz_mod.prepare_textgr_weights()
    assert nz_mod.prepare_textgr_nz_weights(release_nd=True)

    x = torch.randn(tokens, 10240, device="npu", dtype=torch.bfloat16) * 0.2
    block = torch.randn(tokens, 2560, device="npu", dtype=torch.bfloat16) * 0.2
    prev_inj = torch.rand(tokens, 4, device="npu", dtype=torch.bfloat16) * 2.0

    _, nz_mixed, nz_inj = nz_mod.mix(x)
    if tokens > 0:
        _, ref_mixed, ref_inj = stock_mod.mix(x)
        torch.testing.assert_close(nz_mixed, ref_mixed, atol=8e-3, rtol=8e-3)
        if use_combine:
            torch.testing.assert_close(nz_inj, ref_inj, atol=0, rtol=0)
        else:
            assert nz_inj is None

    nz_comb, nz_cmixed, nz_cinj = nz_mod.combine_and_mix(x, block, prev_inj)
    if tokens > 0:
        ref_comb, ref_cmixed, ref_cinj = stock_mod.combine_and_mix(x, block, prev_inj)
        torch.testing.assert_close(nz_comb, ref_comb, atol=0, rtol=0)
        torch.testing.assert_close(nz_cmixed, ref_cmixed, atol=8e-3, rtol=8e-3)
        if use_combine:
            torch.testing.assert_close(nz_cinj, ref_cinj, atol=0, rtol=0)
        else:
            assert nz_cinj is None
