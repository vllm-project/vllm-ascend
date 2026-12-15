# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import torch_npu
from torch import nn

from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual, _textgr_cann_mix
from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final

pytest.importorskip("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")


def make_hc(use_combine, hc_per_branch_norm=True, *, hidden_size=2560, lowrank=320):
    # Exercise the checkpoint-facing weight preparation without distributed
    # Linear initialization; the operator consumes these ordinary ND tensors.
    module = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
    nn.Module.__init__(module)
    module.config = SimpleNamespace(hc_lowrank=lowrank, rms_norm_eps=1e-6, hc_per_branch_norm=hc_per_branch_norm)
    module.hc_count = 4
    module.hidden_size = hidden_size
    module.use_combine = use_combine
    module._textgr_enabled = hc_per_branch_norm
    module._textgr_gamma = None
    module._textgr_nz_down = module._textgr_nz_up = None
    hyper_width = module.hyper_hidden_size
    module.hc_norm = nn.Linear(hyper_width, 1, bias=False, dtype=torch.bfloat16, device="npu")
    module.hc_norm.weight.data = torch.randn(hyper_width, device="npu", dtype=torch.bfloat16) * 0.1
    down = nn.Linear(
        hyper_width, lowrank + 16 if use_combine else lowrank, bias=False, dtype=torch.bfloat16, device="npu"
    )
    if use_combine:
        module.input_mix_weight_down_block_inject = down
    else:
        module.input_mix_weight_down = down
    module.input_mix_weight_up = nn.Linear(lowrank, hyper_width, bias=False, dtype=torch.bfloat16, device="npu")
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


@pytest.fixture
def enable_internal_format(request):
    allow_internal_format = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    request.addfinalizer(lambda: setattr(torch.npu.config, "allow_internal_format", allow_internal_format))
    torch.npu.config.allow_internal_format = True


def cann_reference(module, residual, previous=None, injection=None):
    combined = residual
    if previous is not None:
        valid_rows = previous.shape[0]
        update = previous.float().unsqueeze(1)
        if injection is not None:
            update = update * injection[:valid_rows].float().unsqueeze(-1)
        groups = residual[:valid_rows].unflatten(-1, (module.hc_count, module.hidden_size)).float()
        combined = residual.clone()
        combined[:valid_rows] = (groups + update).flatten(1).to(residual.dtype)
    down, up, gate = module._textgr_cann_weights()
    mixed, next_injection = _textgr_cann_mix(
        combined, down, up, gate, module._textgr_gamma, module.config.rms_norm_eps, module.hc_count
    )
    return combined, mixed, next_injection


def assert_textgr_close(actual, expected):
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[1], expected[1], atol=0.02, rtol=0.02)
    if expected[2] is None:
        assert actual[2] is None
    else:
        torch.testing.assert_close(actual[2], expected[2], atol=0.02, rtol=0.02)


def test_textgr_unvalidated_projection_layout_keeps_cann(enable_internal_format):
    module = make_hc(True, hidden_size=2560, lowrank=320)
    assert not module.prepare_textgr_nz_weights()
    assert module._textgr_nz_down is None
    assert module._textgr_nz_up is None


@pytest.mark.parametrize("scenario", ["mix", "unweighted", "weighted", "padded"])
@torch.inference_mode()
def test_compiled_textgr_matches_cann_across_batch_sizes(enable_internal_format, scenario):
    torch.manual_seed(21794)
    module = make_hc(scenario != "mix", hidden_size=2048, lowrank=256)
    if not module.prepare_textgr_nz_weights():
        pytest.skip("Requires A3 BF16 TextGR NZ weights")
    forward = module.combine_and_mix if module.use_combine else module.mix
    compiled = torch.compile(forward, backend="eager", dynamic=True, fullgraph=True)

    # Warm up from the larger batch before exercising the decode cutoff.
    for tokens in (32, 17, 16, 12, 9, 8, 1):
        residual = torch.randn((tokens, 8192), device="npu", dtype=torch.bfloat16)
        if not module.use_combine:
            assert_textgr_close(compiled(residual), cann_reference(module, residual))
            continue

        block_rows = max(1, tokens - 3) if scenario == "padded" else tokens
        previous = torch.randn((block_rows, 2048), device="npu", dtype=torch.bfloat16)
        injection = None
        if scenario in ("weighted", "padded"):
            injection = torch.rand((tokens, 4), device="npu", dtype=torch.bfloat16) * 2
        expected = cann_reference(module, residual, previous, injection)
        assert_textgr_close(compiled(residual, previous, injection), expected)


@pytest.mark.parametrize("tokens", [8, 12, 16])
@torch.inference_mode()
def test_textgr_graph_replay_matches_cann_after_weight_reload(enable_internal_format, tokens):
    torch.manual_seed(21794)
    module = make_hc(True, hidden_size=2048, lowrank=256)
    if not module.prepare_textgr_nz_weights():
        pytest.skip("Requires A3 BF16 TextGR NZ weights")
    compiled = torch.compile(module.combine_and_mix, backend="eager", dynamic=True, fullgraph=True)
    residual = torch.randn((tokens, 8192), device="npu", dtype=torch.bfloat16)
    previous = torch.randn((tokens, 2048), device="npu", dtype=torch.bfloat16)
    injection = torch.rand((tokens, 4), device="npu", dtype=torch.bfloat16) * 2
    inputs = residual, previous, injection
    expected = cann_reference(module, *inputs)
    compiled(*inputs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = compiled(*inputs)
    graph.replay()
    torch.npu.synchronize()
    assert_textgr_close(actual, expected)

    module.input_mix_weight_down_block_inject.weight.mul_(0.5)
    module.input_mix_weight_up.weight.mul_(0.5)
    module.hc_norm.weight.mul_(0.5)
    module.prepare_textgr_weights()
    assert module.prepare_textgr_nz_weights()
    updated = cann_reference(module, *inputs)
    assert not torch.equal(updated[1], expected[1])
    assert not torch.equal(updated[2], expected[2])
    graph.replay()
    torch.npu.synchronize()
    assert_textgr_close(actual, updated)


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
