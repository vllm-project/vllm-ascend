# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

requires_expert_add = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.ATTN_RES_EXPERT_ADD),
    reason="AttnResFwd expert-add capability is required",
)


def cpu_reference(prefix, addend, blocks, projection, gamma, valid, output_gamma, epsilon, mix):
    raw = (prefix.cpu() + addend.cpu()) if addend is not None else prefix.cpu()
    if mix and valid:
        values = torch.cat((blocks[:, :valid].cpu(), raw.unsqueeze(1)), dim=1).float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + epsilon)
        logits = (normalized * gamma.cpu().float() * projection.cpu().float()).sum(-1)
        materialized = (logits.softmax(-1).unsqueeze(-1) * values).sum(1).bfloat16()
    else:
        materialized = raw

    output = materialized
    if output_gamma is not None:
        value = materialized.float()
        output = (
            value * torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon) * output_gamma.cpu().float()
        ).bfloat16()
    return output, raw, materialized


def assert_precision(actual, expected):
    error = (actual.float().cpu() - expected.float()).abs()
    assert torch.isfinite(actual).all()
    assert (error <= (1 + expected.float().abs()) / 64).float().mean() >= 0.99
    assert error.max() <= 1


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5),
    reason="AttnResFwd is configured for Ascend A3/A5",
)
@pytest.mark.parametrize(
    "tokens,valid,with_add,with_output_norm,optimize_prefill,mix",
    [
        (1, 0, True, False, False, False),
        (1, 1, False, False, False, True),
        (16, 4, True, True, False, True),
        (128, 8, True, True, False, True),
        (625, 8, True, True, True, True),
        (2048, 8, False, True, True, True),
    ],
)
@torch.inference_mode()
def test_attn_res_fwd_precision(tokens, valid, with_add, with_output_norm, optimize_prefill, mix):
    hidden = 7168
    torch.manual_seed(42 + tokens + valid)
    prefix = torch.randn(tokens, hidden, device="npu", dtype=torch.bfloat16)
    addend = torch.randn_like(prefix) if with_add else None
    bank = torch.randn(tokens, 8, hidden, device="npu", dtype=torch.bfloat16)
    bank[:, valid:] = float("nan")
    projection = (torch.randn(1, hidden, device="npu") / hidden**0.5).bfloat16()
    gamma = torch.randn(hidden, device="npu", dtype=torch.bfloat16)
    output_gamma = torch.randn_like(gamma) if with_output_norm else None
    expected_output, expected_raw, expected_mix = cpu_reference(
        prefix, addend, bank, projection, gamma, valid, output_gamma, 1e-5, mix
    )
    write_idx = valid if valid < 8 else -1
    output, raw, materialized = torch.ops._C_ascend.attn_res_fwd(
        prefix,
        addend,
        bank,
        projection,
        gamma,
        1e-5,
        valid,
        output_gamma,
        1e-5,
        write_idx,
        True,
        mix,
        optimize_prefill=optimize_prefill,
    )
    torch_npu.npu.synchronize()

    torch.testing.assert_close(raw.cpu(), expected_raw, rtol=0, atol=0)
    assert_precision(materialized, expected_mix)
    assert_precision(output, expected_output)
    if write_idx >= 0:
        torch.testing.assert_close(bank[:, write_idx].cpu(), expected_raw, rtol=0, atol=0)


@requires_expert_add
@pytest.mark.parametrize(
    "tokens,valid,write_idx,optimize_prefill,padded_bank",
    [
        (1, 0, 0, False, False),
        (3, 4, 4, False, True),
        (16, 4, 4, True, False),
        (128, 8, -1, False, False),
        (625, 4, 4, True, True),
        (2048, 8, -1, True, False),
    ],
)
@torch.inference_mode()
def test_attn_res_fwd_with_expert_add(tokens, valid, write_idx, optimize_prefill, padded_bank):
    hidden = 7168
    torch.manual_seed(42 + tokens)
    prefix = torch.randn(tokens, hidden, device="npu", dtype=torch.bfloat16)
    shared = torch.randn_like(prefix)
    routed = torch.randn_like(prefix)
    # The intermediate rounding gives 0. Summing all three in FP32 gives 1/256.
    prefix[0, 0] = -1
    shared[0, 0] = 1
    routed[0, 0] = 1 / 256
    bank_storage = torch.randn(tokens, 9 if padded_bank else 8, hidden, device="npu", dtype=torch.bfloat16)
    bank = bank_storage[:, -8:]
    reference_bank = bank.clone()
    projection = (torch.randn(1, hidden, device="npu") / hidden**0.5).bfloat16()
    norm = torch.randn_like(prefix[0])
    kwargs = dict(
        output_norm_weight=torch.randn_like(norm),
        block_write_idx=write_idx,
        optimize_prefill=optimize_prefill,
    )
    ops = torch.ops._C_ascend
    expected, expected_raw, _ = ops.attn_res_fwd(
        prefix, shared + routed, reference_bank, projection, norm, 1e-5, valid, **kwargs
    )
    output, raw = ops.attn_res_fwd_with_expert_add(
        prefix, shared, routed, bank, projection, norm, 1e-5, valid, **kwargs
    )
    torch_npu.npu.synchronize()

    assert raw[0, 0].item() == 0
    assert not torch._C._is_alias_of(output, raw)
    torch.testing.assert_close(raw, expected_raw, rtol=0, atol=0)
    torch.testing.assert_close(bank, reference_bank, rtol=0, atol=0)
    assert_precision(output, expected.cpu())


@requires_expert_add
@torch.inference_mode()
def test_attn_res_fwd_with_expert_add_rejects_writable_bank_alias():
    prefix = torch.zeros(1, 7168, device="npu", dtype=torch.bfloat16)
    bank = prefix.unsqueeze(1)
    with pytest.raises(RuntimeError, match="writable bank must not alias routed output"):
        torch.ops._C_ascend.attn_res_fwd_with_expert_add(
            prefix.clone(),
            prefix.clone(),
            prefix,
            bank,
            prefix.clone(),
            prefix[0].clone(),
            1e-5,
            0,
            block_write_idx=0,
        )


@requires_expert_add
@pytest.mark.parametrize("mode", ["compile", "npugraph"])
@torch.inference_mode()
def test_attn_res_fwd_with_expert_add_graph(mode):
    prefix = torch.zeros(2, 7168, device="npu", dtype=torch.bfloat16)
    shared = torch.ones_like(prefix)
    routed = torch.full_like(prefix, 2)
    bank = torch.zeros(2, 1, 7168, device="npu", dtype=torch.bfloat16)
    proj = torch.zeros_like(prefix[:1])
    norm = torch.ones_like(prefix[0])

    def run(prefix, shared, routed, bank, proj, norm):
        return torch.ops._C_ascend.attn_res_fwd_with_expert_add(
            prefix, shared, routed, bank, proj, norm, 1e-5, 0, block_write_idx=0
        )

    args = (prefix, shared, routed, bank, proj, norm)
    if mode == "compile":
        compiled = torch.compile(run, fullgraph=True, backend="aot_eager")
        output, raw = compiled(*args)
    else:
        run(*args)
        bank.zero_()
        torch_npu.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
            output, raw = run(*args)
        routed.fill_(4)
        graph.replay()

    expected = torch.full_like(prefix, 3 if mode == "compile" else 5)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)
    torch.testing.assert_close(bank[:, 0], expected, rtol=0, atol=0)
