# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5),
    reason="AttnResFwdWithExpertAdd supports Ascend A3/A5",
)


@pytest.fixture(scope="module", autouse=True)
def load_custom_op():
    assert enable_custom_op(), "Failed to load vLLM Ascend custom operators"


def assert_precision(actual, expected):
    error = (actual.float().cpu() - expected.float()).abs()
    assert torch.isfinite(actual).all()
    assert (error <= (1 + expected.float().abs()) / 64).float().mean() >= 0.99
    assert error.max() <= 1


@pytest.mark.parametrize(
    "tokens,valid,write_idx,optimize_prefill,padded_bank,with_output_norm",
    [
        (0, 0, -1, False, False, False),
        (1, 0, 0, False, False, False),
        (3, 4, 4, False, True, True),
        (16, 4, 4, True, False, True),
        (32, 4, 4, False, True, True),
        (48, 8, -1, False, False, False),
        (64, 8, -1, True, False, True),
        (65, 8, -1, True, False, True),
        (128, 8, -1, False, False, True),
        (625, 4, 4, True, True, True),
        (2048, 8, -1, True, False, True),
    ],
)
@torch.inference_mode()
def test_attn_res_fwd_with_expert_add(tokens, valid, write_idx, optimize_prefill, padded_bank, with_output_norm):
    hidden = 7168
    torch.manual_seed(42 + tokens)
    prefix = torch.randn(tokens, hidden, device="npu", dtype=torch.bfloat16)
    shared = torch.randn_like(prefix)
    routed = torch.randn_like(prefix)
    # The intermediate rounding gives 0. Summing all three in FP32 gives 1/256.
    if tokens:
        prefix[0, 0] = -1
        shared[0, 0] = 1
        routed[0, 0] = 1 / 256
    bank_storage = torch.randn(tokens, 9 if padded_bank else 8, hidden, device="npu", dtype=torch.bfloat16)
    bank = bank_storage[:, -8:]
    reference_bank = bank.clone()
    projection = (torch.randn(1, hidden, device="npu") / hidden**0.5).bfloat16()
    norm = torch.randn_like(projection[0])
    kwargs = dict(
        output_norm_weight=torch.randn_like(norm) if with_output_norm else None,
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

    assert not torch._C._is_alias_of(output, raw)
    torch.testing.assert_close(raw, expected_raw, rtol=0, atol=0)
    torch.testing.assert_close(bank, reference_bank, rtol=0, atol=0)
    if tokens:
        assert raw[0, 0].item() == 0
        assert_precision(output, expected.cpu())
    else:
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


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
