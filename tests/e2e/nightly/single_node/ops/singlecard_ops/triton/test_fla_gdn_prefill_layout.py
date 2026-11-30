# SPDX-License-Identifier: Apache-2.0
"""Check released chunk32 gate layouts against the sequential GDN recurrence."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.device_op import get_device_adaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def _reference(q, k, v, a_log, a, b, bias, state):
    q, k, v, a_log, a, b, bias, state = (x.detach().float().cpu() for x in (q, k, v, a_log, a, b, bias, state))
    q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).float()
    k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).float()
    repeats = v.shape[2] // q.shape[2]
    q = q.repeat_interleave(repeats, dim=2)
    k = k.repeat_interleave(repeats, dim=2)
    gate = -a_log.exp() * F.softplus(a + bias)
    beta = b.sigmoid()
    state = state.clone()
    outputs = []
    for token in range(q.shape[1]):
        state *= gate[token].exp()[None, :, None, None]
        key = k[:, token]
        prediction = (state * key[:, :, None, :]).sum(-1)
        delta = (v[:, token] - prediction) * beta[token][None, :, None]
        state += delta[:, :, :, None] * key[:, :, None, :]
        outputs.append((state * q[:, token, :, None, :]).sum(-1) * q.shape[-1] ** -0.5)
    return torch.stack(outputs, dim=1), state


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires A5 chunk32 FLA")
@pytest.mark.parametrize("tokens", [24, 29, 65])
@pytest.mark.parametrize("head_first", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_chunk32_sequence_major_gates(tokens, head_first, state_dtype, request):
    # T == Hv is deliberately included: shape-based BTH/BHT guessing cannot
    # establish a layout contract, even when both shapes happen to match.
    from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd

    init_device_properties_triton()
    torch.manual_seed(7)
    hk, hv, dim = 8, 24, 128
    q = torch.randn(1, tokens, hk, dim, dtype=torch.bfloat16, device="npu") * 0.1
    k = torch.randn_like(q)
    v = torch.randn(1, tokens, hv, dim, dtype=q.dtype, device="npu") * 0.1
    if head_first:
        q, k, v = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q, k, v))
    a = torch.randn(tokens, hv, dtype=q.dtype, device="npu") * 0.1
    b = torch.randn_like(a)
    a_log = torch.linspace(-2, -1, hv, device="npu")
    bias = torch.linspace(-0.2, 0.2, hv, device="npu")
    state = torch.randn(1, hv, dim, dim, dtype=state_dtype, device="npu") * 0.001
    expected_out, expected_state = _reference(q, k, v, a_log, a, b, bias, state)
    g, beta = fused_gdn_gating_patch(a_log, a, b, bias, output_raw_beta=True)
    assert g.shape == beta.shape == (1, tokens, hv)
    torch.testing.assert_close(beta, b.unsqueeze(0), rtol=0, atol=0)
    metadata = SimpleNamespace(
        cu_seqlens_host=(0, tokens),
        keep_meta=None,
        chunk_indices_chunk32_host=tuple(value for chunk in range((tokens + 31) // 32) for value in (0, chunk)),
        chunk_indices_chunk64_host=None,
    )
    reference_state_input = state.clone()
    output, final_state = get_device_adaptor().fla_gdn_prefill(
        q, k, v, g, beta, state, dim**-0.5, metadata, chunk_gated_delta_rule_fwd
    )
    # Independently call the released API's canonical BSND path. The adaptor's
    # zero-copy BNSD selection must not alter outputs or recurrent state.
    canonical_out, canonical_state, *_ = chunk_gated_delta_rule_fwd(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g,
        beta,
        initial_state=reference_state_input,
        output_final_state=True,
        chunk_size=32,
        cu_seqlens=metadata.cu_seqlens_host,
        chunk_indices=metadata.chunk_indices_chunk32_host,
        scale=dim**-0.5,
        layout="BSND",
        use_exp2=False,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=False,
        disable_recompute=False,
        state_v_first=True,
    )
    torch.npu.synchronize()
    assert output.shape == v.shape
    torch.testing.assert_close(output, canonical_out, rtol=0, atol=0)
    torch.testing.assert_close(final_state, canonical_state, rtol=0, atol=0)
    output_cpu = output.float().cpu()
    state_cpu = final_state.float().cpu()
    request.node.user_properties.extend(
        [
            ("output_max_abs", (output_cpu - expected_out).abs().max().item()),
            ("state_max_abs", (state_cpu - expected_state).abs().max().item()),
        ]
    )
    torch.testing.assert_close(output_cpu, expected_out, rtol=2e-2, atol=1e-4)
    # The unchanged chunked BF16 kernel has rounded intermediates, unlike the
    # sequential FP32 oracle. Its observed state error is below 4.2e-4; the
    # exact canonical-kernel assertions above separately guard the adaptor.
    torch.testing.assert_close(state_cpu, expected_state, rtol=2e-2, atol=5e-4)
