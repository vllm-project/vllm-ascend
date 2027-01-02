# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A2, reason="A2 small-M W4A8 kernels")


@pytest.fixture(scope="module", autouse=True)
def enable_nz_weights():
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    torch.npu.config.allow_internal_format = True
    try:
        assert enable_custom_op()
        yield
    finally:
        torch.npu.config.allow_internal_format = previous


def _weights(experts, k, n, rng):
    codes = torch.randint(-8, 8, (experts, k, n), dtype=torch.int8, generator=rng)
    scales = torch.empty(experts, n).uniform_(0.002, 0.008, generator=rng)
    packed = (codes[..., ::2] & 15) | ((codes[..., 1::2] & 15) << 4)
    nz = torch_npu.npu_format_cast(packed.npu(), ACL_FORMAT_FRACTAL_NZ).view(torch.int32).contiguous()
    # The runtime stores each positive FP32 scale in the low bits of an INT64.
    return nz, scales.view(torch.int32).long().npu(), codes.float() * scales[:, None, :]


def _check_rows(actual, expected, dtype):
    assert actual.dtype == dtype
    values = actual.cpu().float()
    assert values.shape == expected.shape
    # Allow FP16 tree reductions and BF16 output rounding, checking each route or token independently.
    error = torch.linalg.vector_norm(values - expected, dim=-1)
    assert torch.all(error <= 0.01 * torch.linalg.vector_norm(expected, dim=-1) + 1e-6), error


@pytest.mark.parametrize("tokens", [1, 2, 4])
def test_small_m_w4a8_aiv_moe(tokens):
    # Qwen4 projection sizes with a reduced expert pool. T=2 exercises the cross-token pipeline barrier.
    experts, top_k, hidden, inter = 16, 8, 2048, 512
    rng = torch.Generator().manual_seed(27899)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(tokens)])
    probs = torch.randn(tokens, top_k, generator=rng).softmax(-1)
    x = torch.randn(tokens, hidden, generator=rng).bfloat16()
    w1, s1, up = _weights(experts, hidden, 2 * inter, rng)
    w2, s2, down = _weights(experts, inter, hidden, rng)
    ids_npu, probs_npu = ids.int().npu(), probs.npu()
    ops = torch.ops._C_ascend
    act = ops.w4a8_small_m_gmm1_swiglu(x.npu(), w1, s1, ids_npu)
    out = ops.w4a8_small_m_gmm2_unpermute_f32(act, w2, s2[:, None, :], ids_npu, probs_npu)

    gate, value = torch.einsum("th,tehi->tei", x.float(), up[ids]).chunk(2, dim=-1)
    ref_act = torch.nn.functional.silu(gate) * value
    _check_rows(act, ref_act.flatten(0, 1), torch.float32)
    ref_out = torch.einsum("tei,teih,te->th", ref_act, down[ids], probs)
    _check_rows(out, ref_out, torch.bfloat16)


def test_small_m_w4a8_gmm2_only():
    # The standard GMM1 returns INT8 rows grouped by expert. The reference stays in token order.
    rng = torch.Generator().manual_seed(42)
    ids = torch.tensor([[3, 0, 1, 2], [2, 1, 3, 0]])
    probs = torch.randn(2, 4, generator=rng).softmax(-1)
    w2, s2, down = _weights(4, 512, 4096, rng)
    codes = torch.randint(-127, 128, (8, 512), dtype=torch.int8, generator=rng)
    scales = torch.linspace(0.001, 0.01, 8)
    order = ids.flatten().argsort(stable=True)
    out = torch.ops._C_ascend.w4a8_small_m_gmm2_unpermute(
        codes[order].npu(),
        scales[order].npu(),
        w2,
        s2[:, None, :],
        ids.int().npu(),
        order.argsort().int().npu(),
        probs.npu(),
    )
    ref_act = (codes.float() * scales[:, None]).view(2, 4, 512)
    ref_out = torch.einsum("tei,teih,te->th", ref_act, down[ids], probs)
    _check_rows(out, ref_out, torch.bfloat16)
