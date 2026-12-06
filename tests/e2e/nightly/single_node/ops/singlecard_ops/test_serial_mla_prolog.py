# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.serial_mla_prolog import serial_mla_prolog


@pytest.mark.parametrize("tokens,with_rope", [(1, False), (5, True), (65, True)])
@torch.inference_mode()
def test_serial_mla_prolog(tokens, with_rope):
    if not get_current_hardware_profile().supports(HardwareCapability.SERIAL_MLA_PROLOG):
        pytest.skip("requires the serial MLA kernels")
    generator = torch.Generator().manual_seed(2026)

    def sample(*dims):
        return (torch.randn(dims, generator=generator) * 0.1).bfloat16()

    heads, hidden = 2, 128
    x, down, up, uk = sample(tokens, hidden), sample(hidden, 2112), sample(1536, heads * 192), sample(heads, 128, 512)
    gamma_q, gamma_kv = sample(1536), sample(512)
    angle = torch.randn(tokens, 32, generator=generator).repeat(1, 2)
    sin, cos = (angle.sin().bfloat16(), angle.cos().bfloat16()) if with_rope else (None, None)
    slots = torch.arange(tokens, dtype=torch.int64) * 2
    if tokens > 1:
        slots[-1] = -1
    cache = torch.zeros((2, 128, 1, 512), dtype=torch.bfloat16, device="npu")
    kr = cache.new_zeros((2, 128, 1, 64))

    def norm(t, gamma):
        t = t.float()
        return (t * torch.rsqrt(t.square().mean(-1, keepdim=True) + 1e-5) * gamma).bfloat16()

    def rotate(t):
        if sin is None:
            return t
        even, odd = t.float()[..., ::2], t.float()[..., 1::2]
        pair = torch.cat((even, odd), -1)
        rotated = torch.cat((-odd, even), -1)
        return (pair * cos[:, None] + rotated * sin[:, None]).bfloat16()

    q0, kv0, kr0 = (x.float() @ down.float()).bfloat16().split([1536, 512, 64], -1)
    qnorm = norm(q0, gamma_q)
    qpack = (qnorm.float() @ up.float()).bfloat16().view(tokens, heads, 192)
    expected_q = torch.einsum("thd,hdk->thk", qpack[..., :128].float(), uk.float()).bfloat16()
    q, qr, _, returned_norm, _ = serial_mla_prolog(
        x.npu(),
        down.npu(),
        up.npu(),
        uk.npu(),
        gamma_q.npu(),
        gamma_kv.npu(),
        cache,
        kr,
        slots.npu(),
        sin.npu() if with_rope else None,
        cos.npu() if with_rope else None,
        1e-5,
        1e-5,
        None,
        None,
        None,
        None,
        True,
    )
    # The two matrix reductions use different accumulation orders on CPU and NPU.
    for actual, expected in ((q, expected_q), (qr, rotate(qpack[..., 128:])), (returned_norm, qnorm)):
        torch.testing.assert_close(actual.cpu(), expected, atol=0.03, rtol=0.03)
    valid = slots >= 0
    for actual, expected in ((cache, norm(kv0, gamma_kv)), (kr, rotate(kr0[:, None]).squeeze(1))):
        all_rows = actual.cpu().flatten(0, 2)
        torch.testing.assert_close(all_rows[slots[valid]], expected[valid], atol=0.03, rtol=0.03)
        untouched = torch.ones(all_rows.size(0), dtype=torch.bool)
        untouched[slots[valid]] = False
        assert torch.count_nonzero(all_rows[untouched]) == 0


@pytest.mark.parametrize("merged", [False, True])
@torch.inference_mode()
def test_int8_prolog_cache_layout(merged):
    if not get_current_hardware_profile().supports(HardwareCapability.SERIAL_MLA_PROLOG):
        pytest.skip("requires the serial MLA kernels")
    # Identity slices make both GEMMs and the per-token Q normalization exact.
    tokens, hidden, heads = 2, 128, 2
    x = torch.ones((tokens, hidden), dtype=torch.int8, device="npu")
    down = torch.zeros((hidden, 2112), dtype=torch.int8, device="npu")
    down[0] = 1
    up = torch.zeros((1536, heads * 192), dtype=torch.int8, device="npu")
    up[0] = 1
    uk = torch.ones((heads, 128, 512), dtype=torch.bfloat16, device="npu")
    kv = torch.zeros((1, 128, 1, 656 if merged else 512), dtype=torch.int8 if merged else torch.bfloat16, device="npu")
    kr = uk.new_empty(0) if merged else uk.new_zeros((1, 128, 1, 64))

    def ones(n):
        return torch.ones(n, device="npu", dtype=torch.float32)

    query, qr, _, q8, scales = serial_mla_prolog(
        x,
        down,
        up,
        uk,
        ones(1536).bfloat16(),
        ones(512).bfloat16(),
        kv,
        kr,
        torch.tensor([3, -1], device="npu"),
        None,
        None,
        1e-5,
        1e-5,
        ones(2112),
        ones(tokens),
        ones(heads * 192),
        ones(1) if merged else None,
        True,
    )
    torch.testing.assert_close(query.cpu().float(), torch.full((tokens, heads, 512), 128.0))
    torch.testing.assert_close(qr.cpu().float(), torch.ones(tokens, heads, 64))
    assert (q8.cpu() == 127).all()
    torch.testing.assert_close(scales.cpu(), torch.full((tokens, 1), 1 / 127), rtol=0.01, atol=0)
    cache = kv.cpu().view(128, -1)
    assert not cache[:3].any() and not cache[4:].any()
    if merged:
        assert (cache[3, :512] == 127).all()
        assert (cache[3, 512:640].view(torch.bfloat16) == 1).all()
        torch.testing.assert_close(cache[3, 640:].view(torch.float32), torch.full((4,), 1 / 127), rtol=0.01, atol=0)
    else:
        assert (cache[3] == 1).all()
        assert (kr.cpu()[0, 3] == 1).all()
