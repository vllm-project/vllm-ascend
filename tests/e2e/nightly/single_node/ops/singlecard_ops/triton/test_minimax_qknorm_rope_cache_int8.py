# SPDX-License-Identifier: Apache-2.0
"""INT8 (A8C8) parity tests for minimax_qknorm_rope_cache.

Reference chain, mirroring the separate A8C8 prepare/insert path:
1. a BF16-mode call of the same kernel provides the post-RoPE index rows
   (the separate path also quantizes the post-RoPE BF16 tensor);
2. a CPU amax * (1/127) + round-to-nearest-even chain provides the expected
   (scale, int8) pair.

Scales, untouched slots, and all non-index outputs are compared exactly.
int8 keys are compared exactly except for a near-tie tolerance: |dq| <= 1 is
accepted only when the fp64 quotient sits within 2^-16 of a .5 boundary,
because on-device FP32 division is not IEEE-correctly-rounded and can flip
the rounding direction of an exact tie (1 in 64,896 elements observed). The
(int8 value, scale) pair stays self-consistent, which is the contract the
scoring op requires.
"""

import gc

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import minimax_qknorm_rope_cache

EPS = 1e-6
MAXPOS = 2048

# Real shapes reachable by MiniMax-M3.1-Flash (tp_size = 1): 64 Q heads,
# 4 KV heads, 4 index heads, head_dim 128, rotary_dim 64. The smaller rows
# cover minimal head counts and odd token boundaries.
TEST_CASES = [
    # (num_tokens, num_q_heads, num_kv_heads, num_index_heads)
    (33, 1, 1, 1),
    (128, 8, 2, 2),
    (512, 64, 4, 4),
    (2048, 64, 4, 4),
]


def _run(num_tokens, nq, nkv, nih, index_dtype, index_scale=None):
    """One kernel call with fixed, reproducible inputs.

    Uses separate index projections (index_packed), the production caller
    form for W8A8 QKV with BF16 index weights. Token 7 is a zero-amplitude
    index row; the last tokens carry negative (padding) index slots.
    """
    head_dim, rotary_dim = 128, 64
    num_blocks, block_size = 64, 128
    g = torch.Generator().manual_seed(0)
    packed = torch.randn(num_tokens, (nq + 2 * nkv) * head_dim, generator=g).bfloat16()
    idx_packed = torch.randn(num_tokens, (nih + 1) * head_dim, generator=g).bfloat16()
    idx_packed[7, :] = 0
    w = torch.randn(head_dim, generator=g).bfloat16()
    cos_sin = torch.randn(MAXPOS, rotary_dim, generator=g).float()
    pos = torch.randint(0, MAXPOS, (num_tokens,), generator=g)

    n_valid = max(num_tokens - 5, 1)
    slots = torch.full((num_tokens,), -1, dtype=torch.int64)
    slots[:n_valid] = torch.randperm(num_blocks * block_size, generator=g)[:n_valid]
    islots = torch.full((num_tokens,), -1, dtype=torch.int64)
    islots[:n_valid] = torch.randperm(num_blocks * block_size, generator=g)[:n_valid]

    dev = lambda t: t.to("npu")
    kc = torch.zeros(num_blocks, block_size, nkv, head_dim, dtype=torch.bfloat16, device="npu")
    vc = torch.zeros(num_blocks, block_size, nkv, head_dim, dtype=torch.bfloat16, device="npu")
    ic = torch.zeros(num_blocks, block_size, head_dim, dtype=index_dtype, device="npu")
    q, iq = minimax_qknorm_rope_cache(
        dev(packed), dev(cos_sin), dev(pos), dev(w), dev(w), dev(w), dev(w),
        kc, vc, ic, dev(slots), dev(islots), num_tokens,
        nq, nkv, nih, EPS, index_packed=dev(idx_packed), index_scale=index_scale,
    )
    torch.npu.synchronize()
    return q, iq, kc, vc, ic, islots, n_valid


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)
@pytest.mark.parametrize("num_tokens,nq,nkv,nih", TEST_CASES)
def test_minimax_qknorm_rope_cache_int8(num_tokens, nq, nkv, nih):
    head_dim = 128
    num_blocks, block_size = 64, 128

    # BF16-mode call: golden post-RoPE index rows and untouched-path outputs.
    q0, iq0, kc0, vc0, ic0, islots, n_valid = _run(num_tokens, nq, nkv, nih, torch.bfloat16)

    # INT8-mode call: int8 index cache plus a ones-initialized FP32 ledger,
    # matching the production ensure_key_scale() allocation.
    ledger = torch.ones(num_blocks * block_size, 1, dtype=torch.float32, device="npu")
    q1, iq1, kc1, vc1, ic8, _, _ = _run(num_tokens, nq, nkv, nih, torch.int8, index_scale=ledger)

    # 1) INT8 mode must not disturb any non-index output (constexpr pruning).
    assert torch.equal(q1, q0)
    assert torch.equal(iq1, iq0)
    assert torch.equal(kc1, kc0)
    assert torch.equal(vc1, vc0)

    # 2) Reference quantization from the golden BF16 rows.
    valid = islots >= 0
    slots = islots[valid]
    rows = ic0.view(-1, head_dim)[slots]
    x32 = rows.to(torch.float32)  # same FP32->BF16->FP32 round trip as the kernel
    amax = x32.abs().amax(dim=-1, keepdim=True)
    ref_s = torch.where(amax > 0, amax * (1.0 / 127.0), torch.ones_like(amax))
    ref_q = torch.round(x32 / ref_s).clamp_(min=-127, max=127).to(torch.int8)
    got_q = ic8.view(-1, head_dim)[slots]
    got_s = ledger.view(-1)[slots]

    # Scales are exact.
    assert torch.equal(got_s, ref_s.squeeze(1))
    # Zero-amplitude rows keep scale == 1.0.
    zrow = rows.abs().amax(dim=-1) == 0
    if bool(zrow.any()):
        assert bool((got_s[zrow] == 1.0).all())

    # Keys: exact, with the documented near-tie tolerance for on-device
    # non-IEEE FP32 division flipping an exact tie by one step.
    dq = (got_q.to(torch.int16) - ref_q.to(torch.int16)).abs()
    bad = dq > 0
    assert not bool(bad.any()) or int(dq.max()) <= 1
    if bool(bad.any()):
        r64 = rows.double() / ref_s.double()
        frac64 = r64 - torch.floor(r64)
        near_tie = (frac64 - 0.5).abs() <= (2.0 ** -16)
        assert not bool((bad & ~near_tie).any()), "non-tie int8 mismatch"

    # 3) Untouched slots: cache stays zero, ledger stays at its 1.0 init.
    mask = torch.ones(num_blocks * block_size, dtype=torch.bool)
    mask[slots] = False
    assert int(ic8.view(-1, head_dim)[mask].abs().sum()) == 0
    assert bool((ledger.view(-1)[mask] == 1.0).all())

    gc.collect()
    torch.npu.empty_cache()
