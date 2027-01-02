# SPDX-License-Identifier: Apache-2.0
"""Single-kernel GDP speculative-verify path (Python/Triton, no AscendC).

Fuses, per (row, head, value-tile):
  * four-tap depthwise convolution + SiLU for this head's q/k/v channels,
  * L2 normalization of q and k,
  * the three Householder gated-delta updates per token,
  * the post-token FP32 snapshots.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _conv(history, mixed, weight, row, channel, token, W: tl.constexpr, TAPS: tl.constexpr, C: tl.constexpr):
    acc = tl.zeros(channel.shape, dtype=tl.float32)
    for tap in tl.static_range(TAPS):
        index = token + tap
        if index < TAPS - 1:
            x = tl.load(history + (row * (TAPS - 1) + index) * C + channel)
        else:
            x = tl.load(mixed + (row * W + (index - (TAPS - 1))) * C + channel)
        acc += x.to(tl.float32) * tl.load(weight + tap * C + channel).to(tl.float32)
    return (acc / (1.0 + tl.exp(-acc))).to(tl.bfloat16)


@triton.jit
def _l2(x):
    x = x.to(tl.float32)
    return x * tl.rsqrt(tl.sum(x * x) + 1e-6)


@triton.jit
def gdp_verify_fused_kernel(
    history,
    mixed,
    weight,
    state,
    decay,
    beta,
    out,
    snapshots,
    ROWS,
    HEADS,
    K: tl.constexpr,
    V: tl.constexpr,
    STEPS: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    Q_C: tl.constexpr,
    K_C: tl.constexpr,
    V_C: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    vtile = tl.program_id(2)
    ok = tl.arange(0, BK)
    ov = vtile * BV + tl.arange(0, BV)
    mask_k = ok < K
    mask_v = ov < V

    q_base = head * K
    k_base = Q_C + head * STEPS * K
    v_base = Q_C + K_C + head * STEPS * V

    h = tl.load(
        state + ((row * HEADS + head) * V + ov[:, None]) * K + ok[None, :],
        mask=mask_v[:, None] & mask_k[None, :],
        other=0.0,
    ).to(tl.float32)

    for token in tl.static_range(W):
        q = _l2(_conv(history, mixed, weight, row, q_base + ok, token, W, 4, C)).to(tl.float32)
        for step in tl.static_range(STEPS):
            # k and v channels for this head/step.
            kk = _l2(
                _conv(history, mixed, weight, row, k_base + step * K + ok, token, W, 4, C)
            ).to(tl.float32)
            vv = _conv(
                history, mixed, weight, row, v_base + step * V + vtile * BV + tl.arange(0, BV),
                token, W, 4, C,
            ).to(tl.float32)
            if step == 0:
                g = tl.load(decay + (row * W + token) * HEADS + head).to(tl.float32)
                h *= tl.exp(g)
            b = tl.load(beta + ((row * W + token) * HEADS + head) * STEPS + step).to(tl.float32)
            b_v = vv - tl.sum(h * kk[None, :], 1)
            b_v *= b
            h += b_v[:, None] * kk[None, :]
        o = tl.sum(h * q[None, :], 1) * (K**-0.5)
        tl.store(
            out + ((row * W + token) * HEADS + head) * V + ov,
            o.to(out.dtype.element_ty),
            mask=mask_v,
        )
        token_id = row * W + token + 1
        tl.store(
            snapshots + ((token_id * HEADS + head) * V + ov[:, None]) * K + ok[None, :],
            h,
            mask=mask_v[:, None] & mask_k[None, :],
        )


def gdp_verify_fused(history, mixed, weight_t, decay, beta, state, snapshots, bv=32, warps=1):
    rows, width, channels = mixed.shape
    heads = decay.size(1)
    steps = beta.size(2)
    key_dim = state.size(3)
    value_dim = state.size(2)
    out = torch.empty(rows * width, heads, value_dim, device=mixed.device, dtype=mixed.dtype)
    grid = (rows, heads, (value_dim + bv - 1) // bv)
    gdp_verify_fused_kernel[grid](
        history, mixed, weight_t, state, decay, beta, out, snapshots,
        rows, heads,
        K=key_dim, V=value_dim, STEPS=steps, W=width, C=channels,
        Q_C=heads * key_dim, K_C=heads * steps * key_dim, V_C=heads * steps * value_dim,
        BV=bv, BK=triton.next_power_of_2(key_dim),
        num_warps=warps, num_stages=1, enable_fp_fusion=False,
    )
    return out, snapshots
