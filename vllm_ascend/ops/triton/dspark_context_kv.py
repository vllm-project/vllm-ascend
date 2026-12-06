# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write the three DSpark context projections to their independent A5 SWA pages."""

import torch
import torch_npu
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["ROWS", "CAPACITY0", "CAPACITY1", "CAPACITY2", "PITCH0", "PITCH1", "PITCH2"])
def _context_kv_kernel(
    KV,
    RSTD,
    G0,
    G1,
    G2,
    C0,
    C1,
    C2,
    S0,
    S1,
    S2,
    I0,
    I1,
    I2,
    O0,
    O1,
    O2,
    A0,
    A1,
    A2,
    ROWS,
    CAPACITY0,
    CAPACITY1,
    CAPACITY2,
    PITCH0,
    PITCH1,
    PITCH2,
    BLOCK: tl.constexpr,
):
    layer = tl.program_id(0) % 3
    row = (tl.program_id(0) // 3) * BLOCK + tl.arange(0, BLOCK)
    if layer == 0:
        g, c, s, slots, out, scale_dst, capacity = G0, C0, S0, I0, O0, A0, CAPACITY0
        pitch = PITCH0
    elif layer == 1:
        g, c, s, slots, out, scale_dst, capacity = G1, C1, S1, I1, O1, A1, CAPACITY1
        pitch = PITCH1
    else:
        g, c, s, slots, out, scale_dst, capacity = G2, C2, S2, I2, O2, A2, CAPACITY2
        pitch = PITCH2
    dim = tl.arange(0, 512)
    x = tl.load(KV + (row[:, None] * 3 + layer) * 512 + dim[None, :], row[:, None] < ROWS, 0).to(tl.float32)
    gamma = tl.load(g + dim).to(tl.float32)
    inv = tl.load(RSTD + row * 3 + layer, row < ROWS, 0)
    x = (x * inv[:, None] * gamma[None, :]).to(tl.bfloat16).to(tl.float32)
    neighbor = tl.gather(x, tl.broadcast_to((dim ^ 1)[None, :], (BLOCK, 512)), 1)
    trig = row[:, None] * 64 + (dim[None, :] % 64)
    # npu_rotary_mul converts FP32 tables to its BF16 activation dtype.
    cosine = tl.load(c + trig, row[:, None] < ROWS, 0).to(tl.bfloat16).to(tl.float32)
    sine = tl.load(s + trig, row[:, None] < ROWS, 0).to(tl.bfloat16).to(tl.float32)
    partner = tl.where(dim[None, :] % 2 == 0, -neighbor, neighbor)
    x = tl.where(dim[None, :] < 448, x, x * cosine + partner * sine).to(tl.bfloat16).to(tl.float32)
    grouped = tl.reshape(x, (BLOCK, 16, 32))
    amax = tl.maximum(tl.max(tl.abs(grouped), 2), 1.0e-4)
    raw = (amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
    scale = (((raw >> 23) + ((raw & 0x7FFFFF) != 0).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
    quant = tl.minimum(tl.maximum(grouped / scale[:, :, None], -448.0), 448.0)
    data = tl.reshape(quant.to(tl.float8e4nv).to(tl.uint8, bitcast=True), (BLOCK, 512))
    slot = tl.load(slots + row, row < ROWS, -1).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    offset = (slot // 128) * pitch + (slot % 128) * 544
    tl.store(out + offset[:, None] + dim[None, :], data, valid[:, None])
    tl.store(scale_dst + offset[:, None] // 2 + 256 + tl.arange(0, 16)[None, :], scale.to(tl.bfloat16), valid[:, None])


def store_context_kv(projected, gains, cosines, sines, slots, caches, eps):
    rows = projected.shape[0]
    grid = (3 * triton.cdiv(rows, 4),)
    # Reuse the original RMS reduction and BF16 midpoint behavior. Rstd is
    # independent of gamma; each layer still applies its own weight below.
    _, rstd = torch_npu.npu_rms_norm(projected, gains[0], epsilon=eps)
    _context_kv_kernel[grid](
        projected,
        rstd,
        *gains,
        *cosines,
        *sines,
        *slots,
        *(cache.view(torch.uint8) for cache in caches),
        *(cache.squeeze(2).view(torch.bfloat16) for cache in caches),
        rows,
        *(cache.shape[0] * cache.shape[1] for cache in caches),
        *(cache.stride(0) for cache in caches),
        4,
        enable_fp_fusion=False,
    )


def _pages_may_overlap(bank, other):
    """Check writable page intervals, including interleaved layer placements."""
    page_bytes = 128 * 544
    base, other_base = bank.data_ptr(), other.data_ptr()
    pitch, other_pitch = bank.stride(0), other.stride(0)
    if (
        base + (bank.size(0) - 1) * pitch + page_bytes <= other_base
        or other_base + (other.size(0) - 1) * other_pitch + page_bytes <= base
    ):
        return False
    if pitch != other_pitch:
        return True
    phase = (base - other_base) % pitch
    return phase < page_bytes or pitch - phase < page_bytes


def try_store_context_kv(projected, layers, rope, slots):
    """Publish three packed SWA banks. Other layouts use their existing writer."""
    from vllm_ascend.models.deepseek_v41.mixed_quant_attention import MixedQuantPackedCacheOps

    rows = projected.shape[0]
    if projected.device.type != "npu" or projected.dtype != torch.bfloat16 or not projected.is_contiguous():
        return False
    if len(slots) != 3 or any(slot is None for slot in slots):
        return False
    if slots[0].dtype not in (torch.int32, torch.int64):
        return False
    gains, cosines, sines, caches = [], [], [], []
    eps = None
    for layer, slot in zip(layers, slots):
        attn = layer.self_attn
        if attn.packed_cache_ops is not MixedQuantPackedCacheOps or attn.nope_head_dim != 448:
            return False
        norm = attn.kv_norm
        if getattr(norm, "bias_loaded", False) or (eps is not None and norm.variance_epsilon != eps):
            return False
        eps = norm.variance_epsilon
        weight = norm.weight
        key = attn.rotary_emb.layername
        c, s = rope[0][key], rope[1][key]
        bank = attn.dsa_attn.swa_cache_layer.kv_cache
        if (
            bank.ndim != 4
            or bank.shape[1:] != (128, 1, 544)
            or bank.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or bank.device != projected.device
            or bank.stride(3) != 1
            or bank.stride(1) != 544
            or bank.stride(0) < 128 * 544
            or bank.stride(0) % 2
            or bank.storage_offset() % 2
            or slot.shape != (rows,)
            or slot.dtype != slots[0].dtype
            or weight.shape != (512,)
            or weight.dtype != torch.bfloat16
            or c.shape != (rows, 1, 1, 64)
            or s.shape != c.shape
            or c.dtype != torch.float32
            or s.dtype != torch.float32
            or any(t.device != projected.device or not t.is_contiguous() for t in (weight, c, s, slot))
        ):
            return False
        if any(_pages_may_overlap(bank, other) for other in caches):
            return False
        gains.append(weight)
        cosines.append(c)
        sines.append(s)
        caches.append(bank)
    store_context_kv(projected, gains, cosines, sines, slots, caches, eps)
    return True
