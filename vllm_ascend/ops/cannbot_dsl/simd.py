# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A5 SIMD helpers shared by the two BF16 producers (cannbot DSL 0.8.2)."""

import cannbot_dsl as dsl
from cannbot_dsl import Buffer, MemLoc, dtypes, make_layout, mem_copy
from cannbot_dsl.lang.jit import jit
from cannbot_dsl.lang.vf import vf
from cannbot_dsl.ops import reg
from cannbot_dsl.tensor import tile_slice


@jit
def ub(dtype, size):
    return Buffer(MemLoc.UB, dtype, make_layout((size,)))


@jit
def load32(src, offset, m16):
    # Unpack 64 consecutive BF16 lanes into the low halves of 32-bit lanes.
    raw = reg.vload_unpack(src, offset, unpack_mode="b16_to_b32")
    lanes = reg.vreinterpret_lanes(raw, dtypes.bfloat16)
    return reg.vcast(lanes, dtypes.float32, mask=m16, reg_layout=reg.RegLayout.ZERO)


@jit
def narrow(value, full):
    return reg.vcast(value, dtypes.bfloat16, mask=full, rounding="rn", reg_layout=reg.RegLayout.ZERO)


@jit
def rounded(value, full, m16):
    # Preserve the eager BF16 tensor boundaries, including sigmoid and the first product.
    return reg.vcast(narrow(value, full), dtypes.float32, mask=m16, reg_layout=reg.RegLayout.ZERO)


@jit
def _scales(source, scales, reciprocal, chunks, m16):
    # Unsigned BF16 magnitudes sort numerically. Keep the mantissa until
    # after reduction so nonzero subnormals are distinct from signed zero.
    vl16b = reg.create_mask("vl16", elem_bits=8)
    vl16u = reg.create_mask("vl16", elem_bits=16)
    magnitude = reg.vdups(0x7FFF, dtypes.uint16, mask=m16)
    c8 = reg.vdups(8, dtypes.uint16, mask=m16)
    c262 = reg.vdups(262, dtypes.uint16, mask=m16)
    idx = reg.varange(0, dtypes.uint8)
    one = reg.vdups(1, dtypes.uint8, mask=vl16b)
    even = reg.veqs(reg.vbitwise_and(idx, one, mask=vl16b), 0, mask=vl16b)
    cursor = reg.vstore_unalign_begin(scales)
    for chunk in dsl.range(0, chunks, 1):
        x0, x1 = reg.vload_deinterleave(source, chunk * 256)
        a0 = reg.vbitwise_and(reg.vreinterpret(x0, dtypes.uint16), magnitude, mask=m16)
        a1 = reg.vbitwise_and(reg.vreinterpret(x1, dtypes.uint16), magnitude, mask=m16)
        maximum = reg.vreduce_max_datablock(reg.vmax(a0, a1, mask=m16), mask=m16)
        exponent = reg.vmaxs(reg.vshr(maximum, 7, mask=m16), 8, mask=m16)
        shared = reg.vsub(exponent, c8, mask=m16)
        byte = reg.vcast(shared, dtypes.uint8, mask=m16, reg_layout=reg.RegLayout.ZERO)
        sqz = reg.vsqueeze_and_storeunalign_init(byte, mask=even)
        reg.vsqueeze_and_storeunalign(scales, 0, sqz, cursor)
        # Exact power of two in the upper 16 bits of the FP32 multiplier.
        inverse = reg.vshl(reg.vsub(c262, exponent, mask=m16), 7, mask=m16)
        inverse = reg.vselect(
            reg.vdups(0x3F80, dtypes.uint16, mask=m16), inverse, cond_mask=reg.veqs(maximum, 0, mask=m16)
        )
        dup, _ = reg.vinterleave(inverse, inverse)
        reg.vstore(reciprocal, chunk * 16, dup, vl16u)
    reg.vsqueeze_and_storeunalign_finalize(scales, 0, cursor)


@jit
def _encode(x, scale, layout, m16, full):
    value = reg.vcast(x, dtypes.float32, mask=m16, reg_layout=layout)
    factor = reg.vcast(scale, dtypes.float32, mask=m16, reg_layout=layout)
    scaled = reg.vmul(value, factor, mask=full)
    # On 950PR the saturating cast alone can emit NaN beyond E4M3's finite range.
    scaled = reg.vmins(reg.vmaxs(scaled, -448.0, mask=full), 448.0, mask=full)
    return reg.vcast(scaled, dtypes.float8_e4m3fn, mask=full, reg_layout=reg.RegLayout.ZERO, saturate=True)


@jit
def quantize(source, q, scales, row, width):
    chunks = width // 256
    # Guard the final full-register reads and interleaving store. Only the
    # logical row is copied to GM, even for 40- or 72-byte scale rows.
    reciprocal = ub(dtypes.uint16, chunks * 16 + 128)
    scale = ub(dtypes.uint8, width // 32 + 256)
    even = ub(dtypes.float8_e4m3fn, width // 2 + 256)
    odd = ub(dtypes.float8_e4m3fn, width // 2 + 256)
    output = ub(dtypes.float8_e4m3fn, width + 512)
    with vf(mode="simd"):
        m16 = reg.create_mask("all", elem_bits=16)
        full = reg.create_mask("all", elem_bits=32)
        _scales(source, scale, reciprocal, chunks, m16)
        reg.vmem_bar(mode="vst_vld")
        for chunk in dsl.range(0, chunks, 1):
            for half in range(2):
                offset = chunk * 128 + half * 64
                x = reg.vload(source, offset * 2)
                rs = reg.vload_broadcast(reciprocal, chunk * 16 + half * 8, mode="datablock")
                factor = reg.vreinterpret(rs, dtypes.bfloat16)
                q0 = _encode(x, factor, reg.RegLayout.ZERO, m16, full)
                q1 = _encode(x, factor, reg.RegLayout.ONE, m16, full)
                reg.vstore_pack(even, offset, q0, full, pack_mode=reg.PackMode.B32_TO_B8)
                reg.vstore_pack(odd, offset, q1, full, pack_mode=reg.PackMode.B32_TO_B8)
        reg.vmem_bar(mode="vst_vld")
        for chunk in dsl.range(0, chunks, 1):
            for half in range(2):
                offset = chunk * 128 + half * 64
                reg.vstore_interleave(output, offset * 2, reg.vload(even, offset), reg.vload(odd, offset), width="b8")
    mem_copy(tile_slice(q, (1, width), (row, 0)), output[0:width,].view(1, width))
    size = width // 32
    mem_copy(tile_slice(scales, (1, size), (row, 0)), scale[0:size,].view(1, size))
