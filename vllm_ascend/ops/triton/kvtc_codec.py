"""Optional A2 kernels for contiguous KVTC buckets.

Keep CANN dynamic quantization for its rounding behavior. Only the repair and
wire-format conversion are fused during encoding. Decode reads signed INT4
pairs directly and never materializes the full FP32 activation or metadata.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _tile(
    X,
    Q,
    Scale,
    Offset,
    base,
    wire,
    meta,
    W: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    M: tl.constexpr,
    BITS: tl.constexpr,
):
    rows = tl.arange(0, R)
    columns = tl.arange(0, W)
    grid = base + rows[:, None] * C + columns[None, :]
    mi = meta + rows * M
    if BITS == 16:
        result = tl.load(Q + wire + rows[:, None] * W + columns[None, :])
    else:
        if BITS == 4:
            data = tl.load(Q + wire + rows[:, None] * (W // 2) + tl.arange(0, W // 2)[None, :]).to(tl.int32)
            # Arithmetic shift sign-extends the high nibble of the signed byte.
            left = ((data & 15) ^ 8) - 8
            right = data >> 4
            codes = tl.reshape(tl.join(left, right), (R, W))
        else:
            codes = tl.load(Q + wire + rows[:, None] * W + columns[None, :])
        s = tl.load(Scale + mi).to(tl.float32)
        o = tl.load(Offset + mi).to(tl.float32)
        result = ((codes.to(tl.float32) + o[:, None]) * s[:, None]).to(tl.bfloat16)
    tl.store(X + grid, result)


@triton.jit
def _decode_bucket(
    X,
    I4,
    I8,
    FP,
    Scale,
    Offset,
    n,
    B: tl.constexpr,
    C: tl.constexpr,
    M: tl.constexpr,
    P4: tl.constexpr,
    P8: tl.constexpr,
    PF: tl.constexpr,
    W: tl.constexpr,
    G: tl.constexpr,
    BITS: tl.constexpr,
    COL: tl.constexpr,
    MID: tl.constexpr,
    PAY: tl.constexpr,
):
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    R: tl.constexpr = min(B, 2048 // W)
    T: tl.constexpr = B // R
    for job in range(pid, n * G * T, cores):
        block = job // (G * T)
        group = job // T % G
        row = (job % T) * R
        base = (block * B + row) * C + COL + group * W
        meta = (block * B + row) * M + MID + group
        if BITS == 4:
            _tile(X, I4, Scale, Offset, base, block * P4 + PAY + (group * B + row) * (W // 2), meta, W, R, C, M, BITS)
        elif BITS == 8:
            _tile(X, I8, Scale, Offset, base, block * P8 + PAY + (group * B + row) * W, meta, W, R, C, M, BITS)
        else:
            _tile(X, FP, Scale, Offset, base, block * PF + PAY + (group * B + row) * W, meta, W, R, C, M, BITS)


@triton.jit(do_not_specialize=["n"])
def _decode(
    X,
    I4,
    I8,
    FP,
    Scale,
    Offset,
    n,
    B: tl.constexpr,
    C: tl.constexpr,
    M: tl.constexpr,
    P4: tl.constexpr,
    P8: tl.constexpr,
    PF: tl.constexpr,
    GROUPS: tl.constexpr,
):
    for i in tl.static_range(len(GROUPS)):
        _decode_bucket(
            X,
            I4,
            I8,
            FP,
            Scale,
            Offset,
            n,
            B,
            C,
            M,
            P4,
            P8,
            PF,
            GROUPS[i][0],
            GROUPS[i][1],
            GROUPS[i][2],
            GROUPS[i][3],
            GROUPS[i][4],
            GROUPS[i][5],
        )


@triton.jit(do_not_specialize=["n", "G", "M", "P", "MID", "PAY"])
def _pack(
    X, Q, Scale, Offset, Y, OutScale, OutOffset, n, B: tl.constexpr, W: tl.constexpr, G, M, P, MID, PAY, D: tl.constexpr
):
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    R: tl.constexpr = min(B, 4096 // W)
    T: tl.constexpr = B // R
    for job in range(pid, n * G * T, cores):
        block = job // (G * T)
        group = job // T % G
        row = (job % T) * R + tl.arange(0, R)
        # Native rows are token-major. The wire groups together all tokens
        # for each group, while scales and offsets stay token-major.
        idx = (block * B + row) * G + group
        v = tl.load(X + idx[:, None] * W + tl.arange(0, W)[None, :]).to(tl.float32)
        first = tl.load(X + idx * W).to(tl.float32)
        constant = tl.min((v == first[:, None]).to(tl.int32), 1) != 0
        q = tl.load(Q + idx[:, None] * D + tl.arange(0, D)[None, :])
        scale = tl.load(Scale + idx)
        offset = tl.load(Offset + idx)
        target = block * P + PAY + (group * B + row) * D
        meta = (block * B + row) * M + MID + group
        tl.store(Y + target[:, None] + tl.arange(0, D)[None, :], tl.where(constant[:, None], 0, q))
        tl.store(OutScale + meta, tl.where(constant, 1.0, scale).to(tl.float16))
        # Unary minus can lower to 0 - offset on A2, losing the sign of -0.
        # Flip the FP32 sign bit to match torch.neg even for zero offsets.
        negated = (offset.to(tl.int32, bitcast=True) ^ -2147483648).to(tl.float32, bitcast=True)
        tl.store(OutOffset + meta, tl.where(constant, first, negated).to(tl.float16))


class FusedCodec:
    """Precompute the byte offsets and launch geometry once per worker layout."""

    def __init__(self, layout, device):
        props = triton.runtime.driver.active.utils.get_device_properties(device.index)
        self.grid = (props["num_vectorcore"],)
        buckets = []
        for ids in layout.buckets:
            g = layout.groups[ids[0]]
            bits = {"int4": 4, "int8": 8, "bfloat16": 16}[g.dtype]
            # Decode views packed INT32 words as signed bytes.
            start = g.payload_start * (4 if bits == 4 else 1)
            buckets.append((g.size, len(ids), bits, g.start, g.metadata_index or 0, start))
        p = dict(layout.payload_elements)
        self.args = (
            layout.block_size,
            layout.gemm_dim,
            layout.metadata_count,
            p["int4"] * 4,
            p.get("int8", 0),
            p.get("bfloat16", 0),
            tuple(buckets),
        )
        self.padded = layout.gemm_dim != layout.feature_count

    def decode(self, buffers, out):
        if self.padded:
            # Separate initialization avoids overlapping writes at unaligned tails.
            out.zero_()
        _decode[self.grid](
            out,
            buffers["int4"].view(torch.int8),
            buffers.get("int8"),
            buffers.get("bfloat16"),
            buffers["scales"],
            buffers["offsets"],
            out.shape[0],
            *self.args,
        )

    def pack(self, values, q, scale, offset, out, group, count):
        payload = out[group.dtype]
        block_size, _, metadata_count = self.args[:3]
        words = group.size // 8 if group.dtype == "int4" else group.size
        _pack[self.grid](
            values,
            q,
            scale,
            offset,
            payload,
            out["scales"],
            out["offsets"],
            payload.shape[0],
            block_size,
            group.size,
            count,
            metadata_count,
            payload.shape[1],
            group.metadata_index,
            group.payload_start,
            words,
        )
