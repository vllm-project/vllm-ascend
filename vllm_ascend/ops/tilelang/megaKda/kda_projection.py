# SPDX-License-Identifier: Apache-2.0
"""TileLang projection stages with BF16 weights packed outside the inference path."""

import tilelang.ascend.language as T
from tilelang.language.builtin import access_ptr
from tvm import tirx  # type: ignore[import-not-found,import-untyped]  # Bundled with the Ascend TileLang SDK.

PRELUDE = r"""
struct compact_nz_weight { unsigned short data; };
struct global_nz_weight { unsigned short data; };
__aicore__ inline void asc_copy_gm2l1_nd2nz(__cbuf__ compact_nz_weight* dst, __gm__ compact_nz_weight* src, uint32_t bytes, asc_load_l2_cache_mode mode, uint32_t, uint32_t, uint32_t, uint32_t) {
    asc_copy_gm2l1_align((__cbuf__ uint8_t*)dst, (__gm__ uint8_t*)src, 1, bytes, 0, 0, false, mode, bytes, bytes);
}
__aicore__ inline void asc_copy_gm2l1_nd2nz(__cbuf__ global_nz_weight* dst, __gm__ global_nz_weight* src, uint32_t src_stride, asc_load_l2_cache_mode mode, uint32_t groups, uint32_t bytes_per_group, uint32_t dst_stride, uint32_t) {
    asc_copy_gm2l1_align((__cbuf__ uint8_t*)dst, (__gm__ uint8_t*)src, groups, bytes_per_group, 0, 0, false, mode, src_stride, dst_stride);
}
"""  # noqa: E501 - Preserve the embedded Ascend C source.


def load_compact(dst, src, n, k):
    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.ascend_copy_gm_to_cbuf"),
        access_ptr(dst, "w"),
        access_ptr(src, "r"),
        0,
        n * k * 2,
        0,
        1,
        n * k,
        0,
        0,
        0,
        1,
        "compact_nz_weight",
    )


def load_global(dst, src, out_width, n, k, valid):
    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.ascend_copy_gm_to_cbuf"),
        access_ptr(dst, "w"),
        access_ptr(src, "r"),
        0,
        out_width * 32,
        0,
        k // 16,
        valid * 32,
        n * 32,
        0,
        0,
        1,
        "global_nz_weight",
    )


def pack_weight(weight, n, k, layout="global"):
    import torch

    o, i = weight.shape
    if layout == "global":
        return weight.reshape(o, i // 16, 16).transpose(0, 1).contiguous()
    p = torch.nn.functional.pad(weight, (0, 0, 0, (-o) % n))
    return (
        p.reshape(-1, n, i // k, k // 16, 16).permute(2, 0, 3, 1, 4).contiguous().reshape(i // k, -1, n * k // 16, 16)
    )


def program(input_size, output_size, m, n, k, layout="global", cores=32, cache_hint=0, *, tokens, k_group=0):
    B = T.dynamic("B")
    tiles = (output_size + n - 1) // n
    group_width = max(1, k_group)
    prelude = PRELUDE.replace(
        "false, mode, src_stride", f"false, static_cast<asc_load_l2_cache_mode>({cache_hint}), src_stride"
    )
    ws = (input_size // 16, output_size, 16) if layout == "global" else (input_size // k, tiles, n * k // 16, 16)

    @T.prim_func
    def main(
        X: T.Tensor((B * tokens, input_size), "bfloat16"),  # type: ignore[valid-type]
        W: T.Tensor(ws, "bfloat16"),  # type: ignore[valid-type]
        Y: T.Tensor((T.ceildiv(B * tokens, m) * m, output_size), "bfloat16"),  # type: ignore[valid-type]
        Meta: T.Tensor((B,), "int32"),  # type: ignore[valid-type]
    ):
        with T.Kernel(cores, prelude=prelude) as (bx,):
            a = T.alloc_l1((m, k), "bfloat16")
            b = T.alloc_l1((n, k), "bfloat16")
            acc = T.alloc_l0c((m, n), "float32")
            for it in T.Serial(T.ceildiv(T.ceildiv(B * tokens, m) * tiles - bx, cores)):
                # Neighboring cores share a weight panel across row tiles.
                j = (it * cores + bx) // T.ceildiv(B * tokens, m)
                r = (it * cores + bx) % T.ceildiv(B * tokens, m) * m
                rows = T.min(m, B * tokens - r)
                cols = T.min(n, output_size - j * n)
                for kk in T.Pipelined(input_size // k, num_stages=2, annotations={"enable_offset": True}):
                    # Stagger each core group's first K panel while covering the complete reduction.
                    panel = (kk + (bx // group_width) * group_width) % (input_size // k) if k_group else kk
                    T.copy(X[r : r + rows, panel * k : (panel + 1) * k], a[:rows, :])
                    if layout == "global":
                        load_global(b[0, 0], W[panel * (k // 16), j * n, 0], output_size, n, k, cols)
                    else:
                        load_compact(b[0, 0], W[panel, j, 0, 0], n, k)
                    T.gemm(a, b, acc, transpose_B=True, clear_accum=(kk == 0))
                T.copy(acc[:, :cols], Y[r : r + m, j * n : j * n + cols])

    return main


def prefetch_single_output(source):
    """Prefetch seven 64 KiB Wo panels when the lowered 16-row kernel has the expected L1 layout."""
    prelude, marker, output = source.partition("__aicore__ inline void piece_o(")
    if not marker or "for (int32_t kk = 0; kk < 33; ++kk)" not in output:
        return source, ""

    # The two Wo ping-pong panels occupy slots 0–1. Both activation buffers fit in slot 2.
    # The five additional panels use slots 3–7, ending at the 512 KiB L1 boundary.
    l1 = [line for line in output.splitlines() if "buf_dyn_l1" in line]
    if len(l1) != 4:
        return source, ""
    base, weight, activation, gemm = l1
    pointer = "((__cbuf__ bfloat16_t*)buf_dyn_l1 + (((kk + 1) & 1) * 32768))"
    rotation = "((int64_t)((int32_t)block_idx)) >> (int64_t)2) * (int64_t)4) + ((int64_t)kk)) & (int64_t)31)"
    # At B=1 each core gets one output tile. Check the lowering's column index and
    # DMA pitches before replacing the first seven loads with the transfers below.
    tile = "((((int64_t)it) * (int64_t)32) + ((int64_t)((int32_t)block_idx)))"
    rows = "((((int64_t)B) + (int64_t)15) >> (int64_t)4)"
    tile32, rows32 = "((it * 32) + ((int32_t)block_idx))", "((B + 15) >> 4)"
    dma = (
        "131072, static_cast<asc_load_l2_cache_mode>(0), 16, "
        "(min(128, (4096 - (((0 <= rmod_1) ? rdiv_1 : (rdiv_1 - 1)) * 128))) * 32), 4096, 0);"
    )
    if not (
        "__cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;" in base
        and "o_global_nz_weight" in weight
        and "(&(W[" in weight
        and "for (int32_t it = 0; it < ((B + 15) >> 4); ++it)" in output
        and f"int64_t rdiv = ({tile} / {rows});" in output
        and f"int64_t rmod = ({tile} % {rows});" in output
        and f"int32_t rdiv_1 = ({tile32} / {rows32});" in output
        and f"int32_t rmod_1 = ({tile32} % {rows32});" in output
        and (rotation + " * (int64_t)1048576) + ") in weight
        and "? rdiv : (rdiv - (int64_t)1)) * (int64_t)2048))]))), " + dma in weight
        and rotation in activation
        and "((kk & 1) * 32768)" in weight
        and "asc_copy_gm2l1_nd2nz" in activation
        and "(&(X[" in activation
        and "(((kk & 1) * 4096) + 65536)" in activation
        and "ascend_gemm_l1<16, 256, 128, 128, true, bfloat16_t>" in gemm
        and "((((kk + 1) & 1) * 4096) + 65536)" in gemm
        and pointer in gemm
        and "(kk == 1)" in gemm
    ):
        return source, ""

    # The GEMM consumes logical panel kk-1. Panels 0 and 1 already use the ordinary pointers.
    resident = f"((kk > 2 && kk <= 7) ? (__cbuf__ bfloat16_t*)(buf_dyn_l1 + kk * 65536) : {pointer})"
    output = output.replace(weight, "        if (kk >= 7) " + weight.strip())
    output = output.replace(gemm, gemm.replace(pointer, resident))
    prefetch = """
    for (int i = 0; i < 7; ++i) {
        const int core = (int)block_idx;
        const int panel = (i + (core / 4) * 4) & 31;
        const int slot = i < 2 ? i : i + 1;
        asc_copy_gm2l1_align((__cbuf__ uint8_t*)0 + slot * 65536,
            (__gm__ uint8_t*)(Wo + panel * 1048576 + core * 2048),
            16, 4096, 0, 0, false, static_cast<asc_load_l2_cache_mode>(0), 131072, 4096);
    }
"""
    return prelude + marker + output, prefetch
