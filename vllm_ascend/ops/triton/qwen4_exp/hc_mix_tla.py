# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Qwen4Exp HC for large prefills on Ascend910_9382, triton-ascend 3.6.0.post3.

Only hc.try_hc_combine_mix imports this module, after checking the device, ABI
and inputs. One TLA mixed kernel uses two vector subblocks per Cube core.
"""

from vllm.triton_utils import tl

from vllm_ascend.ops.triton.qwen4_exp.hc_combine_tla import _A3Source, _op, _ub, _vector, tla


def _projection(name, cols, *, accumulate):
    # Each L1 tile is NZ with 16x16 elements per block. The up projection
    # consumes the entire K=256 at once. Only down needs an accumulator loop.
    lhs = "memref<16x4x16x16xbf16, #hivm.address_space<cbuf>>"
    rhs = f"memref<16x{cols // 16}x16x16xbf16, #hivm.address_space<cbuf>>"
    out = f"memref<{cols // 16}x4x16x16xf32, #hivm.address_space<cc>>"
    arg = ", %first: i1" if accumulate else ""
    init = "" if accumulate else "%first = arith.constant true"
    # Tell the pinned A3 lowering about the explicit BF16 Fixpipe below.
    return f"""
    tt.func private @{name}(%a: {lhs}, %b: {rhs}, %c: {out}{arg}) {{
        {init}
        %m = arith.constant 64 : index
        %k = arith.constant 256 : index
        %n = arith.constant {cols} : index
        hivm.hir.mmadL1 {{b_transpose, fixpipe_for_result_already_inserted = true, normalized_in_L0C}}
            ins(%a, %b, %first, %m, %k, %n : {lhs}, {rhs}, i1, index, index, index) outs(%c : {out})
        tt.return
    }}
    """


def _mix_intrinsics() -> str:
    stream = _ub(2048, view=True)
    block = _ub(2048)
    full = _ub(8192)
    small = _ub(8)
    ops = [
        _projection("proj_down", 272, accumulate=True),
        _projection("proj_up", 256, accumulate=False),
        _op("prefetch_weights", "vcast", _ub(128), _ub(128, "bf16")),
        _op("fp32", "vcast", block, _ub(2048, "bf16")),
        _op("scale", "vmul", block, block, "f32"),
        _op("add", "vadd", stream, stream, block),
        _op("square_stream", "vmul", block, stream, stream),
        _op("norm_stream", "vmul", stream, stream, "f32"),
        _op("apply_scale", "vmul", stream, stream, stream),
        _op("mean", "vmul", small, small, factor=1 / 2048),
        _op("eps", "vadd", small, small, factor=1e-6),
        _op("root", "vsqrt", small, small),
        _op("inverse", "vdiv", small, small, small),
        _op("shift_gamma", "vadd", full, full, factor=1.0),
        _op("act_gate", "vdiv", _ub(16, view=True), _ub(16), _ub(16, view=True)),
        _op("mix_apply", "vmul", full, full, full),
        _op("mix_acc", "vadd", block, block, stream),
        _op("mix_result", "vcast", _ub(2048, "bf16"), block),
    ]
    for n in (1024, 512, 256, 128, 64):
        half = _ub(n, view=True)
        ops.append(_op(f"fold{n}", "vadd", half, half, half))
    x = _ub(64, view=True)
    y = _ub(1, view=True)
    ops.append(f"""
    tt.func private @sum64(%x: {x}, %y: {y}) {{
        hivm.hir.vreduce <sum> ins(%x : {x}) outs(%y : {y}) reduce_dims = [0]
        tt.return
    }}
    """)
    for prefix, n in (("act", 272), ("mix", 8192)):
        t = _ub(n)
        ops.extend(
            [
                _op(f"{prefix}_fp32", "vcast", t, _ub(n, "bf16")),
                _op(f"{prefix}_bf16", "vcast", _ub(n, "bf16"), t),
                _op(f"{prefix}_neg", "vmul", t, t, factor=-1.0),
                _op(f"{prefix}_exp", "vexp", t, t),
                _op(f"{prefix}_plusone", "vadd", t, t, factor=1.0),
                _op(f"{prefix}_divide", "vdiv", t, t, t),
                _op(f"{prefix}_quarter", "vmul", t, t, factor=0.25),
            ]
        )
    return "module {\n" + "".join(ops) + "}\n"


class _MixSource(_A3Source):
    intrinsics = staticmethod(_mix_intrinsics)


@tla.jit(do_not_specialize=["rows"])
def _hc_mix_prefill_kernel(
    residual_ptr,
    block_ptr,
    inj_ptr,
    gamma_ptr,
    down_ptr,
    up_ptr,
    residual_out_ptr,
    mixed_ptr,
    injection_out_ptr,
    normalized_ptr,
    up_output_ptr,
    rows,
    GROUPS: tl.constexpr,
    BM: tl.constexpr,
):
    """Pipeline tile t (combine, norm, down), t-1 (SiLU, up) and t-2 (gate, mix).

    Each group owns all stages of its tiles. The four producer/consumer
    pairs use separate block flags. The extra two waves drain the pipeline.
    """
    BN: tl.constexpr = 256
    BKD: tl.constexpr = 256
    GATE_ROWS: tl.constexpr = 2 * GROUPS * BM
    pid = tla.program_id(0)
    tasks = (tla.cdiv(rows, BM) + GROUPS - 1 - pid) // GROUPS
    for wave in tla.range(tasks + 2):
        if wave < tasks:
            offset = (pid + wave * GROUPS) * BM
            with tla.scope.vector():
                g = tla.alloc((8192,), tl.float32)
                tla.load_gm_to_ub(tla.view(gamma_ptr, (8192,)), g)
                _vector("shift_gamma", (g, g))
                coeff_bf = tla.alloc((BM * 2,), tl.bfloat16)
                coef = tla.alloc((BM * 2,), tl.float32)
                tile_start = offset + tla.sub_block_id() * (BM // 2)
                # Keep the 32-row DMA inside the input even for a one-row tail.
                # Padded output rows repeat the last input and are never exposed.
                coeff_start = tla.minimum(tile_start, rows - BM // 2)
                tla.load_gm_to_ub(tla.view(inj_ptr, (BM * 2,), offsets=(coeff_start * 4,)), coeff_bf)
                _vector("prefetch_weights", (coeff_bf, coef))
                ones = tla.alloc((8,), tl.float32)
                tla.fill(ones, 1.0)
                for i in tla.range(BM // 2):
                    row = tile_start + i
                    src = tla.minimum(row, rows - 1)
                    residual_bf = tla.alloc((8192,), tl.bfloat16)
                    block_bf = tla.alloc((2048,), tl.bfloat16)
                    acc = tla.alloc((8192,), tl.float32)
                    block_fp = tla.alloc((2048,), tl.float32)
                    scratch = tla.alloc((2048,), tl.float32)
                    out_bf = tla.alloc((8192,), tl.bfloat16)
                    norm_bf = tla.alloc((8192,), tl.bfloat16)
                    sums = tla.alloc((8,), tl.float32)
                    tla.fill(sums, 0.0)
                    tla.load_gm_to_ub(tla.view(block_ptr, (2048,), offsets=(src * 2048,)), block_bf)
                    tla.load_gm_to_ub(tla.view(residual_ptr, (8192,), offsets=(src * 8192,)), residual_bf)
                    _vector("fp32", (block_bf, block_fp))
                    _vector("mix_fp32", (residual_bf, acc))
                    for c in tla.static_range(4):
                        factor = tla.load_scalar(tla.subview(coef, ((src - coeff_start) * 4 + c,), (1,)))
                        v = tla.subview(acc, (c * 2048,), (2048,))
                        _vector("scale", (block_fp, factor, scratch))
                        _vector("add", (v, scratch, v))
                    # RMSNorm must consume exactly the BF16 values returned to the model.
                    _vector("mix_bf16", (acc, out_bf))
                    tla.store_ub_to_gm(out_bf, tla.view(residual_out_ptr, (8192,), offsets=(row * 8192,)))
                    _vector("mix_fp32", (out_bf, acc))
                    for c in tla.static_range(4):
                        v = tla.subview(acc, (c * 2048,), (2048,))
                        _vector("square_stream", (v, v, scratch))
                        for j in tla.static_range(5):
                            a = tla.subview(scratch, (0,), (1024 >> j,))
                            b = tla.subview(scratch, (1024 >> j,), (1024 >> j,))
                            _vector(("fold1024", "fold512", "fold256", "fold128", "fold64")[j], (a, b, a))
                        _vector("sum64", (tla.subview(scratch, (0,), (64,)), tla.subview(sums, (c,), (1,))))
                    # Match the A3 reduction tree and vector sqrt/div rounding.
                    _vector("mean", (sums, sums))
                    _vector("eps", (sums, sums))
                    _vector("root", (sums, sums))
                    _vector("inverse", (ones, sums, sums))
                    for c in tla.static_range(4):
                        scale = tla.load_scalar(tla.subview(sums, (c,), (1,)))
                        v = tla.subview(acc, (c * 2048,), (2048,))
                        _vector("norm_stream", (v, scale, v))
                        _vector("apply_scale", (v, tla.subview(g, (c * 2048,), (2048,)), v))
                    _vector("mix_bf16", (acc, norm_bf))
                    tla.store_ub_to_gm(norm_bf, tla.view(normalized_ptr, (8192,), offsets=(row * 8192,)))
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, 0)
            with tla.scope.cube():
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE2, 0)
                acc = tla.alloc((272 // 16, BM // 16, 16, 16), tl.float32, space="l0c")
                for k in tla.range(8192 // BKD):
                    a = tla.alloc((BKD // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
                    b = tla.alloc((BKD // 16, 272 // 16, 16, 16), tl.bfloat16, space="l1")
                    tla.load_gm_to_l1(
                        tla.view(normalized_ptr, (BM, BKD), strides=(8192, 1), offsets=(offset, k * BKD)), a
                    )
                    tla.load_gm_to_l1(tla.view(down_ptr, (272, BKD), strides=(8192, 1), offsets=(0, k * BKD)), b)
                    _vector("proj_down", (a, b, acc, k == 0))
                # The mixed output is dead until flag 3. Reuse the first 272
                # columns of each row for down, then the first 256 for SiLU.
                tla.store_l0c_to_gm(
                    acc,
                    tla.view(mixed_ptr, (BM, 272), strides=(2048, 1), offsets=(offset, 0)),
                    tla.FixpipeL0C2GMParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16
                    ),
                )
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, 1)
        if (wave >= 1) & (wave <= tasks):
            prev = (pid + (wave - 1) * GROUPS) * BM
            with tla.scope.vector():
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE2, 1)
                two = tla.alloc((16,), tl.float32)
                tla.fill(two, 2.0)
                for i in tla.range(BM // 2):
                    row = prev + tla.sub_block_id() * (BM // 2) + i
                    x = tla.alloc((272,), tl.bfloat16)
                    f = tla.alloc((272,), tl.float32)
                    den = tla.alloc((272,), tl.float32)
                    y = tla.alloc((272,), tl.bfloat16)
                    tla.load_gm_to_ub(tla.view(mixed_ptr, (272,), offsets=(row * 2048,)), x)
                    _vector("act_fp32", (x, f))
                    _vector("act_quarter", (f, f))
                    _vector("act_neg", (f, den))
                    _vector("act_exp", (den, den))
                    _vector("act_plusone", (den, den))
                    _vector("act_divide", (f, den, f))
                    # The projection is padded to 272. Only lanes 256..259 are gates.
                    _vector("act_gate", (two, tla.subview(den, (256,), (16,)), tla.subview(f, (256,), (16,))))
                    _vector("act_bf16", (f, y))
                    tla.store_ub_to_gm(tla.subview(y, (0,), (256,)), tla.view(mixed_ptr, (256,), offsets=(row * 2048,)))
                    tla.store_ub_to_gm(
                        tla.subview(y, (256,), (4,)), tla.view(injection_out_ptr, (4,), offsets=(row * 4,))
                    )
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, 2)
            with tla.scope.cube():
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE2, 2)
                # Retain the activated tile in L1 for all 32 output tiles.
                lhs = tla.alloc((16, BM // 16, 16, 16), tl.bfloat16, space="l1")
                tla.load_gm_to_l1(tla.view(mixed_ptr, (BM, 256), strides=(2048, 1), offsets=(prev, 0)), lhs)
                # Two gate slots per group. Reusing slot t for t+2 requires
                # flag 2 for t+2, sent after both subblocks have consumed t.
                gate_start = prev % GATE_ROWS
                for tile in tla.range(8192 // BN):
                    rhs = tla.alloc((16, BN // 16, 16, 16), tl.bfloat16, space="l1")
                    acc_up = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
                    tla.load_gm_to_l1(tla.view(up_ptr, (BN, 256), strides=(256, 1), offsets=(tile * BN, 0)), rhs)
                    _vector("proj_up", (lhs, rhs, acc_up))
                    tla.store_l0c_to_gm(
                        acc_up,
                        tla.view(up_output_ptr, (BM, BN), strides=(8192, 1), offsets=(gate_start, tile * BN)),
                        tla.FixpipeL0C2GMParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16
                        ),
                    )
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, 3)
        if wave >= 2:
            last = (pid + (wave - 2) * GROUPS) * BM
            with tla.scope.vector():
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE2, 3)
                gate_start = last % GATE_ROWS
                for i in tla.range(BM // 2):
                    local_row = tla.sub_block_id() * (BM // 2) + i
                    row = last + local_row
                    x = tla.alloc((8192,), tl.bfloat16)
                    g = tla.alloc((8192,), tl.bfloat16)
                    den = tla.alloc((8192,), tl.float32)
                    one = tla.alloc((8192,), tl.float32)
                    f = tla.alloc((8192,), tl.float32)
                    total = tla.alloc((2048,), tl.float32)
                    y = tla.alloc((2048,), tl.bfloat16)
                    tla.load_gm_to_ub(tla.view(up_output_ptr, (8192,), offsets=((gate_start + local_row) * 8192,)), g)
                    tla.load_gm_to_ub(tla.view(normalized_ptr, (8192,), offsets=(row * 8192,)), x)
                    _vector("mix_fp32", (g, den))
                    _vector("mix_neg", (den, den))
                    _vector("mix_exp", (den, den))
                    _vector("mix_plusone", (den, den))
                    tla.fill(one, 1.0)
                    _vector("mix_divide", (one, den, den))
                    _vector("mix_fp32", (x, f))
                    _vector("mix_apply", (den, f, den))
                    _vector("mix_quarter", (den, den))
                    tla.fill(total, 0.0)
                    for c in tla.static_range(4):
                        _vector("mix_acc", (total, tla.subview(den, (c * 2048,), (2048,)), total))
                    _vector("mix_result", (total, y))
                    tla.store_ub_to_gm(y, tla.view(mixed_ptr, (2048,), offsets=(row * 2048,)))


_hc_mix_prefill_kernel.ASTSource = _MixSource


def launch_hc_mix(residual, block_output, injection, gamma, down, up):
    """Launch one mixed task group per A3 Cube core on validated inputs."""
    rows = residual.shape[0]
    groups, tile_rows = 24, 64
    padded = (rows + tile_rows - 1) // tile_rows * tile_rows
    combined = residual.new_empty((padded, 8192))
    mixed = block_output.new_empty((padded, 2048))
    next_injection = injection.new_empty((padded, 4))
    gate_rows = 2 * groups * tile_rows
    work = residual.new_empty((padded + gate_rows, 8192))
    normalized, gates = work.split((padded, gate_rows))
    _hc_mix_prefill_kernel[(groups,)](
        residual,
        block_output,
        injection,
        gamma,
        down,
        up,
        combined,
        mixed,
        next_injection,
        normalized,
        gates,
        rows,
        groups,
        tile_rows,
        # Both subblocks are explicitly indexed. The automatic pass would
        # guard stores on subblock zero and leave half the output unwritten.
        npuir_extra_options=["--skip-hivm-bind-sub-block-pass=true"],
    )
    if padded == rows:
        return combined, mixed, next_injection
    return combined[:rows], mixed[:rows], next_injection[:rows]
