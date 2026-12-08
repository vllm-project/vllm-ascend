# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused TileLang convolution, recurrent verification and gated RMSNorm for GLM KDA."""

from functools import lru_cache
from types import SimpleNamespace

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import ForwardContext
from vllm.logger import logger
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG

_PACKED_INPUTS_KEY = "glm53_flash_fused_kda_inputs"
_MAX_BATCH = 10
_MAX_MTP_GRAPH_BATCH = 100
_MAX_VERIFY_TOKENS = 8


def bind_recurrent(compute, B, L, H, D, *, paged, records_by_request, conv_group=None, graph_batch=0, graph_rows=None):
    """Define the standalone and request-ordered TileLang signatures."""
    import tilelang.ascend.language as T

    pitch = 3 * H * D + H + 2 * D
    rows = B * L if graph_rows is None else graph_rows
    gate_shape = (rows, H * D)
    cs_shape: tuple[object, ...]
    corr_shape: tuple[object, ...]
    kg_shape: tuple[object, ...]
    metadata_shape: tuple[object, ...]
    if paged:
        cs_shape = (T.dynamic("conv_blocks"), conv_group, D) if conv_group is not None else (T.dynamic("conv_rows"), D)
        state_shape = (T.dynamic("state_rows"), D)
        corr_shape = (T.dynamic("correction_rows"), D)
        kg_shape = (T.dynamic("kg_rows"), 2 * D)
        metadata_shape = (T.dynamic("slots"), 8) if graph_batch != 0 else (3, B)
    else:
        cs_shape = (B + 1, L + 2, 3 * H * D)
        state_shape = ((B + 1) * H * D, D)
        corr_shape = (B + 1, H, L, D)
        kg_shape = (B + 1, H, L, 2 * D)
        metadata_shape = (B,)
    commit_shape = (kg_shape[0], D)

    if records_by_request:

        @T.prim_func
        def main(
            P: T.Tensor((rows, pitch), "bfloat16"),  # type: ignore[valid-type]
            FGate: T.Tensor(gate_shape, "bfloat16"),  # type: ignore[valid-type]
            GGate: T.Tensor(gate_shape, "bfloat16"),  # type: ignore[valid-type]
            CW: T.Tensor((H, 3, 4, D), "bfloat16"),  # type: ignore[valid-type]
            CS: T.Tensor(cs_shape, "bfloat16"),  # type: ignore[valid-type]
            State: T.Tensor(state_shape, "float32"),  # type: ignore[valid-type]
            Accepted: T.Tensor(metadata_shape, "int32"),  # type: ignore[valid-type]
            A: T.Tensor((H,), "float32"),  # type: ignore[valid-type]
            DT: T.Tensor((H, D), "float32"),  # type: ignore[valid-type]
            NW: T.Tensor((D,), "bfloat16"),  # type: ignore[valid-type]
            Y: T.Tensor((B * L, H * D), "bfloat16"),  # type: ignore[valid-type]
            Correction: T.Tensor(corr_shape, "float32"),  # type: ignore[valid-type]
            KG: T.Tensor(kg_shape, "bfloat16"),  # type: ignore[valid-type]
            CommitDecay: T.Tensor(commit_shape, "bfloat16"),  # type: ignore[valid-type]
            CommitKey: T.Tensor(commit_shape, "bfloat16"),  # type: ignore[valid-type]
        ):
            compute(P, FGate, GGate, CW, CS, State, Accepted, A, DT, NW, Y, Correction, KG, CommitDecay, CommitKey)

        return main

    @T.prim_func
    def main(
        P: T.Tensor((rows, pitch), "bfloat16"),  # type: ignore[valid-type]
        FGate: T.Tensor(gate_shape, "bfloat16"),  # type: ignore[valid-type]
        GGate: T.Tensor(gate_shape, "bfloat16"),  # type: ignore[valid-type]
        CW: T.Tensor((H, 3, 4, D), "bfloat16"),  # type: ignore[valid-type]
        CS: T.Tensor(cs_shape, "bfloat16"),  # type: ignore[valid-type]
        State: T.Tensor(state_shape, "float32"),  # type: ignore[valid-type]
        Accepted: T.Tensor(metadata_shape, "int32"),  # type: ignore[valid-type]
        A: T.Tensor((H,), "float32"),  # type: ignore[valid-type]
        DT: T.Tensor((H, D), "float32"),  # type: ignore[valid-type]
        NW: T.Tensor((D,), "bfloat16"),  # type: ignore[valid-type]
        Y: T.Tensor((B * L, H * D), "bfloat16"),  # type: ignore[valid-type]
        Correction: T.Tensor(corr_shape, "float32"),  # type: ignore[valid-type]
        KG: T.Tensor(kg_shape, "bfloat16"),  # type: ignore[valid-type]
    ):
        compute(P, FGate, GGate, CW, CS, State, Accepted, A, DT, NW, Y, Correction, KG, None, None)

    return main


def kda_verify_program(
    c,
    *,
    reuse_weights=False,
    fast_math=False,
    precompute_keys=False,
    page_layout=None,
    strided_history=False,
):
    import tilelang.ascend.language as T

    # Use the hardware FP32 SFU on the measured verify schedules.
    six_token_shape = (c.tokens, c.hidden, c.heads, c.dim) == (6, 4096, 64, 128)
    sfu_precision = "ftz_true" if six_token_shape or fast_math else None
    single_wave = c.batch == 1
    vector_checkpoint = getattr(c, "vector_checkpoint", False)
    records_by_request = getattr(c, "records_by_request", False)
    direct_mtp_records = getattr(c, "direct_mtp_records", False)
    graph_batch = getattr(c, "graph_batch", 0)
    B, L, H, D = graph_batch or T.dynamic("B"), c.tokens, c.heads, c.dim
    # Wide graphs share one JIT program per token window. Read the physical
    # row count from the activation tensor; the metadata table may be padded.
    graph_rows = T.dynamic("graph_rows") if graph_batch is None else None
    if graph_rows is not None:
        B = graph_rows // L
    # Read aligned beta rows when all head scalars can share a DMA transfer.
    beta_width = H if (graph_batch == 0 and L == 8) or (direct_mtp_records and L in (5, 7)) else 1
    if L == 5 and graph_batch is None:
        # One 64-byte read supplies the BF16 beta scalars for half the heads.
        beta_width = 32
    projection_steps = 1 if single_wave and L == 2 else L
    # Both query and key rows are packed into the same Cube operand.
    state_rows = 16 if L <= 8 else 32

    # The standalone benchmark reserves row zero. Serving packs several cache fields
    # into a scheduler page and supplies distinct convolution and checkpoint IDs.
    paged = page_layout is not None
    if paged:
        conv_stride, conv_row, state_stride, corr_stride, kg_stride, corr_head_stride, kg_head_stride = page_layout
    else:
        conv_stride = conv_row = state_stride = corr_stride = kg_stride = 0
        corr_head_stride = kg_head_stride = L

    def field(metadata, column, req):
        return metadata[1 + req, column + 2] if graph_batch != 0 else metadata[column, req]

    def active(metadata, req, cs, state, corr, kg):
        if graph_batch == 0:
            return True
        cp, sp, accepted = field(metadata, 0, req), field(metadata, 1, req), field(metadata, 2, req)
        cs_rows = cs.shape[0] * conv_row if strided_history else cs.shape[0]
        return (
            (req < metadata[0, 0])
            & (metadata[1 + req, 0] == req * L)
            & (metadata[1 + req, 1] == (req + 1) * L)
            & (metadata[1 + req, 6] == req)
            & (cp > 0)
            & (sp > 0)
            & (accepted >= 1)
            & (accepted <= c.history_capacity)
            & (cp * conv_stride + (accepted + 1) * conv_row + 3 * H <= cs_rows)
            & (cp * conv_stride + (L + 1) * conv_row + 3 * H <= cs_rows)
            & (sp * state_stride + H * D <= state.shape[0])
            & (req * corr_stride + (H - 1) * corr_head_stride + L <= corr.shape[0])
            & (req * kg_stride + (H - 1) * kg_head_stride + L <= kg.shape[0])
        )

    def head_grid():
        # Each vector block owns one head and reuses its weights across requests.
        return T.Kernel(H) if vector_checkpoint else T.MixedKernel(32, sids=2)

    def head_indices(block):
        return (block // 2, block % 2) if vector_checkpoint else block

    def jobs(core):
        if single_wave:
            return T.Unroll(1)
        if direct_mtp_records:
            return T.Pipelined(B, num_stages=3, annotations={"enable_offset": True})
        return T.Pipelined(T.ceildiv(B * (H // 2) - core, 32), num_stages=3, annotations={"enable_offset": True})

    @T.macro
    def compute(P, FGate, GGate, CW, CS, State, Accepted, A, DT, NW, Y, Correction, KG, CommitDecay, CommitKey):
        with head_grid() as block:
            bx, sid = head_indices(block)
            g0 = T.alloc_shared((L, D), "bfloat16")
            g1 = T.alloc_shared((L, D), "bfloat16")
            window = T.alloc_shared((3, L + 3, D), "bfloat16")
            cw = T.alloc_shared((3, 4, D), "bfloat16")
            conv = T.alloc_shared((3, L, D), "bfloat16")
            gate_weights = T.alloc_shared((L, D), "float32")
            beta = T.alloc_shared((L, beta_width), "bfloat16")
            bs = T.alloc_shared((L,), "float32")
            alog = T.alloc_shared((1,), "float32")
            dt = T.alloc_shared((D,), "float32")
            nw = T.alloc_shared((D,), "bfloat16")
            knq = T.alloc_shared((2, L, D), "float32")
            decay = T.alloc_shared((L, D), "float32")
            qk = T.alloc_shared((state_rows, D), "float32")
            if vector_checkpoint:
                state_ub = T.alloc_shared((D, D), "float32")
            else:
                qkl1 = T.alloc_l1((2 * state_rows, D), "float32")
                sl1 = T.alloc_l1((2 * D, D), "float32")
                cp = T.alloc_l0c((2 * state_rows, 2 * D), "float32")
            proj = T.alloc_shared((state_rows, 2 * D), "float32")
            if precompute_keys:
                adjk = T.alloc_shared((L, D), "float32")
            ck = T.alloc_shared((L, L), "float32")
            cq = T.alloc_shared((L, L), "float32")
            T.set_hf32_mode(None)
            corr = T.alloc_shared((L, D), "float32")
            if not direct_mtp_records:
                kg = T.alloc_shared((L, 2 * D), "bfloat16")
            if paged and records_by_request:
                commit_values = T.alloc_shared((2, L, D), "bfloat16")
            y = T.alloc_shared((L, D), "bfloat16")
            T.copy(NW, nw)
            # Each core owns a fixed head pair across all batch items.
            if reuse_weights:
                owner = 2 * bx + sid
                T.copy(CW[owner, :, :, :], cw)
                T.copy(A[owner : owner + 1], alog)
                T.copy(DT[owner, :], dt)
            # Each Cube core owns one head pair in the single-wave case.
            for it in jobs(bx):
                job = it * 32 + bx
                b = it if direct_mtp_records or reuse_weights else (0 if single_wave else job // (H // 2))
                hp = bx if direct_mtp_records or single_wave or reuse_weights else job % (H // 2)
                h = hp * 2 + sid
                if active(Accepted, b, CS, State, Correction, KG):
                    if vector_checkpoint:
                        first = field(Accepted, 1, b) * state_stride + h * D
                        T.copy(State[first : first + D, :], state_ub)
                    T.copy(FGate[b * L : (b + 1) * L, h * D : (h + 1) * D], g0)
                    T.copy(GGate[b * L : (b + 1) * L, h * D : (h + 1) * D], g1)
                    if not reuse_weights:
                        T.copy(CW[h, :, :, :], cw)
                        T.copy(A[h : h + 1], alog)
                        T.copy(DT[h, :], dt)
                    beta_start = 3 * H * D + (h // beta_width) * beta_width
                    T.copy(P[b * L : (b + 1) * L, beta_start : beta_start + beta_width], beta)
                    for q in T.Serial(3):
                        T.copy(P[b * L : (b + 1) * L, (q * H + h) * D : (q * H + h + 1) * D], window[q, 3 : L + 3, :])
                        if strided_history:
                            offset = (
                                field(Accepted, 0, b) * conv_stride + (field(Accepted, 2, b) - 1) * conv_row + q * H + h
                            )
                            T.copy(
                                CS[offset // conv_row : offset // conv_row + 3, offset % conv_row, :], window[q, :3, :]
                            )
                        elif paged:
                            for tap in T.Unroll(3):
                                offset = (
                                    field(Accepted, 0, b) * conv_stride
                                    + (field(Accepted, 2, b) - 1 + tap) * conv_row
                                    + q * H
                                    + h
                                )
                                T.copy(CS[offset, :], window[q, tap, :])
                        else:
                            # The accepted prefix selects three consecutive rows from the rollback cache.
                            start = Accepted[b] - 1
                            T.copy(
                                CS[b + 1, start : start + 3, (q * H + h) * D : (q * H + h + 1) * D], window[q, :3, :]
                            )
                    with T.SimdVF():
                        one = T.simd.vdup(T.float32(1), "float32")
                        for q in T.Serial(3):
                            for j in T.Unroll(2):
                                kernels = T.simd.alloc_local((4,), "float32")
                                for tap in T.Unroll(4):
                                    kernels[tap] = T.simd.vcvt(
                                        T.simd.vld(cw[q, tap, j * 64], dist="UNPK_B16"), "float32"
                                    )
                                samples = T.simd.alloc_local((L + 3,), "float32")
                                for row in T.Unroll(L + 3):
                                    samples[row] = T.simd.vcvt(
                                        T.simd.vld(window[q, row, j * 64], dist="UNPK_B16"), "float32"
                                    )
                                for t in T.Unroll(L):
                                    cvreg = T.simd.alloc_local((1,), "float32")
                                    cvreg[0] = T.simd.vmul(samples[t], kernels[0])
                                    for tap in T.Unroll(3):
                                        T.simd.vmula(cvreg[0], samples[t + tap + 1], kernels[tap + 1])
                                    x = T.simd.vcvt(
                                        T.simd.vdiv(
                                            cvreg[0],
                                            T.simd.vadd(
                                                one, T.simd.vexp(T.simd.vneg(cvreg[0]), precision=sfu_precision)
                                            ),
                                            precision=sfu_precision,
                                        ),
                                        "bfloat16",
                                    )
                                    T.simd.vsts(conv[q, t, j * 64], x, dist="PK_B32", extent=64)
                                    if not direct_mtp_records and q == 1:
                                        T.simd.vsts(kg[t, j * 64], x, dist="PK_B32", extent=64)
                    for q in T.Serial(3):
                        if strided_history:
                            offset = field(Accepted, 0, b) * conv_stride + q * H + h
                            T.copy(
                                window[q, 1 : L + 3, :],
                                CS[offset // conv_row : offset // conv_row + L + 2, offset % conv_row, :],
                            )
                        elif paged:
                            for row in T.Unroll(L + 2):
                                offset = field(Accepted, 0, b) * conv_stride + row * conv_row + q * H + h
                                T.copy(window[q, row + 1, :], CS[offset, :])
                        else:
                            T.copy(window[q, 1 : L + 3, :], CS[b + 1, :, (q * H + h) * D : (q * H + h + 1) * D])
                    with T.SimdVF():
                        one = T.simd.vdup(T.float32(1), "float32")
                        zero = T.simd.vdup(T.float32(0), "float32")
                        scalar_mask = T.simd.pset(32, "PAT_VL1")
                        av = T.simd.vexp(T.simd.vld(alog[0], dist="BRC_B32"), precision=sfu_precision)
                        running = T.simd.alloc_local((2,), "float32")
                        running[0] = one
                        running[1] = one
                        if not vector_checkpoint:
                            for tail in T.Serial(state_rows - 2 * L):
                                T.simd.vsts(qk[2 * L + tail, 0], zero)
                                T.simd.vsts(qk[2 * L + tail, 64], zero)
                        for t in T.Serial(L):
                            for j in T.Unroll(2):
                                gate_input = T.simd.vcvt(T.simd.vld(g1[t, j * 64], dist="UNPK_B16"), "float32")
                                denominator = T.simd.vadd(
                                    one, T.simd.vexp(T.simd.vneg(gate_input), precision=sfu_precision)
                                )
                                norm_weight = T.simd.vcvt(T.simd.vld(nw[j * 64], dist="UNPK_B16"), "float32")
                                weight = T.simd.vdiv(norm_weight, denominator, precision=sfu_precision)
                                T.simd.vsts(gate_weights[t, j * 64], weight)
                                gate_bf = T.simd.vld(g0[t, j * 64], dist="UNPK_B16")
                                if not direct_mtp_records:
                                    T.simd.vsts(kg[t, D + j * 64], gate_bf, dist="PK_B32")
                                gate_f = T.simd.vcvt(gate_bf, "float32")
                                gg = T.simd.vadd(gate_f, T.simd.vld(dt[j * 64]))
                                den = T.simd.vadd(
                                    one, T.simd.vexp(T.simd.vneg(T.simd.vmul(av, gg)), precision=sfu_precision)
                                )
                                gate = T.simd.vdiv(
                                    T.simd.vdup(T.float32(c.lower_bound), "float32"), den, precision=sfu_precision
                                )
                                decay_value = T.simd.vexp(gate, precision=sfu_precision)
                                T.simd.vsts(decay[t, j * 64], decay_value)
                                if paged and records_by_request:
                                    T.simd.vsts(
                                        commit_values[0, t, j * 64], T.simd.vcvt(decay_value, "bfloat16"), dist="PK_B32"
                                    )
                                running[j] = T.simd.vmul(running[j], decay_value)
                            for q in T.Serial(2):
                                c0 = T.simd.vcvt(T.simd.vld(conv[q, t, 0], dist="UNPK_B16"), "float32")
                                c1 = T.simd.vcvt(T.simd.vld(conv[q, t, 64], dist="UNPK_B16"), "float32")
                                ss = T.simd.vdupv(
                                    T.simd.vadd(T.simd.vcadd(T.simd.vmul(c0, c0)), T.simd.vcadd(T.simd.vmul(c1, c1)))
                                )
                                safe = T.simd.vsel(ss, one, T.simd.vcmp(ss, zero, op="gt"))
                                inv = T.simd.vdiv(
                                    one, T.simd.vsqrt(safe, precision=sfu_precision), precision=sfu_precision
                                )
                                scale = T.simd.vmuls(inv, T.if_then_else(q == 0, T.float32(D**-0.5), T.float32(1)))
                                T.simd.vsts(knq[q, t, 0], T.simd.vmul(c0, scale))
                                T.simd.vsts(knq[q, t, 64], T.simd.vmul(c1, scale))
                                if paged and records_by_request and q == 1:
                                    T.simd.vsts(
                                        commit_values[1, t, 0],
                                        T.simd.vcvt(T.simd.vmul(c0, scale), "bfloat16"),
                                        dist="PK_B32",
                                    )
                                    T.simd.vsts(
                                        commit_values[1, t, 64],
                                        T.simd.vcvt(T.simd.vmul(c1, scale), "bfloat16"),
                                        dist="PK_B32",
                                    )
                                if precompute_keys and q == 1:
                                    T.simd.vsts(
                                        adjk[t, 0],
                                        T.simd.vdiv(T.simd.vmul(c0, scale), running[0], precision=sfu_precision),
                                    )
                                    T.simd.vsts(
                                        adjk[t, 64],
                                        T.simd.vdiv(T.simd.vmul(c1, scale), running[1], precision=sfu_precision),
                                    )
                                T.simd.vsts(qk[(1 - q) * L + t, 0], T.simd.vmul(T.simd.vmul(c0, scale), running[0]))
                                T.simd.vsts(qk[(1 - q) * L + t, 64], T.simd.vmul(T.simd.vmul(c1, scale), running[1]))
                            bv = T.simd.vcvt(T.simd.vld(beta[t, h % beta_width], dist="BRC_B16"), "float32")
                            bb = T.simd.vdiv(
                                one,
                                T.simd.vadd(one, T.simd.vexp(T.simd.vneg(bv), precision=sfu_precision)),
                                precision=sfu_precision,
                            )
                            T.simd.vsts(bs[t], bb, scalar_mask, dist="ONEPT_B32", extent=1)
                    if vector_checkpoint:
                        # Each timestep contributes a decay-weighted key and query vector.
                        with T.SimdVF():
                            first_lane = T.simd.pset(32, "PAT_VL1")
                            for start in T.Unroll(L // projection_steps):
                                vectors = T.simd.alloc_local((4 * projection_steps,), "float32")
                                for i in T.Unroll(projection_steps):
                                    t = start * projection_steps + i
                                    vectors[4 * i] = T.simd.vld(qk[t, 0])
                                    vectors[4 * i + 1] = T.simd.vld(qk[t, 64])
                                    vectors[4 * i + 2] = T.simd.vld(qk[t + L, 0])
                                    vectors[4 * i + 3] = T.simd.vld(qk[t + L, 64])
                                # Reuse each checkpoint row across the positions held in registers.
                                for row in T.Serial(D):
                                    s0 = T.simd.vld(state_ub[row, 0])
                                    s1 = T.simd.vld(state_ub[row, 64])
                                    for i in T.Unroll(projection_steps):
                                        t = start * projection_steps + i
                                        sk = T.simd.vcadd(
                                            T.simd.vadd(
                                                T.simd.vmul(s0, vectors[4 * i]), T.simd.vmul(s1, vectors[4 * i + 1])
                                            )
                                        )
                                        sq = T.simd.vcadd(
                                            T.simd.vadd(
                                                T.simd.vmul(s0, vectors[4 * i + 2]), T.simd.vmul(s1, vectors[4 * i + 3])
                                            )
                                        )
                                        T.simd.vsts(proj[t, sid * D + row], sk, first_lane, dist="ONEPT_B32", extent=1)
                                        T.simd.vsts(
                                            proj[t + L, sid * D + row], sq, first_lane, dist="ONEPT_B32", extent=1
                                        )
                    else:
                        T.dual_copy(qk, qkl1)
                        if paged:
                            start_row = field(Accepted, 1, b) * state_stride + hp * 2 * D
                            T.copy(State[start_row : start_row + 2 * D, :], sl1)
                        else:
                            T.copy(State[((b + 1) * H + hp * 2) * D : ((b + 1) * H + hp * 2 + 2) * D, :], sl1)
                        T.gemm(qkl1, sl1, cp, transpose_B=True, clear_accum=True)
                        T.dual_copy(cp, proj)
                    with T.SimdVF():
                        one = T.simd.pset(32, "PAT_VL1")
                        ratio = T.simd.alloc_local((2,), "float32")
                        for t in T.Serial(L):
                            qt0 = T.simd.vld(knq[0, t, 0])
                            qt1 = T.simd.vld(knq[0, t, 64])
                            kt0 = T.simd.vld(knq[1, t, 0])
                            kt1 = T.simd.vld(knq[1, t, 64])
                            selfq = T.simd.vadd(
                                T.simd.vcadd(T.simd.vmul(kt0, qt0)), T.simd.vcadd(T.simd.vmul(kt1, qt1))
                            )
                            T.simd.vsts(cq[t, t], selfq, one, dist="ONEPT_B32", extent=1)
                            # qk holds Q and K multiplied by cumulative decay. Dividing each
                            # earlier K once replaces the backward decay scan for every query.
                            if precompute_keys:
                                kt0 = T.simd.vld(qk[t, 0])
                                kt1 = T.simd.vld(qk[t, 64])
                                qt0 = T.simd.vld(qk[t + L, 0])
                                qt1 = T.simd.vld(qk[t + L, 64])
                                for u in T.Serial(t):
                                    k0 = T.simd.vld(adjk[u, 0])
                                    k1 = T.simd.vld(adjk[u, 64])
                                    kk = T.simd.vadd(
                                        T.simd.vcadd(T.simd.vmul(k0, kt0)), T.simd.vcadd(T.simd.vmul(k1, kt1))
                                    )
                                    qq = T.simd.vadd(
                                        T.simd.vcadd(T.simd.vmul(k0, qt0)), T.simd.vcadd(T.simd.vmul(k1, qt1))
                                    )
                                    T.simd.vsts(ck[t, u], kk, one, dist="ONEPT_B32", extent=1)
                                    T.simd.vsts(cq[t, u], qq, one, dist="ONEPT_B32", extent=1)
                            else:
                                ratio[0] = T.simd.vdup(T.float32(1), "float32")
                                ratio[1] = T.simd.vdup(T.float32(1), "float32")
                                for back in T.Serial(t):
                                    u = t - 1 - back
                                    ratio[0] = T.simd.vmul(ratio[0], T.simd.vld(decay[u + 1, 0]))
                                    ratio[1] = T.simd.vmul(ratio[1], T.simd.vld(decay[u + 1, 64]))
                                    k0 = T.simd.vmul(T.simd.vld(knq[1, u, 0]), ratio[0])
                                    k1 = T.simd.vmul(T.simd.vld(knq[1, u, 64]), ratio[1])
                                    kk = T.simd.vadd(
                                        T.simd.vcadd(T.simd.vmul(k0, kt0)), T.simd.vcadd(T.simd.vmul(k1, kt1))
                                    )
                                    qq = T.simd.vadd(
                                        T.simd.vcadd(T.simd.vmul(k0, qt0)), T.simd.vcadd(T.simd.vmul(k1, qt1))
                                    )
                                    T.simd.vsts(ck[t, u], kk, one, dist="ONEPT_B32", extent=1)
                                    T.simd.vsts(cq[t, u], qq, one, dist="ONEPT_B32", extent=1)
                    with T.SimdVF():
                        acc = T.simd.alloc_local((4,), "float32")
                        for t in T.Serial(L):
                            acc[0] = T.simd.vld(proj[t, sid * D])
                            acc[1] = T.simd.vld(proj[t, sid * D + 64])
                            acc[2] = T.simd.vld(proj[t + L, sid * D])
                            acc[3] = T.simd.vld(proj[t + L, sid * D + 64])
                            for u in T.Serial(t):
                                c0 = T.simd.vld(corr[u, 0])
                                c1 = T.simd.vld(corr[u, 64])
                                k = T.simd.vld(ck[t, u], dist="BRC_B32")
                                q = T.simd.vld(cq[t, u], dist="BRC_B32")
                                T.simd.vmula(acc[0], c0, k)
                                T.simd.vmula(acc[1], c1, k)
                                T.simd.vmula(acc[2], c0, q)
                                T.simd.vmula(acc[3], c1, q)
                            bet = T.simd.vld(bs[t], dist="BRC_B32")
                            c0 = T.simd.vmul(
                                T.simd.vsub(T.simd.vcvt(T.simd.vld(conv[2, t, 0], dist="UNPK_B16"), "float32"), acc[0]),
                                bet,
                            )
                            c1 = T.simd.vmul(
                                T.simd.vsub(
                                    T.simd.vcvt(T.simd.vld(conv[2, t, 64], dist="UNPK_B16"), "float32"), acc[1]
                                ),
                                bet,
                            )
                            T.simd.vsts(corr[t, 0], c0)
                            T.simd.vsts(corr[t, 64], c1)
                            selfq = T.simd.vld(cq[t, t], dist="BRC_B32")
                            out0 = T.simd.vadd(acc[2], T.simd.vmul(c0, selfq))
                            out1 = T.simd.vadd(acc[3], T.simd.vmul(c1, selfq))
                            # Match the BF16 core-output boundary before RMS normalization.
                            rr0 = T.simd.vcvt(T.simd.vcvt(out0, "bfloat16"), "float32")
                            rr1 = T.simd.vcvt(T.simd.vcvt(out1, "bfloat16"), "float32")
                            ss = T.simd.vdupv(
                                T.simd.vadd(T.simd.vcadd(T.simd.vmul(rr0, rr0)), T.simd.vcadd(T.simd.vmul(rr1, rr1)))
                            )
                            fp32_one = T.simd.vdup(T.float32(1), "float32")
                            inv = T.simd.vdiv(
                                fp32_one,
                                T.simd.vsqrt(
                                    T.simd.vadds(T.simd.vmuls(ss, T.float32(1 / D)), T.float32(c.eps)),
                                    precision=sfu_precision,
                                ),
                                precision=sfu_precision,
                            )
                            yy0 = T.simd.vmul(T.simd.vmul(rr0, inv), T.simd.vld(gate_weights[t, 0]))
                            yy1 = T.simd.vmul(T.simd.vmul(rr1, inv), T.simd.vld(gate_weights[t, 64]))
                            T.simd.vsts(y[t, 0], T.simd.vcvt(yy0, "bfloat16"), dist="PK_B32")
                            T.simd.vsts(y[t, 64], T.simd.vcvt(yy1, "bfloat16"), dist="PK_B32")
                            T.simd.mem_bar("VST_VLD")
                    T.copy(y, Y[b * L : (b + 1) * L, h * D : (h + 1) * D])
                    if paged:
                        record = b if records_by_request else field(Accepted, 1, b)
                        cr = record * corr_stride + h * corr_head_stride
                        kr = record * kg_stride + h * kg_head_stride
                        T.copy(corr, Correction[cr : cr + L, :])
                        if direct_mtp_records:
                            T.copy(conv[1, :, :], KG[kr : kr + L, :D])
                            T.copy(g0, KG[kr : kr + L, D:])
                        else:
                            T.copy(kg, KG[kr : kr + L, :])
                        if records_by_request:
                            T.copy(commit_values[0, :, :], CommitDecay[kr : kr + L, :])
                            T.copy(commit_values[1, :, :], CommitKey[kr : kr + L, :])
                    else:
                        T.copy(corr, Correction[b + 1, h, :, :])
                        if direct_mtp_records:
                            T.copy(conv[1, :, :], KG[b + 1, h, :, :D])
                            T.copy(g0, KG[b + 1, h, :, D:])
                        else:
                            T.copy(kg, KG[b + 1, h, :, :])
                elif graph_batch != 0:
                    with T.SimdVF():
                        z = T.simd.vdup(T.float32(0), "float32")
                        for j in T.unroll(2):
                            T.simd.vsts(y[0, j * 64], T.simd.vcvt(z, "bfloat16"), dist="PK_B32")
                    for t in T.unroll(L):
                        T.copy(y[0, :], Y[b * L + t, h * D : (h + 1) * D])

    return bind_recurrent(
        compute,
        B,
        L,
        H,
        D,
        paged=paged,
        records_by_request=paged and records_by_request,
        conv_group=conv_row if strided_history else None,
        graph_batch=graph_batch,
        graph_rows=graph_rows,
    )


def kda_sequence_program(eps, lower_bound, layout, history_capacity):
    """Stream packed requests through a head-local VK state, including graph replay."""
    import tilelang.ascend.language as T

    rows, slots = T.dynamic("rows"), T.dynamic("slots")
    cs_rows, state_rows = T.dynamic("cs_rows"), T.dynamic("state_rows")
    corr_rows, kg_rows = T.dynamic("corr_rows"), T.dynamic("kg_rows")
    cs_page, cs_row, state_page, corr_page, kg_page, corr_head, kg_head = layout
    heads, dim = 64, 128

    @T.prim_func
    def main(
        P: T.Tensor((rows, 24896), "bfloat16"),
        F: T.Tensor((rows, 8192), "bfloat16"),
        G: T.Tensor((rows, 8192), "bfloat16"),
        CW: T.Tensor((heads, 3, 4, dim), "bfloat16"),
        CS: T.Tensor((cs_rows, dim), "bfloat16"),
        State: T.Tensor((state_rows, dim), "float32"),
        Desc: T.Tensor((slots, 8), "int32"),
        A: T.Tensor((heads,), "float32"),
        DT: T.Tensor((heads, dim), "float32"),
        NW: T.Tensor((dim,), "bfloat16"),
        Y: T.Tensor((rows, 8192), "bfloat16"),
        Correction: T.Tensor((corr_rows, dim), "float32"),
        KG: T.Tensor((kg_rows, 2 * dim), "bfloat16"),
        CommitDecay: T.Tensor((kg_rows, dim), "bfloat16"),
        CommitKey: T.Tensor((kg_rows, dim), "bfloat16"),
    ):
        with T.Kernel(heads) as h:
            state = T.alloc_shared((dim, dim), "float32")
            hist = T.alloc_shared((3, 4, dim), "bfloat16")
            cw = T.alloc_shared((3, 4, dim), "bfloat16")
            conv = T.alloc_shared((3, dim), "bfloat16")
            fg = T.alloc_shared((dim,), "bfloat16")
            gg = T.alloc_shared((dim,), "bfloat16")
            beta = T.alloc_shared((1,), "bfloat16")
            a = T.alloc_shared((1,), "float32")
            dt = T.alloc_shared((dim,), "float32")
            nw = T.alloc_shared((dim,), "bfloat16")
            delta = T.alloc_shared((dim,), "float32")
            core = T.alloc_shared((dim,), "float32")
            y = T.alloc_shared((dim,), "bfloat16")
            commit = T.alloc_shared((2, dim), "bfloat16")
            desc = T.alloc_shared((8,), "int32")
            header = T.alloc_shared((8,), "int32")
            T.copy(CW[h, :, :, :], cw)
            T.copy(A[h : h + 1], a)
            T.copy(DT[h, :], dt)
            T.copy(NW, nw)
            T.copy(Desc[0, :], header)
            for req in T.serial(header[0]):
                T.copy(Desc[req + 1, :], desc)
                start, end = desc[0], desc[1]
                cp, sp, accepted, initial, record = desc[2], desc[3], desc[4], desc[5], desc[6]
                state_base = sp * state_page + h * dim
                if start >= 0 and end <= rows and start < end:
                    if (
                        cp > 0
                        and sp > 0
                        and state_base + dim <= state_rows
                        and cp * cs_page + (history_capacity + 1) * cs_row + 3 * heads <= cs_rows
                        and accepted >= 1
                        and accepted <= history_capacity
                        and (
                            record < 0
                            or (
                                end - start <= T.min(history_capacity, T.min(corr_head, kg_head))
                                and record * corr_page + h * corr_head + end - start <= corr_rows
                                and record * kg_page + h * kg_head + end - start <= kg_rows
                            )
                        )
                    ):
                        if initial != 0:
                            T.copy(State[state_base : state_base + dim, :], state)
                            for q, tap in T.grid(3, 3):
                                offset = cp * cs_page + (accepted - 1 + tap) * cs_row + q * heads + h
                                T.copy(CS[offset, :], hist[q, tap, :])
                        else:
                            with T.SimdVF():
                                zero = T.simd.vdup(T.float32(0), "float32")
                                zero_bf16 = T.simd.vcvt(zero, "bfloat16")
                                for v in T.serial(dim):
                                    T.simd.vsts(state[v, 0], zero)
                                    T.simd.vsts(state[v, 64], zero)
                                for q, tap in T.grid(3, 3):
                                    for j in T.unroll(2):
                                        T.simd.vsts(hist[q, tap, j * 64], zero_bf16, dist="PK_B32")

                        if record >= 0:
                            for q, tap in T.grid(3, 2):
                                offset = cp * cs_page + tap * cs_row + q * heads + h
                                T.copy(hist[q, tap + 1, :], CS[offset, :])
                        for t in T.serial(end - start):
                            row = start + t
                            for q in T.serial(3):
                                col = (q * heads + h) * dim
                                T.copy(P[row, col : col + dim], hist[q, 3, :])
                                if record >= 0:
                                    offset = cp * cs_page + (2 + t) * cs_row + q * heads + h
                                    T.copy(hist[q, 3, :], CS[offset, :])
                            T.copy(F[row, h * dim : (h + 1) * dim], fg)
                            T.copy(G[row, h * dim : (h + 1) * dim], gg)
                            T.copy(P[row, 3 * heads * dim + h : 3 * heads * dim + h + 1], beta)
                            with T.SimdVF():
                                one = T.simd.vdup(T.float32(1), "float32")
                                for q in T.serial(3):
                                    for j in T.unroll(2):
                                        total = T.simd.alloc_local((1,), "float32")
                                        total[0] = T.simd.vdup(T.float32(0), "float32")
                                        for tap in T.unroll(4):
                                            value = T.simd.vld(hist[q, tap, j * 64], dist="UNPK_B16")
                                            weight = T.simd.vld(cw[q, tap, j * 64], dist="UNPK_B16")
                                            T.simd.vmula(
                                                total[0], T.simd.vcvt(value, "float32"), T.simd.vcvt(weight, "float32")
                                            )
                                            if tap > 0:
                                                T.simd.vsts(hist[q, tap - 1, j * 64], value, dist="PK_B32")
                                        activated = T.simd.vdiv(
                                            total[0], T.simd.vadd(one, T.simd.vexp(T.simd.vneg(total[0])))
                                        )
                                        T.simd.vsts(conv[q, j * 64], T.simd.vcvt(activated, "bfloat16"), dist="PK_B32")
                                T.simd.mem_bar("VST_VLD")
                                zero = T.simd.vdup(T.float32(0), "float32")
                                mask = T.simd.pset(32, "PAT_VL1")
                                qv = T.simd.alloc_local((2,), "float32")
                                kv = T.simd.alloc_local((2,), "float32")
                                decay = T.simd.alloc_local((2,), "float32")
                                av = T.simd.vexp(T.simd.vld(a[0], dist="BRC_B32"))
                                beta_f = T.simd.vcvt(T.simd.vld(beta[0], dist="BRC_B16"), "float32")
                                b = T.simd.vdiv(one, T.simd.vadd(one, T.simd.vexp(T.simd.vneg(beta_f))))
                                for j in T.unroll(2):
                                    qv[j] = T.simd.vcvt(T.simd.vld(conv[0, j * 64], dist="UNPK_B16"), "float32")
                                    kv[j] = T.simd.vcvt(T.simd.vld(conv[1, j * 64], dist="UNPK_B16"), "float32")
                                    g = T.simd.vcvt(T.simd.vld(fg[j * 64], dist="UNPK_B16"), "float32")
                                    g = T.simd.vmul(av, T.simd.vadd(g, T.simd.vld(dt[j * 64])))
                                    decay[j] = T.simd.vexp(
                                        T.simd.vdiv(
                                            T.simd.vdup(T.float32(lower_bound), "float32"),
                                            T.simd.vadd(one, T.simd.vexp(T.simd.vneg(g))),
                                        )
                                    )
                                qs = T.simd.vdupv(
                                    T.simd.vcadd(T.simd.vadd(T.simd.vmul(qv[0], qv[0]), T.simd.vmul(qv[1], qv[1])))
                                )
                                ks = T.simd.vdupv(
                                    T.simd.vcadd(T.simd.vadd(T.simd.vmul(kv[0], kv[0]), T.simd.vmul(kv[1], kv[1])))
                                )
                                qi = T.simd.vdiv(
                                    T.simd.vdup(T.float32(dim**-0.5), "float32"),
                                    T.simd.vsqrt(T.simd.vsel(qs, one, T.simd.vcmp(qs, zero, op="gt"))),
                                )
                                ki = T.simd.vdiv(
                                    one, T.simd.vsqrt(T.simd.vsel(ks, one, T.simd.vcmp(ks, zero, op="gt")))
                                )
                                for j in T.unroll(2):
                                    qv[j] = T.simd.vmul(qv[j], qi)
                                    kv[j] = T.simd.vmul(kv[j], ki)
                                    T.simd.vsts(commit[0, j * 64], T.simd.vcvt(decay[j], "bfloat16"), dist="PK_B32")
                                    T.simd.vsts(commit[1, j * 64], T.simd.vcvt(kv[j], "bfloat16"), dist="PK_B32")
                                for group in T.serial(dim // 4):
                                    for lane in T.unroll(4):
                                        v = group * 4 + lane
                                        s0 = T.simd.vmul(T.simd.vld(state[v, 0]), decay[0])
                                        s1 = T.simd.vmul(T.simd.vld(state[v, 64]), decay[1])
                                        pred = T.simd.vdupv(
                                            T.simd.vcadd(T.simd.vadd(T.simd.vmul(s0, kv[0]), T.simd.vmul(s1, kv[1])))
                                        )
                                        vv = T.simd.vcvt(T.simd.vld(conv[2, v], dist="BRC_B16"), "float32")
                                        dv = T.simd.vmul(b, T.simd.vsub(vv, pred))
                                        T.simd.vsts(delta[v], dv, mask, dist="ONEPT_B32", extent=1)
                                        s0 = T.simd.vadd(s0, T.simd.vmul(dv, kv[0]))
                                        s1 = T.simd.vadd(s1, T.simd.vmul(dv, kv[1]))
                                        T.simd.vsts(state[v, 0], s0)
                                        T.simd.vsts(state[v, 64], s1)
                                        ov = T.simd.vcadd(T.simd.vadd(T.simd.vmul(s0, qv[0]), T.simd.vmul(s1, qv[1])))
                                        T.simd.vsts(core[v], ov, mask, dist="ONEPT_B32", extent=1)
                                T.simd.mem_bar("VST_VLD")
                                o0 = T.simd.vcvt(T.simd.vcvt(T.simd.vld(core[0]), "bfloat16"), "float32")
                                o1 = T.simd.vcvt(T.simd.vcvt(T.simd.vld(core[64]), "bfloat16"), "float32")
                                ss = T.simd.vdupv(T.simd.vcadd(T.simd.vadd(T.simd.vmul(o0, o0), T.simd.vmul(o1, o1))))
                                inv = T.simd.vdiv(
                                    one,
                                    T.simd.vsqrt(T.simd.vadds(T.simd.vmuls(ss, T.float32(1 / dim)), T.float32(eps))),
                                )
                                for j in T.unroll(2):
                                    x = T.simd.vcvt(T.simd.vcvt(T.simd.vld(core[j * 64]), "bfloat16"), "float32")
                                    w = T.simd.vcvt(T.simd.vld(nw[j * 64], dist="UNPK_B16"), "float32")
                                    g = T.simd.vcvt(T.simd.vld(gg[j * 64], dist="UNPK_B16"), "float32")
                                    weight = T.simd.vdiv(w, T.simd.vadd(one, T.simd.vexp(T.simd.vneg(g))))
                                    normalized = T.simd.vmul(T.simd.vmul(x, inv), weight)
                                    T.simd.vsts(y[j * 64], T.simd.vcvt(normalized, "bfloat16"), dist="PK_B32")
                            T.copy(y, Y[row, h * dim : (h + 1) * dim])
                            if record >= 0:
                                cr = record * corr_page + h * corr_head + t
                                kr = record * kg_page + h * kg_head + t
                                T.copy(delta, Correction[cr, :])
                                T.copy(conv[1, :], KG[kr, :dim])
                                T.copy(fg, KG[kr, dim:])
                                T.copy(commit[0, :], CommitDecay[kr, :])
                                T.copy(commit[1, :], CommitKey[kr, :])
                        if record < 0:
                            T.copy(state, State[state_base : state_base + dim, :])
                            for q, tap in T.grid(3, 3):
                                offset = cp * cs_page + tap * cs_row + q * heads + h
                                T.copy(hist[q, tap, :], CS[offset, :])
                    else:
                        with T.SimdVF():
                            zero = T.simd.vcvt(T.simd.vdup(T.float32(0), "float32"), "bfloat16")
                            for j in T.unroll(2):
                                T.simd.vsts(y[j * 64], zero, dist="PK_B32")
                        for t in T.serial(end - start):
                            T.copy(y, Y[start + t, h * dim : (h + 1) * dim])
            with T.SimdVF():
                zero = T.simd.vcvt(T.simd.vdup(T.float32(0), "float32"), "bfloat16")
                for j in T.unroll(2):
                    T.simd.vsts(y[j * 64], zero, dist="PK_B32")
            for t in T.serial(rows - header[1]):
                T.copy(y, Y[header[1] + t, h * dim : (h + 1) * dim])

    return main


@lru_cache(maxsize=128)
def compile_sequence(eps, lower_bound, layout, history_capacity):
    return _compile(kda_sequence_program(eps, lower_bound, layout, history_capacity))


def _compile(program):
    import tilelang

    return tilelang.compile(program, target="ascend", execution_backend="tvm_ffi")


@lru_cache(maxsize=128)
def compile_verify(
    eps,
    lower_bound,
    layout,
    tokens,
    *,
    single_request,
    vector_checkpoint,
    reuse_weights,
    records_by_request,
    strided_history=False,
    graph_batch=0,
    history_capacity=0,
    direct_mtp_records=False,
):
    config = SimpleNamespace(
        eps=eps,
        lower_bound=lower_bound,
        batch=1 if single_request else 2,
        graph_batch=graph_batch,
        history_capacity=history_capacity,
        direct_mtp_records=direct_mtp_records,
        tokens=tokens,
        heads=64,
        hidden=4096,
        dim=128,
        vector_checkpoint=vector_checkpoint,
        records_by_request=records_by_request,
    )
    return _compile(
        kda_verify_program(
            config,
            page_layout=layout,
            fast_math=True,
            # Limit the inverse cumulative decay to exp(40) for these windows.
            precompute_keys=tokens in (6, 8)
            and lower_bound >= -5.0
            and (not direct_mtp_records or graph_batch is None or (graph_batch == 0 and tokens == 8)),
            reuse_weights=reuse_weights,
            strided_history=strided_history,
        )
    )


class FusedKDAVerify:
    """Bind the convolution, recurrent verification and gated RMSNorm kernel.

    metadata contains conv page IDs, checkpoint page IDs, and accepted lengths.
    Each column describes one request. All requests in a call must have the
    same verification length T in [1, 16]. Prepare metadata with the scheduler.
    Request-ordered records include BF16 decay and normalized-key commit caches.
    """

    def __init__(self, layer, *, records_by_request=False):
        if records_by_request:
            conv, state = layer.kv_cache
            records = layer.recoverssm_records
            corr, kg = records.correction, records.key_gate
        else:
            conv, state, corr, kg = layer.kv_cache
        if layer._conv_state_dim_first:
            conv = conv.transpose(-1, -2)
        if (
            conv.ndim != 3
            or conv.shape[2] != 3 * 64 * 128
            or conv.stride(2) != 1
            or state.shape[1:] != (64, 128, 128)
            or corr.ndim != 4
            or corr.shape[1] != 64
            or corr.shape[3] != 128
            or kg.ndim != 4
            or kg.shape[1] != 64
            or kg.shape[3] != 256
            or any(not t.size(0) or not t[0].is_contiguous() for t in (state, corr, kg))
            or conv.dtype != torch.bfloat16
            or state.dtype != torch.float32
            or corr.dtype != torch.float32
            or kg.dtype != torch.bfloat16
        ):
            raise ValueError("Unsupported ReplaySSM page layout")
        strides = (conv.stride(0), conv.stride(1), state.stride(0), corr.stride(0), kg.stride(0))
        widths = (128, 128, 128, 128, 256)
        if any(stride % width for stride, width in zip(strides, widths)):
            raise ValueError("Cache strides must be multiples of the corresponding head width")
        # Record pages can be sized for a longer window than the current request.
        layout = tuple(stride // width for stride, width in zip(strides, widths)) + (corr.shape[2], kg.shape[2])
        self.tokens_capacity = min(conv.shape[1] - 2, corr.shape[2], kg.shape[2])
        self.tuned_a5 = self.supports_tuned_device(conv.device)
        self._uniform_graphs = {}
        self._records_by_request = records_by_request
        self._record_capacity = min(corr.shape[0], kg.shape[0])
        self.config = (layer.o_norm.eps, layer.kda_lower_bound, layout)

        def flat(t, width):
            size = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
            if size % width:
                raise ValueError("Cache ends in an incomplete head row")
            return t.as_strided((size // width, width), (width, 1))

        if records_by_request:
            commit_caches = (records.decay_cache, records.normalized_key_cache)
            commit_shape = (*kg.shape[:-1], kg.size(-1) // 2)
            # Match the key/gate row numbering and use the same JIT shape parameter.
            if not kg.is_contiguous() or any(
                cache is None
                or cache.shape != commit_shape
                or cache.dtype != torch.bfloat16
                or cache.device != kg.device
                or not cache.is_contiguous()
                for cache in commit_caches
            ):
                raise ValueError("Unsupported ReplaySSM commit cache layout")
            self._commit_caches = tuple(flat(cache, commit_shape[-1]) for cache in commit_caches)

        if records_by_request:
            self.cw = layer._merged_conv_weight.view(4, 3, 64, 128).permute(2, 1, 0, 3).contiguous()
        else:
            self.cw = (
                torch.stack(
                    [m.weight.reshape(64, 128, 4) for m in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d)], dim=1
                )
                .permute(0, 1, 3, 2)
                .bfloat16()
                .contiguous()
            )
        self.a = layer.A_log.reshape(64).float().contiguous()
        self.dt = layer.dt_bias.reshape(64, 128).float().contiguous()
        self.nw = layer.o_norm.weight.reshape(128).bfloat16().contiguous()
        self.conv, self.state, self.corr, self.kg = [
            flat(t, w) for t, w in zip((conv, state, corr, kg), (128, 128, 128, 256))
        ]

    def sequence_kernel(self):
        return compile_sequence(*self.config, self.tokens_capacity)

    def run_sequences(self, projected, f_gate, g_gate, table, out):
        self.sequence_kernel()(
            projected,
            f_gate,
            g_gate,
            self.cw,
            self.conv,
            self.state,
            table,
            self.a,
            self.dt,
            self.nw,
            out,
            self.corr,
            self.kg,
            *self._commit_caches,
        )

    def prepare_uniform_graph(self, batch, tokens):
        limit = _MAX_MTP_GRAPH_BATCH if self.tuned_a5 and tokens in (6, 8) else _MAX_BATCH
        if 1 <= batch <= min(limit, self._record_capacity) and 2 <= tokens <= min(
            _MAX_VERIFY_TOKENS, self.tokens_capacity
        ):
            key = (batch, tokens)
            if key not in self._uniform_graphs:
                self._uniform_graphs[key] = self._uniform_kernel(batch, tokens, graph=True)

    def run_graph(self, projected, f_gate, g_gate, table, out, descriptor):
        if descriptor is not None and descriptor.uniform and descriptor.num_reqs:
            batch = descriptor.num_reqs
            tokens, rem = divmod(projected.shape[0], batch)
            if not rem and (batch, tokens) in self._uniform_graphs:
                kernel, conv = self._uniform_graphs[batch, tokens]
                kernel(
                    projected,
                    f_gate,
                    g_gate,
                    self.cw,
                    conv,
                    self.state,
                    table,
                    self.a,
                    self.dt,
                    self.nw,
                    out,
                    self.corr,
                    self.kg,
                    *self._commit_caches,
                )
                return
        self.run_sequences(projected, f_gate, g_gate, table, out)

    @staticmethod
    def supports_tuned_device(device):
        return device.type == "npu" and get_current_hardware_profile().supports(HardwareCapability.TILELANG_KDA_VERIFY)

    def __call__(self, projected, f_gate, g_gate, metadata, out):
        if projected.ndim != 2 or projected.shape[1] != 24896:
            raise ValueError("Expected merged QKV, beta, and low-rank gate projections with width 24896")
        rows = projected.shape[0]
        if any(t.shape != (rows, 8192) for t in (f_gate, g_gate, out)):
            raise ValueError("Expected projected gates and output with shape [rows, 8192]")
        if any(
            t.dtype != torch.bfloat16 or t.device != self.conv.device or not t.is_contiguous()
            for t in (projected, f_gate, g_gate, out)
        ):
            raise ValueError("Expected contiguous BF16 inputs and output on the bound cache device")
        if metadata.ndim != 2 or metadata.shape[0] != 3 or not metadata.shape[1]:
            raise ValueError("Expected three metadata fields per request")
        if metadata.dtype != torch.int32 or not metadata.is_contiguous() or metadata.device != projected.device:
            raise ValueError("Expected contiguous int32 metadata on the input device")
        batch = metadata.shape[1]
        tokens, remainder = divmod(rows, batch)
        if remainder or not 1 <= tokens <= min(16, self.tokens_capacity):
            raise ValueError("Expected 1–16 uniform tokens per request within the bound cache capacity")
        if self._records_by_request and batch > self._record_capacity:
            raise ValueError("Verification batch exceeds the request record capacity")
        return self._run_uniform(projected, f_gate, g_gate, metadata, out, batch, tokens)

    def _run_uniform(self, projected, f_gate, g_gate, metadata, out, batch, tokens, *, graph=False):
        middle, conv = self._uniform_kernel(batch, tokens, graph)
        commit_caches = self._commit_caches if self._records_by_request else ()
        middle(
            projected,
            f_gate,
            g_gate,
            self.cw,
            conv,
            self.state,
            metadata,
            self.a,
            self.dt,
            self.nw,
            out,
            self.corr,
            self.kg,
            *commit_caches,
        )
        return out

    def _uniform_kernel(self, batch, tokens, graph):
        # Each core can keep its convolution, decay and bias weights across requests.
        single_eager_mtp7 = not graph and batch == 1 and tokens == 8
        short_batch = 1 < batch <= _MAX_BATCH
        short_records = short_batch and (tokens == 5 or (graph and tokens == 7))
        direct_mtp_records = self.tuned_a5 and (
            short_records
            or (tokens in (6, 8) and (batch <= _MAX_BATCH or (not graph and tokens == 8)) and not single_eager_mtp7)
        )
        shared_mtp = self.tuned_a5 and (short_records or (batch > 1 and tokens in (6, 8)))
        reuse_weights = self.tuned_a5 and ((short_batch and tokens == 2) or shared_mtp or batch > _MAX_BATCH)
        conv = self.conv
        conv_row = self.config[2][1]
        # Group complete history rows so TileLang can transfer a head across several rows at once.
        strided_history = (
            self.tuned_a5
            and (batch > 1 or tokens in (2, 3, 4, 6, 8) or (graph and tokens in (5, 7)))
            and not single_eager_mtp7
            and conv_row > 0
            and conv.shape[0] % conv_row == 0
        )
        if strided_history:
            conv = conv.view(-1, conv_row, 128)
        middle = compile_verify(
            *self.config,
            tokens,
            single_request=batch == 1,
            vector_checkpoint=self.tuned_a5 and ((batch == 1 and tokens <= 4) or (short_batch and tokens in (2, 3))),
            reuse_weights=reuse_weights,
            records_by_request=self._records_by_request,
            strided_history=strided_history,
            direct_mtp_records=direct_mtp_records,
            **(
                {
                    "graph_batch": None if shared_mtp or batch > _MAX_BATCH else batch,
                    "history_capacity": self.tokens_capacity,
                }
                if graph
                else {}
            ),
        )
        return middle, conv


def stage_kda_sequences(table, metadata):
    """Populate one persistent descriptor table per metadata builder, before graph replay.

    Header fields are the request count and the number of packed input tokens.
    Each following row holds [begin, end, conv page, state page, accepted length,
    has initial state, speculative record index, reserved]. A negative record
    index commits the final state directly. Request groups may be interleaved.
    """
    if metadata.num_prefills:
        metadata.fused_kda_sequences = None
        return
    spec = metadata.num_spec_decodes
    ordinary = metadata.num_decodes
    count = spec + ordinary
    if count >= table.shape[0]:
        raise ValueError("KDA request metadata exceeds the scheduler capacity")

    def group(first, n, offsets, token_indices, conv, state_ids, initial, accepted, speculative):
        dst = table[1 + first : 1 + first + n]
        if offsets is None:
            starts = torch.arange(n, device=table.device, dtype=torch.int32)
            lengths = 1
        else:
            starts = offsets[:n]
            lengths = offsets[1 : n + 1] - starts
        if token_indices is not None:
            # Each request is contiguous in the original packed input. Only
            # the request groups were partitioned by the attention builder.
            starts = token_indices.index_select(0, starts.long().clamp_max(token_indices.numel() - 1))
        dst[:, 0].copy_(starts)
        dst[:, 1].copy_(starts + lengths)
        for col, ids in ((2, conv.cache_indices), (3, state_ids)):
            dst[:, col].copy_(ids[:n, 0] if ids.ndim == 2 else ids[:n])
        if accepted is None:
            dst[:, 4].fill_(1)
        else:
            dst[:, 4].copy_(accepted[:n])
        if initial is None:
            dst[:, 5].fill_(1)
        else:
            dst[:, 5].copy_(initial[:n])
        if speculative:
            dst[:, 6].copy_(torch.arange(n, device=table.device, dtype=torch.int32))
        else:
            dst[:, 6].fill_(-1)

    if spec:
        conv = metadata.spec_decode_metadata.spec_causal_conv1d
        group(
            0,
            spec,
            metadata.spec_query_start_loc,
            metadata.spec_token_indx if ordinary else None,
            conv,
            metadata.spec_state_indices_tensor,
            None,
            conv.num_accepted_tokens,
            True,
        )
    if ordinary:
        conv = metadata.non_spec_decode_metadata.causal_conv1d
        group(
            spec,
            ordinary,
            conv.query_start_loc,
            metadata.non_spec_token_indx if spec else None,
            conv,
            metadata.non_spec_state_indices_tensor,
            metadata.has_initial_state,
            None,
            False,
        )
    table[0, 0] = count
    table[0, 1] = metadata.num_spec_decode_tokens + metadata.num_decode_tokens
    metadata.fused_kda_sequences = table


def bind_fused_kda(layer):
    conv, state = layer.kv_cache
    records = layer.recoverssm_records
    binding = layer._fused_kda_binding
    if binding is None or binding[0] is not conv or binding[1] is not state or binding[2] is not records:
        if not FusedKDAVerify.supports_tuned_device(conv.device):
            layer._enable_fused_kda = False
            return None
        try:
            verify = FusedKDAVerify(layer, records_by_request=True)
        except ValueError as exc:
            logger.warning_once("GLM KDA TileLang cache binding rejected: %s", exc)
            layer._enable_fused_kda = False
            return None
        binding = layer._fused_kda_binding = (conv, state, records, verify)
    return binding[3]


def supports_fused_kda(layer, config: VllmConfig) -> bool:
    return (
        HAS_TILELANG
        and get_current_hardware_profile().supports(HardwareCapability.TILELANG_KDA_VERIFY)
        and layer.use_recoverssm
        and layer.tp_size == layer.pcp_size == 1
        and layer.projection_tp is None
        and (layer.hidden_size, layer.num_heads, layer.head_dim, layer.conv_size) == (4096, 64, 128, 4)
        and config.lora_config is None
    )


def try_fused_kda(
    layer,
    projected: torch.Tensor,
    f_gate: torch.Tensor,
    g_gate: torch.Tensor,
    out: torch.Tensor,
    metadata: GDNAttentionMetadata | None,
    context: ForwardContext,
) -> bool:
    if (
        not isinstance(metadata, GDNAttentionMetadata)
        or metadata.num_prefills
        or projected.device.type != "npu"
        or layer._merged_conv_weight is None
    ):
        return False
    graph = context.cudagraph_runtime_mode != CUDAGraphMode.NONE or torch.npu.is_current_stream_capturing()
    sequences = getattr(metadata, "fused_kda_sequences", None)
    streaming = graph or metadata.num_decodes > 0
    if streaming and sequences is None:
        return False
    rows = projected.shape[0]
    conv, state = layer.kv_cache
    if (
        projected.shape != (rows, 24896)
        or f_gate.shape != (1, rows, 64, 128)
        or g_gate.shape != (rows, 64, 128)
        or out.shape != (1, rows, 64, 128)
        or any(
            t.dtype != torch.bfloat16 or t.device != conv.device or not t.is_contiguous()
            for t in (projected, f_gate, g_gate, out)
        )
    ):
        return False
    packed = None if streaming else _uniform_kda_inputs(layer, metadata, context, rows)
    if packed is None and sequences is None:
        return False
    if graph:
        # The metadata builder binds weights, cache addresses and the sequence
        # kernel before capture. Replay reads the current descriptor contents.
        binding = layer._fused_kda_binding
        if (
            binding is None
            or binding[0] is not conv
            or binding[1] is not state
            or binding[2] is not layer.recoverssm_records
        ):
            return False
        verify = binding[3]
    else:
        verify = bind_fused_kda(layer)
        if verify is None:
            return False
    wait_for_kv_layer_from_connector(layer.prefix)
    if graph:
        descriptor = (
            getattr(context, "batch_descriptor", None) if context.cudagraph_runtime_mode == CUDAGraphMode.FULL else None
        )
        verify.run_graph(
            projected, f_gate.view(rows, -1), g_gate.view(rows, -1), sequences, out.view(rows, -1), descriptor
        )
    elif packed is None:
        verify.run_sequences(projected, f_gate.view(rows, -1), g_gate.view(rows, -1), sequences, out.view(rows, -1))
    else:
        verify(projected, f_gate.view(rows, -1), g_gate.view(rows, -1), packed, out.view(rows, -1))
    maybe_save_kv_layer_to_connector(layer.prefix, [])
    return True


def _uniform_kda_inputs(layer, metadata, context, rows):
    if (
        metadata.num_decodes
        or not 1 <= metadata.num_spec_decodes <= _MAX_MTP_GRAPH_BATCH
        or metadata.num_actual_tokens != rows
    ):
        return None

    conv, state = layer.kv_cache
    batch = metadata.num_spec_decodes
    tokens, remainder = divmod(metadata.num_actual_tokens, batch)
    if remainder or not 2 <= tokens <= min(layer.num_spec + 1, _MAX_VERIFY_TOKENS):
        return None
    if batch > _MAX_BATCH and tokens not in (6, 8):
        return None
    records = layer.recoverssm_records
    assert records is not None
    decay_cache, normalized_key_cache = records.decay_cache, records.normalized_key_cache
    if decay_cache is None or normalized_key_cache is None:
        return None
    history = conv.size(-1 if layer._conv_state_dim_first else -2)
    max_accepted = history - 2
    if (
        tokens > min(max_accepted, records.correction.size(2), records.key_gate.size(2))
        or batch > min(records.correction.size(0), records.key_gate.size(0))
        or not records.key_gate.is_contiguous()
        or not decay_cache.is_contiguous()
        or not normalized_key_cache.is_contiguous()
    ):
        return None
    cache_bounds = (conv.size(0), state.size(0), max_accepted)
    return _get_fused_kda_inputs(context, metadata, tokens, cache_bounds)


def _get_fused_kda_inputs(
    context: ForwardContext, metadata: GDNAttentionMetadata, tokens: int, cache_bounds: tuple[int, int, int]
) -> torch.Tensor | None:
    # ForwardContext is recreated for each step, even when metadata buffers are reused.
    cache = context.additional_kwargs.setdefault(_PACKED_INPUTS_KEY, {})
    key = (id(metadata), tokens, cache_bounds)
    if key not in cache:
        cache[key] = _prepare_fused_kda_inputs(metadata, tokens, cache_bounds)
    return cache[key]


def _prepare_fused_kda_inputs(
    metadata: GDNAttentionMetadata, tokens: int, cache_bounds: tuple[int, int, int]
) -> torch.Tensor | None:
    batch = metadata.num_spec_decodes
    indices = metadata.spec_state_indices_tensor
    spec = getattr(metadata, "spec_decode_metadata", None)
    if indices is None or spec is None:
        return None
    conv = spec.spec_causal_conv1d
    pages = conv.cache_indices
    if pages.ndim == 2:
        pages = pages[:, 0]
    positions = metadata.spec_query_start_loc
    if (
        positions is None
        or positions.numel() != batch + 1
        or indices.size(0) != batch
        or pages.numel() != batch
        or conv.num_accepted_tokens.numel() != batch
    ):
        return None
    checkpoint = indices[:, 0]
    accepted = conv.num_accepted_tokens
    max_conv, max_state, max_accepted = cache_bounds
    # Only real, uniform requests with allocated pages can enter this kernel.
    # Check once per cache group, whose metadata is shared across its layers.
    valid = (
        ((pages > 0) & (pages < max_conv)).all()
        & ((checkpoint > 0) & (checkpoint < max_state)).all()
        & ((accepted >= 1) & (accepted <= max_accepted)).all()
        & (positions[0] == 0)
        & ((positions[1:] - positions[:-1]) == tokens).all()
    )
    if not valid.item():
        return None
    return torch.stack((pages, checkpoint, accepted)).to(torch.int32)
