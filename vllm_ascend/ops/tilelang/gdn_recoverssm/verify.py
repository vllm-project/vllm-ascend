# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""GDN Chunked Verify with Triton recurrence for unsupported layouts."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor

from . import (
    DEFAULT_CUBE_BLOCKS,
    HEAD_DIM,
    MAX_GQA_RATIO,
    MAX_WINDOW,
    REPLAY_DECAY_OFFSET,
    REPLAY_DIM,
    REPLAY_KEY_OFFSET,
)
from ._jit import (
    DEVICE_CACHE_SIZE,
    WARMUP_ELEMENTS,
    _GDNTileLangJitKernel,
    device_index_for,
    flatten_strided,
    tensor_layout,
    torch_dtype_from_name,
    validate_write_layout,
)

# Cache immutable dispatch decisions, independently of any compiled kernels.
_DISPATCH_CACHE_SIZE = 128
_NORM_EPS = 1e-6  # Add before rsqrt so zero vectors have a finite inverse norm.
_PROBE_CAPACITY = 4
# Each vector subcore receives its own stack of K rows followed by Q rows.
_SUBCORES = 2
_PROBE_STRIDE = 2 * _PROBE_CAPACITY
_PROBE_ROWS = _SUBCORES * _PROBE_STRIDE
# Bounded to ratio <= 3; TileLang 0.1.15 ascend_gemm_l1 has a cross-call L0A lock race at N=512 (ratio=4).
# TODO(tilelang): Re-enable ratio=4 once upstream ascend_gemm_l1 isolates cross-call L0A buffers/barriers.
_MAX_CHUNKED_GQA_RATIO = 3
# TileLang LowerTileOpPass indexes StridedTensor in signed int32; larger pools fall back to Triton.
_MAX_STRIDED_SPAN = torch.iinfo(torch.int32).max
_BF16_ALIGNMENT = 32 // 2  # 32 bytes, expressed in BF16 elements.
_FP32_ALIGNMENT = 32 // 4  # 32 bytes, expressed in FP32 elements.
# Align each FP32 replay row in UB to a 32-byte boundary for MTE3 DMA writes.
_REPLAY_UB_STRIDE = (REPLAY_DIM + _FP32_ALIGNMENT - 1) // _FP32_ALIGNMENT * _FP32_ALIGNMENT
# One FP32 SIMD vector (64 lanes) processes half of HEAD_DIM; even/odd lanes interleave on store.
_HALF_HEAD_DIM = HEAD_DIM // 2
# One BF16 SIMD vector (128 lanes) stages up to _PROBE_CAPACITY gate values in even lanes (2 * t)
# so vcvt(..., part=0) widens BF16->FP32 inside T.SimdVF without scalar BF16 casts.
_SIMD_BF16_LANES = HEAD_DIM
# Compact per-head metadata buffer [rows, 64] in FP32:
#   row 0[0:L] = step decay, row 0[32:32+L] = cumulative decay,
#   row 1[0:L] = beta, row 2[0:L] = key inv norm, row 3[0:L] = query inv norm.
_META_DECAY_ROW = 0
_META_BETA_ROW = 1
_META_KEY_INV_NORM_ROW = 2
_META_QUERY_INV_NORM_ROW = 3
_META_ROWS = 4
_META_CUM_DECAY_OFFSET = 32


@dataclass(frozen=True)
class ChunkedVerifyKey:
    al_dtype: str
    bias_dtype: str
    off_dtype: str
    ids_dtype: str
    ss_page_stride: int
    hk: int
    hv: int
    window: int
    cube_block_cap: int
    normalize: bool
    scale: float
    sp_beta: float
    threshold: float


def _make_chunked_verify_jit() -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def gdn_recoverssm_verify_chunked(
        A,
        G,
        B,
        Bias,
        Q,
        K,
        V,
        S,
        R,
        Off,
        PageIds,
        Out,
        rows: T.int32,
        pages: T.int32,
        *,
        key: ChunkedVerifyKey,
    ):
        """Fused Cube + SIMD/DMA Chunked Verify for Ascend 950.

        Cube computes only initial-state projections (a single T.gemm per wave, avoiding
        cross-call ascend_gemm_l1 L0A lock overlap across differing TILE_K_SUB stages) and
        transfers them to paired AIV subcores via T.dual_copy. Each AIV subcore owns complete
        128-dim V-heads (strided across sids=2), uses 2D/1D MTE2/MTE3 DMA for G/B/K/Q/V/Out/
        Replay, and runs pairwise K/Q Gram, gate/norm, and the L-step recurrence in T.SimdVF.
        Odd GQA ratios (e.g., ratio=3) clamp the unused tail head index for uniform SIMD execution
        and guard only global memory writebacks.
        """
        ss_page_stride = key.ss_page_stride
        hk = key.hk
        hv = key.hv
        ratio = hv // hk
        height = ratio * HEAD_DIM
        L = key.window
        blocks = key.cube_block_cap
        normalize = key.normalize
        scale = key.scale
        sp_beta = key.sp_beta
        threshold = key.threshold
        al_is_bf16 = key.al_dtype == "bfloat16"
        bias_is_bf16 = key.bias_dtype == "bfloat16"

        nt = T.dynamic("nt")
        ns = T.dynamic("ns")
        noff = T.dynamic("noff")
        nids = T.dynamic("nids")
        off_stride = T.dynamic("off_stride")
        ids_stride = T.dynamic("ids_stride")
        q_row_stride = T.dynamic("q_row_stride")
        k_row_stride = T.dynamic("k_row_stride")
        v_row_stride = T.dynamic("v_row_stride")
        out_row_stride = T.dynamic("out_row_stride")
        g_row_stride = T.dynamic("g_row_stride")
        b_row_stride = T.dynamic("b_row_stride")
        r_page_stride = T.dynamic("r_page_stride")
        r_head_stride = T.dynamic("r_head_stride")

        A: T.Tensor((hv,), key.al_dtype)  # type: ignore[no-redef]
        G: T.StridedTensor((nt, hv), (g_row_stride, 1), "bfloat16")  # type: ignore[no-redef]
        B: T.StridedTensor((nt, hv), (b_row_stride, 1), "bfloat16")  # type: ignore[no-redef]
        Bias: T.Tensor((hv,), key.bias_dtype)  # type: ignore[no-redef]
        Q: T.StridedTensor((nt, hk, HEAD_DIM), (q_row_stride, HEAD_DIM, 1), "bfloat16")  # type: ignore[no-redef]
        K: T.StridedTensor((nt, hk, HEAD_DIM), (k_row_stride, HEAD_DIM, 1), "bfloat16")  # type: ignore[no-redef]
        V: T.StridedTensor((nt, hv, HEAD_DIM), (v_row_stride, HEAD_DIM, 1), "bfloat16")  # type: ignore[no-redef]
        S: T.Tensor((ns, HEAD_DIM), "bfloat16")  # type: ignore[no-redef]
        R: T.StridedTensor(  # type: ignore[no-redef]
            (pages, hv, L, REPLAY_DIM), (r_page_stride, r_head_stride, REPLAY_DIM, 1), "float32"
        )
        Off: T.StridedTensor((noff,), (off_stride,), key.off_dtype)  # type: ignore[no-redef]
        PageIds: T.StridedTensor((nids,), (ids_stride,), key.ids_dtype)  # type: ignore[no-redef]
        Out: T.StridedTensor((nt, hv, HEAD_DIM), (out_row_stride, HEAD_DIM, 1), "bfloat16")  # type: ignore[no-redef]

        total_tasks = rows * hk
        waves = (total_tasks + blocks - 1) // blocks

        # Pad UB buffers to 32-byte / SIMD-vector boundaries so non-16-multiple HV stays aligned.
        hv_bf16_pad = ((hv + _BF16_ALIGNMENT - 1) // _BF16_ALIGNMENT) * _BF16_ALIGNMENT
        hv_aligned = hv == hv_bf16_pad
        hv_vec_chunks = (hv + HEAD_DIM - 1) // HEAD_DIM
        hv_vec_pad = hv_vec_chunks * HEAD_DIM
        odd_ratio = (ratio % _SUBCORES) != 0
        max_heads_per_sid = (ratio + _SUBCORES - 1) // _SUBCORES

        with T.MixedKernel(blocks, sids=_SUBCORES) as (block, sid):
            a_log_f32_ub = T.alloc_shared((hv_vec_pad,), "float32")
            dt_bias_f32_ub = T.alloc_shared((hv_vec_pad,), "float32")
            zero_ub = T.alloc_shared((HEAD_DIM,), "bfloat16")
            state_l1 = T.alloc_l1((height, HEAD_DIM), "bfloat16")
            probes_l1 = T.alloc_l1((_PROBE_ROWS, HEAD_DIM), "bfloat16")
            projection_l0c = T.alloc_l0c((_PROBE_ROWS, height), "float32")
            projection_ub = T.alloc_shared((_PROBE_STRIDE, height), "float32")
            gram_ub = T.alloc_shared((L + 1, 2 * L, _FP32_ALIGNMENT), "float32")
            v_ub = T.alloc_shared((L, HEAD_DIM), "bfloat16")
            k_ub = T.alloc_shared((L, HEAD_DIM), "bfloat16")
            q_ub = T.alloc_shared((L, HEAD_DIM), "bfloat16")
            out_ub = T.alloc_shared((L, HEAD_DIM), "bfloat16")
            replay_ub = T.alloc_shared((L, _REPLAY_UB_STRIDE), "float32")
            update_weights_ub = T.alloc_shared((L - 1, HEAD_DIM), "float32")
            gate_a_ub = T.alloc_shared((L, hv_bf16_pad), "bfloat16")
            gate_b_ub = T.alloc_shared((L, hv_bf16_pad), "bfloat16")
            gate_a_stage_ub = T.alloc_shared((_SIMD_BF16_LANES,), "bfloat16")
            gate_b_stage_ub = T.alloc_shared((_SIMD_BF16_LANES,), "bfloat16")
            meta_ub = T.alloc_shared((_META_ROWS, _HALF_HEAD_DIM), "float32")

            scratch_versions: dict[Any, Any] = {
                a_log_f32_ub: 1,
                dt_bias_f32_ub: 1,
                zero_ub: 1,
                gram_ub: 1,
                v_ub: 1,
                k_ub: 1,
                q_ub: 1,
                out_ub: 1,
                replay_ub: 1,
                update_weights_ub: 1,
                gate_a_ub: 1,
                gate_b_ub: 1,
                gate_a_stage_ub: 1,
                gate_b_stage_ub: 1,
                meta_ub: 1,
            }
            if al_is_bf16:
                a_log_bf16_ub = T.alloc_shared((hv_vec_pad,), "bfloat16")
                scratch_versions[a_log_bf16_ub] = 1
            if bias_is_bf16:
                dt_bias_bf16_ub = T.alloc_shared((hv_vec_pad,), "bfloat16")
                scratch_versions[dt_bias_bf16_ub] = 1
            T.annotate_buffer_versions(scratch_versions)

            # Preload read-only gate parameters and widen BF16->FP32 once outside the wave loop.
            if al_is_bf16:
                T.copy(A[0:hv], a_log_bf16_ub[0:hv])
            else:
                T.copy(A[0:hv], a_log_f32_ub[0:hv])
            if bias_is_bf16:
                T.copy(Bias[0:hv], dt_bias_bf16_ub[0:hv])
            else:
                T.copy(Bias[0:hv], dt_bias_f32_ub[0:hv])

            with T.SimdVF():
                zero_f32 = T.simd.vdup(T.float32(0.0), "float32")
                T.simd.vsts(zero_ub[0], T.reinterpret("bfloat16x128", zero_f32), dist="NORM_B16")
                if al_is_bf16:
                    for chunk in range(hv_vec_chunks):
                        al_pack = T.simd.vld(a_log_bf16_ub[chunk * HEAD_DIM])
                        al_lo, al_hi = T.simd.vintlv(
                            T.simd.vcvt(al_pack, "float32", part=0),
                            T.simd.vcvt(al_pack, "float32", part=1),
                        )
                        T.simd.vsts(a_log_f32_ub[chunk * HEAD_DIM], al_lo)
                        T.simd.vsts(a_log_f32_ub[chunk * HEAD_DIM + _HALF_HEAD_DIM], al_hi)
                if bias_is_bf16:
                    for chunk in range(hv_vec_chunks):
                        bias_pack = T.simd.vld(dt_bias_bf16_ub[chunk * HEAD_DIM])
                        bias_lo, bias_hi = T.simd.vintlv(
                            T.simd.vcvt(bias_pack, "float32", part=0),
                            T.simd.vcvt(bias_pack, "float32", part=1),
                        )
                        T.simd.vsts(dt_bias_f32_ub[chunk * HEAD_DIM], bias_lo)
                        T.simd.vsts(dt_bias_f32_ub[chunk * HEAD_DIM + _HALF_HEAD_DIM], bias_hi)

            for wave in T.serial(waves):
                task = wave * blocks + block
                active_task = task < total_tasks
                safe_task = T.min(task, T.max(total_tasks - 1, 0))
                row = safe_task // hk
                head = safe_task % hk
                raw_page = T.cast(PageIds[row], "int64")
                page = T.cast(
                    T.if_then_else(active_task and raw_page > 0 and raw_page < pages, raw_page, T.int64(0)),
                    "int32",
                )
                base = page * (ss_page_stride // HEAD_DIM) + head * ratio * HEAD_DIM

                # Captured buffers and tail blocks beyond total_tasks clamp to read-only page 0 and
                # empty [0, 0) token ranges so cross-core dual_copy remains uniform.
                start = T.cast(Off[row], "int64")
                stop = T.cast(Off[row + 1], "int64")
                valid_span = active_task and start >= 0 and start <= stop and stop <= nt and stop - start <= L
                begin = T.cast(T.if_then_else(valid_span, start, T.int64(0)), "int32")
                end = T.cast(T.if_then_else(valid_span, stop, T.int64(0)), "int32")
                span_len = end - begin

                if begin + L <= nt:
                    for copy in T.unroll(_SUBCORES):
                        T.copy(
                            K[begin : begin + L, head, 0:HEAD_DIM],
                            probes_l1[copy * _PROBE_STRIDE : copy * _PROBE_STRIDE + L, 0:HEAD_DIM],
                        )
                        T.copy(
                            Q[begin : begin + L, head, 0:HEAD_DIM],
                            probes_l1[
                                copy * _PROBE_STRIDE + _PROBE_CAPACITY : copy * _PROBE_STRIDE + _PROBE_CAPACITY + L,
                                0:HEAD_DIM,
                            ],
                        )
                else:
                    for copy in T.serial(_SUBCORES):
                        for pos in T.serial(L):
                            valid_row = T.if_then_else(begin + pos < end, begin + pos, 0)
                            T.copy(K[valid_row, head, 0:HEAD_DIM], probes_l1[copy * _PROBE_STRIDE + pos, 0:HEAD_DIM])
                            T.copy(
                                Q[valid_row, head, 0:HEAD_DIM],
                                probes_l1[copy * _PROBE_STRIDE + _PROBE_CAPACITY + pos, 0:HEAD_DIM],
                            )
                if L < _PROBE_CAPACITY:
                    for copy in T.serial(_SUBCORES):
                        for pos in T.serial(L, _PROBE_CAPACITY):
                            T.copy(K[0, head, 0:HEAD_DIM], probes_l1[copy * _PROBE_STRIDE + pos, 0:HEAD_DIM])
                            T.copy(
                                Q[0, head, 0:HEAD_DIM],
                                probes_l1[copy * _PROBE_STRIDE + _PROBE_CAPACITY + pos, 0:HEAD_DIM],
                            )

                T.copy(S[base : base + height, 0:HEAD_DIM], state_l1)
                T.gemm(probes_l1, state_l1, projection_l0c, transpose_B=True, clear_accum=True)
                T.dual_copy(projection_l0c, projection_ub)

                if span_len > 0:
                    if page > 0:
                        if hv_aligned:
                            if span_len == L:
                                T.copy(G[begin : begin + L, 0:hv], gate_a_ub[0:L, 0:hv])
                                T.copy(B[begin : begin + L, 0:hv], gate_b_ub[0:L, 0:hv])
                                T.copy(K[begin : begin + L, head, 0:HEAD_DIM], k_ub[0:L, 0:HEAD_DIM])
                                T.copy(Q[begin : begin + L, head, 0:HEAD_DIM], q_ub[0:L, 0:HEAD_DIM])
                            else:
                                for t in T.serial(span_len):
                                    token = begin + t
                                    T.copy(G[token, 0:hv], gate_a_ub[t, 0:hv])
                                    T.copy(B[token, 0:hv], gate_b_ub[t, 0:hv])
                                    T.copy(K[token, head, 0:HEAD_DIM], k_ub[t, 0:HEAD_DIM])
                                    T.copy(Q[token, head, 0:HEAD_DIM], q_ub[t, 0:HEAD_DIM])
                        else:
                            for t in T.serial(span_len):
                                token = begin + t
                                T.copy(G[token, 0:hv], gate_a_ub[t, 0:hv])
                                T.copy(B[token, 0:hv], gate_b_ub[t, 0:hv])
                                T.copy(K[token, head, 0:HEAD_DIM], k_ub[t, 0:HEAD_DIM])
                                T.copy(Q[token, head, 0:HEAD_DIM], q_ub[t, 0:HEAD_DIM])

                        # Compute upper-triangular K/K, K/Q, and Q/Q Gram dot products in FP32 on AIV
                        # once per wave (overlapped with Cube state projection).
                        with T.SimdVF():
                            for i in range(L):
                                ki_pack = T.simd.vld(k_ub[i, 0])
                                ki_even = T.simd.vcvt(ki_pack, "float32", part=0)
                                ki_odd = T.simd.vcvt(ki_pack, "float32", part=1)
                                qi_pack = T.simd.vld(q_ub[i, 0])
                                qi_even = T.simd.vcvt(qi_pack, "float32", part=0)
                                qi_odd = T.simd.vcvt(qi_pack, "float32", part=1)
                                kk_self = T.simd.vadd(T.simd.vmul(ki_even, ki_even), T.simd.vmul(ki_odd, ki_odd))
                                T.simd.vsts(gram_ub[i, i, 0], T.simd.vcadd(kk_self), dist="ONEPT_B32")
                                kq_self = T.simd.vadd(T.simd.vmul(ki_even, qi_even), T.simd.vmul(ki_odd, qi_odd))
                                T.simd.vsts(gram_ub[i, L + i, 0], T.simd.vcadd(kq_self), dist="ONEPT_B32")
                                qq_self = T.simd.vadd(T.simd.vmul(qi_even, qi_even), T.simd.vmul(qi_odd, qi_odd))
                                T.simd.vsts(gram_ub[L, i, 0], T.simd.vcadd(qq_self), dist="ONEPT_B32")
                                for j in range(i + 1, L):
                                    kj_pack = T.simd.vld(k_ub[j, 0])
                                    kj_even = T.simd.vcvt(kj_pack, "float32", part=0)
                                    kj_odd = T.simd.vcvt(kj_pack, "float32", part=1)
                                    kk_dot = T.simd.vadd(T.simd.vmul(ki_even, kj_even), T.simd.vmul(ki_odd, kj_odd))
                                    T.simd.vsts(gram_ub[i, j, 0], T.simd.vcadd(kk_dot), dist="ONEPT_B32")
                                    qj_pack = T.simd.vld(q_ub[j, 0])
                                    qj_even = T.simd.vcvt(qj_pack, "float32", part=0)
                                    qj_odd = T.simd.vcvt(qj_pack, "float32", part=1)
                                    kq_dot = T.simd.vadd(T.simd.vmul(ki_even, qj_even), T.simd.vmul(ki_odd, qj_odd))
                                    T.simd.vsts(gram_ub[i, L + j, 0], T.simd.vcadd(kq_dot), dist="ONEPT_B32")

                        for local_idx in T.serial(max_heads_per_sid):
                            raw_head_offset = sid + _SUBCORES * local_idx
                            # Clamp odd-ratio tail lanes so T.SimdVF stays outside runtime branches.
                            local_head = T.min(raw_head_offset, ratio - 1) if odd_ratio else raw_head_offset
                            h = head * ratio + local_head
                            head_proj_offset = local_head * HEAD_DIM

                            if span_len == L:
                                T.copy(V[begin : begin + L, h, 0:HEAD_DIM], v_ub[0:L, 0:HEAD_DIM])
                            else:
                                for t in T.serial(span_len):
                                    T.copy(V[begin + t, h, 0:HEAD_DIM], v_ub[t, 0:HEAD_DIM])

                            for t in T.serial(L):
                                gate_a_stage_ub[2 * t] = gate_a_ub[t, h]
                                gate_b_stage_ub[2 * t] = gate_b_ub[t, h]
                                meta_ub[_META_KEY_INV_NORM_ROW, t] = gram_ub[t, t, 0]
                                meta_ub[_META_QUERY_INV_NORM_ROW, t] = gram_ub[L, t, 0]

                            with T.SimdVF():
                                v_one = T.simd.vdup(T.float32(1.0), "float32")
                                v_sp_beta = T.simd.vdup(T.float32(sp_beta), "float32")
                                v_inv_sp_beta = T.simd.vdup(T.float32(1.0 / sp_beta), "float32")
                                v_eps = T.simd.vdup(T.float32(_NORM_EPS), "float32")

                                bias_v = T.simd.vld(dt_bias_f32_ub[h], dist="BRC_B32")
                                gate_input_v = T.simd.vadd(
                                    T.simd.vcvt(T.simd.vld(gate_a_stage_ub[0]), "float32", part=0),
                                    bias_v,
                                )
                                beta_input_v = T.simd.vcvt(T.simd.vld(gate_b_stage_ub[0]), "float32", part=0)
                                scaled_v = T.simd.vmul(gate_input_v, v_sp_beta)
                                stable_softplus_v = T.simd.vmul(
                                    T.simd.vadd(
                                        T.simd.vmaxs(scaled_v, T.float32(0.0)),
                                        T.simd.vln(
                                            T.simd.vadds(
                                                T.simd.vexp(T.simd.vneg(T.simd.vabs(scaled_v))),
                                                T.float32(1.0),
                                            )
                                        ),
                                    ),
                                    v_inv_sp_beta,
                                )
                                above_threshold = T.simd.vcmps(scaled_v, T.float32(threshold), op="gt")
                                softplus_v = T.simd.vsel(gate_input_v, stable_softplus_v, above_threshold)
                                exp_a_log_v = T.simd.vexp(T.simd.vld(a_log_f32_ub[h], dist="BRC_B32"))
                                T.simd.vsts(
                                    meta_ub[_META_DECAY_ROW, 0],
                                    T.simd.vexp(T.simd.vneg(T.simd.vmul(exp_a_log_v, softplus_v))),
                                )
                                beta_denom_v = T.simd.vadds(T.simd.vexp(T.simd.vneg(beta_input_v)), T.float32(1.0))
                                T.simd.vsts(meta_ub[_META_BETA_ROW, 0], T.simd.vdiv(v_one, beta_denom_v))
                                if normalize:
                                    k_norm_sq = T.simd.vadd(T.simd.vld(meta_ub[_META_KEY_INV_NORM_ROW, 0]), v_eps)
                                    T.simd.vsts(
                                        meta_ub[_META_KEY_INV_NORM_ROW, 0],
                                        T.simd.vdiv(v_one, T.simd.vsqrt(k_norm_sq)),
                                    )
                                    q_norm_sq = T.simd.vadd(T.simd.vld(meta_ub[_META_QUERY_INV_NORM_ROW, 0]), v_eps)
                                    T.simd.vsts(
                                        meta_ub[_META_QUERY_INV_NORM_ROW, 0],
                                        T.simd.vdiv(v_one, T.simd.vsqrt(q_norm_sq)),
                                    )
                                else:
                                    T.simd.vsts(meta_ub[_META_KEY_INV_NORM_ROW, 0], v_one)
                                    T.simd.vsts(meta_ub[_META_QUERY_INV_NORM_ROW, 0], v_one)

                            cum_decay = T.alloc_var("float32", init=1.0)
                            for t in T.serial(L):
                                step_decay = meta_ub[_META_DECAY_ROW, t]
                                cum_decay = cum_decay * step_decay
                                replay_ub[t, REPLAY_DECAY_OFFSET] = step_decay
                                meta_ub[_META_DECAY_ROW, _META_CUM_DECAY_OFFSET + t] = cum_decay

                            # TODO(tilelang/bisheng): Fusing all L recurrence steps into one T.SimdVF scope
                            # currently triggers a BiSheng compiler frontend segfault during SIMD lowering,
                            # so emit one T.SimdVF per step and stage update_weights through UB. Fuse into
                            # a single register-resident T.SimdVF once BiSheng fixes multi-step lowering.
                            for t in range(L):
                                with T.SimdVF():
                                    decay_v = T.simd.vld(meta_ub[_META_DECAY_ROW, t], dist="BRC_B32")
                                    cum_decay_v = T.simd.vld(
                                        meta_ub[_META_DECAY_ROW, _META_CUM_DECAY_OFFSET + t], dist="BRC_B32"
                                    )
                                    beta_v = T.simd.vld(meta_ub[_META_BETA_ROW, t], dist="BRC_B32")
                                    key_inv_norm_v = T.simd.vld(meta_ub[_META_KEY_INV_NORM_ROW, t], dist="BRC_B32")
                                    query_inv_norm_v = T.simd.vld(meta_ub[_META_QUERY_INV_NORM_ROW, t], dist="BRC_B32")
                                    v_scale = T.simd.vdup(T.float32(scale), "float32")

                                    proj_k_even, proj_k_odd = T.simd.vdintlv(
                                        T.simd.vld(projection_ub[t, head_proj_offset]),
                                        T.simd.vld(projection_ub[t, head_proj_offset + _HALF_HEAD_DIM]),
                                    )
                                    proj_q_even, proj_q_odd = T.simd.vdintlv(
                                        T.simd.vld(projection_ub[_PROBE_CAPACITY + t, head_proj_offset]),
                                        T.simd.vld(
                                            projection_ub[_PROBE_CAPACITY + t, head_proj_offset + _HALF_HEAD_DIM]
                                        ),
                                    )
                                    # acc[0..1]: key prediction even/odd; acc[2..3]: query output even/odd.
                                    acc = T.simd.alloc_local((4,), "float32")
                                    acc[0] = T.simd.vmul(cum_decay_v, proj_k_even)
                                    acc[1] = T.simd.vmul(cum_decay_v, proj_k_odd)
                                    acc[2] = T.simd.vmul(cum_decay_v, proj_q_even)
                                    acc[3] = T.simd.vmul(cum_decay_v, proj_q_odd)

                                    for j in range(t):
                                        gram_kk = T.simd.vld(gram_ub[j, t, 0], dist="BRC_B32")
                                        gram_kq = T.simd.vld(gram_ub[j, L + t, 0], dist="BRC_B32")
                                        prev_weight_even = T.simd.vmul(T.simd.vld(update_weights_ub[j, 0]), decay_v)
                                        prev_weight_odd = T.simd.vmul(
                                            T.simd.vld(update_weights_ub[j, _HALF_HEAD_DIM]), decay_v
                                        )
                                        T.simd.vsts(update_weights_ub[j, 0], prev_weight_even)
                                        T.simd.vsts(update_weights_ub[j, _HALF_HEAD_DIM], prev_weight_odd)
                                        acc[0] = T.simd.vadd(acc[0], T.simd.vmul(prev_weight_even, gram_kk))
                                        acc[1] = T.simd.vadd(acc[1], T.simd.vmul(prev_weight_odd, gram_kk))
                                        acc[2] = T.simd.vadd(acc[2], T.simd.vmul(prev_weight_even, gram_kq))
                                        acc[3] = T.simd.vadd(acc[3], T.simd.vmul(prev_weight_odd, gram_kq))

                                    v_pack = T.simd.vld(v_ub[t, 0])
                                    v_even = T.simd.vcvt(v_pack, "float32", part=0)
                                    v_odd = T.simd.vcvt(v_pack, "float32", part=1)

                                    corr_even = T.simd.vmul(
                                        T.simd.vsub(v_even, T.simd.vmul(acc[0], key_inv_norm_v)),
                                        beta_v,
                                    )
                                    corr_odd = T.simd.vmul(
                                        T.simd.vsub(v_odd, T.simd.vmul(acc[1], key_inv_norm_v)),
                                        beta_v,
                                    )
                                    cur_weight_even = T.simd.vmul(corr_even, key_inv_norm_v)
                                    cur_weight_odd = T.simd.vmul(corr_odd, key_inv_norm_v)
                                    if t < L - 1:
                                        T.simd.vsts(update_weights_ub[t, 0], cur_weight_even)
                                        T.simd.vsts(update_weights_ub[t, _HALF_HEAD_DIM], cur_weight_odd)

                                    gram_self_kq = T.simd.vld(gram_ub[t, L + t, 0], dist="BRC_B32")
                                    out_scale = T.simd.vmul(query_inv_norm_v, v_scale)
                                    out_even = T.simd.vmul(
                                        T.simd.vadd(acc[2], T.simd.vmul(cur_weight_even, gram_self_kq)), out_scale
                                    )
                                    out_odd = T.simd.vmul(
                                        T.simd.vadd(acc[3], T.simd.vmul(cur_weight_odd, gram_self_kq)), out_scale
                                    )

                                    out_even_u16 = T.reinterpret(
                                        "uint16x128", T.simd.vcvt(out_even, "bfloat16", part=0)
                                    )
                                    out_odd_u16 = T.reinterpret("uint16x128", T.simd.vcvt(out_odd, "bfloat16", part=1))
                                    T.simd.vsts(
                                        out_ub[t, 0],
                                        T.reinterpret(
                                            "bfloat16x128",
                                            T.simd.vor(out_even_u16, out_odd_u16),  # codespell:ignore vor
                                        ),
                                        dist="NORM_B16",
                                    )

                                    corr_lo, corr_hi = T.simd.vintlv(corr_even, corr_odd)
                                    T.simd.vsts(replay_ub[t, 0], corr_lo)
                                    T.simd.vsts(replay_ub[t, _HALF_HEAD_DIM], corr_hi)

                                    k_pack = T.simd.vld(k_ub[t, 0])
                                    norm_k_even = T.simd.vmul(T.simd.vcvt(k_pack, "float32", part=0), key_inv_norm_v)
                                    norm_k_odd = T.simd.vmul(T.simd.vcvt(k_pack, "float32", part=1), key_inv_norm_v)
                                    norm_k_lo, norm_k_hi = T.simd.vintlv(norm_k_even, norm_k_odd)
                                    T.simd.vsts(replay_ub[t, REPLAY_KEY_OFFSET], norm_k_lo)
                                    T.simd.vsts(replay_ub[t, REPLAY_KEY_OFFSET + _HALF_HEAD_DIM], norm_k_hi)

                            if (not odd_ratio) or (raw_head_offset < ratio):
                                if span_len == L:
                                    T.copy(out_ub[0:L, 0:HEAD_DIM], Out[begin : begin + L, h, 0:HEAD_DIM])
                                    T.copy(replay_ub[0:L, 0:REPLAY_DIM], R[page, h, 0:L, 0:REPLAY_DIM])
                                else:
                                    for t in T.serial(span_len):
                                        T.copy(out_ub[t, 0:HEAD_DIM], Out[begin + t, h, 0:HEAD_DIM])
                                        T.copy(replay_ub[t, 0:REPLAY_DIM], R[page, h, t, 0:REPLAY_DIM])
                    else:
                        # Null or out-of-range page: zero active output rows without touching replay.
                        for local_idx in T.serial(max_heads_per_sid):
                            raw_head_offset = sid + _SUBCORES * local_idx
                            if (not odd_ratio) or (raw_head_offset < ratio):
                                h = head * ratio + raw_head_offset
                                for t in T.serial(span_len):
                                    T.copy(zero_ub[0:HEAD_DIM], Out[begin + t, h, 0:HEAD_DIM])

    return gdn_recoverssm_verify_chunked


class ChunkedVerifyJitKernel(_GDNTileLangJitKernel[ChunkedVerifyKey]):
    """AscendTileLangJitKernel wrapper for chunked verify using a fused Cube/SIMD+DMA kernel."""

    def _build_jit(self) -> Any:
        return _make_chunked_verify_jit()

    def warmup_inputs(self, compile_key: ChunkedVerifyKey) -> dict[str, Any]:
        return {
            "compile_key": compile_key,
            "tensors": (
                make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.al_dtype), compile_key.hv),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hv),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hv),
                make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.bias_dtype), compile_key.hv),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hk, HEAD_DIM),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hk, HEAD_DIM),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hv, HEAD_DIM),
                make_tilelang_warmup_tensor(torch.bfloat16, HEAD_DIM, HEAD_DIM),
                make_tilelang_warmup_tensor(torch.float32, 2, compile_key.hv, compile_key.window, REPLAY_DIM),
                make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.off_dtype), WARMUP_ELEMENTS),
                make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.ids_dtype), WARMUP_ELEMENTS),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hv, HEAD_DIM),
            ),
            "rows": 1,
            "pages": 2,
        }

    @kernel_launcher
    def __call__(
        self, compile_key: ChunkedVerifyKey, tensors: tuple[Any, ...], rows: int, pages: int
    ) -> tuple[tuple[()], tuple[Any, ...], Mapping[str, Any]]:
        return (), (*tensors, rows, pages), {"key": compile_key}


@lru_cache(maxsize=DEVICE_CACHE_SIZE)
def _default_chunked_kernel(device_index: int) -> ChunkedVerifyJitKernel:
    return ChunkedVerifyJitKernel()


def prepare(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[Any, ...], tuple[torch.Tensor, ...]]:
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != HEAD_DIM or k.shape != q.shape:
        raise ValueError("Q/K must have shape [1,T,HK,128]")
    if v.ndim != 4 or v.shape[:2] != q.shape[:2] or v.shape[-1] != HEAD_DIM:
        raise ValueError("V must have shape [1,T,HV,128]")
    _, tokens, hk, _ = q.shape
    hv = v.shape[2]
    if checkpoint_state.ndim != 4:
        raise ValueError("expected a four-dimensional checkpoint")
    pages = checkpoint_state.shape[0]
    if tokens and not pages:
        raise ValueError("nonempty GDN Verify requires a checkpoint page")
    if not (hk and hv and hv % hk == 0 and hv // hk <= MAX_GQA_RATIO and 1 <= spec_query_len <= MAX_WINDOW):
        raise ValueError("invalid GQA ratio or speculative window")
    if checkpoint_state.shape != (pages, hv, HEAD_DIM, HEAD_DIM) or replay_cache.shape != (
        pages,
        hv,
        spec_query_len,
        REPLAY_DIM,
    ):
        raise ValueError("invalid checkpoint or replay shape")
    if query_start_loc.shape != (state_indices.numel() + 1,) or state_indices.ndim != 1:
        raise ValueError("expected one page ID per request and B+1 offsets")
    if tokens > state_indices.numel() * spec_query_len:
        raise ValueError("invalid window capacity")
    if a.shape not in ((tokens, hv), (1, tokens, hv)) or b.shape not in ((tokens, hv), (1, tokens, hv)):
        raise ValueError("invalid gate shape")
    if A_log.shape != (hv,) or dt_bias.shape != (hv,):
        raise ValueError("invalid gate parameter shape")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, a, b)):
        raise TypeError("BF16 Q/K/V and gate activations required")
    if (
        checkpoint_state.dtype not in (torch.bfloat16, torch.float32)
        or replay_cache.dtype != torch.float32
        or any(t.dtype not in (torch.bfloat16, torch.float32) for t in (A_log, dt_bias))
    ):
        raise TypeError("invalid checkpoint, replay or gate parameter dtype")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (query_start_loc, state_indices)):
        raise TypeError("metadata must use INT32 or INT64")
    if query_start_loc.device.type == state_indices.device.type == "cpu":
        # Never transfer device metadata to the host during graph capture.
        offsets = query_start_loc.tolist()
        if (
            offsets[0] < 0
            or offsets[-1] > tokens
            or any(not 0 <= end - start <= spec_query_len for start, end in zip(offsets, offsets[1:]))
        ):
            raise ValueError("invalid GDN request span")
        active = [
            page
            for page, start, end in zip(state_indices.tolist(), offsets, offsets[1:])
            if start < end and 0 < page < pages
        ]
        if len(active) != len(set(active)):
            raise ValueError("active GDN requests must own distinct replay pages")
    scale_val = HEAD_DIM**-0.5 if scale is None else float(scale)
    if softplus_beta <= 0 or not all(map(math.isfinite, (softplus_beta, softplus_threshold, scale_val))):
        raise ValueError("invalid softplus or scale")
    if out is None:
        # Captured allocations can include inactive token rows. The kernel
        # writes active spans only, so define padding in newly allocated output.
        out = torch.zeros_like(v, memory_format=torch.contiguous_format)
    if out.shape != v.shape or out.dtype != v.dtype:
        raise ValueError("invalid output buffer")
    args = (
        A_log,
        a[0] if a.ndim == 3 else a,
        b[0] if b.ndim == 3 else b,
        dt_bias,
        q[0],
        k[0],
        v[0],
        checkpoint_state,
        replay_cache,
        query_start_loc,
        state_indices,
        out[0],
    )
    if any(t.device != q.device for t in args):
        raise ValueError("all inputs must share a device")
    desc = tuple(tensor_layout(t) for t in args)
    if tokens:
        for index in (8, 11):  # Replay and output are the only writable buffers.
            validate_write_layout(tuple(args[index].shape), desc[index][1])
    config = (
        desc,
        state_indices.numel(),
        hk,
        hv,
        pages,
        spec_query_len,
        bool(use_qk_l2norm_in_kernel),
        scale_val,
        float(softplus_beta),
        float(softplus_threshold),
    )
    return out, config, args


@lru_cache(maxsize=_DISPATCH_CACHE_SIZE)
def supports_chunked_verify(
    window: int, state_dtype: str, heads_per_key: int, checkpoint_stride: tuple[int, ...], checkpoint_offset: int
) -> bool:
    """Validate one immutable cache layout for both registration and execution."""
    # Each subcore uses four K and four Q slots in the 16-row Cube operand, and
    # L1/L0C/UB state-projection tiles [16, ratio * 128] bound ratio <= 4.
    if not 2 <= window <= _PROBE_CAPACITY or state_dtype != "bfloat16" or heads_per_key > _MAX_CHUNKED_GQA_RATIO:
        return False
    # The kernel addresses a page in 128-element rows and packs heads densely.
    page, head, value, key = checkpoint_stride
    return (
        page > 0
        and page % HEAD_DIM == 0
        and (head, value, key) == (HEAD_DIM * HEAD_DIM, HEAD_DIM, 1)
        and checkpoint_offset % _BF16_ALIGNMENT == 0
    )


def _aligned_qk(tensor: torch.Tensor) -> bool:
    # Cube copies contiguous BF16 rows with 32-byte aligned starts and dense heads.
    _, token, head, dim = tensor.stride()
    return (
        head == HEAD_DIM
        and dim == 1
        and token % _BF16_ALIGNMENT == 0
        and tensor.storage_offset() % _BF16_ALIGNMENT == 0
    )


def _within_int32_span(tensor: torch.Tensor) -> bool:
    if not tensor.numel():
        return True
    if any(stride < 0 for stride in tensor.stride()):
        return False
    return 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())) <= _MAX_STRIDED_SPAN


def can_use_chunked_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    checkpoint: torch.Tensor,
    window: int,
    *,
    A_log: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    replay_cache: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    state_indices: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> bool:
    """Check both the warmup layout and actual runtime tensor views before launch."""
    if q.ndim != 4 or q.shape != k.shape or checkpoint.ndim != 4 or not q.shape[2]:
        return False
    if not (
        q.shape[-1] == HEAD_DIM
        and q.dtype == k.dtype == checkpoint.dtype == torch.bfloat16
        and checkpoint.shape[1] % q.shape[2] == 0
        and supports_chunked_verify(
            window,
            "bfloat16",
            checkpoint.shape[1] // q.shape[2],
            tuple(checkpoint.stride()),
            checkpoint.storage_offset() % _BF16_ALIGNMENT,
        )
        and _aligned_qk(q)
        and _aligned_qk(k)
        and _within_int32_span(q)
        and _within_int32_span(k)
        and _within_int32_span(checkpoint)
    ):
        return False
    # StridedTensor MTE2/MTE3 DMA requires unit-stride inner dimensions and int32-addressable spans.
    if A_log is not None and A_log.stride() != (1,):
        return False
    if dt_bias is not None and dt_bias.stride() != (1,):
        return False
    if a is not None and (a.stride(-1) != 1 or not _within_int32_span(a)):
        return False
    if b is not None and (b.stride(-1) != 1 or not _within_int32_span(b)):
        return False
    if v is not None and (v.stride()[-2:] != (HEAD_DIM, 1) or not _within_int32_span(v)):
        return False
    if replay_cache is not None and (
        replay_cache.stride()[-2:] != (REPLAY_DIM, 1) or not _within_int32_span(replay_cache)
    ):
        return False
    if query_start_loc is not None and (query_start_loc.stride(0) < 1 or not _within_int32_span(query_start_loc)):
        return False
    if state_indices is not None and (state_indices.stride(0) < 1 or not _within_int32_span(state_indices)):
        return False
    return out is None or (out.stride()[-2:] == (HEAD_DIM, 1) and _within_int32_span(out))


def verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cube_block_cap: int = DEFAULT_CUBE_BLOCKS,
    chunked_kernel: ChunkedVerifyJitKernel | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    if cube_block_cap < 1:
        raise ValueError("invalid cube_block_cap")
    out, config, inputs = prepare(A_log, a, b, dt_bias, q, k, v, **kwargs)
    if out.device.type != "npu":
        raise ValueError("TileLang Verify requires Ascend NPU tensors")
    if not out.numel():
        return out
    desc, rows, hk, hv, pages, window, normalize, scale, sp_beta, threshold = config
    al, _, _, bias, _, _, _, ss0, _, off, ids, _ = desc
    if not can_use_chunked_verify(
        q,
        k,
        inputs[7],
        window,
        A_log=inputs[0],
        a=inputs[1],
        b=inputs[2],
        dt_bias=inputs[3],
        v=v,
        replay_cache=inputs[8],
        query_start_loc=inputs[9],
        state_indices=inputs[10],
        out=inputs[11],
    ):
        raise ValueError("Unsupported Chunked Verify window, dtype or layout")

    if chunked_kernel is None:
        chunked_kernel = _default_chunked_kernel(device_index_for(out))
    chunked_key = ChunkedVerifyKey(
        al[2],
        bias[2],
        off[2],
        ids[2],
        ss0[1][0],
        hk,
        hv,
        window,
        cube_block_cap,
        normalize,
        scale,
        sp_beta,
        threshold,
    )
    # Preserve padded page-pool strides on S without copying; all other inputs use StridedTensor.
    tensors = (*inputs[:7], flatten_strided(inputs[7]).reshape(-1, HEAD_DIM), *inputs[8:])
    chunked_kernel(chunked_key, tensors, rows, pages)
    return out
