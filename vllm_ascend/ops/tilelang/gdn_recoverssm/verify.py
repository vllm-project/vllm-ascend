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
_VECTOR_THREADS = 256
_VALUE_ROWS_PER_SID = HEAD_DIM // _SUBCORES
_BF16_ALIGNMENT = 32 // 2  # 32 bytes, expressed in BF16 elements.


@dataclass(frozen=True)
class ChunkedVerifyKey:
    al_dtype: str
    bias_dtype: str
    off_dtype: str
    ids_dtype: str
    al_strides: tuple[int, ...]
    ga_strides: tuple[int, ...]
    gb_strides: tuple[int, ...]
    bias_strides: tuple[int, ...]
    qs_strides: tuple[int, ...]
    ks_strides: tuple[int, ...]
    vs_strides: tuple[int, ...]
    ss_strides: tuple[int, ...]
    rs_strides: tuple[int, ...]
    off_strides: tuple[int, ...]
    ids_strides: tuple[int, ...]
    out_strides: tuple[int, ...]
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
    from tilelang.ascend.language.kernel import get_thread_binding

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def gdn_recoverssm_verify_chunked(
        A, G, B, Bias, Q, K, V, S, R, Off, PageIds, Out, rows: T.int32, pages: T.int32, *, key: ChunkedVerifyKey
    ):
        hk = key.hk
        hv = key.hv
        L = key.window
        blocks = key.cube_block_cap
        normalize = key.normalize
        scale = key.scale
        sp_beta = key.sp_beta
        threshold = key.threshold
        al_strides = key.al_strides
        ga_strides = key.ga_strides
        gb_strides = key.gb_strides
        bias_strides = key.bias_strides
        vs_strides = key.vs_strides
        ss_strides = key.ss_strides
        rs_strides = key.rs_strides
        off_strides = key.off_strides
        ids_strides = key.ids_strides
        out_strides = key.out_strides
        ratio = hv // hk
        height = ratio * HEAD_DIM

        na, ng, nb, nbi, nt, nv, ns, nr, noff, nids, nout = T.dynamic("na ng nb nbi nt nv ns nr noff nids nout")
        A: T.Tensor((na,), key.al_dtype)  # type: ignore[no-redef]
        G: T.Tensor((ng,), "bfloat16")  # type: ignore[no-redef]
        B: T.Tensor((nb,), "bfloat16")  # type: ignore[no-redef]
        Bias: T.Tensor((nbi,), key.bias_dtype)  # type: ignore[no-redef]
        Q: T.StridedTensor((nt, hk, HEAD_DIM), key.qs_strides, "bfloat16")  # type: ignore[no-redef]
        K: T.StridedTensor((nt, hk, HEAD_DIM), key.ks_strides, "bfloat16")  # type: ignore[no-redef]
        V: T.Tensor((nv,), "bfloat16")  # type: ignore[no-redef]
        S: T.Tensor((ns, HEAD_DIM), "bfloat16")  # type: ignore[no-redef]
        R: T.Tensor((nr,), "float32")  # type: ignore[no-redef]
        Off: T.Tensor((noff,), key.off_dtype)  # type: ignore[no-redef]
        PageIds: T.Tensor((nids,), key.ids_dtype)  # type: ignore[no-redef]
        Out: T.Tensor((nout,), "bfloat16")  # type: ignore[no-redef]
        total_tasks = rows * hk
        waves = (total_tasks + blocks - 1) // blocks
        with T.MixedKernel(blocks, sids=_SUBCORES) as (block, sid):
            for wave in T.serial(waves):
                task = wave * blocks + block
                active_task = task < total_tasks
                safe_task = T.min(task, T.max(total_tasks - 1, 0))
                row = safe_task // hk
                head = safe_task % hk
                raw_page = T.cast(PageIds[row * ids_strides[0]], "int64")
                page = T.cast(
                    T.if_then_else(active_task and raw_page > 0 and raw_page < pages, raw_page, T.int64(0)), "int32"
                )
                base = page * (ss_strides[0] // HEAD_DIM) + head * ratio * HEAD_DIM
                state_l1 = T.alloc_l1((height, HEAD_DIM), "bfloat16")
                probes_l1 = T.alloc_l1((_PROBE_ROWS, HEAD_DIM), "bfloat16")
                gram_l0c = T.alloc_l0c((_PROBE_ROWS, _PROBE_ROWS), "float32")
                projection_l0c = T.alloc_l0c((_PROBE_ROWS, height), "float32")
                projection_ub = T.alloc_shared((_PROBE_STRIDE, height), "float32")
                gram_ub = T.alloc_shared((_PROBE_STRIDE, _PROBE_ROWS), "float32")
                decay_ub = T.alloc_shared((ratio * L,), "float32")
                beta_ub = T.alloc_shared((ratio * L,), "float32")
                key_inv_norm_ub = T.alloc_shared((L,), "float32")
                query_inv_norm_ub = T.alloc_shared((L,), "float32")
                # Captured buffers and tail blocks beyond total_tasks clamp to
                # read-only page 0 and empty [0, 0) token ranges so cross-core
                # dual_copy remains uniform while tail blocks write no outputs.
                start = T.cast(Off[row * off_strides[0]], "int64")
                stop = T.cast(Off[(row + 1) * off_strides[0]], "int64")
                valid_span = active_task and start >= 0 and start <= stop and stop <= nt and stop - start <= L
                begin = T.if_then_else(valid_span, start, T.int64(0))
                end = T.if_then_else(valid_span, stop, T.int64(0))
                if active_task and begin == row * L and row * L + L <= nt:
                    for copy in T.unroll(_SUBCORES):
                        T.copy(
                            K[row * L : row * L + L, head, 0:HEAD_DIM],
                            probes_l1[copy * _PROBE_STRIDE : copy * _PROBE_STRIDE + L, 0:HEAD_DIM],
                        )
                        T.copy(
                            Q[row * L : row * L + L, head, 0:HEAD_DIM],
                            probes_l1[
                                copy * _PROBE_STRIDE + _PROBE_CAPACITY : copy * _PROBE_STRIDE + _PROBE_CAPACITY + L,
                                0:HEAD_DIM,
                            ],
                        )
                elif begin + L <= nt:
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
                    for copy in T.unroll(_SUBCORES):
                        for pos in T.unroll(L):
                            valid_row = T.if_then_else(begin + pos < end, begin + pos, 0)
                            T.copy(K[valid_row, head, 0:HEAD_DIM], probes_l1[copy * _PROBE_STRIDE + pos, 0:HEAD_DIM])
                            T.copy(
                                Q[valid_row, head, 0:HEAD_DIM],
                                probes_l1[copy * _PROBE_STRIDE + _PROBE_CAPACITY + pos, 0:HEAD_DIM],
                            )
                # Cube consumes a full 16-row tile. The unused lanes do not
                # participate in the recurrence or generate replay records.
                if L < _PROBE_CAPACITY:
                    for copy in T.unroll(_SUBCORES):
                        for pos in T.unroll(L, _PROBE_CAPACITY):
                            T.copy(K[0, head, 0:HEAD_DIM], probes_l1[copy * _PROBE_STRIDE + pos, 0:HEAD_DIM])
                            T.copy(
                                Q[0, head, 0:HEAD_DIM],
                                probes_l1[copy * _PROBE_STRIDE + _PROBE_CAPACITY + pos, 0:HEAD_DIM],
                            )
                T.copy(S[base : base + height, 0:HEAD_DIM], state_l1)
                # Each AIV gets a copy of the K/Q rows projected onto the initial state.
                T.gemm(probes_l1, state_l1, projection_l0c, transpose_B=True, clear_accum=True)
                T.dual_copy(projection_l0c, projection_ub)
                # Gram entries [j, t] and [j, _PROBE_CAPACITY + t] give K_j dot K_t and K_j dot Q_t.
                T.gemm(probes_l1, probes_l1, gram_l0c, transpose_B=True, clear_accum=True)
                T.dual_copy(gram_l0c, gram_ub)

                with T.SimtVF(threads=_VECTOR_THREADS):
                    tid = get_thread_binding(0)
                    gate_page = T.if_then_else(active_task, T.cast(PageIds[row * ids_strides[0]], "int64"), T.int64(0))
                    # Gate and normalization coefficients are independent of V.
                    # Produce them once in this same VF, then share across all
                    # 64 value rows of a head without another kernel or launch.
                    if tid < ratio * L:
                        gate_head = head * ratio + tid // L
                        pos = tid % L
                        token = begin + pos
                        gate_decay = T.alloc_var("float32", init=1.0)
                        gate_beta = T.alloc_var("float32", init=0.0)
                        if token < end and gate_page > 0 and gate_page < pages:
                            gate_input = T.cast(
                                G[token * ga_strides[0] + gate_head * ga_strides[1]], "float32"
                            ) + T.cast(Bias[gate_head * bias_strides[0]], "float32")
                            scaled_input = gate_input * sp_beta
                            softplus = T.if_then_else(
                                scaled_input > threshold,
                                gate_input,
                                (T.max(scaled_input, 0.0) + T.log1p(T.exp(-T.abs(scaled_input)))) / sp_beta,
                            )
                            gate_decay = T.exp(-T.exp(T.cast(A[gate_head * al_strides[0]], "float32")) * softplus)
                            gate_beta = 1.0 / (
                                1.0 + T.exp(-T.cast(B[token * gb_strides[0] + gate_head * gb_strides[1]], "float32"))
                            )
                        # Exactly one shared-memory write per producer and
                        # buffer; initialize registers rather than writing a
                        # default and overwriting it in a divergent branch.
                        decay_ub[tid] = gate_decay
                        beta_ub[tid] = gate_beta
                    if tid < L:
                        key_inv_norm = T.alloc_var("float32", init=1.0)
                        query_inv_norm = T.alloc_var("float32", init=1.0)
                        if begin + tid < end and gate_page > 0 and gate_page < pages:
                            key_inv_norm = T.rsqrt(gram_ub[tid, tid] + _NORM_EPS) if normalize else 1.0
                            query_inv_norm = (
                                T.rsqrt(gram_ub[_PROBE_CAPACITY + tid, _PROBE_CAPACITY + tid] + _NORM_EPS)
                                if normalize
                                else 1.0
                            )
                        key_inv_norm_ub[tid] = key_inv_norm
                        query_inv_norm_ub[tid] = query_inv_norm
                    # All threads, including padded value lanes, participate.
                    T.evaluate(T.tvm_storage_sync("shared"))
                    if tid < ratio * _VALUE_ROWS_PER_SID:
                        h = head * ratio + tid // _VALUE_ROWS_PER_SID
                        v = sid * _VALUE_ROWS_PER_SID + tid % _VALUE_ROWS_PER_SID
                        page = T.if_then_else(active_task, T.cast(PageIds[row * ids_strides[0]], "int64"), T.int64(0))
                        update_weights = T.alloc_local((L,), "float32")
                        for z0 in T.unroll(L):
                            update_weights[z0] = 0.0
                        key_inv_norms = T.alloc_local((L,), "float32")
                        cumulative_decay = T.alloc_var("float32", init=1.0)
                        for t in T.unroll(L):
                            if begin + t < end:
                                token = begin + t
                                if page > 0 and page < pages:
                                    decay = decay_ub[(h % ratio) * L + t]
                                    beta = beta_ub[(h % ratio) * L + t]
                                    cumulative_decay = cumulative_decay * decay
                                    key_inv_norms[t] = key_inv_norm_ub[t]
                                    step_query_inv_norm = query_inv_norm_ub[t]
                                    prediction = T.alloc_var(
                                        "float32",
                                        init=cumulative_decay * projection_ub[t, (h % ratio) * REPLAY_KEY_OFFSET + v],
                                    )
                                    output = T.alloc_var(
                                        "float32",
                                        init=cumulative_decay
                                        * projection_ub[_PROBE_CAPACITY + t, (h % ratio) * REPLAY_KEY_OFFSET + v],
                                    )
                                    for j in T.unroll(t):
                                        update_weights[j] = update_weights[j] * decay
                                        prediction = prediction + update_weights[j] * gram_ub[j, t]
                                        output = output + update_weights[j] * gram_ub[j, _PROBE_CAPACITY + t]
                                    correction = (
                                        T.cast(
                                            V[token * vs_strides[0] + h * vs_strides[1] + v * vs_strides[2]], "float32"
                                        )
                                        - prediction * key_inv_norms[t]
                                    ) * beta
                                    update_weights[t] = correction * key_inv_norms[t]
                                    output = (
                                        (output + update_weights[t] * gram_ub[t, _PROBE_CAPACITY + t])
                                        * step_query_inv_norm
                                        * scale
                                    )
                                    record = page * rs_strides[0] + h * rs_strides[1] + t * rs_strides[2]
                                    R[record + v * rs_strides[3]] = correction
                                    R[record + (REPLAY_KEY_OFFSET + v) * rs_strides[3]] = (
                                        T.cast(
                                            K[token, head, v],
                                            "float32",
                                        )
                                        * key_inv_norms[t]
                                    )
                                    if v == 0:
                                        R[record + REPLAY_DECAY_OFFSET * rs_strides[3]] = decay
                                    Out[token * out_strides[0] + h * out_strides[1] + v * out_strides[2]] = T.cast(
                                        output, "bfloat16"
                                    )
                                else:
                                    Out[token * out_strides[0] + h * out_strides[1] + v * out_strides[2]] = T.cast(
                                        0.0, "bfloat16"
                                    )

    return gdn_recoverssm_verify_chunked



_REPLAY_ROW_ALIGN = 264  # 264 * 4 = 1056 B (32B aligned, >= REPLAY_DIM=257)


def _can_use_simd_verify(key: ChunkedVerifyKey) -> bool:
    ratio = key.hv // key.hk
    return (
        1 <= ratio <= MAX_GQA_RATIO
        and key.window >= 2
        and key.window <= _PROBE_CAPACITY
        and key.al_dtype == "float32"
        and key.bias_dtype == "bfloat16"
        and key.al_strides == (1,)
        and key.bias_strides == (1,)
        and key.ga_strides[1] == 1
        and key.gb_strides[1] == 1
        and key.vs_strides[1] == HEAD_DIM
        and key.vs_strides[2] == 1
        and key.out_strides[1] == HEAD_DIM
        and key.out_strides[2] == 1
        and key.rs_strides[2] == REPLAY_DIM
        and key.rs_strides[3] == 1
        and key.off_strides == (1,)
        and key.ids_strides == (1,)
    )


def _make_simd_chunked_verify_jit() -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
    )
    def gdn_recoverssm_verify_chunked_simd(
        A, G, B, Bias, Q, K, V, S, R, Off, PageIds, Out,
        rows: T.int32, pages: T.int32, *, key: ChunkedVerifyKey,
    ):
        ss_strides = key.ss_strides
        hk = key.hk
        hv = key.hv
        ratio = hv // hk
        height = ratio * HEAD_DIM
        L = key.window
        blocks = key.cube_block_cap
        normalize = key.normalize
        scale = key.scale
        sp_beta = key.sp_beta

        nt = T.dynamic("nt")
        ns = T.dynamic("ns")
        noff = T.dynamic("noff")
        nids = T.dynamic("nids")
        q_row_stride = T.dynamic("q_row_stride")
        k_row_stride = T.dynamic("k_row_stride")
        v_row_stride = T.dynamic("v_row_stride")
        out_row_stride = T.dynamic("out_row_stride")
        g_row_stride = T.dynamic("g_row_stride")
        b_row_stride = T.dynamic("b_row_stride")
        r_page_stride = T.dynamic("r_page_stride")
        r_head_stride = T.dynamic("r_head_stride")

        A: T.Tensor((hv,), "float32")  # type: ignore[no-redef]
        G: T.StridedTensor((nt, hv), (g_row_stride, 1), "bfloat16")  # type: ignore[no-redef]
        B: T.StridedTensor((nt, hv), (b_row_stride, 1), "bfloat16")  # type: ignore[no-redef]
        Bias: T.Tensor((hv,), "bfloat16")  # type: ignore[no-redef]
        Q: T.StridedTensor((nt, hk, HEAD_DIM), (q_row_stride, HEAD_DIM, 1), "bfloat16")  # type: ignore[no-redef]
        K: T.StridedTensor((nt, hk, HEAD_DIM), (k_row_stride, HEAD_DIM, 1), "bfloat16")  # type: ignore[no-redef]
        V: T.StridedTensor((nt, hv, HEAD_DIM), (v_row_stride, HEAD_DIM, 1), "bfloat16")  # type: ignore[no-redef]
        S: T.Tensor((ns, HEAD_DIM), "bfloat16")  # type: ignore[no-redef]
        R: T.StridedTensor((pages, hv, L, REPLAY_DIM), (r_page_stride, r_head_stride, REPLAY_DIM, 1), "float32")  # type: ignore[no-redef]
        Off: T.Tensor((noff,), key.off_dtype)  # type: ignore[no-redef]
        PageIds: T.Tensor((nids,), key.ids_dtype)  # type: ignore[no-redef]
        Out: T.StridedTensor((nt, hv, HEAD_DIM), (out_row_stride, HEAD_DIM, 1), "bfloat16")  # type: ignore[no-redef]

        total_tasks = rows * hk
        waves = (total_tasks + blocks - 1) // blocks

        hv_f32_pad = ((hv + 7) // 8) * 8
        hv_bf16_pad = ((hv + 15) // 16) * 16
        hv_aligned = hv == hv_bf16_pad
        odd_ratio = (ratio % _SUBCORES) != 0
        max_heads_per_sid = (ratio + _SUBCORES - 1) // _SUBCORES

        with T.MixedKernel(blocks, sids=_SUBCORES) as (block, sid):
            alog_ub = T.alloc_shared((hv_f32_pad,), "float32")
            bias_ub = T.alloc_shared((hv_bf16_pad,), "bfloat16")
            T.copy(A[0:hv], alog_ub[0:hv])
            T.copy(Bias[0:hv], bias_ub[0:hv])

            for wave in T.serial(waves):
                task = wave * blocks + block
                active_task = task < total_tasks
                safe_task = T.min(task, T.max(total_tasks - 1, 0))
                row = safe_task // hk
                head = safe_task % hk
                raw_page = T.cast(PageIds[row], "int64")
                page = T.cast(
                    T.if_then_else(active_task and raw_page > 0 and raw_page < pages, raw_page, T.int64(0)), "int32"
                )
                base = page * (ss_strides[0] // HEAD_DIM) + head * ratio * HEAD_DIM

                state_l1 = T.alloc_l1((height, HEAD_DIM), "bfloat16")
                probes_l1 = T.alloc_l1((_PROBE_ROWS, HEAD_DIM), "bfloat16")
                gram_l0c = T.alloc_l0c((_PROBE_ROWS, _PROBE_ROWS), "float32")
                projection_l0c = T.alloc_l0c((_PROBE_ROWS, height), "float32")

                projection_ub = T.alloc_shared((_PROBE_STRIDE, height), "float32")
                gram_ub = T.alloc_shared((_PROBE_STRIDE, _PROBE_ROWS), "float32")

                v_ub = T.alloc_shared((L, HEAD_DIM), "bfloat16")
                k_ub = T.alloc_shared((L, HEAD_DIM), "bfloat16")
                out_ub = T.alloc_shared((L, HEAD_DIM), "bfloat16")
                replay_ub = T.alloc_shared((L, _REPLAY_ROW_ALIGN), "float32")
                uw_ub = T.alloc_shared((L - 1, HEAD_DIM), "float32")
                g_dma_ub = T.alloc_shared((L, hv_bf16_pad), "bfloat16")
                b_dma_ub = T.alloc_shared((L, hv_bf16_pad), "bfloat16")
                g_stg_ub = T.alloc_shared((128,), "bfloat16")
                b_stg_ub = T.alloc_shared((128,), "bfloat16")
                bias_stg_ub = T.alloc_shared((128,), "bfloat16")
                meta_ub = T.alloc_shared((4, 64), "float32")

                start = T.cast(Off[row], "int64")
                stop = T.cast(Off[row + 1], "int64")
                valid_span = active_task and start >= 0 and start <= stop and stop <= nt and stop - start <= L
                begin = T.if_then_else(valid_span, start, T.int64(0))
                end = T.if_then_else(valid_span, stop, T.int64(0))

                if active_task and begin == row * L and row * L + L <= nt:
                    for copy in T.unroll(_SUBCORES):
                        T.copy(
                            K[row * L : row * L + L, head, 0:HEAD_DIM],
                            probes_l1[copy * _PROBE_STRIDE : copy * _PROBE_STRIDE + L, 0:HEAD_DIM],
                        )
                        T.copy(
                            Q[row * L : row * L + L, head, 0:HEAD_DIM],
                            probes_l1[
                                copy * _PROBE_STRIDE + _PROBE_CAPACITY : copy * _PROBE_STRIDE + _PROBE_CAPACITY + L,
                                0:HEAD_DIM,
                            ],
                        )
                elif begin + L <= nt:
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
                    for copy in T.unroll(_SUBCORES):
                        for pos in T.unroll(L):
                            valid_row = T.if_then_else(begin + pos < end, begin + pos, 0)
                            T.copy(K[valid_row, head, 0:HEAD_DIM], probes_l1[copy * _PROBE_STRIDE + pos, 0:HEAD_DIM])
                            T.copy(
                                Q[valid_row, head, 0:HEAD_DIM],
                                probes_l1[copy * _PROBE_STRIDE + _PROBE_CAPACITY + pos, 0:HEAD_DIM],
                            )
                if L < _PROBE_CAPACITY:
                    for copy in T.unroll(_SUBCORES):
                        for pos in T.unroll(L, _PROBE_CAPACITY):
                            T.copy(K[0, head, 0:HEAD_DIM], probes_l1[copy * _PROBE_STRIDE + pos, 0:HEAD_DIM])
                            T.copy(
                                Q[0, head, 0:HEAD_DIM],
                                probes_l1[copy * _PROBE_STRIDE + _PROBE_CAPACITY + pos, 0:HEAD_DIM],
                            )

                T.copy(S[base : base + height, 0:HEAD_DIM], state_l1)
                T.gemm(probes_l1, state_l1, projection_l0c, transpose_B=True, clear_accum=True)
                T.dual_copy(projection_l0c, projection_ub)
                T.gemm(probes_l1, probes_l1, gram_l0c, transpose_B=True, clear_accum=True)
                T.dual_copy(gram_l0c, gram_ub)

                valid_page = active_task and page > 0 and page < pages
                span_len = end - begin
                full_win = valid_page and (span_len == L) and (begin + L <= nt)

                if valid_page:
                    # Load shared G, B, and K once per (row, head) across subcore V-heads.
                    if full_win:
                        if hv_aligned:
                            T.copy(G[begin : begin + L, 0:hv], g_dma_ub[0:L, 0:hv])
                            T.copy(B[begin : begin + L, 0:hv], b_dma_ub[0:L, 0:hv])
                        else:
                            for t in T.serial(L):
                                T.copy(G[begin + t, 0:hv], g_dma_ub[t, 0:hv])
                                T.copy(B[begin + t, 0:hv], b_dma_ub[t, 0:hv])
                        T.copy(K[begin : begin + L, head, 0:HEAD_DIM], k_ub[0:L, 0:HEAD_DIM])
                    else:
                        for t in T.serial(span_len):
                            tok = begin + t
                            T.copy(G[tok, 0:hv], g_dma_ub[t, 0:hv])
                            T.copy(B[tok, 0:hv], b_dma_ub[t, 0:hv])
                            T.copy(K[tok, head, 0:HEAD_DIM], k_ub[t, 0:HEAD_DIM])

                    for r_local in range(max_heads_per_sid):
                        h_raw = sid + _SUBCORES * r_local
                        h_local = T.min(h_raw, ratio - 1) if odd_ratio else h_raw
                        h = head * ratio + h_local
                        h_off = h_local * HEAD_DIM

                        if full_win:
                            T.copy(V[begin : begin + L, h, 0:HEAD_DIM], v_ub[0:L, 0:HEAD_DIM])
                        else:
                            for t in T.serial(span_len):
                                T.copy(V[begin + t, h, 0:HEAD_DIM], v_ub[t, 0:HEAD_DIM])

                        b_raw = bias_ub[h]
                        for t in range(L):
                            bias_stg_ub[2 * t] = b_raw
                            g_stg_ub[2 * t] = g_dma_ub[t, h]
                            b_stg_ub[2 * t] = b_dma_ub[t, h]
                            meta_ub[2, t] = gram_ub[t, t]
                            meta_ub[3, t] = gram_ub[_PROBE_CAPACITY + t, _PROBE_CAPACITY + t]

                        with T.SimdVF():
                            v_one = T.simd.vdup(T.float32(1.0), "float32")
                            v_sp_beta = T.simd.vdup(T.float32(sp_beta), "float32")
                            v_inv_sp_beta = T.simd.vdup(T.float32(1.0 / sp_beta), "float32")
                            v_eps = T.simd.vdup(T.float32(_NORM_EPS), "float32")

                            g_vec = T.simd.vadd(
                                T.simd.vcvt(T.simd.vld(g_stg_ub[0]), "float32", part=0),
                                T.simd.vcvt(T.simd.vld(bias_stg_ub[0]), "float32", part=0),
                            )
                            b_vec = T.simd.vcvt(T.simd.vld(b_stg_ub[0]), "float32", part=0)
                            scaled_v = T.simd.vmul(g_vec, v_sp_beta)
                            sp_v = T.simd.vmul(
                                T.simd.vadd(
                                    T.simd.vmaxs(scaled_v, T.float32(0.0)),
                                    T.simd.vln(
                                        T.simd.vadds(T.simd.vexp(T.simd.vneg(T.simd.vabs(scaled_v))), T.float32(1.0))
                                    ),
                                ),
                                v_inv_sp_beta,
                            )
                            exp_alog_v = T.simd.vexp(T.simd.vld(alog_ub[h], dist="BRC_B32"))
                            T.simd.vsts(meta_ub[0, 0], T.simd.vexp(T.simd.vneg(T.simd.vmul(exp_alog_v, sp_v))))
                            T.simd.vsts(
                                meta_ub[1, 0],
                                T.simd.vdiv(v_one, T.simd.vadds(T.simd.vexp(T.simd.vneg(b_vec)), T.float32(1.0))),
                            )
                            if normalize:
                                T.simd.vsts(
                                    meta_ub[2, 0],
                                    T.simd.vdiv(v_one, T.simd.vsqrt(T.simd.vadd(T.simd.vld(meta_ub[2, 0]), v_eps))),
                                )
                                T.simd.vsts(
                                    meta_ub[3, 0],
                                    T.simd.vdiv(v_one, T.simd.vsqrt(T.simd.vadd(T.simd.vld(meta_ub[3, 0]), v_eps))),
                                )
                            else:
                                T.simd.vsts(meta_ub[2, 0], v_one)
                                T.simd.vsts(meta_ub[3, 0], v_one)

                        for t in range(L):
                            d_t = meta_ub[0, t]
                            replay_ub[t, REPLAY_DECAY_OFFSET] = d_t
                            if t == 0:
                                meta_ub[0, 32] = d_t
                            else:
                                meta_ub[0, 32 + t] = meta_ub[0, 32 + t - 1] * d_t

                        for t in range(L):
                            with T.SimdVF():
                                decay_v = T.simd.vld(meta_ub[0, t], dist="BRC_B32")
                                cum_v = T.simd.vld(meta_ub[0, 32 + t], dist="BRC_B32")
                                beta_v = T.simd.vld(meta_ub[1, t], dist="BRC_B32")
                                kinv_v = T.simd.vld(meta_ub[2, t], dist="BRC_B32")
                                qinv_v = T.simd.vld(meta_ub[3, t], dist="BRC_B32")
                                v_scale = T.simd.vdup(T.float32(scale), "float32")

                                pk_e, pk_o = T.simd.vdintlv(
                                    T.simd.vld(projection_ub[t, h_off]),
                                    T.simd.vld(projection_ub[t, h_off + 64]),
                                )
                                pq_e, pq_o = T.simd.vdintlv(
                                    T.simd.vld(projection_ub[_PROBE_CAPACITY + t, h_off]),
                                    T.simd.vld(projection_ub[_PROBE_CAPACITY + t, h_off + 64]),
                                )
                                acc = T.simd.alloc_local((4,), "float32")
                                acc[0] = T.simd.vmul(cum_v, pk_e)
                                acc[1] = T.simd.vmul(cum_v, pk_o)
                                acc[2] = T.simd.vmul(cum_v, pq_e)
                                acc[3] = T.simd.vmul(cum_v, pq_o)

                                for j in range(t):
                                    g_jt = T.simd.vld(gram_ub[j, t], dist="BRC_B32")
                                    g_jq = T.simd.vld(gram_ub[j, _PROBE_CAPACITY + t], dist="BRC_B32")
                                    uwe = T.simd.vmul(T.simd.vld(uw_ub[j, 0]), decay_v)
                                    uwo = T.simd.vmul(T.simd.vld(uw_ub[j, 64]), decay_v)
                                    T.simd.vsts(uw_ub[j, 0], uwe)
                                    T.simd.vsts(uw_ub[j, 64], uwo)
                                    acc[0] = T.simd.vadd(acc[0], T.simd.vmul(uwe, g_jt))
                                    acc[1] = T.simd.vadd(acc[1], T.simd.vmul(uwo, g_jt))
                                    acc[2] = T.simd.vadd(acc[2], T.simd.vmul(uwe, g_jq))
                                    acc[3] = T.simd.vadd(acc[3], T.simd.vmul(uwo, g_jq))

                                v_pack = T.simd.vld(v_ub[t, 0])
                                v_e = T.simd.vcvt(v_pack, "float32", part=0)
                                v_o = T.simd.vcvt(v_pack, "float32", part=1)

                                corr_e = T.simd.vmul(T.simd.vsub(v_e, T.simd.vmul(acc[0], kinv_v)), beta_v)
                                corr_o = T.simd.vmul(T.simd.vsub(v_o, T.simd.vmul(acc[1], kinv_v)), beta_v)
                                cur_uwe = T.simd.vmul(corr_e, kinv_v)
                                cur_uwo = T.simd.vmul(corr_o, kinv_v)
                                if t < L - 1:
                                    T.simd.vsts(uw_ub[t, 0], cur_uwe)
                                    T.simd.vsts(uw_ub[t, 64], cur_uwo)

                                g_tq = T.simd.vld(gram_ub[t, _PROBE_CAPACITY + t], dist="BRC_B32")
                                out_scale = T.simd.vmul(qinv_v, v_scale)
                                out_e = T.simd.vmul(T.simd.vadd(acc[2], T.simd.vmul(cur_uwe, g_tq)), out_scale)
                                out_o = T.simd.vmul(T.simd.vadd(acc[3], T.simd.vmul(cur_uwo, g_tq)), out_scale)

                                o_eb = T.reinterpret("uint16x128", T.simd.vcvt(out_e, "bfloat16", part=0))
                                o_ob = T.reinterpret("uint16x128", T.simd.vcvt(out_o, "bfloat16", part=1))
                                T.simd.vsts(
                                    out_ub[t, 0],
                                    T.reinterpret("bfloat16x128", T.simd.vor(o_eb, o_ob)),  # codespell:ignore vor
                                    dist="NORM_B16",
                                )

                                c_lo, c_hi = T.simd.vintlv(corr_e, corr_o)
                                T.simd.vsts(replay_ub[t, 0], c_lo)
                                T.simd.vsts(replay_ub[t, 64], c_hi)

                                k_pack = T.simd.vld(k_ub[t, 0])
                                nk_e = T.simd.vmul(T.simd.vcvt(k_pack, "float32", part=0), kinv_v)
                                nk_o = T.simd.vmul(T.simd.vcvt(k_pack, "float32", part=1), kinv_v)
                                k_lo, k_hi = T.simd.vintlv(nk_e, nk_o)
                                T.simd.vsts(replay_ub[t, REPLAY_KEY_OFFSET], k_lo)
                                T.simd.vsts(replay_ub[t, REPLAY_KEY_OFFSET + 64], k_hi)

                        if odd_ratio:
                            if h_raw < ratio:
                                if full_win:
                                    T.copy(out_ub[0:L, 0:HEAD_DIM], Out[begin : begin + L, h, 0:HEAD_DIM])
                                    T.copy(replay_ub[0:L, 0:REPLAY_DIM], R[page, h, 0:L, 0:REPLAY_DIM])
                                else:
                                    for t in T.serial(span_len):
                                        T.copy(out_ub[t, 0:HEAD_DIM], Out[begin + t, h, 0:HEAD_DIM])
                                        T.copy(replay_ub[t, 0:REPLAY_DIM], R[page, h, t, 0:REPLAY_DIM])
                        else:
                            if full_win:
                                T.copy(out_ub[0:L, 0:HEAD_DIM], Out[begin : begin + L, h, 0:HEAD_DIM])
                                T.copy(replay_ub[0:L, 0:REPLAY_DIM], R[page, h, 0:L, 0:REPLAY_DIM])
                            else:
                                for t in T.serial(span_len):
                                    T.copy(out_ub[t, 0:HEAD_DIM], Out[begin + t, h, 0:HEAD_DIM])
                                    T.copy(replay_ub[t, 0:REPLAY_DIM], R[page, h, t, 0:REPLAY_DIM])
                elif active_task and begin < end:
                    with T.SimdVF():
                        z = T.simd.vdup(T.float32(0.0), "float32")
                        zb = T.reinterpret("bfloat16x128", T.simd.vcvt(z, "bfloat16", part=0))
                        T.simd.vsts(out_ub[0, 0], zb, dist="NORM_B16")
                    for r_local in range(max_heads_per_sid):
                        h_raw = sid + _SUBCORES * r_local
                        if odd_ratio:
                            if h_raw < ratio:
                                h = head * ratio + T.min(h_raw, ratio - 1)
                                for t in T.serial(span_len):
                                    T.copy(out_ub[0, 0:HEAD_DIM], Out[begin + t, h, 0:HEAD_DIM])
                        else:
                            h = head * ratio + h_raw
                            for t in T.serial(span_len):
                                T.copy(out_ub[0, 0:HEAD_DIM], Out[begin + t, h, 0:HEAD_DIM])

    return gdn_recoverssm_verify_chunked_simd


class SimdChunkedVerifyJitKernel(_GDNTileLangJitKernel[ChunkedVerifyKey]):
    """AscendTileLangJitKernel wrapper for chunked verify using a fused Cube/SIMD+DMA kernel."""

    def _build_jit(self) -> Any:
        return _make_simd_chunked_verify_jit()

    def warmup_inputs(self, compile_key: ChunkedVerifyKey) -> dict[str, Any]:
        return {
            "compile_key": compile_key,
            "tensors": (
                make_tilelang_warmup_tensor(torch.float32, compile_key.hv),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hv, strides=compile_key.ga_strides),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hv, strides=compile_key.gb_strides),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.hv),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hk, HEAD_DIM, strides=compile_key.qs_strides),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hk, HEAD_DIM, strides=compile_key.ks_strides),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hv, HEAD_DIM, strides=compile_key.vs_strides),
                make_tilelang_warmup_tensor(torch.bfloat16, HEAD_DIM, HEAD_DIM),
                make_tilelang_warmup_tensor(torch.float32, 2, compile_key.hv, compile_key.window, REPLAY_DIM, strides=compile_key.rs_strides),
                make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.off_dtype), WARMUP_ELEMENTS),
                make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.ids_dtype), WARMUP_ELEMENTS),
                make_tilelang_warmup_tensor(torch.bfloat16, compile_key.window, compile_key.hv, HEAD_DIM, strides=compile_key.out_strides),
            ),
            "rows": 1,
            "pages": 2,
        }

    @kernel_launcher
    def __call__(
        self, compile_key: ChunkedVerifyKey, tensors: tuple[Any, ...], rows: int, pages: int
    ) -> tuple[tuple[()], tuple[Any, ...], Mapping[str, Any]]:
        return (), (*tensors, rows, pages), {"key": compile_key}


class ChunkedVerifyJitKernel(_GDNTileLangJitKernel[ChunkedVerifyKey]):
    """AscendTileLangJitKernel wrapper for chunked verify using a fused Cube/SIMT kernel."""

    def __init__(self) -> None:
        super().__init__()
        self._simd = SimdChunkedVerifyJitKernel()

    def register_warmup(self, keys: Any) -> None:
        simd_keys = [k for k in keys if _can_use_simd_verify(k)]
        simt_keys = [k for k in keys if not _can_use_simd_verify(k)]
        if simd_keys:
            self._simd.register_warmup(simd_keys)
        if simt_keys:
            super().register_warmup(simt_keys)

    def _build_jit(self) -> Any:
        return _make_chunked_verify_jit()

    def warmup_inputs(self, compile_key: ChunkedVerifyKey) -> dict[str, Any]:
        return {
            "compile_key": compile_key,
            "tensors": (
                make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.al_dtype), compile_key.hv),
                make_tilelang_warmup_tensor(torch.bfloat16, WARMUP_ELEMENTS),
                make_tilelang_warmup_tensor(torch.bfloat16, WARMUP_ELEMENTS),
                make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.bias_dtype), compile_key.hv),
                make_tilelang_warmup_tensor(
                    torch.bfloat16, compile_key.window, compile_key.hk, HEAD_DIM, strides=compile_key.qs_strides
                ),
                make_tilelang_warmup_tensor(
                    torch.bfloat16, compile_key.window, compile_key.hk, HEAD_DIM, strides=compile_key.ks_strides
                ),
                make_tilelang_warmup_tensor(torch.bfloat16, WARMUP_ELEMENTS),
                make_tilelang_warmup_tensor(torch.bfloat16, HEAD_DIM, HEAD_DIM),
                make_tilelang_warmup_tensor(torch.float32, WARMUP_ELEMENTS),
                make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.off_dtype), WARMUP_ELEMENTS),
                make_tilelang_warmup_tensor(torch_dtype_from_name(compile_key.ids_dtype), WARMUP_ELEMENTS),
                make_tilelang_warmup_tensor(torch.bfloat16, WARMUP_ELEMENTS),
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
        a.reshape(tokens, hv),
        b.reshape(tokens, hv),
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
    # Each subcore uses four K and four Q slots in the 16-row Cube operand.
    # Each of 256 vector threads owns one of 64 rows per value head.
    if (
        not 2 <= window <= _PROBE_CAPACITY
        or state_dtype != "bfloat16"
        or heads_per_key > _VECTOR_THREADS // _VALUE_ROWS_PER_SID
    ):
        return False
    # The kernel addresses a page in 128-element rows and packs heads densely.
    page, head, value, key = checkpoint_stride
    return (
        page % HEAD_DIM == 0
        and (head, value, key) == (HEAD_DIM * HEAD_DIM, HEAD_DIM, 1)
        and checkpoint_offset % _BF16_ALIGNMENT == 0
    )


def _aligned_qk(tensor: torch.Tensor) -> bool:
    # Cube copies contiguous BF16 rows with 32-byte aligned starts.
    _, token, head, dim = tensor.stride()
    return (
        dim == 1
        and token % _BF16_ALIGNMENT == 0
        and head % _BF16_ALIGNMENT == 0
        and tensor.storage_offset() % _BF16_ALIGNMENT == 0
    )


def can_use_chunked_verify(q: torch.Tensor, k: torch.Tensor, checkpoint: torch.Tensor, window: int) -> bool:
    """Check both the warmup layout and the actual Q/K views before launch."""
    if q.ndim != 4 or q.shape != k.shape or checkpoint.ndim != 4 or not q.shape[2]:
        return False
    return (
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
    )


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
    if not can_use_chunked_verify(q, k, inputs[7], window):
        raise ValueError("Unsupported Chunked Verify window, dtype or layout")

    if chunked_kernel is None:
        chunked_kernel = _default_chunked_kernel(device_index_for(out))
    al, ga, gb, bias, qs, ks, vs, ss0, rs, off, ids, os = desc
    chunked_key = ChunkedVerifyKey(
        al[2],
        bias[2],
        off[2],
        ids[2],
        al[1],
        ga[1],
        gb[1],
        bias[1],
        qs[1],
        ks[1],
        vs[1],
        ss0[1],
        rs[1],
        off[1],
        ids[1],
        os[1],
        hk,
        hv,
        window,
        cube_block_cap,
        normalize,
        scale,
        sp_beta,
        threshold,
    )
    if _can_use_simd_verify(chunked_key):
        simd_tensors = (
            inputs[0],
            inputs[1],
            inputs[2],
            inputs[3],
            inputs[4],
            inputs[5],
            inputs[6],
            flatten_strided(inputs[7]).reshape(-1, HEAD_DIM),
            inputs[8],
            inputs[9],
            inputs[10],
            inputs[11],
        )
        chunked_kernel._simd(chunked_key, simd_tensors, rows, pages)
        return out
    # Keep Q and K strided for Cube. Flatten the page pool without copying padding.
    tensors = tuple(t if i in (4, 5) else flatten_strided(t) for i, t in enumerate(inputs))
    chunked_kernel(chunked_key, (*tensors[:7], tensors[7].reshape(-1, HEAD_DIM), *tensors[8:]), rows, pages)
    return out
