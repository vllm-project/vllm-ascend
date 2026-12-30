# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# TileLang uses tensor constructors as PrimFunc parameter annotations.
# mypy: disable-error-code=valid-type
"""CANN prepare and direct-state chunk64 KDA recurrence on Ascend A5."""

from collections.abc import Callable
from functools import cache
from math import log
from typing import NamedTuple

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher
from vllm.utils.math_utils import cdiv

from vllm_ascend.ops.kda import KDA_CHUNK_SIZE
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.ops.tilelang.kda.prefill_policy import (
    KDA_PREFILL_HEAD_DIM as _HEAD_DIM,
)
from vllm_ascend.ops.tilelang.kda.prefill_policy import (
    has_kda_prefill_state_layout,
    resolve_kda_prefill_offsets,
)

_VALUE_TILE = 32
_MEDIUM_VALUE_TILE = 64
_SMALL_HEAD_THRESHOLD = 4
_MEDIUM_HEAD_COUNT = 16
_DOMINANT_CHUNK_FRACTION = 0.8
_STATE_ALIGNMENT_BYTES = 32
_SIMD_WIDTH = KDA_CHUNK_SIZE
_VECTOR_SUBCORES = 2
_FIXPIPE_UNIT_FLAG = 3


class _RecurrenceKey(NamedTuple):
    heads: int
    cores: int
    value_tile: int
    state_stride: int
    state_dtype: str


def _state_type(dtype: torch.dtype, stride: int | None, heads: int) -> str | None:
    if (
        dtype not in (torch.float32, torch.bfloat16)
        or stride is None
        or stride < heads * _HEAD_DIM * _HEAD_DIM
        or stride * dtype.itemsize % _STATE_ALIGNMENT_BYTES
    ):
        return None
    return "bfloat16" if dtype == torch.bfloat16 else "float32"


def _direct_value_tile(heads: int, cores: int) -> int:
    if heads <= _SMALL_HEAD_THRESHOLD:
        value_tile = _VALUE_TILE
    elif heads <= _MEDIUM_HEAD_COUNT:
        value_tile = _MEDIUM_VALUE_TILE
    else:
        return _HEAD_DIM
    jobs = heads * (_HEAD_DIM // value_tile)
    if jobs // 2 <= cores < jobs:
        return value_tile * 2
    return value_tile


@cache
def _recurrence_jit():
    import tilelang
    import tilelang.ascend.language as T

    @tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True},
    )
    def _recurrence(HEADS: int, CORES: int, VALUE_TILE: int, STATE_STRIDE: int, STATE_DTYPE: str):
        bf16_cache = STATE_DTYPE == "bfloat16"
        state_pages = T.dynamic("state_pages")
        tokens = T.dynamic("tokens")
        sequences = T.dynamic("sequences")
        chunk_size, dim = KDA_CHUNK_SIZE, _HEAD_DIM
        simd_width = _SIMD_WIDTH
        tail_rows = chunk_size // _VECTOR_SUBCORES
        half = VALUE_TILE // _VECTOR_SUBCORES
        value_tiles = dim // VALUE_TILE
        width = HEADS * dim
        ln2 = log(2)
        vector_tile = (chunk_size, half)
        cube_tile = (chunk_size, VALUE_TILE)

        @T.macro
        def stage_tail(source, scratch, target, head, start, rows, cols):
            # An empty AIV slice loads the last live row and clears it below, keeping the DMA nonempty.
            copy_rows = T.max(rows, 1)
            T.copy(source[head, start : start + copy_rows, :], scratch[:copy_rows, :])
            with T.SimdVF():
                zero = T.simd.vcvt(T.simd.vdup(T.float32(0), "float32"), "bfloat16", sat=False)
                for i in T.Serial(rows, tail_rows):
                    for j in T.Unroll(cols // simd_width):
                        T.simd.vsts(scratch[i, j * simd_width], zero, dist="PK_B32", extent=simd_width)
            T.dual_copy(scratch[:tail_rows, :], target)

        @T.macro
        def cast_state(state, state_bf16, rounding):
            with T.SimdVF():
                for i in T.Serial(half):
                    for j in T.Unroll(dim // simd_width):
                        x = T.simd.vld(state[i, j * simd_width])
                        T.simd.vsts(
                            state_bf16[i, j * simd_width],
                            T.simd.vcvt(x, "bfloat16", round=rounding, sat=False),
                            dist="PK_B32",
                            extent=simd_width,
                        )

        @T.macro
        def project_state(
            state_bf16_l1,
            log_decay,
            decay,
            state_projection_rhs,
            projection_rhs_l0,
            state_l0,
            projection,
        ):
            T.copy(state_projection_rhs, projection_rhs_l0)
            with T.SimdVF():
                for j in T.Unroll(dim // simd_width):
                    x = T.simd.vmuls(T.simd.vld(log_decay[j * simd_width]), T.float32(ln2))
                    T.simd.vsts(decay[j * simd_width], T.simd.vexp(x, precision="ftz_true"))

            T.copy(state_bf16_l1, state_l0)
            T.gemm(
                projection_rhs_l0,
                state_l0,
                projection,
                transpose_B=True,
                clear_accum=True,
                unit_flag_ctrl=_FIXPIPE_UNIT_FLAG,
            )

        @T.macro
        def recurrence_step(
            state,
            state_bf16,
            state_l0,
            projection,
            u,
            decay,
            qg,
            qg_l0,
            aqk,
            aqk_l0,
            update_rhs,
            update_rhs_l0,
            correction_l1,
            correction_l0,
            correction_b,
            output_acc,
            update,
            updated,
            vector_fp32,
            vector_bf16,
        ):
            T.dual_copy(projection, vector_fp32, unit_flag_ctrl=_FIXPIPE_UNIT_FLAG)
            T.copy(qg, qg_l0)
            T.gemm(qg_l0, state_l0, output_acc, transpose_B=True, clear_accum=True)
            T.copy(update_rhs, update_rhs_l0)
            T.copy(aqk, aqk_l0)
            with T.SimdVF():
                for i in T.Serial(half):
                    tile_row = i * simd_width // half
                    tile_col = i * simd_width % half
                    x = T.simd.vcvt(T.simd.vld(u[tile_row, tile_col], dist="UNPK_B16"), "float32")
                    delta = T.simd.vsub(x, T.simd.vld(vector_fp32[tile_row, tile_col]))
                    T.simd.vsts(
                        vector_bf16[tile_row, tile_col],
                        T.simd.vcvt(delta, "bfloat16", round="ROUND_A", sat=False),
                        dist="PK_B32",
                        extent=simd_width,
                    )

            T.dual_copy(vector_bf16, correction_l1)
            T.copy(correction_l1, correction_l0)
            T.copy(correction_l1, correction_b)
            T.gemm(
                correction_l0,
                update_rhs_l0,
                update,
                transpose_A=True,
                clear_accum=True,
                unit_flag_ctrl=_FIXPIPE_UNIT_FLAG,
            )
            T.gemm(aqk_l0, correction_b, output_acc, clear_accum=False, unit_flag_ctrl=_FIXPIPE_UNIT_FLAG)
            T.dual_copy(update, updated, unit_flag_ctrl=_FIXPIPE_UNIT_FLAG)
            with T.SimdVF():
                for i in T.Serial(half):
                    for j in T.Unroll(dim // simd_width):
                        x = T.simd.vld(state[i, j * simd_width])
                        d = T.simd.vld(decay[j * simd_width])
                        add = T.simd.vld(updated[i, j * simd_width])
                        # Keep the FP32 recurrence and build the next Cube operand from the same register.
                        next_state = T.simd.vadd(T.simd.vmul(x, d), add)
                        T.simd.vsts(state[i, j * simd_width], next_state)
                        T.simd.vsts(
                            state_bf16[i, j * simd_width],
                            T.simd.vcvt(next_state, "bfloat16", round="ROUND_A", sat=False),
                            dist="PK_B32",
                            extent=simd_width,
                        )

        @T.prim_func
        def kda_chunk64_prefill_recurrence(
            W_batch: T.Tensor((1, HEADS, tokens, dim), "bfloat16"),
            U_batch: T.Tensor((1, HEADS, tokens, dim), "bfloat16"),
            KG_batch: T.Tensor((1, HEADS, tokens, dim), "bfloat16"),
            QG_batch: T.Tensor((1, HEADS, tokens, dim), "bfloat16"),
            G_batch: T.Tensor((1, HEADS, tokens, dim), "float32"),
            AQK_batch: T.Tensor((1, HEADS, tokens, chunk_size), "bfloat16"),
            Cache: T.StridedTensor((state_pages, width, dim), (STATE_STRIDE, dim, 1), STATE_DTYPE),
            CuTokens: T.Tensor((sequences + 1,), "int32"),
            Slots: T.Tensor((sequences,), "int32"),
            HasState: T.Tensor((sequences,), "bool"),
            Out_batch: T.Tensor((1, tokens, HEADS, dim), "bfloat16"),
        ):
            W = T.view(W_batch, (HEADS, tokens, dim))
            U = T.view(U_batch, (HEADS, tokens, dim))
            KG = T.view(KG_batch, (HEADS, tokens, dim))
            QG = T.view(QG_batch, (HEADS, tokens, dim))
            G = T.view(G_batch, (HEADS, tokens, dim))
            AQK = T.view(AQK_batch, (HEADS, tokens, chunk_size))
            Out = T.view(Out_batch, (tokens, HEADS, dim))

            with T.MixedKernel(CORES, sids=_VECTOR_SUBCORES) as (core, sid):
                state = T.alloc_shared((half, dim), "float32")
                # Reuse the BF16 state buffer to stage the tail operands at their full row width.
                state_bf16 = T.alloc_shared((max(half, tail_rows), dim), "bfloat16")
                state_bf16_l1 = T.alloc_l1((VALUE_TILE, dim), "bfloat16")
                u = T.alloc_shared(vector_tile, "bfloat16")
                # The correction consumes the projection before the output is copied back.
                vector_fp32 = T.alloc_shared(vector_tile, "float32")
                vector_bf16 = T.alloc_shared(vector_tile, "bfloat16")
                correction_l1 = T.alloc_l1(cube_tile, "bfloat16")
                state_projection_rhs = T.alloc_l1((chunk_size, dim), "bfloat16")
                update_rhs = T.alloc_l1((chunk_size, dim), "bfloat16")
                # UB-to-L1 ND-to-NZ copies require full contiguous source rows.
                tail_aqk = T.alloc_shared((tail_rows, chunk_size), "bfloat16")
                state_l0 = T.alloc_l0b((VALUE_TILE, dim), "bfloat16")
                projection_rhs_l0 = T.alloc_l0a((chunk_size, dim), "bfloat16")
                correction_l0 = T.alloc_l0a(cube_tile, "bfloat16")
                correction_b = T.alloc_l0b(cube_tile, "bfloat16")
                update_rhs_l0 = T.alloc_l0b((chunk_size, dim), "bfloat16")
                projection = T.alloc_l0c(cube_tile, "float32")
                update = T.alloc_l0c((VALUE_TILE, dim), "float32")
                updated = T.alloc_shared((half, dim), "float32")
                qg = T.alloc_l1((chunk_size, dim), "bfloat16")
                aqk = T.alloc_l1((chunk_size, chunk_size), "bfloat16")
                qg_l0 = T.alloc_l0a((chunk_size, dim), "bfloat16")
                aqk_l0 = T.alloc_l0a((chunk_size, chunk_size), "bfloat16")
                output_acc = T.alloc_l0c(cube_tile, "float32")
                log_decay = T.alloc_shared((dim,), "float32")
                decay = T.alloc_shared((dim,), "float32")

                jobs = sequences * HEADS * value_tiles
                for iteration in T.Serial(T.ceildiv(jobs, CORES)):
                    job = core + iteration * CORES
                    if job < jobs:
                        sequence = job // (HEADS * value_tiles)
                        head = (job // value_tiles) % HEADS
                        value_offset = (job % value_tiles) * VALUE_TILE
                        state_row = head * dim + value_offset
                        value_start = value_offset + sid * half
                        page = Slots[sequence]
                        token_start = CuTokens[sequence]
                        token_end = CuTokens[sequence + 1]
                        T.assume(token_start >= 0 and token_end > token_start and token_end <= tokens)
                        valid_page = page > 0 and page < state_pages
                        if valid_page and HasState[sequence]:
                            if bf16_cache:
                                T.dual_copy(Cache[page, state_row : state_row + VALUE_TILE, :], state_bf16[:half, :])
                                with T.SimdVF():
                                    for i in T.Serial(half):
                                        for j in T.Unroll(dim // simd_width):
                                            value = T.simd.vld(state_bf16[i, j * simd_width], dist="UNPK_B16")
                                            T.simd.vsts(state[i, j * simd_width], T.simd.vcvt(value, "float32"))
                            else:
                                T.dual_copy(Cache[page, state_row : state_row + VALUE_TILE, :], state)
                                cast_state(state, state_bf16, "ROUND_A")
                        else:
                            with T.SimdVF():
                                zero = T.simd.vdup(T.float32(0), "float32")
                                zero_bf16 = T.simd.vcvt(zero, "bfloat16", sat=False)
                                for i in T.Serial(half):
                                    for j in T.Unroll(dim // simd_width):
                                        T.simd.vsts(state[i, j * simd_width], zero)
                                        T.simd.vsts(
                                            state_bf16[i, j * simd_width],
                                            zero_bf16,
                                            dist="PK_B32",
                                            extent=simd_width,
                                        )
                        # Keep the chunk loop outside the page guard so TileLang can schedule cross-iteration flags.
                        seq_len = T.if_then_else(valid_page, token_end - token_start, 0)
                        full_chunks = seq_len // chunk_size
                        tail = seq_len - full_chunks * chunk_size
                        for c in T.Serial(full_chunks):
                            row = token_start + c * chunk_size
                            T.assume(row >= token_start and row + chunk_size <= token_end)
                            T.copy(U[head, row : row + chunk_size, value_start : value_start + half], u)
                            T.copy(G[head, row + chunk_size - 1, :], log_decay)
                            T.copy(W[head, row : row + chunk_size, :], state_projection_rhs)
                            T.copy(QG[head, row : row + chunk_size, :], qg)
                            T.dual_copy(state_bf16[:half, :], state_bf16_l1)
                            project_state(
                                state_bf16_l1,
                                log_decay,
                                decay,
                                state_projection_rhs,
                                projection_rhs_l0,
                                state_l0,
                                projection,
                            )
                            T.copy(KG[head, row : row + chunk_size, :], update_rhs)
                            T.copy(AQK[head, row : row + chunk_size, :], aqk)
                            recurrence_step(
                                state,
                                state_bf16,
                                state_l0,
                                projection,
                                u,
                                decay,
                                qg,
                                qg_l0,
                                aqk,
                                aqk_l0,
                                update_rhs,
                                update_rhs_l0,
                                correction_l1,
                                correction_l0,
                                correction_b,
                                output_acc,
                                update,
                                updated,
                                vector_fp32,
                                vector_bf16,
                            )
                            T.copy(
                                output_acc,
                                Out[row : row + chunk_size, head, value_offset : value_offset + VALUE_TILE],
                                unit_flag_ctrl=_FIXPIPE_UNIT_FLAG,
                            )

                        if tail > 0:
                            row = token_start + full_chunks * chunk_size
                            T.assume(row >= token_start and tail < chunk_size and row + tail <= tokens)
                            with T.SimdVF():
                                zero = T.simd.vcvt(T.simd.vdup(T.float32(0), "float32"), "bfloat16", sat=False)
                                for i in T.Serial(half):
                                    T.simd.vsts(
                                        u[i * simd_width // half, i * simd_width % half],
                                        zero,
                                        dist="PK_B32",
                                        extent=simd_width,
                                    )
                            T.copy(U[head, row : row + tail, value_start : value_start + half], u[:tail, :])
                            T.copy(G[head, token_end - 1, :], log_decay)
                            tail_start = sid * tail_rows
                            tail_row = row + T.min(tail_start, tail - 1)
                            tail_live = T.min(T.max(tail - tail_start, 0), tail_rows)
                            T.dual_copy(state_bf16[:half, :], state_bf16_l1)
                            stage_tail(W, state_bf16, state_projection_rhs, head, tail_row, tail_live, dim)
                            stage_tail(QG, state_bf16, qg, head, tail_row, tail_live, dim)
                            project_state(
                                state_bf16_l1,
                                log_decay,
                                decay,
                                state_projection_rhs,
                                projection_rhs_l0,
                                state_l0,
                                projection,
                            )
                            stage_tail(KG, state_bf16, update_rhs, head, tail_row, tail_live, dim)
                            stage_tail(AQK, tail_aqk, aqk, head, tail_row, tail_live, chunk_size)
                            recurrence_step(
                                state,
                                state_bf16,
                                state_l0,
                                projection,
                                u,
                                decay,
                                qg,
                                qg_l0,
                                aqk,
                                aqk_l0,
                                update_rhs,
                                update_rhs_l0,
                                correction_l1,
                                correction_l0,
                                correction_b,
                                output_acc,
                                update,
                                updated,
                                vector_fp32,
                                vector_bf16,
                            )
                            T.dual_copy(output_acc, vector_fp32, unit_flag_ctrl=_FIXPIPE_UNIT_FLAG)
                            with T.SimdVF():
                                for i in T.Serial(half):
                                    tile_row = i * simd_width // half
                                    tile_col = i * simd_width % half
                                    z = T.simd.vld(vector_fp32[tile_row, tile_col])
                                    T.simd.vsts(
                                        vector_bf16[tile_row, tile_col],
                                        T.simd.vcvt(z, "bfloat16"),
                                        dist="PK_B32",
                                        extent=simd_width,
                                    )
                            T.copy(vector_bf16[:tail, :], Out[row : row + tail, head, value_start : value_start + half])
                        if valid_page:
                            if bf16_cache:
                                # Cache writes use round-to-nearest-even, unlike the Cube projection.
                                cast_state(state, state_bf16, "ROUND_R")
                                T.dual_copy(state_bf16[:half, :], Cache[page, state_row : state_row + VALUE_TILE, :])
                            else:
                                T.dual_copy(state, Cache[page, state_row : state_row + VALUE_TILE, :])
                        else:
                            with T.SimdVF():
                                zero = T.simd.vcvt(T.simd.vdup(T.float32(0), "float32"), "bfloat16", sat=False)
                                for i in T.Serial(half):
                                    T.simd.vsts(
                                        u[i * simd_width // half, i * simd_width % half],
                                        zero,
                                        dist="PK_B32",
                                        extent=simd_width,
                                    )
                            for c in T.Serial(T.ceildiv(token_end - token_start, chunk_size)):
                                row = token_start + c * chunk_size
                                live = T.min(chunk_size, token_end - row)
                                T.copy(u[:live, :], Out[row : row + live, head, value_start : value_start + half])

        return kda_chunk64_prefill_recurrence

    return _recurrence


def _is_device_vector(tensor, *, device, dtype, size):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.dim() == 1
        and tensor.numel() == size
        and tensor.is_contiguous()
    )


@cache
def _prepare_kernel():
    from fla_npu.ops.ascendc import npu_chunk_kda_fwd_prepare

    return npu_chunk_kda_fwd_prepare


def _prepare_with_cann(q, k, v, raw_gate, beta, a_log, dt_bias, lower_bound, cu_seqlens_host, chunk_indices_host):
    single_request = len(cu_seqlens_host) == 2
    g, aqk, _, w, u, _, kg, qg_scaled, *_ = _prepare_kernel()(
        q,
        k,
        v,
        raw_gate,
        beta,
        q.shape[-1] ** -0.5,
        KDA_CHUNK_SIZE,
        layout="BSND",
        cu_seqlens=None if single_request else cu_seqlens_host,
        chunk_indices=None if single_request else chunk_indices_host,
        safe_gate=True,
        lower_bound=lower_bound,
        use_gate_in_kernel=True,
        A_log=a_log.reshape(-1),
        dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        backward_mode="none",
    )
    return w, u, kg, qg_scaled, g, aqk


class ChunkKdaPrefill(AscendTileLangJitKernel[_RecurrenceKey]):
    """Run the CANN prepare and the precompiled TileLang KDA recurrence."""

    CompileKey = _RecurrenceKey

    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device
        self._device_index = device.index
        self.cores = getattr(torch.npu.get_device_properties(device), "cube_core_num", 0) if device.type == "npu" else 0

    def dispatch(
        self, *, heads: int, cores: int, state_stride: int, state_dtype: str, prefer_full_tile: bool
    ) -> _RecurrenceKey:
        return self.CompileKey(
            heads=heads,
            cores=cores,
            value_tile=_HEAD_DIM if prefer_full_tile else _direct_value_tile(heads, cores),
            state_stride=state_stride,
            state_dtype=state_dtype,
        )

    def get_warmup_keys(self, *, heads: int, cores: int, state_stride: int, state_dtype: str) -> list[_RecurrenceKey]:
        return self._trace_dispatch(self.dispatch)(
            heads=heads, cores=cores, state_stride=state_stride, state_dtype=state_dtype, prefer_full_tile=(False, True)
        )

    def warmup_inputs(self, compile_key: _RecurrenceKey) -> dict[str, _RecurrenceKey]:
        return {"key": compile_key}

    def kernel(self):
        return _recurrence_jit()

    @kernel_launcher
    def __call__(self, key: _RecurrenceKey):
        return (), key

    def _warmed_recurrence(self, key: _RecurrenceKey):
        return self(key) if self.is_jit_cached(self.kernel(), key) else None

    def prefill(
        self,
        q,
        k,
        v,
        raw_gate,
        beta,
        cache,
        state_indices,
        has_initial_state,
        a_log,
        dt_bias,
        lower_bound,
        output_buffer=None,
        *,
        cu_seqlens_host,
        chunk_indices_host: tuple[int, ...],
        cu_tokens,
    ):
        """Prepare operands for warmed direct-state recurrence, or return ``None`` on a miss."""
        batch, tokens, heads, dim = q.shape
        offsets = resolve_kda_prefill_offsets(tokens, heads, dim, cu_seqlens_host)
        cores = self.cores
        if (
            batch != 1
            or offsets is None
            or q.device != self.device
            or cores <= 0
            or q.dtype != k.dtype
            or q.dtype != v.dtype
            or raw_gate.dtype != q.dtype
            or beta.dtype != q.dtype
            or a_log.dtype != torch.float32
            or dt_bias.dtype != torch.float32
            or a_log.numel() != heads
            or dt_bias.numel() != heads * dim
            or not dt_bias.is_contiguous()
            or q.dtype != torch.bfloat16
            or q.shape != k.shape
            or q.shape != v.shape
            or raw_gate.shape != q.shape
            or beta.shape != q.shape[:-1]
            or any(x.device != q.device for x in (k, v, raw_gate, beta, cache, a_log, dt_bias))
            or not has_kda_prefill_state_layout(cache, heads, dim)
            or lower_bound is None
        ):
            return None

        cu_seqlens_host = offsets.starts
        state_stride = cache.stride(0)
        state_dtype = _state_type(cache.dtype, state_stride, heads)
        if state_dtype is None:
            return None
        sequences = len(cu_seqlens_host) - 1
        dispatch_inputs = dict(heads=heads, cores=cores, state_stride=state_stride, state_dtype=state_dtype)
        # Prefer the narrower tile only while the batch fits in one wave.
        value_tile = _direct_value_tile(heads, cores)
        prefer_full_tile = sequences * heads * (_HEAD_DIM // value_tile) > cores
        if prefer_full_tile and value_tile < _HEAD_DIM:
            num_chunks = len(chunk_indices_host) // 2
            longest_chunks = cdiv(offsets.max_length, KDA_CHUNK_SIZE)
            prefer_full_tile = longest_chunks < num_chunks * _DOMINANT_CHUNK_FRACTION
        key = self.dispatch(**dispatch_inputs, prefer_full_tile=prefer_full_tile)
        recurrence = self._warmed_recurrence(key)
        if recurrence is None and prefer_full_tile and value_tile < _HEAD_DIM:
            default_key = self.dispatch(**dispatch_inputs, prefer_full_tile=False)
            recurrence = self._warmed_recurrence(default_key)
        if recurrence is None:
            return None

        if not (
            _is_device_vector(cu_tokens, device=q.device, dtype=torch.int32, size=sequences + 1)
            and _is_device_vector(state_indices, device=q.device, dtype=torch.int32, size=sequences)
            and _is_device_vector(has_initial_state, device=q.device, dtype=torch.bool, size=sequences)
        ):
            return None

        w, u, kg, qg, g, aqk = _prepare_with_cann(
            q, k, v, raw_gate, beta, a_log, dt_bias, lower_bound, cu_seqlens_host, chunk_indices_host
        )
        out = output_buffer
        if (
            out is None
            or out.shape != v.shape
            or out.dtype != v.dtype
            or out.device != v.device
            or not out.is_contiguous()
        ):
            out = v.new_empty(v.shape)
        recurrence(
            w,
            u,
            kg,
            qg,
            g,
            aqk,
            cache.view(-1, heads * dim, dim),
            cu_tokens,
            state_indices,
            has_initial_state,
            out,
        )
        return out


@cache
def _prefill_for_device(device: torch.device) -> ChunkKdaPrefill:
    return ChunkKdaPrefill(device)


def register_kda_prefill_warmup(
    device, heads, head_dim, state_stride, projected_dtype, state_dtype=torch.float32
) -> Callable | None:
    cache_type = _state_type(state_dtype, state_stride, heads)
    if (
        device.type != "npu"
        or head_dim != _HEAD_DIM
        or heads <= 0
        or cache_type is None
        or projected_dtype != torch.bfloat16
    ):
        return None
    _prepare_kernel()
    prefill = _prefill_for_device(device)
    if prefill.cores <= 0:
        return None
    prefill.register_warmup(heads=heads, cores=prefill.cores, state_stride=state_stride, state_dtype=cache_type)
    return prefill.prefill
