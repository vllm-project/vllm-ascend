# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CANN prepare and direct-state chunk64 KDA recurrence on Ascend A5."""

import fcntl
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from functools import cache, lru_cache
from hashlib import sha256
from math import log
from pathlib import Path
from typing import NamedTuple

import tilelang
import tilelang.ascend.language as T
import torch
from fla_npu.ops.ascendc import npu_chunk_kda_fwd_prepare
from tilelang.env import env as tilelang_env

from vllm_ascend.ops.kda import KDA_CHUNK_SIZE
from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel
from vllm_ascend.ops.tilelang.kda_prefill_policy import (
    KDA_PREFILL_HEAD_DIM as _HEAD_DIM,
)
from vllm_ascend.ops.tilelang.kda_prefill_policy import KDA_PREFILL_HEADS, use_tilelang_kda_direct_state

_VALUE_TILE = 32
_MEDIUM_VALUE_TILE = 64
_SMALL_HEAD_THRESHOLD = 8
_MEDIUM_HEAD_COUNT = 16
_STATE_STRIDE_ALIGNMENT = 8
_SIMD_WIDTH = KDA_CHUNK_SIZE
_VECTOR_SUBCORES = 2
_FIXPIPE_UNIT_FLAG = 3


class _RecurrenceKey(NamedTuple):
    heads: int
    value_tile: int
    state_stride: int


def _direct_value_tile(heads: int, cores: int) -> int:
    if heads <= _SMALL_HEAD_THRESHOLD:
        value_tile = _VALUE_TILE
    elif heads == _MEDIUM_HEAD_COUNT:
        value_tile = _MEDIUM_VALUE_TILE
    else:
        return _HEAD_DIM
    jobs = heads * (_HEAD_DIM // value_tile)
    if jobs // 2 <= cores < jobs:
        return value_tile * 2
    return value_tile


def _program(heads, cores, value_tile, *, state_stride):
    state_pages = T.dynamic("state_pages")
    tokens = T.dynamic("tokens")
    sequences = T.dynamic("sequences")
    chunk_size, dim = KDA_CHUNK_SIZE, _HEAD_DIM
    simd_width = _SIMD_WIDTH
    tail_rows = chunk_size // _VECTOR_SUBCORES
    half = value_tile // _VECTOR_SUBCORES
    value_tiles = dim // value_tile
    width = heads * dim
    ln2 = log(2)
    vector_tile = (chunk_size, half)
    cube_tile = (chunk_size, value_tile)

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
    def project_state(
        state,
        state_bf16,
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
            for i in T.Serial(half):
                for j in T.Unroll(dim // simd_width):
                    x = T.simd.vld(state[i, j * simd_width])
                    T.simd.vsts(
                        state_bf16[i, j * simd_width],
                        T.simd.vcvt(x, "bfloat16", round="ROUND_A", sat=False),
                        dist="PK_B32",
                        extent=simd_width,
                    )
            for j in T.Unroll(dim // simd_width):
                x = T.simd.vmuls(T.simd.vld(log_decay[j * simd_width]), T.float32(ln2))
                T.simd.vsts(decay[j * simd_width], T.simd.vexp(x, precision="ftz_true"))

        T.dual_copy(state_bf16[:half, :], state_bf16_l1)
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
        T.dual_copy(output_acc, vector_fp32, unit_flag_ctrl=_FIXPIPE_UNIT_FLAG)
        T.dual_copy(update, updated, unit_flag_ctrl=_FIXPIPE_UNIT_FLAG)
        with T.SimdVF():
            for i in T.Serial(half):
                for j in T.Unroll(dim // simd_width):
                    x = T.simd.vld(state[i, j * simd_width])
                    d = T.simd.vld(decay[j * simd_width])
                    add = T.simd.vld(updated[i, j * simd_width])
                    T.simd.vsts(state[i, j * simd_width], T.simd.vadd(T.simd.vmul(x, d), add))
                tile_row = i * simd_width // half
                tile_col = i * simd_width % half
                z = T.simd.vld(vector_fp32[tile_row, tile_col])
                T.simd.vsts(
                    vector_bf16[tile_row, tile_col],
                    T.simd.vcvt(z, "bfloat16"),
                    dist="PK_B32",
                    extent=simd_width,
                )

    @T.prim_func
    def kda_chunk64_prefill_recurrence(
        W_batch: T.Tensor((1, heads, tokens, dim), "bfloat16"),
        U_batch: T.Tensor((1, heads, tokens, dim), "bfloat16"),
        KG_batch: T.Tensor((1, heads, tokens, dim), "bfloat16"),
        QG_batch: T.Tensor((1, heads, tokens, dim), "bfloat16"),
        G_batch: T.Tensor((1, heads, tokens, dim), "float32"),
        AQK_batch: T.Tensor((1, heads, tokens, chunk_size), "bfloat16"),
        Cache: T.StridedTensor((state_pages, width, dim), (state_stride, dim, 1), "float32"),
        CuTokens: T.Tensor((sequences + 1,), "int32"),
        Slots: T.Tensor((sequences,), "int32"),
        HasState: T.Tensor((sequences,), "bool"),
        Out_batch: T.Tensor((1, tokens, heads, dim), "bfloat16"),
    ):
        W = T.view(W_batch, (heads, tokens, dim))
        U = T.view(U_batch, (heads, tokens, dim))
        KG = T.view(KG_batch, (heads, tokens, dim))
        QG = T.view(QG_batch, (heads, tokens, dim))
        G = T.view(G_batch, (heads, tokens, dim))
        AQK = T.view(AQK_batch, (heads, tokens, chunk_size))
        Out = T.view(Out_batch, (tokens, heads, dim))

        with T.MixedKernel(cores, sids=_VECTOR_SUBCORES) as (core, sid):
            state = T.alloc_shared((half, dim), "float32")
            # Reuse the BF16 state buffer to stage the tail operands at their full row width.
            state_bf16 = T.alloc_shared((max(half, tail_rows), dim), "bfloat16")
            state_bf16_l1 = T.alloc_l1((value_tile, dim), "bfloat16")
            u = T.alloc_shared(vector_tile, "bfloat16")
            # The correction consumes the projection before the output is copied back.
            vector_fp32 = T.alloc_shared(vector_tile, "float32")
            vector_bf16 = T.alloc_shared(vector_tile, "bfloat16")
            correction_l1 = T.alloc_l1(cube_tile, "bfloat16")
            state_projection_rhs = T.alloc_l1((chunk_size, dim), "bfloat16")
            update_rhs = T.alloc_l1((chunk_size, dim), "bfloat16")
            # UB-to-L1 ND-to-NZ copies require full contiguous source rows.
            tail_aqk = T.alloc_shared((tail_rows, chunk_size), "bfloat16")
            state_l0 = T.alloc_l0b((value_tile, dim), "bfloat16")
            projection_rhs_l0 = T.alloc_l0a((chunk_size, dim), "bfloat16")
            correction_l0 = T.alloc_l0a(cube_tile, "bfloat16")
            correction_b = T.alloc_l0b(cube_tile, "bfloat16")
            update_rhs_l0 = T.alloc_l0b((chunk_size, dim), "bfloat16")
            projection = T.alloc_l0c(cube_tile, "float32")
            update = T.alloc_l0c((value_tile, dim), "float32")
            updated = T.alloc_shared((half, dim), "float32")
            qg = T.alloc_l1((chunk_size, dim), "bfloat16")
            aqk = T.alloc_l1((chunk_size, chunk_size), "bfloat16")
            qg_l0 = T.alloc_l0a((chunk_size, dim), "bfloat16")
            aqk_l0 = T.alloc_l0a((chunk_size, chunk_size), "bfloat16")
            output_acc = T.alloc_l0c(cube_tile, "float32")
            log_decay = T.alloc_shared((dim,), "float32")
            decay = T.alloc_shared((dim,), "float32")

            jobs = sequences * heads * value_tiles
            for iteration in T.Serial(T.ceildiv(jobs, cores)):
                job = core + iteration * cores
                if job < jobs:
                    sequence = job // (heads * value_tiles)
                    head = (job // value_tiles) % heads
                    value_offset = (job % value_tiles) * value_tile
                    state_row = head * dim + value_offset
                    value_start = value_offset + sid * half
                    page = Slots[sequence]
                    T.assume(page >= 0 and page < state_pages)
                    if HasState[sequence]:
                        T.dual_copy(Cache[page, state_row : state_row + value_tile, :], state)
                    else:
                        with T.SimdVF():
                            zero = T.simd.vdup(T.float32(0), "float32")
                            for i in T.Serial(half):
                                for j in T.Unroll(dim // simd_width):
                                    T.simd.vsts(state[i, j * simd_width], zero)

                    token_start = CuTokens[sequence]
                    token_end = CuTokens[sequence + 1]
                    T.assume(token_start >= 0 and token_end > token_start and token_end <= tokens)
                    seq_len = token_end - token_start
                    full_chunks = seq_len // chunk_size
                    tail = seq_len - full_chunks * chunk_size
                    for c in T.Serial(full_chunks):
                        row = token_start + c * chunk_size
                        T.assume(row >= token_start and row + chunk_size <= token_end)
                        T.copy(U[head, row : row + chunk_size, value_start : value_start + half], u)
                        T.copy(G[head, row + chunk_size - 1, :], log_decay)
                        T.copy(W[head, row : row + chunk_size, :], state_projection_rhs)
                        T.copy(QG[head, row : row + chunk_size, :], qg)
                        project_state(
                            state,
                            state_bf16,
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
                        T.copy(vector_bf16, Out[row : row + chunk_size, head, value_start : value_start + half])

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
                        stage_tail(W, state_bf16, state_projection_rhs, head, tail_row, tail_live, dim)
                        stage_tail(QG, state_bf16, qg, head, tail_row, tail_live, dim)
                        project_state(
                            state,
                            state_bf16,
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
                        T.copy(vector_bf16[:tail, :], Out[row : row + tail, head, value_start : value_start + half])
                    T.dual_copy(state, Cache[page, state_row : state_row + value_tile, :])

    return kda_chunk64_prefill_recurrence


def _compile_program(device: torch.device, program) -> Callable:
    with torch.npu.device(device), ExitStack() as resources:
        if tilelang_env.is_cache_enabled():
            digest = sha256(program.script(show_meta=True).encode()).hexdigest()
            directory = Path(tilelang_env.TILELANG_CACHE_DIR) / ".vllm-ascend-kda-locks"
            with suppress(OSError):
                directory.mkdir(parents=True, exist_ok=True)
                lock = resources.enter_context((directory / f"{digest}.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX)
        return tilelang.compile(
            program,
            target="ascend",
            execution_backend="tvm_ffi",
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True},
        )


@lru_cache(maxsize=16)
def _cube_core_count(device: torch.device) -> int:
    npu = getattr(torch, "npu", None)
    is_available = getattr(npu, "is_available", None)
    get_props = getattr(npu, "get_device_properties", None)
    if not callable(is_available) or not callable(get_props) or not is_available():
        return 0
    return int(get_props(device).cube_core_num)


def _is_device_vector(tensor, *, device, dtype, size):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.dim() == 1
        and tensor.numel() == size
        and tensor.is_contiguous()
    )


def _prepare_with_cann(q, k, v, raw_gate, beta, a_log, dt_bias, lower_bound, cu_seqlens_host, chunk_indices_host):
    single_request = len(cu_seqlens_host) == 2
    g, aqk, _, w, u, _, kg, qg_scaled, *_ = npu_chunk_kda_fwd_prepare(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        raw_gate.contiguous(),
        beta.contiguous(),
        q.shape[-1] ** -0.5,
        KDA_CHUNK_SIZE,
        layout="BSND",
        cu_seqlens=None if single_request else list(cu_seqlens_host),
        chunk_indices=None if single_request else list(chunk_indices_host),
        safe_gate=True,
        lower_bound=lower_bound,
        use_gate_in_kernel=True,
        A_log=a_log.reshape(-1).contiguous(),
        dt_bias=dt_bias.contiguous(),
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        backward_mode="none",
    )
    return w, u, kg, qg_scaled, g, aqk


class ChunkKdaPrefill(AscendTileLangJitKernel[_RecurrenceKey]):
    """Run the CANN prepare and the precompiled TileLang KDA recurrence."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device

    def get_warmup_keys(self, keys: Iterable[_RecurrenceKey]) -> list[_RecurrenceKey]:
        return list(keys)

    def warmup_inputs(self, compile_key):
        # Explicit PrimFuncs describe their tensors without warmup inputs.
        return {}

    def compile(self, compile_key: _RecurrenceKey) -> None:
        self.compile_many((compile_key,))

    def compile_many(self, compile_keys: Iterable[_RecurrenceKey]) -> None:
        compiled = self._compiled_cache
        keys = tuple(dict.fromkeys(key for key in compile_keys if key not in compiled))
        if not keys:
            return
        cores = _cube_core_count(self.device)
        programs = {key: _program(key.heads, cores, key.value_tile, state_stride=key.state_stride) for key in keys}
        if len(keys) == 1:
            key = keys[0]
            compiled[key] = _compile_program(self.device, programs[key])
            return

        with ThreadPoolExecutor(max_workers=1) as executor:
            futures = {key: executor.submit(_compile_program, self.device, programs[key]) for key in keys[1::2]}
            for key in keys[::2]:
                compiled[key] = _compile_program(self.device, programs[key])
            for key, future in futures.items():
                compiled[key] = future.result()

    def __call__(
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
        cu_tokens,
        chunk_indices_host=None,
    ):
        """Prepare operands for warmed direct-state recurrence, or return ``None`` on a miss."""
        batch, tokens, heads, dim = q.shape
        cores = _cube_core_count(self.device) if q.device == self.device and self.device.type == "npu" else 0
        if (
            batch != 1
            or not use_tilelang_kda_direct_state(tokens, heads, dim, cu_seqlens_host)
            or cores <= 0
            or q.dtype != k.dtype
            or q.dtype != v.dtype
            or q.dtype != torch.bfloat16
            or q.shape != k.shape
            or q.shape != v.shape
            or raw_gate.shape != q.shape
            or beta.shape != q.shape[:-1]
            or any(x.device != q.device for x in (k, v, raw_gate, beta, cache))
            or cache.dtype != torch.float32
            or cache.dim() != 4
            or cache.shape[1:] != (heads, dim, dim)
            or cache.stride()[1:] != (dim * dim, dim, 1)
            or cache.stride(0) % _STATE_STRIDE_ALIGNMENT
            or lower_bound is None
        ):
            return None

        sequences = len(cu_seqlens_host) - 1
        state_stride = cache.stride(0)
        direct_tile = _direct_value_tile(heads, cores)
        value_tile = _HEAD_DIM if sequences * heads >= cores else direct_tile
        recurrence = self._compiled_cache.get(_RecurrenceKey(heads, value_tile, state_stride))
        if recurrence is None and value_tile != direct_tile:
            recurrence = self._compiled_cache.get(_RecurrenceKey(heads, direct_tile, state_stride))
        if recurrence is None:
            return None

        if not (
            _is_device_vector(cu_tokens, device=q.device, dtype=torch.int32, size=sequences + 1)
            and _is_device_vector(state_indices, device=q.device, dtype=torch.int32, size=sequences)
            and _is_device_vector(has_initial_state, device=q.device, dtype=torch.bool, size=sequences)
        ):
            return None

        if sequences > 1 and chunk_indices_host is None:
            chunk_indices_host = tuple(
                index
                for sequence, (start, end) in enumerate(zip(cu_seqlens_host, cu_seqlens_host[1:]))
                for chunk, _ in enumerate(range(start, end, KDA_CHUNK_SIZE))
                for index in (sequence, chunk)
            )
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


def register_kda_prefill_warmup(device, heads, head_dim, state_stride, projected_dtype) -> ChunkKdaPrefill | None:
    if (
        device.type != "npu"
        or head_dim != _HEAD_DIM
        or heads not in KDA_PREFILL_HEADS
        or state_stride is None
        or projected_dtype != torch.bfloat16
    ):
        return None
    cores = _cube_core_count(device)
    if cores <= 0:
        return None
    value_tile = _direct_value_tile(heads, cores)
    keys = (_RecurrenceKey(heads, value_tile, state_stride),)
    if value_tile < _HEAD_DIM:
        keys += (_RecurrenceKey(heads, _HEAD_DIM, state_stride),)
    prefill = _prefill_for_device(device)
    prefill.register_warmup(keys)
    return prefill
