# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pack, compact active rows, and launch the A3 shape-generic model Verify kernels."""

from contextlib import contextmanager
from functools import lru_cache
from threading import Lock

import torch
import triton
import triton.language as tl

from ._model_cube import build_pipeline

_CUBE_CORES = 24
_JOBS_PER_ROW = 8
_PIPELINE_DEPTH = 2


@triton.jit
def _scan_valid_rows(Starts, row, TOKENS: tl.constexpr, ROWS: tl.constexpr, SCAN_BLOCK: tl.constexpr):
    prior = tl.zeros((), dtype=tl.int32)
    total = tl.zeros((), dtype=tl.int32)
    for base in tl.static_range(0, ROWS, SCAN_BLOCK):
        offs = base + tl.arange(0, SCAN_BLOCK)
        in_range = offs < ROWS
        s0 = tl.load(Starts + offs, mask=in_range, other=0)
        s1 = tl.load(Starts + offs + 1, mask=in_range, other=0)
        v = in_range & (s0 >= 0) & (s1 <= TOKENS) & (s1 > s0) & (s1 - s0 <= 4)
        vi = v.to(tl.int32)
        prior += tl.sum(tl.where(offs < row, vi, 0), axis=0)
        total += tl.sum(vi, axis=0)
    return prior, total


@triton.jit
def build_verify_step_meta_kernel(
    Starts,
    Slots,
    Meta,
    TOKENS: tl.constexpr,
    ROWS: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= ROWS:
        return
    begin = tl.load(Starts + row)
    end = tl.load(Starts + row + 1)
    valid = (begin >= 0) & (end <= TOKENS) & (end > begin) & (end - begin <= 4)
    compact_row, total_valid = _scan_valid_rows(Starts, row, TOKENS, ROWS, SCAN_BLOCK)
    if row == 0:
        tl.store(Meta + 0, total_valid)
    map_off = (ROWS + 1 + row) * 4
    if valid:
        page = tl.load(Slots + row * INDEX_STRIDE)
        clamped = tl.minimum(tl.maximum(page, 0), PAGES - 1) * PAGE_ROWS
        m_off = (1 + compact_row) * 4
        tl.store(Meta + m_off + 0, page)
        tl.store(Meta + m_off + 1, clamped)
        tl.store(Meta + m_off + 2, begin)
        tl.store(Meta + m_off + 3, end)
        tl.store(Meta + map_off, compact_row)
    else:
        tl.store(Meta + map_off, -1)


@triton.jit
def pack_model_verify(
    Q,
    K,
    A,
    B,
    ALog,
    Bias,
    Starts,
    Packed,
    Gates,
    Slots,
    PageTable,
    Meta,
    TOKENS: tl.constexpr,
    ROWS: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    A_STRIDE: tl.constexpr,
    B_STRIDE: tl.constexpr,
    JOBS: tl.constexpr,
    PRECOMPUTED_EXP: tl.constexpr = False,
    HAS_PAGE_TABLE: tl.constexpr = False,
    HAS_STEP_META: tl.constexpr = False,
    INDEX_STRIDE: tl.constexpr = 1,
    PAGES: tl.constexpr = 0,
    PAGE_ROWS: tl.constexpr = 0,
    SCAN_BLOCK: tl.constexpr = 64,
):
    program = tl.program_id(0)
    TILE_JOBS: tl.constexpr = JOBS // 2
    if program < TILE_JOBS:
        pair = program % 4
        if HAS_STEP_META:
            compact_row = program // 4
            total_valid = tl.load(Meta + 0)
            valid = compact_row < total_valid
            begin = 0
            end = 0
            if valid:
                m_off = (1 + compact_row) * 4
                begin = tl.load(Meta + m_off + 2)
                end = tl.load(Meta + m_off + 3)
        else:
            row = program // 4
            begin = tl.load(Starts + row)
            end = tl.load(Starts + row + 1)
            valid = (begin >= 0) & (end <= TOKENS) & (end > begin) & (end - begin <= 4)
            compact_row = 0
            if valid:
                compact_row, _ = _scan_valid_rows(Starts, row, TOKENS, ROWS, SCAN_BLOCK)
        if valid:
            out_job = compact_row * 8 + pair * 2
            plane = tl.arange(0, 8)
            cols = tl.arange(0, 256)
            qk_token = begin + plane % 4
            element = pair * 256 + cols[None, :]
            qk_active = qk_token < end
            key = tl.load(K + qk_token[:, None] * K_STRIDE + element, (qk_active & (plane < 4))[:, None], other=0)
            query = tl.load(Q + qk_token[:, None] * Q_STRIDE + element, (qk_active & (plane >= 4))[:, None], other=0)
            raw = tl.where(plane[:, None] < 4, key, query)
            # Permute [8, 256] -> [2, 8, 128] -> [16, 128] in UB for a single contiguous 4 KiB burst store.
            dense_raw = tl.reshape(tl.permute(tl.reshape(raw, (8, 2, 128)), (1, 0, 2)), (16, 128))
            rows16 = tl.arange(0, 16)
            cols128 = tl.arange(0, 128)
            tl.store(Packed + out_job * 1024 + rows16[:, None] * 128 + cols128[None, :], dense_raw)
            fp32 = dense_raw.to(tl.float32)
            norm = tl.reshape(tl.rsqrt(tl.sum(fp32 * fp32, axis=1) + 1e-6), (2, 8))
            tl.store(Gates + (out_job + tl.arange(0, 2)[:, None]) * 48 + 32 + plane[None, :], norm)
    else:
        if HAS_STEP_META:
            compact_row = program - TILE_JOBS
            total_valid = tl.load(Meta + 0)
            valid = compact_row < total_valid
            begin = 0
            end = 0
            if valid:
                m_off = (1 + compact_row) * 4
                begin = tl.load(Meta + m_off + 2)
                end = tl.load(Meta + m_off + 3)
        else:
            row = program - TILE_JOBS
            begin = tl.load(Starts + row)
            end = tl.load(Starts + row + 1)
            valid = (begin >= 0) & (end <= TOKENS) & (end > begin) & (end - begin <= 4)
            compact_row, total_valid = _scan_valid_rows(Starts, row, TOKENS, ROWS, SCAN_BLOCK)
            if row == 0:
                tl.store(Meta + 0, total_valid)
            if valid:
                if HAS_PAGE_TABLE:
                    page = tl.load(PageTable + row * 2)
                    clamped = tl.load(PageTable + row * 2 + 1)
                else:
                    page = tl.load(Slots + row * INDEX_STRIDE)
                    clamped = tl.minimum(tl.maximum(page, 0), PAGES - 1) * PAGE_ROWS
                m_off = (1 + compact_row) * 4
                tl.store(Meta + m_off + 0, page)
                tl.store(Meta + m_off + 1, clamped)
                tl.store(Meta + m_off + 2, begin)
                tl.store(Meta + m_off + 3, end)
        if valid:
            lane = tl.arange(0, 128)
            gate_head = lane // 16
            value_head = gate_head * 3 + lane % 4
            token = begin + lane % 16 // 4
            active = (token < end) & (lane % 4 < 3)
            a = tl.load(A + token * A_STRIDE + value_head, active, other=0).to(tl.float32)
            b = tl.load(B + token * B_STRIDE + value_head, active, other=0).to(tl.float32)
            bias = tl.load(Bias + value_head, lane % 4 < 3, other=0).to(tl.float32)
            a_const = tl.load(ALog + value_head, lane % 4 < 3, other=1.0 if PRECOMPUTED_EXP else 0.0).to(tl.float32)
            if not PRECOMPUTED_EXP:
                a_const = tl.exp(a_const)
            x = a + bias
            softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
            decay = tl.exp(-a_const * softplus)
            beta = tl.sigmoid(b)
            offset = (compact_row * 8 + gate_head) * 48 + lane % 16
            tl.store(Gates + offset, decay)
            tl.store(Gates + offset + 16, beta)


@triton.jit
def _exp_a_log(A, Out):
    h = tl.arange(0, 32)
    tl.store(Out + h, tl.exp(tl.load(A + h, h < 24, other=0).to(tl.float32)), h < 24)


def prepare_exp_a_log(a_log):
    out = torch.empty_like(a_log, dtype=torch.float32)
    _exp_a_log[(1,)](a_log, out, enable_fp_fusion=False)
    return out


def _scan_block_for_rows(rows: int) -> int:
    if rows <= 16:
        return 16
    if rows <= 64:
        return 64
    return 256


def prepare_step_meta(
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    pages: int,
    state_stride: int,
    tokens: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build reusable [2 * rows + 1, 4] compacted step metadata for all layers in one step."""
    rows = state_indices.numel()
    if out is None:
        out = torch.empty((2 * rows + 1, 4), dtype=torch.int32, device=state_indices.device)
    if rows == 0 or tokens == 0:
        out[0, 0].zero_()
        return out
    build_verify_step_meta_kernel[(rows,)](
        query_start_loc,
        state_indices,
        out,
        TOKENS=tokens,
        ROWS=rows,
        INDEX_STRIDE=state_indices.stride(0),
        PAGES=pages,
        PAGE_ROWS=state_stride // 128,
        SCAN_BLOCK=_scan_block_for_rows(rows),
        enable_fp_fusion=False,
    )
    return out


class _StreamWorkspace:
    def __init__(self):
        self.lock = Lock()
        self.rows = 0
        self.buffers = None


_EAGER_WORKSPACES = {}
_WORKSPACE_LOCK = Lock()


def _allocate_workspace(device, rows):
    jobs = rows * _JOBS_PER_ROW
    return (
        torch.empty((jobs, 8, 128), dtype=torch.bfloat16, device=device),
        torch.empty((jobs, 48), dtype=torch.float32, device=device),
        torch.empty((_CUBE_CORES * _PIPELINE_DEPTH, 16, 384), dtype=torch.float32, device=device),
        torch.empty((_CUBE_CORES * _PIPELINE_DEPTH, 16, 16), dtype=torch.float32, device=device),
        torch.empty(((rows + 1) * 4,), dtype=torch.int32, device=device),
    )


@contextmanager
def _workspace(device, stream, rows, capturing):
    if capturing:
        yield _allocate_workspace(device, rows)
        return
    with _WORKSPACE_LOCK:
        key = (device.index, stream)
        entry = _EAGER_WORKSPACES.get(key)
        if entry is None:
            entry = _EAGER_WORKSPACES[key] = _StreamWorkspace()
    # Serialize the Pack and Cube submissions when two host threads use one stream.
    with entry.lock:
        if entry.rows < rows:
            entry.buffers = _allocate_workspace(device, rows)
            entry.rows = rows
        yield entry.buffers


@lru_cache(maxsize=64)
def _get_kernel(
    rows,
    pages,
    tokens,
    state_stride,
    replay_stride,
    index_stride,
    value_stride,
    gate_stride,
    q_stride,
    k_stride,
    z_stride,
    norm_eps,
    address_mode="compacted",
    norm_activation="sigmoid",
    norm_weight_fp32=False,
):
    use_dense = address_mode == "compacted"
    return build_pipeline(
        rows,
        pages,
        state_stride,
        replay_stride,
        index_stride,
        value_stride,
        depth=_PIPELINE_DEPTH,
        variant="model",
        gate_stride=gate_stride,
        token_count=tokens,
        prefetch_state=rows > 8,
        dual_gemm=True,
        directional_fix_sync=True,
        directional_input_sync=True,
        dense_qk=use_dense,
        dense_qk_once=use_dense,
        q_stride=q_stride,
        k_stride=k_stride,
        z_stride=z_stride,
        norm_eps=norm_eps,
        norm_activation=norm_activation if norm_eps is not None else "silu",
        norm_weight_fp32=norm_weight_fp32 if norm_eps is not None else False,
        vector_rstd=norm_eps is not None,
        address_mode=address_mode,
    )


def run_model_verify(
    A_log,
    a,
    b,
    dt_bias,
    q,
    k,
    v,
    *,
    checkpoint_state,
    replay_cache,
    query_start_loc,
    state_indices,
    out,
    z,
    norm_weight,
    norm_eps,
    exp_a_log,
    page_table,
    step_meta=None,
    norm_activation="sigmoid",
):
    rows, tokens = state_indices.numel(), q.shape[1]
    pages = checkpoint_state.shape[0]
    jobs = rows * _JOBS_PER_ROW
    a, b = a.view(tokens, 24), b.view(tokens, 24)
    norm_weight_fp32 = False
    if z is None:
        # Unused operands retain the fixed kernel ABI without allocating extra buffers.
        z = norm_weight = v
    else:
        norm_eps = float(norm_eps)
        norm_weight_fp32 = norm_weight.dtype == torch.float32

    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)

    kernel = _get_kernel(
        rows,
        pages,
        tokens,
        checkpoint_state.stride(0),
        replay_cache.stride(0),
        state_indices.stride(0),
        v.stride(1),
        a.stride(0),
        q.stride(1),
        k.stride(1),
        z.stride(1),
        norm_eps,
        "compacted",
        norm_activation,
        norm_weight_fp32,
    )
    stream = torch.npu.current_stream(q.device).npu_stream
    capturing = torch.npu.is_current_stream_capturing()
    with _workspace(q.device, stream, rows, capturing) as buffers:
        packed, gates, projection, gram, owned_meta = buffers
        meta_tensor = owned_meta if step_meta is None else step_meta.view(-1)
        pack_model_verify[(jobs // 2 + rows,)](
            q,
            k,
            a,
            b,
            exp_a_log if exp_a_log is not None else A_log,
            dt_bias,
            query_start_loc,
            packed,
            gates,
            state_indices,
            state_indices if page_table is None else page_table,
            meta_tensor,
            TOKENS=tokens,
            ROWS=rows,
            Q_STRIDE=q.stride(1),
            K_STRIDE=k.stride(1),
            A_STRIDE=a.stride(0),
            B_STRIDE=b.stride(0),
            JOBS=jobs,
            PRECOMPUTED_EXP=exp_a_log is not None,
            HAS_PAGE_TABLE=page_table is not None,
            HAS_STEP_META=step_meta is not None,
            INDEX_STRIDE=state_indices.stride(0),
            PAGES=pages,
            PAGE_ROWS=checkpoint_state.stride(0) // 128,
            SCAN_BLOCK=_scan_block_for_rows(rows),
            enable_fp_fusion=False,
        )
        cube_meta = meta_tensor[: (rows + 1) * 4]
        kernel.adapter._forward_from_prebuild_lib(
            checkpoint_state,
            cube_meta,
            packed,
            gates,
            projection,
            gram,
            v,
            replay_cache,
            query_start_loc,
            out,
            a,
            b,
            A_log,
            A_log,
            q,
            k,
            z,
            norm_weight,
            stream=stream,
        )
    return out
