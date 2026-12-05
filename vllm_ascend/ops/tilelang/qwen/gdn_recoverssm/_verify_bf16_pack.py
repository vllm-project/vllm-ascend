# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Pack, compact active rows, and launch the shape-generic BF16 model Verify kernels."""

from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from threading import Lock

import tilelang
import torch
from tilelang import language as T

from ._launch import launch_prebuilt
from ._verify_bf16_cube import build_pipeline

_CUBE_CORES = 24
_JOBS_PER_ROW = 8
_PIPELINE_DEPTH = 2

_STEP_META_SOURCE = r"""
{
using namespace AscendC;
if (GetSubBlockIdx() == 0) {
    auto meta_ub = ascend_ub.GetWithOffset<int32_t>(2052, 0);
    GlobalTensor<int32_t> starts_g, slots_g, pt_g, meta_g;
    starts_g.SetGlobalBuffer((__gm__ int32_t*)starts_handle);
    slots_g.SetGlobalBuffer((__gm__ int32_t*)slots_handle);
    pt_g.SetGlobalBuffer((__gm__ int32_t*)page_table_handle);
    meta_g.SetGlobalBuffer((__gm__ int32_t*)meta_handle);
    const bool use_ub_burst = (rows <= 256);
    int32_t total = 0;
    for (int32_t row = 0; row < rows; ++row) {
        const int32_t begin = starts_g.GetValue(row);
        const int32_t end = starts_g.GetValue(row + 1);
        const bool valid = (begin >= 0) && (end <= tokens) && (end > begin) && (end - begin <= 4);
        const int32_t map_off = (rows + 1 + row) * 4;
        if (valid) {
            int32_t page = 0;
            int32_t clamped = 0;
            if (@HAS_PAGE_TABLE@) {
                page = pt_g.GetValue(row * 2);
                clamped = pt_g.GetValue(row * 2 + 1);
            } else {
                page = slots_g.GetValue(row * index_stride);
                int32_t c = page < 0 ? 0 : (page > pages - 1 ? pages - 1 : page);
                clamped = c * page_rows;
            }
            const int32_t m_off = (1 + total) * 4;
            if (use_ub_burst) {
                meta_ub.SetValue(m_off + 0, page);
                meta_ub.SetValue(m_off + 1, clamped);
                meta_ub.SetValue(m_off + 2, begin);
                meta_ub.SetValue(m_off + 3, end);
                if (write_row_map != 0) {
                    meta_ub.SetValue(map_off, total);
                }
            } else {
                meta_ub.SetValue(0, page);
                meta_ub.SetValue(1, clamped);
                meta_ub.SetValue(2, begin);
                meta_ub.SetValue(3, end);
                SetFlag<HardEvent::S_MTE3>(0);
                WaitFlag<HardEvent::S_MTE3>(0);
                DataCopyExtParams p = {1, uint32_t(4 * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(meta_g[m_off], meta_ub[0], p);
                SetFlag<HardEvent::MTE3_S>(0);
                WaitFlag<HardEvent::MTE3_S>(0);
                if (write_row_map != 0) {
                    meta_ub.SetValue(0, total);
                    SetFlag<HardEvent::S_MTE3>(0);
                    WaitFlag<HardEvent::S_MTE3>(0);
                    DataCopyExtParams pm = {1, uint32_t(sizeof(int32_t)), 0, 0, 0};
                    DataCopyPad(meta_g[map_off], meta_ub[0], pm);
                    SetFlag<HardEvent::MTE3_S>(0);
                    WaitFlag<HardEvent::MTE3_S>(0);
                }
            }
            ++total;
        } else if (write_row_map != 0) {
            if (use_ub_burst) {
                meta_ub.SetValue(map_off, -1);
            } else {
                meta_ub.SetValue(0, -1);
                SetFlag<HardEvent::S_MTE3>(0);
                WaitFlag<HardEvent::S_MTE3>(0);
                DataCopyExtParams pm = {1, uint32_t(sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(meta_g[map_off], meta_ub[0], pm);
                SetFlag<HardEvent::MTE3_S>(0);
                WaitFlag<HardEvent::MTE3_S>(0);
            }
        }
    }
    meta_ub.SetValue(0, total);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    if (use_ub_burst) {
        const int32_t out_elems = (write_row_map != 0 ? (2 * rows + 1) : (rows + 1)) * 4;
        DataCopyExtParams p = {1, uint32_t(out_elems * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(meta_g[0], meta_ub[0], p);
    } else {
        DataCopyExtParams p = {1, uint32_t(sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(meta_g[0], meta_ub[0], p);
    }
    PipeBarrier<PIPE_ALL>();
}
}
"""

_PACK_VERIFY_SOURCE = r"""
{
using namespace AscendC;
auto qk_bf = ascend_ub.GetWithOffset<bfloat16_t>(1024, 0);
auto qk_fp = ascend_ub.GetWithOffset<float>(1024, 2048);
auto reduce_tmp = ascend_ub.GetWithOffset<float>(128, 6144);
auto norm_tmp = ascend_ub.GetWithOffset<float>(64, 6656);
auto ab_bf = ascend_ub.GetWithOffset<bfloat16_t>(128, 6912);
auto ab_fp = ascend_ub.GetWithOffset<float>(128, 7168);
auto a_vec = ascend_ub.GetWithOffset<float>(16, 7680);
auto b_vec = ascend_ub.GetWithOffset<float>(16, 7744);
auto alog_vec = ascend_ub.GetWithOffset<float>(16, 7808);
auto bias_vec = ascend_ub.GetWithOffset<float>(16, 7872);
auto x_vec = ascend_ub.GetWithOffset<float>(16, 7936);
auto sp_vec = ascend_ub.GetWithOffset<float>(16, 8000);
auto gates_ub = ascend_ub.GetWithOffset<float>(48, 8064);
auto alog_ub = ascend_ub.GetWithOffset<float>(32, 8256);
auto bias_ub = ascend_ub.GetWithOffset<float>(32, 8384);

GlobalTensor<bfloat16_t> q_g, k_g, a_g, b_g, packed_g;
GlobalTensor<@ALOG_CTYPE@> alog_g;
GlobalTensor<@BIAS_CTYPE@> bias_g;
GlobalTensor<float> gates_g;
GlobalTensor<int32_t> meta_g;
q_g.SetGlobalBuffer((__gm__ bfloat16_t*)q_handle);
k_g.SetGlobalBuffer((__gm__ bfloat16_t*)k_handle);
a_g.SetGlobalBuffer((__gm__ bfloat16_t*)a_handle);
b_g.SetGlobalBuffer((__gm__ bfloat16_t*)b_handle);
alog_g.SetGlobalBuffer((__gm__ @ALOG_CTYPE@*)alog_handle);
bias_g.SetGlobalBuffer((__gm__ @BIAS_CTYPE@*)bias_handle);
meta_g.SetGlobalBuffer((__gm__ int32_t*)meta_handle);
packed_g.SetGlobalBuffer((__gm__ bfloat16_t*)packed_handle);
gates_g.SetGlobalBuffer((__gm__ float*)gates_handle);

#define G2U(dst,src,n,width,stride,Tp) do { \
  DataCopyExtParams p={uint16_t(n),uint32_t((width)*sizeof(Tp)),uint32_t(((stride)-(width))*sizeof(Tp)),0,0}; \
  DataCopyPadExtParams<Tp> pad={false,0,0,0}; DataCopyPad((dst),(src),p,pad); } while(0)
#define U2G(dst,buf,n,width,stride,Tp) do { \
  DataCopyExtParams p={uint16_t(n),uint32_t((width)*sizeof(Tp)),0,uint32_t(((stride)-(width))*sizeof(Tp)),0}; \
  DataCopyPad((dst),(buf),p); } while(0)
#define SYNC(event) do { SetFlag<HardEvent::event>(0); WaitFlag<HardEvent::event>(0); } while(0)
#define BV() PipeBarrier<PIPE_V>()

const int vid = (GetBlockIdx() / 2) * 2 + GetSubBlockIdx();
const int total_jobs = meta_g.GetValue(0) * 8;
if (vid < total_jobs) {
    Duplicate(alog_ub, 0.0f, 32);
    Duplicate(bias_ub, 0.0f, 32);
    Duplicate(ab_bf, bfloat16_t(0), 64);
    BV();
    SYNC(V_MTE2);
    @LOAD_ALOG@
    @LOAD_BIAS@
    SYNC(MTE2_V);
    @CAST_ALOG@
    @CAST_BIAS@
    BV();
    if (!@PRECOMPUTED_EXP@) {
        Exp(alog_ub, alog_ub, 32);
        BV();
    }
    SYNC(V_S);
}

for (int job = vid; job < total_jobs; job += 48) {
    const int compact_row = job / 8;
    const int head = job % 8;
    const int m_off = (1 + compact_row) * 4;
    const int begin = meta_g.GetValue(m_off + 2);
    const int end = meta_g.GetValue(m_off + 3);
    const int count = end - begin;

    Duplicate(qk_bf, bfloat16_t(0), 1024);
    Duplicate(ab_bf, bfloat16_t(0), 128);
    BV();
    SYNC(V_MTE2);

    G2U(qk_bf[0], k_g[int64_t(begin) * k_stride + head * 128], count, 128, k_stride, bfloat16_t);
    G2U(qk_bf[512], q_g[int64_t(begin) * q_stride + head * 128], count, 128, q_stride, bfloat16_t);
    for (int t = 0; t < count; ++t) {
        G2U(ab_bf[t * 16], a_g[int64_t(begin + t) * a_stride + head * 3], 1, 3, 3, bfloat16_t);
        G2U(ab_bf[64 + t * 16], b_g[int64_t(begin + t) * b_stride + head * 3], 1, 3, 3, bfloat16_t);
    }
    SYNC(MTE2_MTE3);
    U2G(packed_g[int64_t(job) * 1024], qk_bf, 1, 1024, 1024, bfloat16_t);

    SYNC(MTE2_V);
    Cast(qk_fp, qk_bf, RoundMode::CAST_NONE, 1024);
    Cast(ab_fp, ab_bf, RoundMode::CAST_NONE, 128);
    BV();
    Mul(qk_fp, qk_fp, qk_fp, 1024);
    BV();
    for (int p = 0; p < 8; ++p) {
        ReduceSum(norm_tmp[p * 8], qk_fp[p * 128], reduce_tmp, 128);
        BV();
    }
    Adds(norm_tmp, norm_tmp, 1e-6f, 64);
    BV();
    Sqrt(norm_tmp, norm_tmp, 64);
    Duplicate(reduce_tmp, 1.0f, 64);
    BV();
    Div(norm_tmp, reduce_tmp, norm_tmp, 64);
    BV();
    SYNC(V_S);

    for (int t = 0; t < 4; ++t) {
        for (int l = 0; l < 4; ++l) {
            const int idx = t * 4 + l;
            const bool act = (t < count) && (l < 3);
            a_vec.SetValue(idx, act ? ab_fp.GetValue(t * 16 + l) : 0.0f);
            b_vec.SetValue(idx, act ? ab_fp.GetValue(64 + t * 16 + l) : 0.0f);
            alog_vec.SetValue(idx, (l < 3) ? alog_ub.GetValue(head * 3 + l) : 1.0f);
            bias_vec.SetValue(idx, (l < 3) ? bias_ub.GetValue(head * 3 + l) : 0.0f);
        }
    }
    SYNC(S_V);

    Add(x_vec, a_vec, bias_vec, 16);
    BV();
    Mins(sp_vec, x_vec, 20.0f, 16);
    BV();
    Exp(sp_vec, sp_vec, 16);
    BV();
    Adds(sp_vec, sp_vec, 1.0f, 16);
    BV();
    Ln(sp_vec, sp_vec, 16);
    BV();
    Max(sp_vec, sp_vec, x_vec, 16);
    BV();
    Mul(sp_vec, sp_vec, alog_vec, 16);
    BV();
    Muls(sp_vec, sp_vec, -1.0f, 16);
    BV();
    Exp(gates_ub[0], sp_vec, 16);

    Muls(b_vec, b_vec, -1.0f, 16);
    BV();
    Exp(b_vec, b_vec, 16);
    BV();
    Adds(b_vec, b_vec, 1.0f, 16);
    BV();
    Duplicate(x_vec, 1.0f, 16);
    BV();
    Div(gates_ub[16], x_vec, b_vec, 16);
    BV();
    SYNC(V_S);

    for (int p = 0; p < 8; ++p) {
        gates_ub.SetValue(32 + p, norm_tmp.GetValue(p * 8));
    }
    SYNC(S_MTE3);
    U2G(gates_g[int64_t(job) * 48], gates_ub, 1, 48, 48, float);
    PipeBarrier<PIPE_ALL>();
}

#undef G2U
#undef U2G
#undef SYNC
#undef BV
}
"""


@lru_cache(maxsize=4)
def _get_step_meta_kernel(has_page_table: bool, platform: str = "A3"):
    code = _STEP_META_SOURCE.replace("@HAS_PAGE_TABLE@", "true" if has_page_table else "false")

    @T.prim_func
    def build_verify_step_meta(
        starts: T.Tensor((1,), "int32"),
        slots: T.Tensor((1,), "int32"),
        page_table: T.Tensor((1,), "int32"),
        meta: T.Tensor((1,), "int32"),
        tokens: T.int32,
        rows: T.int32,
        index_stride: T.int32,
        pages: T.int32,
        page_rows: T.int32,
        write_row_map: T.int32,
    ):
        with T.Kernel(1, is_npu=True) as (core, sub):  # noqa: SIM117
            with T.Scope("V"):
                T._src_code(code)

    sig = sha256(code.encode()).hexdigest()[:12]
    return tilelang.compile(
        build_verify_step_meta.with_attr("global_symbol", f"gdn_verify_step_meta_pt{int(has_page_table)}_{sig}"),
        target="ascendc",
        platform=platform,
    )


@lru_cache(maxsize=16)
def _get_pack_kernel(
    precomputed_exp: bool, alog_bf16: bool = False, bias_bf16: bool = False, platform: str = "A3"
):
    alog_dtype = "bfloat16" if alog_bf16 else "float32"
    bias_dtype = "bfloat16" if bias_bf16 else "float32"
    code = (
        _PACK_VERIFY_SOURCE.replace("@PRECOMPUTED_EXP@", "true" if precomputed_exp else "false")
        .replace("@ALOG_CTYPE@", "bfloat16_t" if alog_bf16 else "float")
        .replace("@BIAS_CTYPE@", "bfloat16_t" if bias_bf16 else "float")
        .replace(
            "@LOAD_ALOG@",
            "G2U(ab_bf[0], alog_g[0], 1, 24, 24, bfloat16_t);"
            if alog_bf16
            else "G2U(alog_ub, alog_g[0], 1, 24, 24, float);",
        )
        .replace(
            "@LOAD_BIAS@",
            "G2U(ab_bf[32], bias_g[0], 1, 24, 24, bfloat16_t);"
            if bias_bf16
            else "G2U(bias_ub, bias_g[0], 1, 24, 24, float);",
        )
        .replace("@CAST_ALOG@", "Cast(alog_ub, ab_bf[0], RoundMode::CAST_NONE, 32);" if alog_bf16 else "")
        .replace("@CAST_BIAS@", "Cast(bias_ub, ab_bf[32], RoundMode::CAST_NONE, 32);" if bias_bf16 else "")
    )

    @T.prim_func
    def pack_verify(
        q: T.Tensor((1,), "bfloat16"),
        k: T.Tensor((1,), "bfloat16"),
        a: T.Tensor((1,), "bfloat16"),
        b: T.Tensor((1,), "bfloat16"),
        alog: T.Tensor((1,), alog_dtype),
        bias: T.Tensor((1,), bias_dtype),
        meta: T.Tensor((1,), "int32"),
        packed: T.Tensor((1,), "bfloat16"),
        gates: T.Tensor((1,), "float32"),
        q_stride: T.int32,
        k_stride: T.int32,
        a_stride: T.int32,
        b_stride: T.int32,
    ):
        with T.Kernel(24, is_npu=True) as (core, sub):  # noqa: SIM117
            with T.Scope("V"):
                T._src_code(code)

    sig = sha256(code.encode()).hexdigest()[:12]
    return tilelang.compile(
        pack_verify.with_attr(
            "global_symbol",
            f"gdn_verify_pack_exp{int(precomputed_exp)}_a{int(alog_bf16)}_b{int(bias_bf16)}_{sig}",
        ),
        target="ascendc",
        platform=platform,
    )


def prepare_step_meta(
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    pages: int,
    state_stride: int,
    tokens: int,
    out: torch.Tensor | None = None,
    platform: str = "A3",
) -> torch.Tensor:
    """Build reusable [2 * rows + 1, 4] compacted step metadata for all layers in one step."""
    rows = state_indices.numel()
    if out is None:
        out = torch.empty((2 * rows + 1, 4), dtype=torch.int32, device=state_indices.device)
    if rows == 0 or tokens == 0:
        out[0, 0].zero_()
        if rows > 0:
            out[rows + 1 :, 0].fill_(-1)
        return out
    launch_prebuilt(
        _get_step_meta_kernel(False, platform),
        query_start_loc,
        state_indices,
        state_indices,
        out,
        tokens,
        rows,
        state_indices.stride(0),
        pages,
        state_stride // 128,
        1,
    )
    return out


class _StreamWorkspace:
    def __init__(self):
        self.lock = Lock()
        self.rows = 0
        self.buffers = None


class _WorkspaceRegistry:
    def __init__(self):
        self._lock = Lock()
        self._entries: dict[tuple[int | None, int], _StreamWorkspace] = {}

    def get(self, device, stream) -> _StreamWorkspace:
        key = (device.index, stream)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = self._entries[key] = _StreamWorkspace()
            return entry


_WORKSPACE_REGISTRY = _WorkspaceRegistry()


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
    entry = _WORKSPACE_REGISTRY.get(device, stream)
    # Serialize the Pack and Cube submissions when two host threads use one stream.
    with entry.lock:
        if entry.rows < rows:
            entry.buffers = _allocate_workspace(device, rows)
            entry.rows = rows
        yield entry.buffers


@lru_cache(maxsize=256)
def _get_kernel(
    pages,
    state_stride,
    replay_stride,
    value_stride,
    norm_eps,
    prefetch_state,
    norm_activation="sigmoid",
    norm_weight_fp32=False,
    platform="A3",
):
    return build_pipeline(
        pages,
        state_stride,
        replay_stride,
        value_stride,
        depth=_PIPELINE_DEPTH,
        prefetch_state=prefetch_state,
        norm_eps=norm_eps,
        norm_activation=norm_activation if norm_eps is not None else "silu",
        norm_weight_fp32=norm_weight_fp32 if norm_eps is not None else False,
        platform=platform,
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
    platform="A3",
):
    rows, tokens = state_indices.numel(), q.shape[1]
    pages = checkpoint_state.shape[0]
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
        pages,
        checkpoint_state.stride(0),
        replay_cache.stride(0),
        v.stride(1),
        norm_eps,
        rows > 8,
        norm_activation,
        norm_weight_fp32,
        platform,
    )
    stream = torch.npu.current_stream(q.device).npu_stream
    capturing = torch.npu.is_current_stream_capturing()
    with _workspace(q.device, stream, rows, capturing) as buffers:
        packed, gates, projection, gram, owned_meta = buffers
        if step_meta is None:
            launch_prebuilt(
                _get_step_meta_kernel(page_table is not None, platform),
                query_start_loc,
                state_indices,
                state_indices if page_table is None else page_table,
                owned_meta,
                tokens,
                rows,
                state_indices.stride(0),
                pages,
                checkpoint_state.stride(0) // 128,
                0,
            )
            meta_tensor = owned_meta
        else:
            meta_tensor = step_meta.view(-1)
        alog_tensor = exp_a_log if exp_a_log is not None else A_log
        launch_prebuilt(
            _get_pack_kernel(
                exp_a_log is not None,
                alog_tensor.dtype == torch.bfloat16,
                dt_bias.dtype == torch.bfloat16,
                platform,
            ),
            q,
            k,
            a,
            b,
            alog_tensor,
            dt_bias,
            meta_tensor,
            packed,
            gates,
            q.stride(1),
            k.stride(1),
            a.stride(0),
            b.stride(0),
        )
        cube_meta = meta_tensor[: (rows + 1) * 4]
        launch_prebuilt(
            kernel,
            checkpoint_state,
            cube_meta,
            packed,
            gates,
            projection,
            gram,
            v,
            replay_cache,
            out,
            z,
            norm_weight,
        )
    return out
