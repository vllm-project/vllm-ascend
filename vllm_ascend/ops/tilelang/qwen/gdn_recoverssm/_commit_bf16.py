# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Double-buffered 64x128 vectorized backward checkpoint recovery."""

import tilelang
from tilelang import language as T


def build(align: bool, platform: str = "A3"):
    # 24 V-heads * 2 value-tiles (64x128 each) = 48 tiles per (row, layer),
    # matching the 48 AIVs on Ascend A3 with zero wave remainder.
    # Outer products use Brcb + BinaryRepeatParams(src0BlkStride=0, src1RepStride=0)
    # to eliminate scalar UB reads, 32x Duplicate loops, and keys[] UB copies.
    boundary_decl = (
        r"""
        int64_t cur_bpage = 0;
        int cur_prefix = 0;
        bool write_boundary = false;
        """
        if align
        else ""
    )
    boundary_plan = (
        r"""
        cur_bpage = bounds.GetValue(cur_row);
        cur_prefix = prefixes.GetValue(cur_row);
        write_boundary = cur_bpage > 0 && (cur_bpage != cur_dst || cur_prefix != cur_cnt);
        float boundary_decay = 1.0f;
        if (write_boundary) {
            AscendC::Duplicate(boundary_acc[0], 0.0f, 8192);
        }
        """
        if align
        else ""
    )
    boundary_step = (
        r"""
            if (write_boundary && step < cur_prefix) {
                AscendC::Muls(weighted[0], records[rec_off + step * 264 + 128], boundary_decay, 128);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(outer[0], weighted[0], brcb_buf[0], 64, 64,
                             AscendC::BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                AscendC::Mul(outer[64], weighted[64], brcb_buf[0], 64, 64,
                             AscendC::BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(boundary_acc[0], boundary_acc[0], outer[0], 8192);
                AscendC::PipeBarrier<PIPE_V>();
                boundary_decay *= d;
            }
        """
        if align
        else ""
    )
    boundary_write = (
        r"""
        if (write_boundary) {
            AscendC::Muls(outer[0], initial[0], boundary_decay, 8192);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(outer[0], outer[0], boundary_acc[0], 8192);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(half[half_off], outer[0], AscendC::RoundMode::CAST_RINT, 8192);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
            state.SetGlobalBuffer(cur_sbase + cur_bpage * cur_sstride);
            AscendC::DataCopy(state[offset], half[half_off], 8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
        }
        """
        if align
        else ""
    )

    code = r"""
    const int lane_id = AscendC::GetBlockIdx() / 2 * 2 + AscendC::GetSubBlockIdx();
    const int head = lane_id >> 1;
    const int value = (lane_id & 1) << 6;
    const int offset = head * 16384 + value * 128;

    const bool cache_table = layers > 0 && layers <= 64;
    if (cache_table) {
        AscendC::DataCopyPad(
            table_ub[0],
            table[0],
            AscendC::DataCopyExtParams(1, uint32_t(layers * 4 * sizeof(int64_t)), 0, 0, 0),
            AscendC::DataCopyPadExtParams<int64_t>(false, 0, 0, 0)
        );
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(3);
    }

    int num_active = 0;
    const bool use_active_ub = rows <= 256;
    if (use_active_ub) {
        for (int r = 0; r < rows; ++r) {
            const int c = counts.GetValue(r);
            const int64_t sp = src.GetValue(r * src_stride);
            const int64_t dp = finals.GetValue(r);
            if (c > 0 && sp > 0 && dp > 0) {
                active_ub.SetValue(num_active, r);
                ++num_active;
            }
        }
    }

    if (use_active_ub && layers > 1) {
        const int total_waves = num_active * layers;
        if (total_waves > 0) {
            const int r0 = active_ub.GetValue(0);
            const int64_t sp0 = src.GetValue(r0 * src_stride);
            const int c0 = counts.GetValue(r0);
            const int n0 = c0 < 4 ? c0 : 4;
            auto sb0 = (__gm__ bfloat16_t*)(cache_table ? table_ub.GetValue(0) : table.GetValue(0));
            const int64_t ss0 = cache_table ? table_ub.GetValue(layers) : table.GetValue(layers);
            auto rb0 = (__gm__ float*)(cache_table ? table_ub.GetValue(2 * layers) : table.GetValue(2 * layers));
            const int64_t rs0 = cache_table ? table_ub.GetValue(3 * layers) : table.GetValue(3 * layers);
            state.SetGlobalBuffer(sb0 + sp0 * ss0);
            replay.SetGlobalBuffer(rb0 + sp0 * rs0);
            AscendC::DataCopy(half[0], state[offset], 8192);
            AscendC::DataCopyPad(
                records[0], replay[head * 1028],
                AscendC::DataCopyExtParams(n0, 1028, 0, 0, 0),
                AscendC::DataCopyPadExtParams<float>(true, 0, 7, 0.0f)
            );
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);

            for (int w = 0; w < total_waves; ++w) {
                const int cur = w & 1;
                const int nxt = cur ^ 1;
                const int half_off = cur * 8192;
                const int rec_off = cur * 1056;

                if (w + 1 < total_waves) {
                    if (w >= 1) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(nxt);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nxt);
                    }
                    const int nw = w + 1;
                    const int nrow = active_ub.GetValue(nw / layers);
                    const int nlay = nw % layers;
                    const int64_t nsp = src.GetValue(nrow * src_stride);
                    const int ncnt = counts.GetValue(nrow);
                    const int nn = ncnt < 4 ? ncnt : 4;
                    auto nsb = (__gm__ bfloat16_t*)(cache_table ? table_ub.GetValue(nlay) : table.GetValue(nlay));
                    const int64_t nss = cache_table ? table_ub.GetValue(layers + nlay) : table.GetValue(layers + nlay);
                    auto nrb = (__gm__ float*)(
                        cache_table ? table_ub.GetValue(2 * layers + nlay) : table.GetValue(2 * layers + nlay)
                    );
                    const int64_t nrs = (
                        cache_table ? table_ub.GetValue(3 * layers + nlay) : table.GetValue(3 * layers + nlay)
                    );
                    state.SetGlobalBuffer(nsb + nsp * nss);
                    replay.SetGlobalBuffer(nrb + nsp * nrs);
                    AscendC::DataCopy(half[nxt * 8192], state[offset], 8192);
                    AscendC::DataCopyPad(
                        records[nxt * 1056], replay[head * 1028],
                        AscendC::DataCopyExtParams(nn, 1028, 0, 0, 0),
                        AscendC::DataCopyPadExtParams<float>(true, 0, 7, 0.0f)
                    );
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nxt);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(nxt);
                }

                const int cur_row = active_ub.GetValue(w / layers);
                const int cur_lay = w % layers;
                const int cur_cnt = counts.GetValue(cur_row);
                const int64_t cur_dst = finals.GetValue(cur_row);
                const int n = cur_cnt < 4 ? cur_cnt : 4;
                auto cur_sbase = (__gm__ bfloat16_t*)(
                    cache_table ? table_ub.GetValue(cur_lay) : table.GetValue(cur_lay)
                );
                const int64_t cur_sstride = (
                    cache_table ? table_ub.GetValue(layers + cur_lay) : table.GetValue(layers + cur_lay)
                );
                @BOUNDARY_DECL@

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(cur);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(cur);

                AscendC::Cast(initial[0], half[half_off], AscendC::RoundMode::CAST_NONE, 8192);
                AscendC::Duplicate(acc[0], 0.0f, 8192);
                float decay = 1.0f;
                @BOUNDARY_PLAN@
                AscendC::PipeBarrier<PIPE_V>();

                for (int step = n - 1; step >= 0; --step) {
                    const float d = records.GetValue(rec_off + step * 264 + 256);
                    AscendC::Muls(weighted[0], records[rec_off + step * 264 + 128], decay, 128);
                    AscendC::Brcb(
                        brcb_buf[0], records[rec_off + step * 264 + value], 8,
                        AscendC::BrcbRepeatParams(1, 8)
                    );
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(outer[0], weighted[0], brcb_buf[0], 64, 64,
                                 AscendC::BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                    AscendC::Mul(outer[64], weighted[64], brcb_buf[0], 64, 64,
                                 AscendC::BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(acc[0], acc[0], outer[0], 8192);
                    AscendC::PipeBarrier<PIPE_V>();
                    decay *= d;
                    @BOUNDARY_STEP@
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(cur);

                @BOUNDARY_WRITE@
                AscendC::Muls(initial[0], initial[0], decay, 8192);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(initial[0], initial[0], acc[0], 8192);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(half[half_off], initial[0], AscendC::RoundMode::CAST_RINT, 8192);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(cur);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(cur);
                state.SetGlobalBuffer(cur_sbase + cur_dst * cur_sstride);
                AscendC::DataCopy(state[offset], half[half_off], 8192);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(cur);
            }
            const int last_buf = (total_waves - 1) & 1;
            // The final iteration skips prefetch, so the penultimate slot's
            // reuse events have no consumer in the loop either.
            if (total_waves > 1) {
                const int prev_buf = last_buf ^ 1;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(prev_buf);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(prev_buf);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(last_buf);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(last_buf);
        }
    } else {
        // Serialized wave path for L=1 (preserves cross-row alias safety) or rows > 256.
        for (int cur_row = 0; cur_row < rows; ++cur_row) {
            const int cur_cnt = counts.GetValue(cur_row);
            const int64_t sp = src.GetValue(cur_row * src_stride);
            const int64_t cur_dst = finals.GetValue(cur_row);
            if (cur_cnt <= 0 || sp <= 0 || cur_dst <= 0) continue;
            const int n = cur_cnt < 4 ? cur_cnt : 4;
            for (int cur_lay = 0; cur_lay < layers; ++cur_lay) {
                const int half_off = 0;
                const int rec_off = 0;
                auto cur_sbase = (__gm__ bfloat16_t*)(
                    cache_table ? table_ub.GetValue(cur_lay) : table.GetValue(cur_lay)
                );
                const int64_t cur_sstride = (
                    cache_table ? table_ub.GetValue(layers + cur_lay) : table.GetValue(layers + cur_lay)
                );
                auto cur_rbase = (__gm__ float*)(
                    cache_table ? table_ub.GetValue(2 * layers + cur_lay) : table.GetValue(2 * layers + cur_lay)
                );
                const int64_t cur_rstride = (
                    cache_table ? table_ub.GetValue(3 * layers + cur_lay) : table.GetValue(3 * layers + cur_lay)
                );
                @BOUNDARY_DECL@

                state.SetGlobalBuffer(cur_sbase + sp * cur_sstride);
                replay.SetGlobalBuffer(cur_rbase + sp * cur_rstride);
                AscendC::DataCopy(half[0], state[offset], 8192);
                AscendC::DataCopyPad(
                    records[0], replay[head * 1028],
                    AscendC::DataCopyExtParams(n, 1028, 0, 0, 0),
                    AscendC::DataCopyPadExtParams<float>(true, 0, 7, 0.0f)
                );
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

                AscendC::Cast(initial[0], half[0], AscendC::RoundMode::CAST_NONE, 8192);
                AscendC::Duplicate(acc[0], 0.0f, 8192);
                float decay = 1.0f;
                @BOUNDARY_PLAN@
                AscendC::PipeBarrier<PIPE_V>();

                for (int step = n - 1; step >= 0; --step) {
                    const float d = records.GetValue(step * 264 + 256);
                    AscendC::Muls(weighted[0], records[step * 264 + 128], decay, 128);
                    AscendC::Brcb(
                        brcb_buf[0], records[step * 264 + value], 8,
                        AscendC::BrcbRepeatParams(1, 8)
                    );
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(outer[0], weighted[0], brcb_buf[0], 64, 64,
                                 AscendC::BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                    AscendC::Mul(outer[64], weighted[64], brcb_buf[0], 64, 64,
                                 AscendC::BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(acc[0], acc[0], outer[0], 8192);
                    AscendC::PipeBarrier<PIPE_V>();
                    decay *= d;
                    @BOUNDARY_STEP@
                }

                @BOUNDARY_WRITE@
                AscendC::Muls(initial[0], initial[0], decay, 8192);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(initial[0], initial[0], acc[0], 8192);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(half[0], initial[0], AscendC::RoundMode::CAST_RINT, 8192);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                state.SetGlobalBuffer(cur_sbase + cur_dst * cur_sstride);
                AscendC::DataCopy(state[offset], half[0], 8192);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            }
        }
    }
    // Retire pending work on every pipe before another kernel reuses the AIV.
    AscendC::PipeBarrier<PIPE_ALL>();
    """

    elem_bytes = {"bfloat16_t": 2, "float": 4, "int32_t": 4, "int64_t": 8}
    layout = [
        ("half", "bfloat16_t", 2 * 8192),
        ("records", "float", 2 * 1056),
        ("initial", "float", 8192),
        ("acc", "float", 8192),
        ("outer", "float", 8192),
        ("brcb_buf", "float", 512),
        ("weighted", "float", 128),
        ("table_ub", "int64_t", 256),
        ("active_ub", "int32_t", 256),
    ]
    if align:
        layout.append(("boundary_acc", "float", 8192))
    offset = 0
    bindings = []
    for name, dtype, count in layout:
        bindings.append(f"auto {name} = ascend_ub.GetWithOffset<{dtype}>({count}, {offset});")
        offset += count * elem_bytes[dtype]
    assert offset <= 184 * 1024
    code = "\n".join(bindings) + "\n" + code
    code = (
        code.replace("@BOUNDARY_DECL@", boundary_decl)
        .replace("@BOUNDARY_PLAN@", boundary_plan)
        .replace("@BOUNDARY_STEP@", boundary_step)
        .replace("@BOUNDARY_WRITE@", boundary_write)
    )

    @T.prim_func
    def recover_backward(
        state: T.Tensor((1,), "bfloat16"),
        replay: T.Tensor((1,), "float32"),
        table: T.Tensor((1,), "int64"),
        src: T.Tensor((1,), "int32"),
        counts: T.Tensor((1,), "int32"),
        finals: T.Tensor((1,), "int32"),
        bounds: T.Tensor((1,), "int32"),
        prefixes: T.Tensor((1,), "int32"),
        rows: T.int32,
        layers: T.int32,
        src_stride: T.int32,
    ):
        with T.Kernel(24, is_npu=True) as (core, sub):  # noqa: SIM117
            with T.Scope("V"):
                T._src_code(code)

    return tilelang.compile(
        recover_backward.with_attr("global_symbol", f"a3_recover_backward_v3_1_{int(align)}"),
        target="ascendc",
        platform=platform,
    )
