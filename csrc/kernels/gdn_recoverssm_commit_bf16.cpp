/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel_operator.h"
#include "types.h"

#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

template <bool Align>
class GdnRecoverSSMCommitBf16Kernel {
public:
    __aicore__ inline GdnRecoverSSMCommitBf16Kernel() = default;

    __aicore__ inline void Init(
        GM_ADDR table_gm,
        GM_ADDR src_gm,
        GM_ADDR counts_gm,
        GM_ADDR finals_gm,
        GM_ADDR bounds_gm,
        GM_ADDR prefixes_gm,
        int32_t rows,
        int32_t layers,
        int32_t src_stride)
    {
        rows_ = rows;
        layers_ = layers;
        src_stride_ = src_stride;

        table_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(table_gm));
        src_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src_gm));
        counts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts_gm));
        finals_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(finals_gm));
        bounds_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bounds_gm));
        prefixes_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prefixes_gm));

        const uint32_t total_ub = Align ? 184u * 1024u : 152u * 1024u;
        pipe_.InitBuffer(ub_, total_ub);
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;

        uint32_t off = 0;
        auto half = ub_.GetWithOffset<bfloat16_t>(2 * 8192, off);
        off += 2 * 8192 * sizeof(bfloat16_t);
        auto records = ub_.GetWithOffset<float>(2 * 1056, off);
        off += 2 * 1056 * sizeof(float);
        auto initial = ub_.GetWithOffset<float>(8192, off);
        off += 8192 * sizeof(float);
        auto acc = ub_.GetWithOffset<float>(8192, off);
        off += 8192 * sizeof(float);
        auto outer = ub_.GetWithOffset<float>(8192, off);
        off += 8192 * sizeof(float);
        auto brcb_buf = ub_.GetWithOffset<float>(512, off);
        off += 512 * sizeof(float);
        auto weighted = ub_.GetWithOffset<float>(128, off);
        off += 128 * sizeof(float);
        auto table_ub = ub_.GetWithOffset<int64_t>(256, off);
        off += 256 * sizeof(int64_t);
        auto active_ub = ub_.GetWithOffset<int32_t>(256, off);
        off += 256 * sizeof(int32_t);
        LocalTensor<float> boundary_acc;
        if constexpr (Align) {
            boundary_acc = ub_.GetWithOffset<float>(8192, off);
        }

        // 24 V-heads * 2 value-tiles (64x128 each) = 48 AIV lanes.
        const int32_t lane_id = GetBlockIdx();
        const int32_t head = lane_id >> 1;
        const int32_t value = (lane_id & 1) << 6;
        const int32_t offset = head * 16384 + value * 128;

        GlobalTensor<bfloat16_t> state;
        GlobalTensor<float> replay;

        const bool cache_table = layers_ > 0 && layers_ <= 64;
        if (cache_table) {
            DataCopyPad(
                table_ub[0],
                table_[0],
                DataCopyExtParams(1, static_cast<uint32_t>(layers_ * 4 * sizeof(int64_t)), 0, 0, 0),
                DataCopyPadExtParams<int64_t>(false, 0, 0, 0));
            SetFlag<HardEvent::MTE2_S>(3);
            WaitFlag<HardEvent::MTE2_S>(3);
        }

        int32_t num_active = 0;
        const bool use_active_ub = rows_ <= 256;
        if (use_active_ub) {
            for (int32_t r = 0; r < rows_; ++r) {
                const int32_t c = counts_.GetValue(r);
                const int64_t sp = src_.GetValue(r * src_stride_);
                const int64_t dp = finals_.GetValue(r);
                if (c > 0 && sp > 0 && dp > 0) {
                    active_ub.SetValue(num_active, r);
                    ++num_active;
                }
            }
        }

        #define GET_TABLE(idx) (cache_table ? table_ub.GetValue(idx) : table_.GetValue(idx))

        if (use_active_ub && layers_ > 1) {
            const int32_t total_waves = num_active * layers_;
            if (total_waves > 0) {
                const int32_t r0 = active_ub.GetValue(0);
                const int64_t sp0 = src_.GetValue(r0 * src_stride_);
                const int32_t c0 = counts_.GetValue(r0);
                const int32_t n0 = c0 < 4 ? c0 : 4;
                auto sb0 = reinterpret_cast<__gm__ bfloat16_t*>(GET_TABLE(0));
                const int64_t ss0 = GET_TABLE(layers_);
                auto rb0 = reinterpret_cast<__gm__ float*>(GET_TABLE(2 * layers_));
                const int64_t rs0 = GET_TABLE(3 * layers_);
                state.SetGlobalBuffer(sb0 + sp0 * ss0);
                replay.SetGlobalBuffer(rb0 + sp0 * rs0);
                DataCopy(half[0], state[offset], 8192);
                DataCopyPad(
                    records[0],
                    replay[head * 1028],
                    DataCopyExtParams(static_cast<uint16_t>(n0), 1028, 0, 0, 0),
                    DataCopyPadExtParams<float>(true, 0, 7, 0.0f));
                SetFlag<HardEvent::MTE2_V>(0);
                SetFlag<HardEvent::MTE2_S>(0);

                for (int32_t w = 0; w < total_waves; ++w) {
                    const int32_t cur = w & 1;
                    const int32_t nxt = cur ^ 1;
                    const int32_t half_off = cur * 8192;
                    const int32_t rec_off = cur * 1056;

                    if (w + 1 < total_waves) {
                        if (w >= 1) {
                            WaitFlag<HardEvent::MTE3_MTE2>(nxt);
                            WaitFlag<HardEvent::V_MTE2>(nxt);
                        }
                        const int32_t nw = w + 1;
                        const int32_t nrow = active_ub.GetValue(nw / layers_);
                        const int32_t nlay = nw % layers_;
                        const int64_t nsp = src_.GetValue(nrow * src_stride_);
                        const int32_t ncnt = counts_.GetValue(nrow);
                        const int32_t nn = ncnt < 4 ? ncnt : 4;
                        auto nsb = reinterpret_cast<__gm__ bfloat16_t*>(GET_TABLE(nlay));
                        const int64_t nss = GET_TABLE(layers_ + nlay);
                        auto nrb = reinterpret_cast<__gm__ float*>(GET_TABLE(2 * layers_ + nlay));
                        const int64_t nrs = GET_TABLE(3 * layers_ + nlay);
                        state.SetGlobalBuffer(nsb + nsp * nss);
                        replay.SetGlobalBuffer(nrb + nsp * nrs);
                        DataCopy(half[nxt * 8192], state[offset], 8192);
                        DataCopyPad(
                            records[nxt * 1056],
                            replay[head * 1028],
                            DataCopyExtParams(static_cast<uint16_t>(nn), 1028, 0, 0, 0),
                            DataCopyPadExtParams<float>(true, 0, 7, 0.0f));
                        SetFlag<HardEvent::MTE2_V>(nxt);
                        SetFlag<HardEvent::MTE2_S>(nxt);
                    }

                    const int32_t cur_row = active_ub.GetValue(w / layers_);
                    const int32_t cur_lay = w % layers_;
                    const int32_t cur_cnt = counts_.GetValue(cur_row);
                    const int64_t cur_dst = finals_.GetValue(cur_row);
                    const int32_t n = cur_cnt < 4 ? cur_cnt : 4;
                    auto cur_sbase = reinterpret_cast<__gm__ bfloat16_t*>(GET_TABLE(cur_lay));
                    const int64_t cur_sstride = GET_TABLE(layers_ + cur_lay);

                    int64_t cur_bpage = 0;
                    int32_t cur_prefix = 0;
                    bool write_boundary = false;

                    WaitFlag<HardEvent::MTE2_V>(cur);
                    WaitFlag<HardEvent::MTE2_S>(cur);

                    Cast(initial[0], half[half_off], RoundMode::CAST_NONE, 8192);
                    Duplicate(acc[0], 0.0f, 8192);
                    float decay = 1.0f;
                    float boundary_decay = 1.0f;
                    if constexpr (Align) {
                        cur_bpage = bounds_.GetValue(cur_row);
                        cur_prefix = prefixes_.GetValue(cur_row);
                        write_boundary = cur_bpage > 0 && (cur_bpage != cur_dst || cur_prefix != cur_cnt);
                        if (write_boundary) {
                            Duplicate(boundary_acc[0], 0.0f, 8192);
                        }
                    }
                    PipeBarrier<PIPE_V>();

                    for (int32_t step = n - 1; step >= 0; --step) {
                        const float d = records.GetValue(rec_off + step * 264 + 256);
                        Muls(weighted[0], records[rec_off + step * 264 + 128], decay, 128);
                        Brcb(brcb_buf[0], records[rec_off + step * 264 + value], 8, BrcbRepeatParams(1, 8));
                        PipeBarrier<PIPE_V>();
                        Mul(outer[0], weighted[0], brcb_buf[0], 64, 64, BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                        Mul(outer[64], weighted[64], brcb_buf[0], 64, 64, BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                        PipeBarrier<PIPE_V>();
                        Add(acc[0], acc[0], outer[0], 8192);
                        PipeBarrier<PIPE_V>();
                        decay *= d;
                        if constexpr (Align) {
                            if (write_boundary && step < cur_prefix) {
                                Muls(weighted[0], records[rec_off + step * 264 + 128], boundary_decay, 128);
                                PipeBarrier<PIPE_V>();
                                Mul(outer[0], weighted[0], brcb_buf[0], 64, 64, BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                                Mul(outer[64], weighted[64], brcb_buf[0], 64, 64, BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                                PipeBarrier<PIPE_V>();
                                Add(boundary_acc[0], boundary_acc[0], outer[0], 8192);
                                PipeBarrier<PIPE_V>();
                                boundary_decay *= d;
                            }
                        }
                    }
                    SetFlag<HardEvent::V_MTE2>(cur);

                    if constexpr (Align) {
                        if (write_boundary) {
                            Muls(outer[0], initial[0], boundary_decay, 8192);
                            PipeBarrier<PIPE_V>();
                            Add(outer[0], outer[0], boundary_acc[0], 8192);
                            PipeBarrier<PIPE_V>();
                            Cast(half[half_off], outer[0], RoundMode::CAST_RINT, 8192);
                            SetFlag<HardEvent::V_MTE3>(2);
                            WaitFlag<HardEvent::V_MTE3>(2);
                            state.SetGlobalBuffer(cur_sbase + cur_bpage * cur_sstride);
                            DataCopy(state[offset], half[half_off], 8192);
                            SetFlag<HardEvent::MTE3_V>(2);
                            WaitFlag<HardEvent::MTE3_V>(2);
                        }
                    }
                    Muls(initial[0], initial[0], decay, 8192);
                    PipeBarrier<PIPE_V>();
                    Add(initial[0], initial[0], acc[0], 8192);
                    PipeBarrier<PIPE_V>();
                    Cast(half[half_off], initial[0], RoundMode::CAST_RINT, 8192);
                    SetFlag<HardEvent::V_MTE3>(cur);
                    WaitFlag<HardEvent::V_MTE3>(cur);
                    state.SetGlobalBuffer(cur_sbase + cur_dst * cur_sstride);
                    DataCopy(state[offset], half[half_off], 8192);
                    SetFlag<HardEvent::MTE3_MTE2>(cur);
                }
                const int32_t last_buf = (total_waves - 1) & 1;
                if (total_waves > 1) {
                    const int32_t prev_buf = last_buf ^ 1;
                    WaitFlag<HardEvent::MTE3_MTE2>(prev_buf);
                    WaitFlag<HardEvent::V_MTE2>(prev_buf);
                }
                WaitFlag<HardEvent::MTE3_MTE2>(last_buf);
                WaitFlag<HardEvent::V_MTE2>(last_buf);
            }
        } else {
            for (int32_t cur_row = 0; cur_row < rows_; ++cur_row) {
                const int32_t cur_cnt = counts_.GetValue(cur_row);
                const int64_t sp = src_.GetValue(cur_row * src_stride_);
                const int64_t cur_dst = finals_.GetValue(cur_row);
                if (cur_cnt <= 0 || sp <= 0 || cur_dst <= 0) {
                    continue;
                }
                const int32_t n = cur_cnt < 4 ? cur_cnt : 4;
                for (int32_t cur_lay = 0; cur_lay < layers_; ++cur_lay) {
                    auto cur_sbase = reinterpret_cast<__gm__ bfloat16_t*>(GET_TABLE(cur_lay));
                    const int64_t cur_sstride = GET_TABLE(layers_ + cur_lay);
                    auto cur_rbase = reinterpret_cast<__gm__ float*>(GET_TABLE(2 * layers_ + cur_lay));
                    const int64_t cur_rstride = GET_TABLE(3 * layers_ + cur_lay);

                    state.SetGlobalBuffer(cur_sbase + sp * cur_sstride);
                    replay.SetGlobalBuffer(cur_rbase + sp * cur_rstride);
                    DataCopy(half[0], state[offset], 8192);
                    DataCopyPad(
                        records[0],
                        replay[head * 1028],
                        DataCopyExtParams(static_cast<uint16_t>(n), 1028, 0, 0, 0),
                        DataCopyPadExtParams<float>(true, 0, 7, 0.0f));
                    SetFlag<HardEvent::MTE2_V>(0);
                    WaitFlag<HardEvent::MTE2_V>(0);
                    SetFlag<HardEvent::MTE2_S>(0);
                    WaitFlag<HardEvent::MTE2_S>(0);

                    Cast(initial[0], half[0], RoundMode::CAST_NONE, 8192);
                    Duplicate(acc[0], 0.0f, 8192);
                    float decay = 1.0f;
                    float boundary_decay = 1.0f;
                    int64_t cur_bpage = 0;
                    int32_t cur_prefix = 0;
                    bool write_boundary = false;
                    if constexpr (Align) {
                        cur_bpage = bounds_.GetValue(cur_row);
                        cur_prefix = prefixes_.GetValue(cur_row);
                        write_boundary = cur_bpage > 0 && (cur_bpage != cur_dst || cur_prefix != cur_cnt);
                        if (write_boundary) {
                            Duplicate(boundary_acc[0], 0.0f, 8192);
                        }
                    }
                    PipeBarrier<PIPE_V>();

                    for (int32_t step = n - 1; step >= 0; --step) {
                        const float d = records.GetValue(step * 264 + 256);
                        Muls(weighted[0], records[step * 264 + 128], decay, 128);
                        Brcb(brcb_buf[0], records[step * 264 + value], 8, BrcbRepeatParams(1, 8));
                        PipeBarrier<PIPE_V>();
                        Mul(outer[0], weighted[0], brcb_buf[0], 64, 64, BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                        Mul(outer[64], weighted[64], brcb_buf[0], 64, 64, BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                        PipeBarrier<PIPE_V>();
                        Add(acc[0], acc[0], outer[0], 8192);
                        PipeBarrier<PIPE_V>();
                        decay *= d;
                        if constexpr (Align) {
                            if (write_boundary && step < cur_prefix) {
                                Muls(weighted[0], records[step * 264 + 128], boundary_decay, 128);
                                PipeBarrier<PIPE_V>();
                                Mul(outer[0], weighted[0], brcb_buf[0], 64, 64, BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                                Mul(outer[64], weighted[64], brcb_buf[0], 64, 64, BinaryRepeatParams(1, 1, 0, 16, 0, 1));
                                PipeBarrier<PIPE_V>();
                                Add(boundary_acc[0], boundary_acc[0], outer[0], 8192);
                                PipeBarrier<PIPE_V>();
                                boundary_decay *= d;
                            }
                        }
                    }

                    if constexpr (Align) {
                        if (write_boundary) {
                            Muls(outer[0], initial[0], boundary_decay, 8192);
                            PipeBarrier<PIPE_V>();
                            Add(outer[0], outer[0], boundary_acc[0], 8192);
                            PipeBarrier<PIPE_V>();
                            Cast(half[0], outer[0], RoundMode::CAST_RINT, 8192);
                            SetFlag<HardEvent::V_MTE3>(2);
                            WaitFlag<HardEvent::V_MTE3>(2);
                            state.SetGlobalBuffer(cur_sbase + cur_bpage * cur_sstride);
                            DataCopy(state[offset], half[0], 8192);
                            SetFlag<HardEvent::MTE3_V>(2);
                            WaitFlag<HardEvent::MTE3_V>(2);
                        }
                    }
                    Muls(initial[0], initial[0], decay, 8192);
                    PipeBarrier<PIPE_V>();
                    Add(initial[0], initial[0], acc[0], 8192);
                    PipeBarrier<PIPE_V>();
                    Cast(half[0], initial[0], RoundMode::CAST_RINT, 8192);
                    SetFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::V_MTE3>(0);
                    state.SetGlobalBuffer(cur_sbase + cur_dst * cur_sstride);
                    DataCopy(state[offset], half[0], 8192);
                    SetFlag<HardEvent::MTE3_MTE2>(0);
                    WaitFlag<HardEvent::MTE3_MTE2>(0);
                }
            }
        }
        #undef GET_TABLE
        PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::GlobalTensor<int64_t> table_;
    AscendC::GlobalTensor<int32_t> src_;
    AscendC::GlobalTensor<int32_t> counts_;
    AscendC::GlobalTensor<int32_t> finals_;
    AscendC::GlobalTensor<int32_t> bounds_;
    AscendC::GlobalTensor<int32_t> prefixes_;
    int32_t rows_{0};
    int32_t layers_{0};
    int32_t src_stride_{1};
};

#define DEFINE_GDN_COMMIT_BF16_KERNEL(SUFFIX, ALIGN_VAL)                                                       \
    extern "C" __global__ __aicore__ void gdn_recoverssm_commit_bf16_##SUFFIX(                                 \
        GM_ADDR table,                                                                                         \
        GM_ADDR src,                                                                                           \
        GM_ADDR counts,                                                                                        \
        GM_ADDR finals,                                                                                        \
        GM_ADDR bounds,                                                                                        \
        GM_ADDR prefixes,                                                                                      \
        int32_t rows,                                                                                          \
        int32_t layers,                                                                                        \
        int32_t src_stride)                                                                                    \
    {                                                                                                          \
        GdnRecoverSSMCommitBf16Kernel<ALIGN_VAL> op;                                                           \
        op.Init(table, src, counts, finals, bounds, prefixes, rows, layers, src_stride);                       \
        op.Process();                                                                                          \
    }

DEFINE_GDN_COMMIT_BF16_KERNEL(a0, false)
DEFINE_GDN_COMMIT_BF16_KERNEL(a1, true)

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

namespace vllm_ascend {

extern void gdn_recoverssm_commit_bf16_impl(
    void* stream,
    void* table,
    void* src,
    void* counts,
    void* finals,
    void* bounds,
    void* prefixes,
    int32_t rows,
    int32_t layers,
    int32_t src_stride,
    bool align)
{
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    if (align) {
        gdn_recoverssm_commit_bf16_a1<<<48, nullptr, stream>>>(
            table, src, counts, finals, bounds, prefixes, rows, layers, src_stride);
    } else {
        gdn_recoverssm_commit_bf16_a0<<<48, nullptr, stream>>>(
            table, src, counts, finals, bounds, prefixes, rows, layers, src_stride);
    }
#endif
}

}  // namespace vllm_ascend
