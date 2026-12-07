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

#include "gdn_recoverssm_common.h"
#include "types.h"

#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

class GdnRecoverSSMCommitFp32Kernel {
public:
    __aicore__ inline GdnRecoverSSMCommitFp32Kernel() = default;

    __aicore__ inline void Init(
        GM_ADDR table_gm, GM_ADDR source_gm, GM_ADDR counts_gm,
        GM_ADDR final_gm, GM_ADDR boundary_gm, GM_ADDR prefix_gm,
        int32_t layers, int32_t batch, int32_t heads, int32_t index_stride, int32_t align)
    {
        layers_ = layers;
        batch_ = batch;
        heads_ = heads;
        index_stride_ = index_stride;
        align_ = (align != 0);

        table_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(table_gm));
        source_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(source_gm));
        counts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts_gm));
        final_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(final_gm));
        boundary_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(boundary_gm));
        prefix_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prefix_gm));

        // UB: h (64KB) + outer (64KB) + records (4*264*4B) + brcb_scratch (1024*4B) ~ 137KB < 192KB.
        pipe_.InitBuffer(ub_, 144 * 1024);
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;
        using namespace gdn_recoverssm;

        constexpr int32_t kStateElems = kHeadDim * kHeadDim;
        uint32_t off = 0;
        auto h = AllocUb<float>(ub_, kStateElems, off);
        auto outer = AllocUb<float>(ub_, kStateElems, off);
        auto records = AllocUb<float>(ub_, kWindow * kRecordUbPitch, off);
        auto brcb_scratch = AllocUb<float>(ub_, kHeadDim * 8, off);

        GlobalTensor<float> state_gm;
        GlobalTensor<float> replay_gm;

        const int32_t total_jobs = batch_ * layers_ * heads_;
        const int32_t block_num = GetBlockNum();
        const BinaryRepeatParams outer_params(1, 0, 1, 16, 1, 0);

        for (int32_t job = GetBlockIdx(); job < total_jobs; job += block_num) {
            const int32_t row = job / (heads_ * layers_);
            const int32_t layer = (job / heads_) % layers_;
            const int32_t head = job % heads_;

            const int32_t n = counts_.GetValue(row);
            const int32_t s = source_.GetValue(row * index_stride_);
            const int32_t f = final_.GetValue(row);
            if (s <= 0 || f <= 0 || n <= 0) {
                continue;
            }
            const int32_t b = boundary_.GetValue(row);
            const int32_t length = prefix_.GetValue(row);
            const int32_t step_limit = n < kWindow ? n : kWindow;

            auto state_base = reinterpret_cast<__gm__ float*>(table_.GetValue(layer));
            const int64_t state_stride = table_.GetValue(layers_ + layer);
            auto replay_base = reinterpret_cast<__gm__ float*>(table_.GetValue(2 * layers_ + layer));
            const int64_t replay_stride = table_.GetValue(3 * layers_ + layer);
            const int64_t hv_offset = static_cast<int64_t>(head) * kStateElems;

            state_gm.SetGlobalBuffer(state_base + static_cast<int64_t>(s) * state_stride + hv_offset);
            replay_gm.SetGlobalBuffer(
                replay_base + static_cast<int64_t>(s) * replay_stride +
                static_cast<int64_t>(head) * kWindow * kRecordGmPitch);

            DataCopy(h, state_gm, kStateElems);
            DataCopyPad(
                records, replay_gm,
                DataCopyExtParams{static_cast<uint16_t>(step_limit), static_cast<uint32_t>(kRecordGmPitch * sizeof(float)), 0, 0, 0},
                DataCopyPadExtParams<float>{true, 0, 7, 0.0f});
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            const bool need_boundary = align_ && (b > 0) && ((b != f) || (length != n));
            if (need_boundary && (length <= 0 || length > step_limit)) {
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                state_gm.SetGlobalBuffer(state_base + static_cast<int64_t>(b) * state_stride + hv_offset);
                DataCopy(state_gm, h, kStateElems);
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
            }

            for (int32_t step = 0; step < step_limit; ++step) {
                const int32_t rec_off = step * kRecordUbPitch;
                SetFlag<HardEvent::V_S>(0);
                WaitFlag<HardEvent::V_S>(0);
                const float decay = records.GetValue(rec_off + 2 * kHeadDim);
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);

                Muls(h, h, decay, kStateElems);
                PipeBarrier<PIPE_V>();
                Brcb(brcb_scratch, records[rec_off], kHeadDim / 8, BrcbRepeatParams(1, 8));
                PipeBarrier<PIPE_V>();
                Mul(outer[0], brcb_scratch, records[rec_off + kHeadDim], uint64_t(64), kHeadDim, outer_params);
                Mul(outer[64], brcb_scratch, records[rec_off + kHeadDim + 64], uint64_t(64), kHeadDim, outer_params);
                PipeBarrier<PIPE_V>();
                Add(h, h, outer, kStateElems);
                PipeBarrier<PIPE_V>();

                if (need_boundary && (step + 1 == length)) {
                    SetFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::V_MTE3>(0);
                    state_gm.SetGlobalBuffer(state_base + static_cast<int64_t>(b) * state_stride + hv_offset);
                    DataCopy(state_gm, h, kStateElems);
                    SetFlag<HardEvent::MTE3_V>(0);
                    WaitFlag<HardEvent::MTE3_V>(0);
                }
            }

            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            state_gm.SetGlobalBuffer(state_base + static_cast<int64_t>(f) * state_stride + hv_offset);
            DataCopy(state_gm, h, kStateElems);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::GlobalTensor<int64_t> table_;
    AscendC::GlobalTensor<int32_t> source_, counts_, final_, boundary_, prefix_;
    int32_t layers_{0}, batch_{0}, heads_{0}, index_stride_{1};
    bool align_{false};
};

extern "C" __global__ __aicore__ void gdn_recoverssm_commit_fp32_kernel(
    GM_ADDR table, GM_ADDR source, GM_ADDR counts, GM_ADDR final_idx, GM_ADDR boundary, GM_ADDR prefix,
    int32_t layers, int32_t batch, int32_t heads, int32_t index_stride, int32_t align)
{
    GdnRecoverSSMCommitFp32Kernel op;
    op.Init(table, source, counts, final_idx, boundary, prefix, layers, batch, heads, index_stride, align);
    op.Process();
}

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

namespace vllm_ascend {

extern void gdn_recoverssm_commit_fp32_impl(
    void* stream, void* table, void* source, void* counts, void* final_idx, void* boundary, void* prefix,
    int32_t layers, int32_t batch, int32_t heads, int32_t index_stride, bool align, uint32_t block_dim)
{
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    gdn_recoverssm_commit_fp32_kernel<<<block_dim, nullptr, stream>>>(
        table, source, counts, final_idx, boundary, prefix, layers, batch, heads, index_stride, align ? 1 : 0);
#endif
}

}  // namespace vllm_ascend
