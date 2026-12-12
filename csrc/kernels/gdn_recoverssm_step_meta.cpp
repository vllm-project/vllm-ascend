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

#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))

class GdnRecoverSSMStepMetaKernel {
public:
    static constexpr int32_t kMetaElems = (gdn_recoverssm::kMaxRows + 1) * gdn_recoverssm::kMetaWidth;

    __aicore__ inline void Init(
        GM_ADDR starts_gm,
        GM_ADDR slots_gm,
        GM_ADDR meta_gm,
        int32_t tokens,
        int32_t rows,
        int32_t index_stride,
        int32_t pages,
        int32_t page_rows)
    {
        tokens_ = tokens;
        rows_ = rows;
        index_stride_ = index_stride;
        pages_ = pages;
        page_rows_ = page_rows;

        starts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(starts_gm));
        slots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_gm));
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(meta_gm));
        pipe_.InitBuffer(ub_, kMetaElems * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;
        auto meta_ub = ub_.GetWithOffset<int32_t>(kMetaElems, 0);
        const int32_t clamped_rows = rows_ < gdn_recoverssm::kMaxRows ? rows_ : gdn_recoverssm::kMaxRows;
        int32_t total = 0;

        for (int32_t row = 0; row < clamped_rows; ++row) {
            const int32_t begin = starts_.GetValue(row);
            const int32_t end = starts_.GetValue(row + 1);
            const bool valid = (begin >= 0) && (end <= tokens_) && (end > begin) &&
                (end - begin <= gdn_recoverssm::kWindow);
            if (valid) {
                const int32_t page = slots_.GetValue(row * index_stride_);
                const int32_t c = page < 0 ? 0 : (page > pages_ - 1 ? pages_ - 1 : page);
                const int32_t m_off = (1 + total) * gdn_recoverssm::kMetaWidth;
                meta_ub.SetValue(m_off + 0, page);
                meta_ub.SetValue(m_off + 1, c * page_rows_);
                meta_ub.SetValue(m_off + 2, begin);
                meta_ub.SetValue(m_off + 3, end);
                ++total;
            }
        }
        meta_ub.SetValue(0, total);
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        const int32_t out_elems = (clamped_rows + 1) * gdn_recoverssm::kMetaWidth;
        DataCopyExtParams p = {1, static_cast<uint32_t>(out_elems * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(meta_[0], meta_ub[0], p);
        PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::GlobalTensor<int32_t> starts_;
    AscendC::GlobalTensor<int32_t> slots_;
    AscendC::GlobalTensor<int32_t> meta_;
    int32_t tokens_{0};
    int32_t rows_{0};
    int32_t index_stride_{1};
    int32_t pages_{0};
    int32_t page_rows_{0};
};

extern "C" __global__ __aicore__ void gdn_recoverssm_step_meta_kernel(
    GM_ADDR starts, GM_ADDR slots, GM_ADDR meta,
    int32_t tokens, int32_t rows, int32_t index_stride,
    int32_t pages, int32_t page_rows)
{
    GdnRecoverSSMStepMetaKernel op;
    op.Init(starts, slots, meta, tokens, rows, index_stride, pages, page_rows);
    op.Process();
}

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

namespace vllm_ascend {

extern void gdn_recoverssm_step_meta_impl(
    void* stream, void* starts, void* slots, void* meta,
    int32_t tokens, int32_t rows, int32_t index_stride,
    int32_t pages, int32_t page_rows)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    gdn_recoverssm_step_meta_kernel<<<1, nullptr, stream>>>(
        starts, slots, meta, tokens, rows, index_stride, pages, page_rows);
#endif
}

}  // namespace vllm_ascend
