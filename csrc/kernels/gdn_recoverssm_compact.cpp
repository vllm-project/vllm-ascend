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

class GdnRecoverSSMCompactKernel {
public:
    __aicore__ inline GdnRecoverSSMCompactKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR base_addr_gm, GM_ADDR block_strides_gm, GM_ADDR token_strides_gm,
        GM_ADDR source_gm, GM_ADDR counts_gm, GM_ADDR finals_gm,
        GM_ADDR boundaries_gm, GM_ADDR lengths_gm,
        int32_t rows, int32_t layers, int32_t src_stride, int32_t null_page,
        int32_t channels, int32_t history, int32_t tile, int32_t align, int32_t index_is_i64)
    {
        rows_ = rows;
        layers_ = layers;
        src_stride_ = src_stride;
        null_page_ = null_page;
        channels_ = channels;
        history_ = history;
        tile_ = tile;
        parts_ = channels / tile;
        align_ = (align != 0);
        index_is_i64_ = (index_is_i64 != 0);

        base_addr_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(base_addr_gm));
        block_strides_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(block_strides_gm));
        token_strides_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(token_strides_gm));
        source_i32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(source_gm));
        source_i64_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(source_gm));
        counts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts_gm));
        finals_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(finals_gm));
        boundaries_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(boundaries_gm));
        lengths_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths_gm));

        const uint32_t snap_bytes = static_cast<uint32_t>(history_) * static_cast<uint32_t>(tile_) * sizeof(bfloat16_t);
        const uint32_t total_ub = (align_ ? 2u : 1u) * snap_bytes + 3u * 64u * sizeof(int64_t) + 256u * sizeof(int32_t);
        pipe_.InitBuffer(ub_, total_ub);
    }

    __aicore__ inline void Process()
    {
        const int32_t lane = AscendC::GetBlockIdx();
        const int32_t block_num = AscendC::GetBlockNum();
        const uint32_t elements = static_cast<uint32_t>(history_) * static_cast<uint32_t>(tile_);
        uint32_t offset = 0;

        auto snapshot = ub_.GetWithOffset<bfloat16_t>(elements, offset);
        offset += elements * sizeof(bfloat16_t);
        AscendC::LocalTensor<bfloat16_t> edge_snapshot;
        if (align_) {
            edge_snapshot = ub_.GetWithOffset<bfloat16_t>(elements, offset);
            offset += elements * sizeof(bfloat16_t);
        }
        auto base_ub = ub_.GetWithOffset<int64_t>(64, offset);
        offset += 64 * sizeof(int64_t);
        auto bstride_ub = ub_.GetWithOffset<int64_t>(64, offset);
        offset += 64 * sizeof(int64_t);
        auto tstride_ub = ub_.GetWithOffset<int64_t>(64, offset);
        offset += 64 * sizeof(int64_t);
        auto active_ub = ub_.GetWithOffset<int32_t>(256, offset);

        AscendC::GlobalTensor<bfloat16_t> page;

        const bool cache_tables = layers_ > 0 && layers_ <= 64;
        if (cache_tables) {
            const uint32_t bytes = static_cast<uint32_t>(layers_) * sizeof(int64_t);
            const AscendC::DataCopyExtParams tcopy(1, bytes, 0, 0, 0);
            const AscendC::DataCopyPadExtParams<int64_t> tpad(false, 0, 0, 0);
            AscendC::DataCopyPad(base_ub[0], base_addr_[0], tcopy, tpad);
            AscendC::DataCopyPad(bstride_ub[0], block_strides_[0], tcopy, tpad);
            AscendC::DataCopyPad(tstride_ub[0], token_strides_[0], tcopy, tpad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);
        }

        int32_t num_active = 0;
        const bool use_active_ub = rows_ <= 256;
        if (use_active_ub) {
            for (int32_t r = 0; r < rows_; ++r) {
                const int64_t from = ReadSource(r * src_stride_);
                const int32_t n = counts_.GetValue(r);
                const int64_t to = static_cast<int64_t>(finals_.GetValue(r));
                if (from > null_page_ && n > 0 && to > null_page_) {
                    active_ub.SetValue(num_active, r);
                    ++num_active;
                }
            }
        }

        const int64_t effective_rows = use_active_ub ? static_cast<int64_t>(num_active) : static_cast<int64_t>(rows_);
        const int64_t total_jobs = effective_rows * layers_ * parts_;
        const uint32_t tile_bytes = static_cast<uint32_t>(tile_) * sizeof(bfloat16_t);

        for (int64_t job = lane; job < total_jobs; job += block_num) {
            const int32_t r_idx = static_cast<int32_t>(job / (static_cast<int64_t>(layers_) * parts_));
            const int32_t row = use_active_ub ? active_ub.GetValue(r_idx) : r_idx;
            const int32_t layer = static_cast<int32_t>((job / parts_) % layers_);
            const int32_t channel = static_cast<int32_t>(job % parts_) * tile_;
            const int64_t from = ReadSource(row * src_stride_);
            const int32_t n = counts_.GetValue(row);
            const int64_t to = static_cast<int64_t>(finals_.GetValue(row));
            if (!use_active_ub && (from <= null_page_ || n <= 0 || to <= null_page_)) {
                continue;
            }

            auto base = reinterpret_cast<__gm__ bfloat16_t*>(
                cache_tables ? base_ub.GetValue(layer) : base_addr_.GetValue(layer));
            const int64_t page_stride = cache_tables ? bstride_ub.GetValue(layer) : block_strides_.GetValue(layer);
            const int64_t token_stride = cache_tables ? tstride_ub.GetValue(layer) : token_strides_.GetValue(layer);
            const uint32_t gap = static_cast<uint32_t>((token_stride - tile_) * sizeof(bfloat16_t));
            const AscendC::DataCopyExtParams load(static_cast<uint16_t>(history_), tile_bytes, gap, 0, 0);
            const AscendC::DataCopyExtParams store(static_cast<uint16_t>(history_), tile_bytes, 0, gap, 0);

            page.SetGlobalBuffer(base + from * page_stride);
            AscendC::DataCopyPad(
                snapshot[0],
                page[static_cast<int64_t>(n - 1) * token_stride + channel],
                load,
                AscendC::DataCopyPadExtParams<bfloat16_t>(false, 0, 0, 0));

            int64_t edge = -1;
            int32_t prefix = 0;
            if (align_) {
                edge = static_cast<int64_t>(boundaries_.GetValue(row));
                prefix = lengths_.GetValue(row);
                if (edge > null_page_ && prefix > 0) {
                    AscendC::DataCopyPad(
                        edge_snapshot[0],
                        page[static_cast<int64_t>(prefix - 1) * token_stride + channel],
                        load,
                        AscendC::DataCopyPadExtParams<bfloat16_t>(false, 0, 0, 0));
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);

            if (align_ && edge > null_page_ && prefix > 0) {
                page.SetGlobalBuffer(base + edge * page_stride);
                AscendC::DataCopyPad(page[channel], edge_snapshot[0], store);
                AscendC::PipeBarrier<PIPE_MTE3>();
            }
            page.SetGlobalBuffer(base + to * page_stride);
            AscendC::DataCopyPad(page[channel], snapshot[0], store);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline int64_t ReadSource(int32_t idx) const
    {
        return index_is_i64_ ? source_i64_.GetValue(idx) : static_cast<int64_t>(source_i32_.GetValue(idx));
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::GlobalTensor<int64_t> base_addr_, block_strides_, token_strides_;
    AscendC::GlobalTensor<int32_t> source_i32_, counts_, finals_, boundaries_, lengths_;
    AscendC::GlobalTensor<int64_t> source_i64_;
    int32_t rows_{0}, layers_{0}, src_stride_{1}, null_page_{0}, channels_{0}, history_{0}, tile_{0}, parts_{0};
    bool align_{false}, index_is_i64_{false};
};

extern "C" __global__ __aicore__ void gdn_recoverssm_compact_kernel(
    GM_ADDR base_addr, GM_ADDR block_strides, GM_ADDR token_strides,
    GM_ADDR source, GM_ADDR counts, GM_ADDR finals, GM_ADDR boundaries, GM_ADDR lengths,
    int32_t rows, int32_t layers, int32_t src_stride, int32_t null_page,
    int32_t channels, int32_t history, int32_t tile, int32_t align, int32_t index_is_i64)
{
    GdnRecoverSSMCompactKernel op;
    op.Init(base_addr, block_strides, token_strides, source, counts, finals, boundaries, lengths,
            rows, layers, src_stride, null_page, channels, history, tile, align, index_is_i64);
    op.Process();
}

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

namespace vllm_ascend {

extern void gdn_recoverssm_compact_impl(
    void* stream, void* base_addr, void* block_strides, void* token_strides,
    void* source, void* counts, void* finals, void* boundaries, void* lengths,
    int32_t rows, int32_t layers, int32_t src_stride, int32_t null_page,
    int32_t channels, int32_t history, int32_t tile, bool align, bool index_is_int64, uint32_t block_dim)
{
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
    gdn_recoverssm_compact_kernel<<<block_dim, nullptr, stream>>>(
        base_addr, block_strides, token_strides, source, counts, finals, boundaries, lengths,
        rows, layers, src_stride, null_page, channels, history, tile,
        align ? 1 : 0, index_is_int64 ? 1 : 0);
#endif
}

}  // namespace vllm_ascend
