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
        int32_t src_stride,
        int32_t num_v_heads)
    {
        rows_ = rows;
        layers_ = layers;
        src_stride_ = src_stride;
        num_v_heads_ = num_v_heads;

        table_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(table_gm));
        src_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src_gm));
        counts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts_gm));
        finals_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(finals_gm));
        bounds_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bounds_gm));
        prefixes_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prefixes_gm));

        constexpr uint32_t total_ub = Align ? sizeof(UbLayout) : offsetof(UbLayout, boundary_acc);
        pipe_.InitBuffer(ub_, total_ub);
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;

        if (rows_ == 0 || layers_ == 0) {
            return;
        }

        auto half_in = GDN_UB_VIEW(ub_, UbLayout, half_in);
        auto half_out = GDN_UB_VIEW(ub_, UbLayout, half_out);
        auto records = GDN_UB_VIEW(ub_, UbLayout, records);
        auto acc = GDN_UB_VIEW(ub_, UbLayout, acc);
        auto outer = GDN_UB_VIEW(ub_, UbLayout, outer);
        auto broadcasts = GDN_UB_VIEW(ub_, UbLayout, broadcasts);
        auto weighted = GDN_UB_VIEW(ub_, UbLayout, weighted);
        auto table_ub = GDN_UB_VIEW(ub_, UbLayout, table_ub);
        auto counts = GDN_UB_VIEW(ub_, UbLayout, counts);
        auto finals = GDN_UB_VIEW(ub_, UbLayout, finals);
        auto bounds = GDN_UB_VIEW(ub_, UbLayout, bounds);
        auto prefixes = GDN_UB_VIEW(ub_, UbLayout, prefixes);
        auto src = GDN_UB_VIEW(ub_, UbLayout, src);
        auto active = GDN_UB_VIEW(ub_, UbLayout, active);
        LocalTensor<float> boundary_acc;
        if constexpr (Align) {
            boundary_acc = GDN_UB_VIEW(ub_, UbLayout, boundary_acc);
        }

        const bool cache_table = layers_ <= kCachedLayers;
        if (cache_table) {
            gdn_recoverssm::LoadRows(table_ub, table_, layers_ * kTableFields);
        }
        const int32_t rows = rows_ < kRows ? rows_ : kRows;
        gdn_recoverssm::LoadRows(counts, counts_, rows);
        gdn_recoverssm::LoadRows(finals, finals_, rows);
        if constexpr (Align) {
            gdn_recoverssm::LoadRows(bounds, bounds_, rows);
            gdn_recoverssm::LoadRows(prefixes, prefixes_, rows);
        }
        // A strided copy packs one int32 per 32-byte block. Borrow input UB
        // before the tile pipeline starts, then compact the first column.
        auto strided_src = ub_.GetWithOffset<int32_t>(kRows * gdn_recoverssm::kFloatsPerBlock, 0);
        if (src_stride_ <= 1) {
            gdn_recoverssm::LoadRows(src, src_, src_stride_ == 0 ? 1 : rows);
        } else {
            gdn_recoverssm::LoadRows(strided_src, src_, 1, rows, src_stride_ - 1);
        }
        SetFlag<HardEvent::MTE2_S>(3);
        WaitFlag<HardEvent::MTE2_S>(3);

        int32_t num_active = 0;
        for (int32_t row = 0; row < rows; ++row) {
            const int32_t sp = src_stride_ > 1 ? strided_src.GetValue(row * gdn_recoverssm::kFloatsPerBlock) : src.GetValue(src_stride_ == 0 ? 0 : row);
            if (counts.GetValue(row) > 0 && sp > 0 && finals.GetValue(row) > 0) {
                src.SetValue(row, sp);
                active.SetValue(num_active++, row);
            }
        }

        const int32_t waves_per_lane = num_active * layers_;
        const int64_t total_tasks = static_cast<int64_t>(waves_per_lane) * num_v_heads_ * kTilesPerHead;
        const int32_t block_idx = GetBlockIdx();
        const int32_t block_num = GetBlockNum();
        const int32_t task_begin = total_tasks * block_idx / block_num;
        const int32_t task_end = total_tasks * (block_idx + 1) / block_num;
        if (task_begin == task_end) {
            return;
        }

        // Keep layer accesses contiguous inside a lane, including where a
        // core's interval begins or ends partway through the lane.
        auto cur = GetTask(task_begin, waves_per_lane, active, src, counts, table_ub, cache_table);
        PipeBarrier<PIPE_ALL>();
        Prefetch(cur, half_in, records, 0);
        for (int32_t task = task_begin; task < task_end; ++task) {
            const int32_t buf = (task - task_begin) & 1;
            const int32_t next = buf ^ 1;
            Tile next_tile;
            if (task + 1 < task_end) {
                if (task > task_begin) {
                    WaitFlag<HardEvent::V_MTE2>(next);
                }
                next_tile = GetTask(task + 1, waves_per_lane, active, src, counts, table_ub, cache_table);
                Prefetch(next_tile, half_in[next * kTile], records[next * kRecords], next);
            }

            WaitFlag<HardEvent::MTE2_V>(buf);
            WaitFlag<HardEvent::MTE2_S>(buf);
            auto tile_records = records[buf * kRecords];
            for (int32_t step = 0; step < cur.n; ++step) {
                Brcb(broadcasts[step * kBroadcast], tile_records[step * kRecordPitch + cur.value],
                     8, BrcbRepeatParams(1, 8));
            }
            const float decay = PrepareWeights(tile_records, weighted, cur.n);
            PipeBarrier<PIPE_V>();
            Accumulate(acc, outer, weighted, broadcasts, cur.n);

            bool write_boundary = false;
            int32_t boundary = 0;
            float boundary_decay = 1.0f;
            const int32_t dst = finals.GetValue(cur.row);
            if constexpr (Align) {
                boundary = bounds.GetValue(cur.row);
                const int32_t prefix = prefixes.GetValue(cur.row);
                write_boundary = gdn_recoverssm::NeedsBoundary(boundary, dst, prefix, counts.GetValue(cur.row), 0);
                if (write_boundary) {
                    const int32_t n = prefix < cur.n ? prefix : cur.n;
                    if (n > 0) {
                        boundary_decay = PrepareWeights(tile_records, weighted, n);
                        PipeBarrier<PIPE_V>();
                        Accumulate(boundary_acc, outer, weighted, broadcasts, n);
                    } else {
                        Duplicate(boundary_acc, 0.0f, kTile);
                    }
                }
            }

            Cast(outer, half_in[buf * kTile], RoundMode::CAST_NONE, kTile);
            SetFlag<HardEvent::V_MTE2>(buf);
            PipeBarrier<PIPE_V>();
            // MTE3 owns only the output recycle event. Prefetch of the next
            // input can issue while MTE3 still writes the previous tile.
            if (task - task_begin >= kBuffers) {
                WaitFlag<HardEvent::MTE3_V>(buf);
            }
            auto output = half_out[buf * kTile];
            if constexpr (Align) {
                if (write_boundary) {
                    Axpy(boundary_acc, outer, boundary_decay, kTile);
                    PipeBarrier<PIPE_V>();
                    Store(cur, boundary, boundary_acc, output, buf);
                    WaitFlag<HardEvent::MTE3_V>(buf);
                }
            }
            Axpy(acc, outer, decay, kTile);
            PipeBarrier<PIPE_V>();
            Store(cur, dst, acc, output, buf);

            if (task + 1 < task_end) {
                cur = next_tile;
            }
        }

        const int32_t last = (task_end - task_begin - 1) & 1;
        if (task_end - task_begin > 1) {
            WaitFlag<HardEvent::V_MTE2>(last ^ 1);
            WaitFlag<HardEvent::MTE3_V>(last ^ 1);
        }
        WaitFlag<HardEvent::V_MTE2>(last);
        WaitFlag<HardEvent::MTE3_V>(last);
        PipeBarrier<PIPE_ALL>();
    }

private:
    static constexpr int32_t kRows = gdn_recoverssm::kMaxRows;
    static constexpr int32_t kCachedLayers = gdn_recoverssm::kCachedLayers;
    static constexpr int32_t kHeadDim = gdn_recoverssm::kHeadDim;
    static constexpr int32_t kWindow = gdn_recoverssm::kWindow;
    static constexpr int32_t kTileRows = 64;
    static constexpr int32_t kVectorWidth = gdn_recoverssm::kVectorWidth;
    static constexpr int32_t kTilesPerHead = kHeadDim / kTileRows;
    static constexpr int32_t kTile = kTileRows * kHeadDim;
    static constexpr int32_t kBroadcast = kTileRows * gdn_recoverssm::kFloatsPerBlock;
    static constexpr int32_t kTableFields = 4;  // state address/stride, replay address/stride
    static constexpr int32_t kBuffers = 2;  // ping-pong
    static constexpr int32_t kRecordPitch = gdn_recoverssm::kRecordUbPitch;
    static constexpr int32_t kRecords = gdn_recoverssm::kHeadUbPitch;
    static_assert(kHeadDim == 2 * kVectorWidth);
    struct UbLayout {
        alignas(gdn_recoverssm::kBlockBytes) bfloat16_t half_in[kBuffers * kTile], half_out[kBuffers * kTile];
        alignas(gdn_recoverssm::kBlockBytes) float records[kBuffers * kRecords], acc[kTile], outer[kTile];
        alignas(gdn_recoverssm::kBlockBytes) float broadcasts[kWindow * kBroadcast], weighted[kWindow * kHeadDim];
        alignas(gdn_recoverssm::kBlockBytes) int64_t table_ub[kTableFields * kCachedLayers];
        alignas(gdn_recoverssm::kBlockBytes) int32_t counts[kRows], finals[kRows], bounds[kRows], prefixes[kRows];
        alignas(gdn_recoverssm::kBlockBytes) int32_t src[kRows], active[kRows];
        alignas(gdn_recoverssm::kBlockBytes) float boundary_acc[kTile];
    };

    struct Tile {
        __gm__ bfloat16_t* state;
        __gm__ float* replay;
        int64_t state_stride;
        int32_t row;
        int32_t head;
        int32_t value;
        int32_t n;
        int64_t src_page;

        __aicore__ inline int32_t Offset() const
        {
            return head * kHeadDim * kHeadDim + value * kHeadDim;
        }
    };

    __aicore__ inline int64_t TableEntry(AscendC::LocalTensor<int64_t> ub, bool cached, int32_t index)
    {
        return cached ? ub.GetValue(index) : table_.GetValue(index);
    }

    __aicore__ inline Tile GetTask(
        int32_t task, int32_t waves_per_lane, AscendC::LocalTensor<int32_t> active,
        AscendC::LocalTensor<int32_t> src, AscendC::LocalTensor<int32_t> counts,
        AscendC::LocalTensor<int64_t> table, bool cached)
    {
        const int32_t lane = task / waves_per_lane;
        const int32_t wave = task % waves_per_lane;
        const int32_t row = active.GetValue(wave / layers_);
        const int32_t layer = wave % layers_;
        const int64_t page = src.GetValue(row);
        const int64_t ss = TableEntry(table, cached, layers_ + layer);
        const int64_t rs = TableEntry(table, cached, 3 * layers_ + layer);
        auto sb = reinterpret_cast<__gm__ bfloat16_t*>(TableEntry(table, cached, layer));
        auto rb = reinterpret_cast<__gm__ float*>(TableEntry(table, cached, 2 * layers_ + layer));
        const int32_t count = counts.GetValue(row);
        return {sb, rb + page * rs, ss, row, lane / kTilesPerHead,
                (lane % kTilesPerHead) * kTileRows, count < kWindow ? count : kWindow, page};
    }

    __aicore__ inline void Prefetch(
        const Tile& tile, AscendC::LocalTensor<bfloat16_t> input, AscendC::LocalTensor<float> records, int32_t buf)
    {
        using namespace AscendC;
        GlobalTensor<bfloat16_t> state;
        GlobalTensor<float> replay;
        state.SetGlobalBuffer(tile.state + tile.src_page * tile.state_stride);
        replay.SetGlobalBuffer(tile.replay);
        DataCopy(input, state[tile.Offset()], kTile);
        DataCopyPad(
            records, replay[tile.head * gdn_recoverssm::kHeadGmPitch],
            DataCopyExtParams(static_cast<uint16_t>(tile.n), gdn_recoverssm::kRecordGmPitch * sizeof(float), 0, 0, 0),
            DataCopyPadExtParams<float>(true, 0, 7, 0.0f));
        SetFlag<HardEvent::MTE2_V>(buf);
        SetFlag<HardEvent::MTE2_S>(buf);
    }

    __aicore__ inline float PrepareWeights(
        AscendC::LocalTensor<float> records, AscendC::LocalTensor<float> weighted, int32_t n)
    {
        // Each accepted update is scaled by the decays of the later accepted tokens.
        float decay = 1.0f;
        for (int32_t step = n - 1; step >= 0; --step) {
            AscendC::Muls(weighted[step * kHeadDim], records[step * kRecordPitch + kHeadDim], decay, kHeadDim);
            decay *= records.GetValue(step * kRecordPitch + gdn_recoverssm::kDecayOffset);
        }
        return decay;
    }

    __aicore__ inline void Accumulate(
        AscendC::LocalTensor<float> acc, AscendC::LocalTensor<float> outer, AscendC::LocalTensor<float> weighted,
        AscendC::LocalTensor<float> broadcasts, int32_t n)
    {
        using namespace AscendC;
        const BinaryRepeatParams params(1, 1, 0, kHeadDim / gdn_recoverssm::kFloatsPerBlock, 0, 1);
        const int32_t last = n - 1;
        Mul(acc, weighted[last * kHeadDim], broadcasts[last * kBroadcast], kVectorWidth, kTileRows, params);
        Mul(acc[kVectorWidth], weighted[last * kHeadDim + kVectorWidth], broadcasts[last * kBroadcast],
            kVectorWidth, kTileRows, params);
        for (int32_t step = last - 1; step >= 0; --step) {
            Mul(outer, weighted[step * kHeadDim], broadcasts[step * kBroadcast], kVectorWidth, kTileRows, params);
            Mul(outer[kVectorWidth], weighted[step * kHeadDim + kVectorWidth], broadcasts[step * kBroadcast],
                kVectorWidth, kTileRows, params);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, outer, kTile);
            PipeBarrier<PIPE_V>();
        }
        if (n == 1) {
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void Store(
        const Tile& tile, int64_t page, AscendC::LocalTensor<float> acc,
        AscendC::LocalTensor<bfloat16_t> output, int32_t buf)
    {
        using namespace AscendC;
        Cast(output, acc, RoundMode::CAST_RINT, kTile);
        SetFlag<HardEvent::V_MTE3>(buf);
        WaitFlag<HardEvent::V_MTE3>(buf);
        GlobalTensor<bfloat16_t> state;
        state.SetGlobalBuffer(tile.state + page * tile.state_stride);
        DataCopy(state[tile.Offset()], output, kTile);
        SetFlag<HardEvent::MTE3_V>(buf);
    }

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
    int32_t num_v_heads_{24};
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
        int32_t src_stride,                                                                                    \
        int32_t num_v_heads)                                                                                   \
    {                                                                                                          \
        GdnRecoverSSMCommitBf16Kernel<ALIGN_VAL> op;                                                           \
        op.Init(table, src, counts, finals, bounds, prefixes, rows, layers, src_stride, num_v_heads);          \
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
    int32_t num_v_heads,
    bool align,
    uint32_t block_dim)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    if (align) {
        gdn_recoverssm_commit_bf16_a1<<<block_dim, nullptr, stream>>>(
            table, src, counts, finals, bounds, prefixes, rows, layers, src_stride, num_v_heads);
    } else {
        gdn_recoverssm_commit_bf16_a0<<<block_dim, nullptr, stream>>>(
            table, src, counts, finals, bounds, prefixes, rows, layers, src_stride, num_v_heads);
    }
#endif
}

}  // namespace vllm_ascend
