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

        const uint32_t total_ub = Align ? 188u * 1024u : 156u * 1024u;
        pipe_.InitBuffer(ub_, total_ub);
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;

        if (rows_ == 0 || layers_ == 0) {
            return;
        }

        uint32_t off = 0;
        auto half_in = gdn_recoverssm::AllocUb<bfloat16_t>(ub_, 2 * kTile, off);
        auto half_out = gdn_recoverssm::AllocUb<bfloat16_t>(ub_, 2 * kTile, off);
        auto records = gdn_recoverssm::AllocUb<float>(ub_, 2 * kRecords, off);
        auto acc = gdn_recoverssm::AllocUb<float>(ub_, kTile, off);
        auto outer = gdn_recoverssm::AllocUb<float>(ub_, kTile, off);
        auto broadcasts = gdn_recoverssm::AllocUb<float>(ub_, 4 * kBroadcast, off);
        auto weighted = gdn_recoverssm::AllocUb<float>(ub_, 4 * 128, off);
        auto table_ub = gdn_recoverssm::AllocUb<int64_t>(ub_, 4 * kCachedLayers, off);
        auto counts = gdn_recoverssm::AllocUb<int32_t>(ub_, kRows, off);
        auto finals = gdn_recoverssm::AllocUb<int32_t>(ub_, kRows, off);
        auto bounds = gdn_recoverssm::AllocUb<int32_t>(ub_, kRows, off);
        auto prefixes = gdn_recoverssm::AllocUb<int32_t>(ub_, kRows, off);
        auto src = gdn_recoverssm::AllocUb<int32_t>(ub_, kRows, off);
        auto active = gdn_recoverssm::AllocUb<int32_t>(ub_, kRows, off);
        LocalTensor<float> boundary_acc;
        if constexpr (Align) {
            boundary_acc = gdn_recoverssm::AllocUb<float>(ub_, kTile, off);
        }

        const bool cache_table = layers_ <= kCachedLayers;
        if (cache_table) {
            LoadMetadata(table_ub, table_, layers_ * 4);
        }
        const int32_t rows = rows_ < kRows ? rows_ : kRows;
        LoadMetadata(counts, counts_, rows);
        LoadMetadata(finals, finals_, rows);
        if constexpr (Align) {
            LoadMetadata(bounds, bounds_, rows);
            LoadMetadata(prefixes, prefixes_, rows);
        }
        // A strided copy packs one int32 per 32-byte block. Borrow input UB
        // before the tile pipeline starts, then compact the first column.
        auto strided_src = ub_.GetWithOffset<int32_t>(kRows * 8, 0);
        if (src_stride_ <= 1) {
            LoadMetadata(src, src_, src_stride_ == 0 ? 1 : rows);
        } else {
            DataCopyPad(
                strided_src, src_,
                DataCopyExtParams(static_cast<uint16_t>(rows), sizeof(int32_t),
                                  static_cast<uint32_t>(src_stride_ - 1) * 4u, 0, 0),
                DataCopyPadExtParams<int32_t>(false, 0, 0, 0));
        }
        SetFlag<HardEvent::MTE2_S>(3);
        WaitFlag<HardEvent::MTE2_S>(3);

        int32_t num_active = 0;
        for (int32_t row = 0; row < rows; ++row) {
            const int32_t sp = src_stride_ > 1 ? strided_src.GetValue(row * 8) : src.GetValue(src_stride_ == 0 ? 0 : row);
            if (counts.GetValue(row) > 0 && sp > 0 && finals.GetValue(row) > 0) {
                src.SetValue(row, sp);
                active.SetValue(num_active++, row);
            }
        }

        const int32_t waves_per_lane = num_active * layers_;
        const int64_t total_tasks = static_cast<int64_t>(waves_per_lane) * num_v_heads_ * 2;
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
                write_boundary = boundary > 0 && (boundary != dst || prefix != counts.GetValue(cur.row));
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
            if (task - task_begin >= 2) {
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
    static constexpr int32_t kRows = 256;
    static constexpr int32_t kCachedLayers = 64;
    static constexpr int32_t kTile = 64 * 128;
    static constexpr int32_t kBroadcast = 64 * 8;
    static constexpr int32_t kRecordPitch = gdn_recoverssm::kRecordUbPitch;
    static constexpr int32_t kRecords = 4 * kRecordPitch;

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
            return head * 128 * 128 + value * 128;
        }
    };

    template <typename T>
    __aicore__ inline void LoadMetadata(
        AscendC::LocalTensor<T> dst, AscendC::GlobalTensor<T> src, int32_t count)
    {
        AscendC::DataCopyPad(
            dst, src, AscendC::DataCopyExtParams(1, count * sizeof(T), 0, 0, 0),
            AscendC::DataCopyPadExtParams<T>(false, 0, 0, 0));
    }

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
        return {sb, rb + page * rs, ss, row, lane >> 1, (lane & 1) << 6, count < 4 ? count : 4, page};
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
            records, replay[tile.head * 4 * gdn_recoverssm::kRecordGmPitch],
            DataCopyExtParams(static_cast<uint16_t>(tile.n), gdn_recoverssm::kRecordGmPitch * sizeof(float), 0, 0, 0),
            DataCopyPadExtParams<float>(true, 0, 7, 0.0f));
        SetFlag<HardEvent::MTE2_V>(buf);
        SetFlag<HardEvent::MTE2_S>(buf);
    }

    __aicore__ inline float PrepareWeights(
        AscendC::LocalTensor<float> records, AscendC::LocalTensor<float> weighted, int32_t n)
    {
        float decay = 1.0f;
        for (int32_t step = n - 1; step >= 0; --step) {
            AscendC::Muls(weighted[step * 128], records[step * kRecordPitch + 128], decay, 128);
            decay *= records.GetValue(step * kRecordPitch + 256);
        }
        return decay;
    }

    __aicore__ inline void Accumulate(
        AscendC::LocalTensor<float> acc, AscendC::LocalTensor<float> outer, AscendC::LocalTensor<float> weighted,
        AscendC::LocalTensor<float> broadcasts, int32_t n)
    {
        using namespace AscendC;
        const BinaryRepeatParams params(1, 1, 0, 16, 0, 1);
        const int32_t last = n - 1;
        Mul(acc, weighted[last * 128], broadcasts[last * kBroadcast], 64, 64, params);
        Mul(acc[64], weighted[last * 128 + 64], broadcasts[last * kBroadcast], 64, 64, params);
        for (int32_t step = last - 1; step >= 0; --step) {
            Mul(outer, weighted[step * 128], broadcasts[step * kBroadcast], 64, 64, params);
            Mul(outer[64], weighted[step * 128 + 64], broadcasts[step * kBroadcast], 64, 64, params);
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
    bool align)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    constexpr uint32_t block_dim = 48u;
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
