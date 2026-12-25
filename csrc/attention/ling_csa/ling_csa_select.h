// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ling_csa_emit.h"

namespace ling_csa {
// Each pair of AIVs owns 16 consecutive rows. The paired Cube consumes
// only this core's flags, so no global barrier or host count is required.
constexpr uint32_t CHECK_ROWS = 8;
constexpr uint32_t CORE_ROWS = 2 * CHECK_ROWS;
constexpr uint32_t CHECK_FINISHED = 4;
constexpr uint32_t MASK_READY = 5;
constexpr float CUTOFF_RTOL = 0x1p-19f;

template <typename T>
__aicore__ inline void ReadCandidates(LocalTensor<T> dst, GlobalTensor<T> src) {
    DataCopyExtParams copy{1, (KEEP + 1) * sizeof(T), 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(dst, src, copy, pad);
}

// The 513th candidate is used only to detect an uncertain cutoff. Bound
// the first 512 IDs and scores without relying on the vendor's sort order.
__aicore__ inline bool Check(LocalTensor<float> data, GlobalTensor<int32_t> indices,
                             GlobalTensor<float> scores, uint32_t groups) {
    auto ids = data[16 * KEEP].ReinterpretCast<int32_t>();
    auto values = data[18 * KEEP];
    auto bounds = data[20 * KEEP];
    auto temp = data[21 * KEEP];
    ReadCandidates(ids, indices);
    ReadCandidates(values, scores);
    Fence<HardEvent::MTE2_V>();
    Cast(data, ids, RoundMode::CAST_NONE, KEEP);
    ReduceMin(bounds, values, temp, KEEP, false);
    PipeBarrier<PIPE_V>();
    ReduceMax(bounds[8], values, temp, KEEP, false);
    PipeBarrier<PIPE_V>();
    ReduceMin(bounds[16], data, temp, KEEP, false);
    PipeBarrier<PIPE_V>();
    ReduceMax(bounds[24], data, temp, KEEP, false);
    Fence<HardEvent::V_S>();
    float lo = bounds.GetValue(0);
    float hi = bounds.GetValue(8);
    float extra = values.GetValue(KEEP);
    int32_t extraId = ids.GetValue(KEEP);
    float peak = hi > -lo ? hi : -lo;
    bool valid = bounds.GetValue(16) >= 0 && static_cast<int32_t>(bounds.GetValue(24)) < static_cast<int32_t>(groups) &&
                 static_cast<uint32_t>(extraId) < groups &&
                 values.ReinterpretCast<int32_t>().GetValue(KEEP) != LIServiceVec::NEG_INF;
    return valid && lo - extra > peak * CUTOFF_RTOL;
}

__aicore__ inline void CheckAndPack(LocalTensor<float> data, GM_ADDR ids, GM_ADDR values, GM_ADDR rawLength,
                                    GM_ADDR output, GlobalTensor<int64_t> pos, GlobalTensor<int32_t> flags,
                                    uint32_t rows, uint32_t core, uint32_t lane) {
    GlobalTensor<int32_t> indices, length, tokens;
    GlobalTensor<float> scores;
    indices.SetGlobalBuffer((__gm__ int32_t*)ids);
    scores.SetGlobalBuffer((__gm__ float*)values);
    length.SetGlobalBuffer((__gm__ int32_t*)rawLength);
    tokens.SetGlobalBuffer((__gm__ int32_t*)output);
    auto status = data[24 * KEEP].ReinterpretCast<int32_t>();
    int64_t prefix = static_cast<int64_t>(length.GetValue(0)) - rows;
    for (uint32_t first = core * CORE_ROWS + lane * CHECK_ROWS; first < rows; first += REPAIR_CORES * CORE_ROWS) {
        uint32_t n = LICommon::Min(CHECK_ROWS, rows - first);
        for (uint32_t j = 0; j < n; ++j) {
            uint32_t row = first + j;
            uint32_t off = row * (KEEP + 1);
            int64_t p = pos.GetValue(row);
            uint32_t visible = p < 0 ? 0 : LICommon::Min(p, static_cast<int64_t>(RATIO * MAX_GROUPS - 1)) + 1;
            uint32_t groups = visible / RATIO;
            bool safe = groups <= KEEP;
            if (!safe && (prefix + row + 1) / RATIO == groups) {
                safe = Check(data, indices[off], scores[off], groups);
            }
            if (safe) {
                Emit(data, data[KEEP], tokens[off], visible, true);
            }
            status.SetValue(j, safe ? 0 : 1);
            PipeBarrier<PIPE_ALL>();
        }
        Fence<HardEvent::S_MTE3>();
        LIServiceVec::CopyOut(flags[first], status, n);
        Fence<HardEvent::MTE3_S>();
    }
}
}  // namespace ling_csa
