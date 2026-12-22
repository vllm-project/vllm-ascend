// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"
#include "../fused_lightning_indexer_manage/op_kernel/lightning_indexer_common.h"
#include "../fused_lightning_indexer_manage/op_kernel/lightning_indexer_vector.h"
#include "ling_csa.h"

namespace ling_csa {
using namespace AscendC;
// Ascend vector operands must start at a 32-byte boundary. Mask the
// first partial repeat instead of shifting the UB pointer to a token.
__aicore__ inline void Pad(LocalTensor<int32_t> dst, uint32_t live, uint32_t total, int32_t value) {
    constexpr uint32_t lanes = 64;
    uint32_t base = (live / lanes) * lanes;
    uint64_t mask[2] = {~uint64_t{0} << (live % lanes), 0};
    Duplicate(dst[base], value, mask, 1, 1, 8);
    if (base + lanes < total) {
        Duplicate(dst[base + lanes], value, total - base - lanes);
    }
    PipeBarrier<PIPE_V>();
}

// Identical gate multiplication, FP32 reduction order and tie order in prefill and decode.
__aicore__ inline void ScoreRun(LocalTensor<float> data, LocalTensor<float> broad, LocalTensor<float> values,
                               LocalTensor<int32_t> ids, LocalTensor<float> sorted, LocalTensor<float> temp,
                               uint32_t start, uint32_t live) {
    // One repeat per head, broadcast the same gate to all 64 columns.
    for (uint32_t j = 0; j < KEEP; j += 64) {
        Mul(data[j], data[j], broad, 64, HEADS, {1, 1, 0, KEEP / 8, KEEP / 8, 1});
    }
    PipeBarrier<PIPE_V>();
    // Match the A3 FP32 head order of the six-row DSpark reference.
    // A tree can cancel a small signed gate before the TopK cutoff.
    // Each vector add still processes 512 independent keys.
    Add(values, data, data[KEEP], KEEP);
    PipeBarrier<PIPE_V>();
    for (uint32_t head = 2; head < HEADS; ++head) {
        Add(values, values, data[head * KEEP], KEEP);
        PipeBarrier<PIPE_V>();
    }
    if (live < KEEP) {
        Pad(values.ReinterpretCast<int32_t>(), live, KEEP, LIServiceVec::NEG_INF);
    }
    ArithProgression<int32_t>(ids, static_cast<int32_t>(start), 1, KEEP);
    PipeBarrier<PIPE_V>();
    Sort<float, true>(sorted, values, ids.ReinterpretCast<uint32_t>(), temp, KEEP / 32);
}
}  // namespace ling_csa
