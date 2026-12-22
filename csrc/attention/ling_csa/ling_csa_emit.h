// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ling_csa_score.h"

namespace ling_csa {
template <HardEvent E>
__aicore__ inline void Fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

// Restore chronological order, then emit either the compact SFA blocks
// or the 4-token runs used by decode. No sort or cache reads for short rows.
__aicore__ inline void Emit(LocalTensor<float> ids, LocalTensor<float> work, GlobalTensor<int32_t> output,
                           uint32_t visible, bool grouped) {
    auto ordered = work.ReinterpretCast<int32_t>();
    auto packed = ordered[KEEP];
    const uint32_t full = visible / RATIO;
    const uint32_t budget = grouped ? KEEP : BUDGET;
    const uint32_t size = grouped ? KEEP + 1 : TOKENS;
    if (full <= KEEP) {
        ArithProgression<int32_t>(packed, 0, 1, budget);
        PipeBarrier<PIPE_V>();
        uint32_t valid = grouped ? (visible + RATIO - 1) / RATIO : visible;
        if (valid < budget) {
            Pad(packed, valid, budget, -1);
        }
    } else {
        auto sorted = work[6 * KEEP];
        auto tmp = work[8 * KEEP];
        Muls(ids, ids, -1.0f, KEEP);
        PipeBarrier<PIPE_V>();
        Sort<float, true>(sorted, ids, ids.ReinterpretCast<uint32_t>(), tmp, KEEP / 32);
        PipeBarrier<PIPE_V>();
        auto bits = work[10 * KEEP].ReinterpretCast<uint32_t>();
        LIServiceVec::ExtractScoreBits(bits, sorted.ReinterpretCast<uint32_t>(), KEEP);
        auto positions = bits.ReinterpretCast<float>();
        Muls(positions, positions, -1.0f, KEEP);
        PipeBarrier<PIPE_V>();
        Cast(ordered, positions, RoundMode::CAST_RINT, KEEP);
        PipeBarrier<PIPE_V>();
        if (grouped) {
            DataCopy(packed, ordered, KEEP);
        } else {
            // For token i gather 4 * (group[i/4] - i/4) and add i.
            auto offsets = work[6 * KEEP].ReinterpretCast<int32_t>();
            auto seq = work[10 * KEEP].ReinterpretCast<int32_t>();
            ArithProgression<int32_t>(offsets, 0, 1, KEEP);
            ArithProgression<int32_t>(seq, 0, 1, BUDGET);
            PipeBarrier<PIPE_V>();
            Sub(ordered, ordered, offsets, KEEP);
            ShiftRight(offsets.ReinterpretCast<uint32_t>(), seq.ReinterpretCast<uint32_t>(), 2U, BUDGET);
            PipeBarrier<PIPE_V>();
            Muls(ordered, ordered, static_cast<int32_t>(RATIO), KEEP);
            Muls(offsets, offsets, static_cast<int32_t>(sizeof(int32_t)), BUDGET);
            PipeBarrier<PIPE_V>();
            Gather(packed, ordered, offsets.ReinterpretCast<uint32_t>(), 0U, BUDGET);
            PipeBarrier<PIPE_V>();
            Add(packed, packed, seq, BUDGET);
        }
    }
    Fence<HardEvent::V_S>();
    uint32_t tail = full >= KEEP ? visible % RATIO : 0;
    for (uint32_t i = 0; i < size - budget; ++i) {
        int32_t next = grouped ? full : full * RATIO + i;
        packed.SetValue(budget + i, i < tail ? next : -1);
    }
    Fence<HardEvent::S_MTE3>();
    Fence<HardEvent::V_MTE3>();
    LIServiceVec::CopyOut(output, packed, size);
}
}  // namespace ling_csa
