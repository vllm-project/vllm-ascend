// SPDX-License-Identifier: Apache-2.0
// Native direct output, same validated raw-mask pipeline math.
#pragma once
#include "g1_cube.hpp"
namespace G1SplitVector {
using namespace G1SplitBase;
__aicore__ inline void vector_direct(
    GM_ADDR tokenMasks, GM_ADDR countInput, GM_ADDR scoresInput,
    GM_ADDR probabilityOutput, GM_ADDR contributionInput, GM_ADDR output,
    uint32_t numRows, uint32_t queryHeads, uint32_t gqa, uint32_t batch,
    uint32_t kvHead, uint32_t headTile, uint32_t split, uint32_t splits, uint32_t numPages, GM_ADDR groupInput) {
    const uint32_t sub = GetSubBlockIdx();
    constexpr uint32_t ActiveRows = 4;
    TPipe pipe;
    TBuf<TPosition::VECCALC> floats, probabilityBuffer, outputBuffer;
    constexpr uint32_t StateFloats = 7 * Rows + Rows * 8;
    pipe.InitBuffer(floats, (Rows * N + N + StateFloats + 2 * Rows * D) * sizeof(float));
    pipe.InitBuffer(probabilityBuffer, Rows * N * sizeof(BF16));
    pipe.InitBuffer(outputBuffer, Rows * D * sizeof(BF16));
    auto arena = floats.Get<float>();
    auto scores = arena;
    auto mask32 = arena[Rows * N];
    auto oldMax = arena[Rows * N + N];
    auto newMax = oldMax[Rows];
    auto tileMax = oldMax[2 * Rows];
    auto safeMax = oldMax[3 * Rows];
    auto alpha = oldMax[4 * Rows];
    auto tileSum = oldMax[5 * Rows];
    auto denominator = oldMax[6 * Rows];
    auto broadcast = oldMax[7 * Rows];
    auto accumulator = oldMax[StateFloats];
    auto contribution = accumulator[Rows * D];
    auto probability = probabilityBuffer.Get<BF16>();
    auto normalized = outputBuffer.Get<BF16>();
    TBuf<TPosition::VECCALC> maskScratch;
    pipe.InitBuffer(maskScratch, (32 + 5 * N) * sizeof(uint32_t) + 32);
    auto rawBits = maskScratch.Get<uint32_t>();
    auto gatherIndex = rawBits[32];
    auto laneBits = gatherIndex[N];
    auto expanded = laneBits[N];
    auto shifted = expanded[N];
    auto zeros = shifted[N].template ReinterpretCast<float>();
    auto predicate = zeros[N].template ReinterpretCast<uint8_t>();
    for (uint32_t lane = 0; lane < N; ++lane) {
        gatherIndex.SetValue(lane, (lane / 4) * sizeof(uint32_t));
        laneBits.SetValue(lane, 1U << (lane % 4));
    }
    Duplicate(zeros, 0.0F, N);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> gScores, gContribution;
    GlobalTensor<BF16> gProbability;
    GlobalTensor<float> gOutput;
    GlobalTensor<int32_t> gGroups;
    GlobalTensor<uint32_t> gMask;
    GlobalTensor<int32_t> counts;
    gScores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoresInput));
    gContribution.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(contributionInput));
    gMask.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tokenMasks));
    gProbability.SetGlobalBuffer(reinterpret_cast<__gm__ BF16*>(probabilityOutput));
    gOutput.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    gGroups.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(groupInput));
    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(countInput));
    const int32_t rawCount = counts.GetValue(0);
    const uint32_t fullCount = rawCount > 0 ? (uint32_t(rawCount) < 4096 ? uint32_t(rawCount) : 4096) : 0;
    const uint32_t totalTiles = (fullCount + 31) / 32;
    const uint32_t beginGroup0 = (totalTiles * split / splits) * 32;
    const uint32_t beginGroup = beginGroup0 < fullCount ? beginGroup0 : fullCount;
    const uint32_t endGroup0 = (totalTiles * (split + 1) / splits) * 32;
    const uint32_t endGroup = endGroup0 < fullCount ? endGroup0 : fullCount;
    const uint32_t count = endGroup > beginGroup ? endGroup - beginGroup : 0;
    const uint32_t tiles = (count + 31) / 32;
    gMask.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tokenMasks) + beginGroup);
    gGroups.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(groupInput) + beginGroup);
    Duplicate(probability, BF16(0.f), Rows * N); PipeBarrier<PIPE_V>();
    // AIV1 has no live query. It supplies the zero probability half and protocol flags only.
    if (sub) {
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            const uint32_t slot = tile % 3;
            CrossCoreWaitFlag(slot * 3);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gProbability[slot * M * N + Rows * N], probability, Rows * N);
            CrossCoreSetFlag<2, PIPE_MTE3>(slot * 3 + 1);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            CrossCoreWaitFlag(slot * 3 + 2);
        }
        CrossCoreSetFlag<2, PIPE_MTE3>(9); PipeBarrier<PIPE_ALL>(); return;
    }
    Duplicate(oldMax, 0.f, StateFloats + 2 * Rows * D); PipeBarrier<PIPE_V>();
    Duplicate(oldMax, -__builtin_inff(), Rows);
    Duplicate(denominator, 0.0F, Rows);
    Duplicate(accumulator, 0.0F, Rows * D);
    PipeBarrier<PIPE_V>();
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        const uint32_t slot = tile % 3;
        CrossCoreWaitFlag(slot * 3);
        DataCopy(scores, gScores[slot * M * N], ActiveRows * N);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Muls(scores, scores, 0.0625F, ActiveRows * N);
        PipeBarrier<PIPE_V>();
        DataCopy(rawBits, gMask[tile * 32], 32);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const bool tail = tile * 32 + lane >= count;
            if (tail) rawBits.SetValue(lane, 0);
            else {
                const int32_t physical = gGroups.GetValue(tile * 32 + lane);
                if (physical < 0 || uint32_t(physical) >= numPages * 32) rawBits.SetValue(lane, 0);
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(expanded, rawBits, gatherIndex, 0, N);
        PipeBarrier<PIPE_V>();
        for (uint32_t localQuery = 0; localQuery < 1; ++localQuery) {
            const uint32_t query = sub * 2 + localQuery;
            ShiftRight(shifted, expanded, uint32_t(query * 4), N);
            PipeBarrier<PIPE_V>();
            // A3 count-based And reinterprets every input as16-bit lanes.
            // Use the supported uint16 API with2*N lanes to cover all N words.
            And(shifted.template ReinterpretCast<uint16_t>(), shifted.template ReinterpretCast<uint16_t>(),
                laneBits.template ReinterpretCast<uint16_t>(), N * 2);
            PipeBarrier<PIPE_V>();
            Cast(mask32, shifted.template ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, N);
            PipeBarrier<PIPE_V>();
            CompareScalar(predicate, mask32, 0.0F, CMPMODE::GT, N);
            PipeBarrier<PIPE_V>();
            Select(mask32, predicate, zeros, -__builtin_inff(), SELMODE::VSEL_TENSOR_SCALAR_MODE, N);
            PipeBarrier<PIPE_V>();
            for (uint32_t part = 0; part < N; part += 64) {
                Add(scores[localQuery * 4 * N + part], scores[localQuery * 4 * N + part], mask32[part],
                    uint64_t(64), 4, BinaryRepeatParams(1, 1, 1, N / 8, N / 8, 0));
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        WholeReduceMax(tileMax, scores, uint64_t(64), ActiveRows, 1, 1, N / 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(mask32, scores[64], uint64_t(64), ActiveRows, 1, 1, N / 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(tileMax, tileMax, mask32, ActiveRows);
        PipeBarrier<PIPE_V>();
        Max(newMax, oldMax, tileMax, ActiveRows);
        PipeBarrier<PIPE_V>();
        Maxs(safeMax, newMax, -3.4028234663852886e38F, ActiveRows);
        PipeBarrier<PIPE_V>();
        Sub(alpha, oldMax, safeMax, ActiveRows);
        PipeBarrier<PIPE_V>();
        Exp(alpha, alpha, ActiveRows);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast.template ReinterpretCast<uint32_t>(), safeMax.template ReinterpretCast<uint32_t>(),
            Rows / 8, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        for (uint32_t part = 0; part < N; part += 64) {
            Sub(scores[part], scores[part], broadcast, uint64_t(64), ActiveRows,
                BinaryRepeatParams(1, 1, 0, N / 8, N / 8, 1));
        }
        PipeBarrier<PIPE_V>();
        Exp(scores, scores, ActiveRows * N);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(tileSum, scores, uint64_t(64), ActiveRows, 1, 1, N / 8);
        WholeReduceSum(mask32, scores[64], uint64_t(64), ActiveRows, 1, 1, N / 8);
        PipeBarrier<PIPE_V>();
        Add(tileSum, tileSum, mask32, ActiveRows);
        PipeBarrier<PIPE_V>();
        Mul(denominator, denominator, alpha, ActiveRows);
        PipeBarrier<PIPE_V>();
        Add(denominator, denominator, tileSum, ActiveRows);
        PipeBarrier<PIPE_V>();
        Adds(oldMax, newMax, 0.0F, ActiveRows);
        PipeBarrier<PIPE_V>();
        Cast(probability, scores, RoundMode::CAST_RINT, ActiveRows * N);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gProbability[slot * M * N + sub * Rows * N], probability, Rows * N);
        CrossCoreSetFlag<2, PIPE_MTE3>(slot * 3 + 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        CrossCoreWaitFlag(slot * 3 + 2);
        DataCopy(contribution, gContribution[slot * M * D], ActiveRows * D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Brcb(broadcast.template ReinterpretCast<uint32_t>(), alpha.template ReinterpretCast<uint32_t>(),
            Rows / 8, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        for (uint32_t segment = 0; segment < D / 64; ++segment) {
            Mul(accumulator[segment * 64], accumulator[segment * 64], broadcast, uint64_t(64), ActiveRows,
                BinaryRepeatParams(1, 1, 0, D / 8, D / 8, 1));
        }
        PipeBarrier<PIPE_V>();
        Add(accumulator, accumulator, contribution, ActiveRows * D);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    }
    // Publish FP32 numerator/max/denominator, never divide locally or cast partials to BF16.
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
    auto stats = normalized.template ReinterpretCast<float>();
    for (uint32_t head = 0; head < 4; ++head) {
        Duplicate(stats, 0.f, 8); PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        stats.SetValue(0, oldMax.GetValue(head)); stats.SetValue(1, denominator.GetValue(head));
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopy(gOutput[(uint64_t(split) * 4 + head) * 264], accumulator[head * D], D);
        DataCopy(gOutput[(uint64_t(split) * 4 + head) * 264 + 256], stats, 8);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0); WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
    CrossCoreSetFlag<2, PIPE_MTE3>(9); PipeBarrier<PIPE_ALL>();
}
} // namespace G1SplitVector
