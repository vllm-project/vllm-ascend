// SPDX-License-Identifier: Apache-2.0
// Native direct output, same validated raw-mask pipeline math.
#pragma once
#include "union_bf16_attention_cube.hpp"
namespace UnionA3NoPackWideVector {
using namespace UnionA3NoPackWideBase;
__aicore__ inline void vector_direct(
    GM_ADDR tokenMasks, GM_ADDR countInput, GM_ADDR scoresInput,
    GM_ADDR probabilityOutput, GM_ADDR contributionInput, GM_ADDR output,
    uint32_t numRows, uint32_t queryHeads, uint32_t gqa, uint32_t batch,
    uint32_t kvHead, uint32_t headTile) {
    const uint32_t sub = GetSubBlockIdx();
    TPipe pipe;
    TBuf<TPosition::VECCALC> floats, probabilityBuffer, outputBuffer;
    constexpr uint32_t StateFloats = 7 * Rows + Rows * 8;
    pipe.InitBuffer(floats, (Rows * N + N + StateFloats + 2 * Rows * D + 3 * Rows) * sizeof(float));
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
    auto alphaHistory = contribution[Rows * D]; // 3 slots, FP32; consumed strictly in tile order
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
    GlobalTensor<BF16> gProbability, gOutput;
    GlobalTensor<uint32_t> gMask;
    GlobalTensor<int32_t> counts;
    gScores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scoresInput));
    gContribution.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(contributionInput));
    gMask.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tokenMasks));
    gProbability.SetGlobalBuffer(reinterpret_cast<__gm__ BF16*>(probabilityOutput));
    gOutput.SetGlobalBuffer(reinterpret_cast<__gm__ BF16*>(output));
    counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(countInput));
    const uint32_t tiles = (counts.GetValue(0) + 31) / 32;
    Duplicate(oldMax, -__builtin_inff(), Rows);
    Duplicate(denominator, 0.0F, Rows);
    Duplicate(accumulator, 0.0F, Rows * D);
    PipeBarrier<PIPE_V>();
    // One-tile deferred O update: softmax(tile+1) can precede PV(tile) consume.
    // Two-step softmax/P lookahead, with FP32 alpha ring3 and strict original
    // contribution order. P(t+2) never depends on O(t); final denominator is
    // unchanged. Ring slot is reused only after its previous alpha was folded.
    for (uint32_t step = 0; step < tiles + 2; ++step) {
      if (step < tiles) {
        const uint32_t tile = step;
        const uint32_t slot = tile % 3;
        CrossCoreWaitFlag(slot * 3);
        DataCopy(scores, gScores[slot * M * N + sub * Rows * N], Rows * N);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Muls(scores, scores, 0.0625F, Rows * N);
        PipeBarrier<PIPE_V>();
        DataCopy(rawBits, gMask[tile * 32], 32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Gather(expanded, rawBits, gatherIndex, 0, N);
        PipeBarrier<PIPE_V>();
        for (uint32_t localQuery = 0; localQuery < 2; ++localQuery) {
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
        WholeReduceMax(tileMax, scores, uint64_t(64), Rows, 1, 1, N / 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(mask32, scores[64], uint64_t(64), Rows, 1, 1, N / 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(tileMax, tileMax, mask32, Rows);
        PipeBarrier<PIPE_V>();
        Max(newMax, oldMax, tileMax, Rows);
        PipeBarrier<PIPE_V>();
        Maxs(safeMax, newMax, -3.4028234663852886e38F, Rows);
        PipeBarrier<PIPE_V>();
        Sub(alpha, oldMax, safeMax, Rows);
        PipeBarrier<PIPE_V>();
        Exp(alpha, alpha, Rows);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast.template ReinterpretCast<uint32_t>(), safeMax.template ReinterpretCast<uint32_t>(),
            Rows / 8, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        for (uint32_t part = 0; part < N; part += 64) {
            Sub(scores[part], scores[part], broadcast, uint64_t(64), Rows,
                BinaryRepeatParams(1, 1, 0, N / 8, N / 8, 1));
        }
        PipeBarrier<PIPE_V>();
        Exp(scores, scores, Rows * N);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(tileSum, scores, uint64_t(64), Rows, 1, 1, N / 8);
        WholeReduceSum(mask32, scores[64], uint64_t(64), Rows, 1, 1, N / 8);
        PipeBarrier<PIPE_V>();
        Add(tileSum, tileSum, mask32, Rows);
        PipeBarrier<PIPE_V>();
        Mul(denominator, denominator, alpha, Rows);
        PipeBarrier<PIPE_V>();
        Add(denominator, denominator, tileSum, Rows);
        PipeBarrier<PIPE_V>();
        Adds(oldMax, newMax, 0.0F, Rows);
        PipeBarrier<PIPE_V>();
        Cast(probability, scores, RoundMode::CAST_RINT, Rows * N);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gProbability[slot * M * N + sub * Rows * N], probability, Rows * N);
        Adds(alphaHistory[slot * Rows], alpha, 0.0F, Rows);
        PipeBarrier<PIPE_V>();
        CrossCoreSetFlag<2, PIPE_MTE3>(slot * 3 + 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
      }
      if (step >= 2) {
        const uint32_t tile = step - 2;
        const uint32_t slot = tile % 3;
        CrossCoreWaitFlag(slot * 3 + 2);
        DataCopy(contribution, gContribution[slot * M * D + sub * Rows * D], Rows * D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Brcb(broadcast.template ReinterpretCast<uint32_t>(), alphaHistory[slot * Rows].template ReinterpretCast<uint32_t>(),
            Rows / 8, BrcbRepeatParams(1, 8));
        PipeBarrier<PIPE_V>();
        for (uint32_t segment = 0; segment < D / 64; ++segment) {
            Mul(accumulator[segment * 64], accumulator[segment * 64], broadcast, uint64_t(64), Rows,
                BinaryRepeatParams(1, 1, 0, D / 8, D / 8, 1));
        }
        PipeBarrier<PIPE_V>();
        Add(accumulator, accumulator, contribution, Rows * D);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
      }
    }
    // A nonempty online-softmax denominator is >=1; empty rows use1.
    Maxs(safeMax, denominator, 1.0F, Rows);
    PipeBarrier<PIPE_V>();
    Brcb(broadcast.template ReinterpretCast<uint32_t>(), safeMax.template ReinterpretCast<uint32_t>(),
        Rows / 8, BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    for (uint32_t segment = 0; segment < D / 64; ++segment) {
        Div(accumulator[segment * 64], accumulator[segment * 64], broadcast, uint64_t(64), Rows,
            BinaryRepeatParams(1, 1, 0, D / 8, D / 8, 1));
    }
    PipeBarrier<PIPE_V>();
    Cast(normalized, accumulator, RoundMode::CAST_RINT, Rows * D);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint32_t firstHead = headTile * 4;
    const uint32_t validHeads = gqa - firstHead < 4 ? gqa - firstHead : 4;
    for (uint32_t localQuery = 0; localQuery < 2; ++localQuery) {
        const uint32_t row = batch * 4 + sub * 2 + localQuery;
        if (row < numRows && validHeads) {
            const uint64_t offset = (uint64_t(row) * queryHeads + kvHead * gqa + firstHead) * D;
            DataCopy(gOutput[offset], normalized[localQuery * 4 * D], validHeads * D);
        }
    }
    CrossCoreSetFlag<2, PIPE_MTE3>(9);
    PipeBarrier<PIPE_ALL>();
}
}  // namespace UnionA3NoPackWideVector
