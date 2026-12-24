// SPDX-License-Identifier: Apache-2.0
// Shared C220 schedule for Huginn-0125 packed QKV and gate/up projections.

#pragma once

#include <type_traits>
#include "tensorutils_cce.h"

namespace huginn {
using namespace ascrip;

constexpr int kHidden = 5280;
constexpr int kStage = 96;
constexpr int kCubeK = 16;
constexpr int kCores = 20;
constexpr int kStages = kHidden / kStage;
constexpr int kBuffers = 2;
constexpr int kL0SlotBytes = 32768;
constexpr uint64_t kWeightL2Bypass = 1ULL << 44;

template <int Rows, int kOutput, int kTile>
__aicore__ inline void streamed_projection(GM_ADDR x_gm, GM_ADDR weight_gm, GM_ADDR out_gm)
{
    constexpr int kTiles = kOutput / kTile;
    constexpr int kWeightSlotBytes = kTile * kStage * sizeof(bfloat16_t);
    static_assert(kOutput % kTile == 0 && kHidden % kStage == 0 && kStage % kCubeK == 0);
    constexpr int input_slot_bytes = Rows * kStage * sizeof(bfloat16_t);
    static_assert(kBuffers * (input_slot_bytes + kWeightSlotBytes) <= 512 * 1024);
    static_assert(kTile * kCubeK * sizeof(bfloat16_t) <= kL0SlotBytes);
    static_assert(Rows * kTile * sizeof(float) <= 128 * 1024);

    GMTensor<bfloat16_t> x(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    // The host checks the L2 bypass offset before selecting the C220 kernels.
    GMTensor<bfloat16_t> weight(reinterpret_cast<__gm__ bfloat16_t*>(weight_gm + kWeightL2Bypass));
    GMTensor<bfloat16_t> out(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    SetAtomicNone();

    DEvent<PIPE_MTE1, PIPE_MTE2, kBuffers, 0, 1> stage_free;
    DEvent<PIPE_MTE2, PIPE_MTE1, 0, 0, 1> stage_ready;
    DEvent<PIPE_M, PIPE_MTE1, kBuffers, 0, 1> operand_free;
    DEvent<PIPE_MTE1, PIPE_M, 0, 0, 1> operand_ready;
    SEvent<PIPE_FIX, PIPE_M, 1, 0> accumulator_free;
    SEvent<PIPE_M, PIPE_FIX, 0, 0> accumulator_ready;

    const Buff<bfloat16_t, Position::L1, kBuffers> input(0, input_slot_bytes);
    const Buff<bfloat16_t, Position::L1, kBuffers> weights(kBuffers * input_slot_bytes, kWeightSlotBytes);
    const Buff<bfloat16_t, Position::L0A, kBuffers> left(0, kL0SlotBytes);
    const Buff<bfloat16_t, Position::L0B, kBuffers> right(0, kL0SlotBytes);
    const Tensor<float, Position::L0C> accumulator(0);
    const int core = GetCubeIdx();
    const int first_tile = core * kTiles / kCores;
    const int end_tile = (core + 1) * kTiles / kCores;
    const int work = (end_tile - first_tile) * kStages;

    int loaded = 0;
    int operand = 0;
    for (int step = 0; step < work; ++step) {
        // Prefetch the next stage while MTE1 and the Cube consume the current
        // stage. Each L1 slot is reusable once its final L0 copy completes.
        for (; loaded < work && loaded < step + kBuffers; ++loaded) {
            const int tile = first_tile + loaded / kStages;
            const int stage = loaded % kStages;
            const int packed_index = stage * kTiles + tile;
            stage_free.wait();
            gm_to_l1_nd2nz(input.get(loaded), x[stage * kStage], Rows, kStage, Rows, kHidden);
            gm_to_l1(weights.get(loaded), weight[packed_index * kTile * kStage], 1, kWeightSlotBytes / 32, 0, 0);
            stage_ready.set();
        }

        const int stage = step % kStages;
        const int tile = first_tile + step / kStages;
        stage_ready.wait();
        if (stage == 0) {
            accumulator_free.wait();
        }
        const auto input_tile = input.get(step);
        const auto weight_tile = weights.get(step);
        for (int k = 0; k < kStage; k += kCubeK) {
            operand_free.wait();
            const auto l0a = left.get(operand);
            const auto l0b = right.get(operand);
            l1_to_l0<false>(l0a, input_tile[k * Rows], Rows, kStage, Rows, kCubeK);
            l1_to_l0<false>(l0b, weight_tile[k * kTile], kTile, kStage, kTile, kCubeK);
            operand_ready.set();
            operand_ready.wait();
            // Keep FP32 accumulation in increasing K order and round once in Fixpipe.
            if (stage == 0 && k == 0) {
                ascrip::mmad(accumulator, l0a, l0b, Rows, kTile, kCubeK, true);
            } else {
                ascrip::mmad(accumulator, l0a, l0b, Rows, kTile, kCubeK, false);
            }
            PipeBarrier<PIPE_M>();
            operand_free.set();
            ++operand;
        }
        stage_free.set();
        if (stage + 1 == kStages) {
            accumulator_ready.set();
            accumulator_ready.wait();
            l0c_to_gm_nz2nd(out[tile * kTile], accumulator, Rows, kTile, kOutput, Rows, false, 0.0f, 0, false, false);
            accumulator_free.set();
        }
    }
}
}  // namespace huginn
