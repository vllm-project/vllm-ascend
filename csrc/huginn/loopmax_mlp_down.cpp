// SPDX-License-Identifier: Apache-2.0
// Packed Huginn-0125 MLP down projection for C220 proposal and verifier graphs.

#include <type_traits>
#include "tensorutils_cce.h"

using namespace ascrip;

namespace {
constexpr int kInput = 17920;
constexpr int kOutput = 5280;
constexpr int kTile = 96;
constexpr int kPackedStage = 1120;
constexpr int kStage = 560;
constexpr int kCubeK = 224;
constexpr int kCores = 20;
constexpr int kTiles = kOutput / kTile;
constexpr int kTilesPerCore = (kTiles + kCores - 1) / kCores;
constexpr int kStages = kInput / kStage;
constexpr int kStagesPerPack = kPackedStage / kStage;
constexpr int kBuffers = 2;
constexpr int kWeightSlotBytes = kTile * kStage * sizeof(bfloat16_t);
constexpr uint64_t kWeightL2Bypass = 1ULL << 44;

template <int Rows>
__aicore__ inline void project_mlp_down(GM_ADDR x_gm, GM_ADDR weight_gm, GM_ADDR out_gm)
{
    constexpr int input_slot_bytes = Rows * kStage * sizeof(bfloat16_t);
    static_assert(kBuffers * (input_slot_bytes + kWeightSlotBytes) <= 512 * 1024);
    static_assert(kTile * kCubeK * sizeof(bfloat16_t) <= 64 * 1024);
    static_assert(Rows * kTile * sizeof(float) * kTilesPerCore <= 128 * 1024);

    GMTensor<bfloat16_t> x(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    // The host checks the alias offset before selecting the C220 kernels.
    GMTensor<bfloat16_t> weight(reinterpret_cast<__gm__ bfloat16_t*>(weight_gm + kWeightL2Bypass));
    GMTensor<bfloat16_t> out(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    SetAtomicNone();

    DEvent<PIPE_MTE1, PIPE_MTE2, kBuffers, 0, 1> weight_free;
    DEvent<PIPE_MTE2, PIPE_MTE1, 0, 0, 1> stage_ready;
    DEvent<PIPE_MTE1, PIPE_MTE2, kBuffers, 3, 4> input_free;
    SEvent<PIPE_M, PIPE_MTE1, 1, 0> operand_free;
    SEvent<PIPE_MTE1, PIPE_M, 0, 0> operand_ready;
    SEvent<PIPE_M, PIPE_FIX, 0, 0> output_ready;

    const Buff<bfloat16_t, Position::L1, kBuffers> input(0, input_slot_bytes);
    const Buff<bfloat16_t, Position::L1, kBuffers> weights(kBuffers * input_slot_bytes, kWeightSlotBytes);
    const Tensor<bfloat16_t, Position::L0A> left(0);
    const Tensor<bfloat16_t, Position::L0B> right(0);
    const Buff<float, Position::L0C, kTilesPerCore> accumulators(0, Rows * kTile * sizeof(float));
    const int core = GetCubeIdx();
    const int first_tile = core * kTiles / kCores;
    const int tile_count = (core + 1) * kTiles / kCores - first_tile;
    const int work = tile_count * kStages;

    int loaded = 0;
    for (int step = 0; step < work; ++step) {
        // Keep the next weight DMA in flight. Within a stage, all local output
        // tiles share one input copy in L1.
        for (; loaded < work && loaded < step + kBuffers; ++loaded) {
            const int stage = loaded / tile_count;
            const int tile = loaded % tile_count;
            const int packed_index = (stage / kStagesPerPack) * kTiles + first_tile + tile;
            const int part = stage % kStagesPerPack;

            weight_free.wait();
            if (tile == 0) {
                input_free.wait();
                gm_to_l1_nd2nz(input.get(stage), x[stage * kStage], Rows, kStage, Rows, kInput);
            }
            gm_to_l1(weights.get(loaded), weight[packed_index * kTile * kPackedStage + part * kTile * kStage],
                     1, kWeightSlotBytes / 32, 0, 0);
            stage_ready.set();
        }

        const int stage = step / tile_count;
        const int tile = step % tile_count;
        stage_ready.wait();
        const auto input_tile = input.get(stage);
        const auto weight_tile = weights.get(step);
        const auto acc = accumulators.get(tile);

        // Each output tile accumulates every input column in increasing K
        // order. The last 112 columns of each stage use a shorter Cube step.
        for (int k = 0; k < kStage; k += kCubeK) {
            const int cube_k = Min(kCubeK, kStage - k);
            operand_free.wait();
            l1_to_l0<false>(left, input_tile[k * Rows], Rows, kStage, Rows, cube_k);
            l1_to_l0<false>(right, weight_tile[k * kTile], kTile, kStage, kTile, cube_k);
            operand_ready.set();
            operand_ready.wait();
            if (stage == 0 && k == 0) {
                ascrip::mmad(acc, left, right, Rows, kTile, cube_k, true);
            } else {
                ascrip::mmad(acc, left, right, Rows, kTile, cube_k, false);
            }
            PipeBarrier<PIPE_M>();
            operand_free.set();
        }
        weight_free.set();
        if (tile + 1 == tile_count) {
            input_free.set();
        }
    }

    output_ready.set();
    output_ready.wait();
    for (int tile = 0; tile < tile_count; ++tile) {
        l0c_to_gm_nz2nd(out[(first_tile + tile) * kTile], accumulators.get(tile),
                        Rows, kTile, kOutput, Rows, false, 0.0f, 0, false, false);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void huginn_loopmax_mlp_down_16_direct(GM_ADDR x, GM_ADDR weight, GM_ADDR out)
{
    project_mlp_down<16>(x, weight, out);
}

extern "C" __global__ __aicore__ void huginn_loopmax_mlp_down_32_direct(GM_ADDR x, GM_ADDR weight, GM_ADDR out)
{
    project_mlp_down<32>(x, weight, out);
}
