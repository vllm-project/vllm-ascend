// SPDX-License-Identifier: Apache-2.0
// A single pair of DMA streams packs the selected keys and their rotary components.
#include "kernel_operator.h"
#include "ling_csa.h"

using namespace AscendC;
using namespace ling_csa;

namespace {
constexpr uint32_t CORES = 48;
constexpr uint32_t TILE = 64;
constexpr uint32_t TILES = GATHER_PAGES * MLA_PAGE / TILE;
static_assert(MLA_PAGE % TILE == 0 && TILE % RATIO == 0);

template <HardEvent E>
__aicore__ inline void Fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
}  // namespace

extern "C" __global__ __aicore__ void ling_csa_gather(GM_ADDR key, GM_ADDR rope, GM_ADDR slots, GM_ADDR outK,
                                                      GM_ADDR outR, uint32_t rows, uint32_t pages,
                                                      uint64_t kStride, uint64_t rStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GlobalTensor<bfloat16_t> k, r, dstK, dstR;
    GlobalTensor<uint32_t> ids;
    k.SetGlobalBuffer((__gm__ bfloat16_t*)key);
    r.SetGlobalBuffer((__gm__ bfloat16_t*)rope);
    ids.SetGlobalBuffer((__gm__ uint32_t*)slots);
    dstK.SetGlobalBuffer((__gm__ bfloat16_t*)outK);
    dstR.SetGlobalBuffer((__gm__ bfloat16_t*)outR);
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, TILE * ((MLA_KEY + MLA_ROPE) * sizeof(bfloat16_t) + sizeof(uint32_t)));
    auto keys = ub.Get<bfloat16_t>();
    auto rot = keys[TILE * MLA_KEY];
    auto offsets = rot[TILE * MLA_ROPE].ReinterpretCast<uint32_t>();
    for (uint32_t task = GetBlockIdx(); task < rows * TILES; task += GetBlockNum()) {
        uint32_t base = task * TILE;
        DataCopy(offsets, ids[base], TILE);
        Fence<HardEvent::MTE2_S>();
        // Four selected consecutive tokens cannot cross the aligned MLA page.
        // Arbitrary, masked and partial runs take the checked scalar path.
        for (uint32_t j = 0; j < TILE;) {
            uint32_t slot = offsets.GetValue(j);
            uint32_t count = 1;
            if (j % RATIO == 0 && slot % RATIO == 0 && slot < pages * MLA_PAGE &&
                offsets.GetValue(j + 1) == slot + 1 && offsets.GetValue(j + 2) == slot + 2 &&
                offsets.GetValue(j + 3) == slot + 3) {
                count = RATIO;
            }
            if (slot >= pages * MLA_PAGE) {
                slot = 0;
            }
            uint32_t page = slot / MLA_PAGE;
            uint32_t idx = slot % MLA_PAGE;
            DataCopy(keys[j * MLA_KEY], k[page * kStride + idx * MLA_KEY], count * MLA_KEY);
            DataCopy(rot[j * MLA_ROPE], r[page * rStride + idx * MLA_ROPE], count * MLA_ROPE);
            j += count;
        }
        Fence<HardEvent::MTE2_MTE3>();
        DataCopy(dstK[base * MLA_KEY], keys, TILE * MLA_KEY);
        DataCopy(dstR[base * MLA_ROPE], rot, TILE * MLA_ROPE);
        Fence<HardEvent::MTE3_MTE2>();
    }
}

namespace ling_csa {
void GatherKv(void* stream, void* key, void* rope, void* slots, void* outK, void* outR, uint32_t rows,
              uint32_t pages, uint64_t kStride, uint64_t rStride) {
    uint32_t blocks = rows * TILES < CORES ? rows * TILES : CORES;
    ling_csa_gather<<<blocks, nullptr, stream>>>((uint8_t*)key, (uint8_t*)rope, (uint8_t*)slots,
        (uint8_t*)outK, (uint8_t*)outR, rows, pages, kStride, rStride);
}
}  // namespace ling_csa
