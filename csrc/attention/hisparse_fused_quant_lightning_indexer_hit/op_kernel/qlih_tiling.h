#pragma once
#include <cstdint>

namespace qlih {
// One bit per logical KV page in the arch22 fill planner's UB.
constexpr uint32_t ARCH22_PAGE_WORDS = 2048;
} // namespace qlih

// Shared layout for the host tiler and AI Core kernel.
struct QlihTilingData {
    uint32_t usedCoreNum;
    uint32_t batchSize;
    uint32_t totalQueryRows;
    uint32_t poolSize;
    uint32_t sourceCapacity;
    uint32_t indexHeads;
    uint32_t maxBlockNumPerBatch;
    uint32_t weightStride;
    uint32_t keyStride;
    uint32_t scaleStride;
    uint32_t queryTileSize;
    uint32_t kvBlockSize;
    int32_t nullBlock;
    uint32_t residentBlocks;
    uint32_t hotBlocks;
    uint32_t bitmapWords;
    uint32_t stage;
    uint32_t hasReverse;
    uint32_t poolEpochs;
};
