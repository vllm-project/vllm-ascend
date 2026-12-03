#ifndef QLI_SHAREDK_TILING_H
#define QLI_SHAREDK_TILING_H

#include <cstdint>

struct SharedKQliTiling {
    uint32_t bSize;
    uint32_t n2Size;
    uint32_t gSize;
    uint32_t s1Size;
    uint32_t s2Size;
    uint32_t sparseCount;
    uint32_t usedCoreNum;
    uint32_t blockSize;
    uint32_t maxBlockNumPerBatch;
    uint32_t sparseMode;
    uint32_t cmpRatio;
    uint32_t returnValue;
    int32_t maxSeqlenQ;
    uint32_t keyStride0;
    uint32_t keyDequantScaleStride0;
    uint32_t quantMode;
    uint32_t candidateMode;
    uint32_t candidateTopkBlocks;
    uint32_t candidateBlockSize;
    uint32_t dcpEnable;
    uint32_t cpWorld;
    uint32_t cpRank;
    uint32_t cpInterleaveSize;
    // Extensions for shared-K optimization
    uint32_t s1BaseSizeOverride;    // 4 or 8 for gSize=32, 0 = auto
    uint32_t useS2Block256Override; // 1 = force 256-token L1 prefetch, 0 = 128
    uint32_t scoreRowStride;        // compact per-AIC scoreGm row stride (aligned to 128), 0 = full kSeqSize
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    uint32_t pad3;
    uint32_t pad4;
    uint32_t pad5;
};

static_assert(sizeof(SharedKQliTiling) == 128, "SharedKQliTiling must be 128 bytes (32B aligned)");

#endif
