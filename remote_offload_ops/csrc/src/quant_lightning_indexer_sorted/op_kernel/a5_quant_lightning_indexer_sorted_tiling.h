#ifndef A5_QUANT_LIGHTNING_INDEXER_SORTED_TILING_H
#define A5_QUANT_LIGHTNING_INDEXER_SORTED_TILING_H

#include <cstdint>

struct A5QuantLightningIndexerSortedTilingData {
    uint32_t bSize;
    uint32_t tSize;
    uint32_t n2Size;
    uint32_t gSize;
    uint32_t s1Size;
    uint32_t s2Size;
    uint32_t sparseCount;
    uint32_t keyStride0;
    uint32_t keyDequantScaleStride0;
    uint32_t usedCoreNum;
    uint32_t blockSize;
    uint32_t maxBlockNumPerBatch;
    uint32_t sparseMode;
};

#endif
