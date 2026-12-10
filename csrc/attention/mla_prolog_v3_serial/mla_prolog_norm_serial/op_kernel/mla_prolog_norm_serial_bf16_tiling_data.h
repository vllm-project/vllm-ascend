#ifndef MLA_PROLOG_NORM_SERIAL_BF16_TILING_DATA_H
#define MLA_PROLOG_NORM_SERIAL_BF16_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

namespace MlaPrologNormSerialBf16 {
#pragma pack(push, 8)
struct alignas(8) MlaPrologNormSerialBf16TilingData {
    uint64_t kvStride0;
    uint64_t krStride0;
    uint64_t kvTokenStride;
    uint64_t krTokenStride;
    uint32_t totalTokens;
    uint32_t hcq;
    uint32_t hckv;
    uint32_t dr;
    uint32_t seqSize;
    uint32_t blockSize;
    uint32_t cacheMode;
    uint32_t doRope;
    float epsilonCq;
    float epsilonCkv;
    float qcQrScale;
    float kcScale;
    float reciprocalCq;
    float reciprocalCkv;
};
#pragma pack(pop)
}

#endif
