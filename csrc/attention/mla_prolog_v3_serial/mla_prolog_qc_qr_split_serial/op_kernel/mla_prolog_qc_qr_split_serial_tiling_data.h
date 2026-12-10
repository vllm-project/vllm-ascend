#ifndef MLA_PROLOG_QC_QR_SPLIT_SERIAL_TILING_DATA_H
#define MLA_PROLOG_QC_QR_SPLIT_SERIAL_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

// Plain decimal integer literals for Ascend C TILING_KEY_IS() precompilation regex.
#define MLA_QCQR_SERIAL_TK_BF16_DIRECT 0
#define MLA_QCQR_SERIAL_TK_BF16_ROPE 1
#define MLA_QCQR_SERIAL_TK_INT32_DEQUANT_DIRECT 2

namespace MlaPrologQcQrSplitSerial {
#pragma pack(push, 8)
struct alignas(8) MlaPrologQcQrSplitSerialTilingData {
    uint32_t totalTokens;
    uint32_t numHeads;
    uint32_t dimHead;
    uint32_t dimRope;
    uint32_t totalTasks;
    uint32_t tokenGroup;
    uint32_t doRope;
    uint32_t doDequant;
    uint32_t headChunk;
    uint32_t numHeadChunks;
    uint32_t tokenTasks;
};
#pragma pack(pop)
}

#endif
