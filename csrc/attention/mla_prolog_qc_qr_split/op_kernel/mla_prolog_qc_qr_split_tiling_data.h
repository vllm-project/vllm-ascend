#ifndef MLA_PROLOG_QC_QR_SPLIT_TILING_DATA_H
#define MLA_PROLOG_QC_QR_SPLIT_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

namespace MlaPrologQcQrSplit {
#pragma pack(push, 8)
struct alignas(8) MlaPrologQcQrSplitTilingData {
    uint32_t totalTokens;
    uint32_t numHeads;
    uint32_t dimHead;
    uint32_t dimRope;
    uint32_t totalTasks;
    uint32_t tokenGroup;
    uint32_t doRope;
};
#pragma pack(pop)
}

#endif
