// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "qlih_tiling.h"

// QLIH receives QlihTilingData. The shared arch22 TopK implementation expects
// this local projection of QLIM's generated tiling type, which is only emitted
// by CANN when building the Manage operator itself.
struct HisparseFusedQuantLightningIndexerManageTilingData {
    uint32_t bSize;
    uint32_t tSize;
    uint32_t s2Size;
    uint32_t usedCoreNum;
    uint32_t blockSize;
    uint32_t maxBlockNumPerBatch;
    uint32_t poolSize;
    uint32_t n1Size;
    uint32_t cacheSlotsSize;
    uint32_t scheduleMode;
    uint32_t kvBlockSize;
    int32_t nullBlock;
    uint32_t residentBlocks;
    uint32_t hotBlocks;
    uint32_t keyStride;
    uint32_t scaleStride;
};

// The Manage-specific template key is not part of the fixed INT8 Hit ABI.
// CANN stages each operator's op_kernel contents under the operator name.
#define TEMPLATE_TILING_KEY_LI_MANAGE_MTP_C8_H_
#if __has_include("../../hisparse_fused_quant_lightning_indexer_manage/op_kernel/arch22/hisparse_fused_quant_lightning_indexer_manage_impl.h")
#include "../../hisparse_fused_quant_lightning_indexer_manage/op_kernel/arch22/hisparse_fused_quant_lightning_indexer_manage_impl.h"
#else
#include "../hisparse_fused_quant_lightning_indexer_manage/arch22/hisparse_fused_quant_lightning_indexer_manage_impl.h"
#endif
#undef TEMPLATE_TILING_KEY_LI_MANAGE_MTP_C8_H_
