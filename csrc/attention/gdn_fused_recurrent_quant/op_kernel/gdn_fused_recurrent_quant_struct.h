/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_fused_recurrent_quant_struct.h
 * \brief Plain tiling struct shared by op_host tiling and the fused kernel.
 *
 * Node 2.2 self-built fused GDN decode recurrent operator:
 *   int8 state pool + per-(slot, head, Dv-row) fp32 scale pool,
 *   dequant(fp32) -> stock recurrent math (order pinned to the vendor kernel)
 *   -> requant(int8) inside one kernel launch.
 *
 * Field layout/order mirrors the vendor RecurrentGatedDeltaRuleTilingData so
 * the host tiling and the kernel share one POD contract; scale strides are
 * appended for the new scale pool. Packed to 8 bytes like the vendor struct.
 */

#ifndef GDN_FUSED_RECURRENT_QUANT_STRUCT_H
#define GDN_FUSED_RECURRENT_QUANT_STRUCT_H

#include <cstdint>

namespace GdnFusedRecurrentQuant {

#pragma pack(push, 8)
struct alignas(8) GdnFusedRecurrentQuantTilingData {
    uint32_t vectorCoreNum;       // aiv cores launched (== SetBlockDim)
    uint32_t ubCalSize;           // bytes of one vStep x alignK fp32 working cube
    uint32_t ubRestBytes;         // bytes of the tmpBuff (VECCALC) region
    uint32_t t;                   // total tokens
    uint32_t nk;                  // key/query heads
    uint32_t dk;                  // key dim
    uint32_t nv;                  // value heads
    uint32_t dv;                  // value dim
    uint32_t sBlockNum;           // state/scale pool rows (bounds-check bound)
    uint32_t b;                   // sequences (cuSeqlens length - 1)
    uint32_t vStep;               // dv rows processed per step
    uint32_t stateOutBufferNum;   // 1 or 2
    uint32_t attnOutBufferNum;    // 1 or 2
    float scale;                  // attr scale_value (q pre-scale)
    uint32_t hasGama;             // optional g present (scalar decay)
    uint32_t hasGamaK;            // optional gk present (per-channel decay)
    uint32_t hasAcceptedTokens;   // optional num_accepted_tokens present
    uint32_t stateStride0;        // int8 state elements per slot  (nv*dv*dk)
    uint32_t stateStride1;        // int8 state elements per head  (dv*dk)
    uint32_t stateStride2;        // int8 state elements per dv-step (dk)
    uint32_t scaleStride0;        // fp32 scale elements per slot (nv*dv)
    uint32_t scaleStride1;        // fp32 scale elements per head (dv)
    uint32_t scaleStride2;        // fp32 scale elements per dv-step (1)
};
#pragma pack(pop)

} // namespace GdnFusedRecurrentQuant

#endif // GDN_FUSED_RECURRENT_QUANT_STRUCT_H
