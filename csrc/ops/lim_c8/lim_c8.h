// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

extern "C" void launch_lim_residency_c8_simt(
    void* stream, uint32_t blocks,
    uint8_t* topkLogicalPtr, uint8_t* hotTagsPtr, uint8_t* lruPtr,
    uint8_t* resolvedSlotsPtr, uint8_t* missMaskPtr,
    uint8_t* missHostRowsPtr, uint8_t* missHotSlotsPtr,
    uint8_t* missCountsPtr, uint8_t* unionCountsPtr,
    uint32_t batchSize, uint32_t tokensPerReq, uint32_t topk,
    uint32_t hotSlots, uint32_t maxMissPerReq);

extern "C" void launch_ub_direct_gather_c8(
    void* stream, uint32_t blocks,
    uint64_t hostDevicePtr, uint8_t* dstHbmPtr,
    uint8_t* missHostRowsPtr, uint8_t* missHotSlotsPtr, uint8_t* missCountsPtr,
    uint32_t batchSize, uint32_t maxMissPerReq,
    uint64_t hostReqStrideBytes, uint64_t dstReqStrideBytes, uint32_t rowBytes);
