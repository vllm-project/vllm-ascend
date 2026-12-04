// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

extern "C" void launch_aiv_searchsorted(
    void* stream, uint32_t blocks,
    uint8_t* sortedPtr, uint8_t* valuesPtr, uint8_t* outPtr,
    uint32_t sortedLen, uint32_t numValues, uint32_t rightSide, uint32_t isInt64);

extern "C" void launch_fused_dcp_slot_mapping(
    void* stream,
    uint8_t* qslPtr, uint8_t* posPtr, uint8_t* btPtr,
    uint8_t* slotOutPtr, uint8_t* reqOutPtr,
    uint8_t* globalSeqLensPtr, uint8_t* localSeqLensOutPtr,
    uint32_t numReqs, uint32_t numInputTokens, uint32_t numActualTokens,
    uint32_t btCols, uint32_t blockSize, uint32_t dcpSize, uint32_t dcpRank);

extern "C" void launch_dcp_fast_flash_mla_meta(
    void* stream, uint8_t* lengths, uint8_t* cu, uint8_t* used, uint8_t* schedule,
    uint32_t requests, uint32_t heads, uint32_t cores, uint32_t schedCols);
