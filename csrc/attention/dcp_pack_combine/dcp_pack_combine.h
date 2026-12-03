#pragma once

#include <cstdint>

extern "C" {

// Kernel 1: AscendC Raw-FP32 2-slot LSE DCP Pack (SOA-in-rank 32B-aligned layout!)
// Packs partialOutput [numTokens, numHeads, headDim] BF16 + softmaxLse [numTokens, numHeads] FP32
// (and optional softmaxSum FP32 when fromStats != 0: lse = max + log(sum))
// into send [dcpSize, localHeads, numTokens, headDim + 2] BF16 where each rank r's contiguous slice is:
//   [out_block: localHeads * numTokens * headDim BF16 | lse_block: localHeads * numTokens FP32]
// Zero wire bloat (still 514 bf16/row < Triton's 516!), 100% compatible with 1 single dist.all_to_all_single,
// and 100% 32B/1024B-aligned pure DataCopy bursts (zero DataCopyPad on the 12.6 MB payload!).
int launch_dcp_pack_out_raw_lse(
    void* stream,
    uint32_t blockDim,
    void* partialOutput,
    void* softmaxLse,
    void* softmaxSum,
    void* send,
    int32_t dcpSize,
    int32_t numTokens,
    int32_t numHeads,
    int32_t headDim,
    int64_t outStrideT,
    int64_t outStrideH,
    int64_t lseStrideT,
    int64_t lseStrideH,
    int64_t sumStrideT,
    int64_t sumStrideH,
    int32_t fromStats);

// Kernel 2: AscendC Raw-FP32 2-slot LSE DCP Combine (SOA-in-rank pure 1D DataCopy!)
// Merges recv [dcpSize, localHeads, numTokens, headDim + 2] BF16 (+ optional localOutput/localLse)
// into output [numTokens, localHeads, headDim] (outHeadMajor==0) or [localHeads, numTokens, headDim] (outHeadMajor==1),
// optionally applying output *= sigmoid(gate) in FP32 before BF16 cast.
int launch_fused_dcp_lse_combine_raw(
    void* stream,
    uint32_t blockDim,
    void* recv,
    void* output,
    void* localOutput,
    void* localLse,
    void* gate,
    int32_t dcpSize,
    int32_t localHeads,
    int32_t numTokens,
    int32_t headDim,
    int64_t outStrideT,
    int64_t outStrideH,
    int64_t locOutStrideT,
    int64_t locOutStrideH,
    int64_t locLseStrideT,
    int64_t locLseStrideH,
    int64_t gateStrideT,
    int64_t gateStrideH,
    int32_t hasLocal,
    int32_t outHeadMajor,
    int32_t hasGate);

} // extern "C"
