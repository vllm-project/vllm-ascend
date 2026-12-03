// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" {

int launch_mega_pre_qli_k_w(
    void* stream,
    void* kwIn,
    void* lnGamma,
    void* lnBeta,
    void* slotsIn,
    void* kCacheOut,
    void* ksCacheOut,
    void* weightsOut,
    uint32_t numTokens,
    float eps,
    uint64_t kBlockStride,
    uint64_t ksBlockStride,
    uint32_t blockSize);

int launch_mega_pre_dsa_norm_cache(
    void* stream,
    void* qkvAIn,
    void* gammaCqIn,
    void* gammaCkvIn,
    void* slotsSfaIn,
    void* qCFp8Out,
    void* qCScOut,
    void* kvCacheOut,
    uint32_t numTokens,
    float epsCq,
    float epsCkv,
    uint32_t isFp32Input,
    uint64_t kvBlockStride,
    uint32_t kvBlockSize);

int launch_mega_pre_qli_q_fwht_quant(
    void* stream,
    void* qIn,
    void* qFp8Out,
    void* qScaleOut,
    uint32_t numTokens,
    uint32_t inRowStride,
    uint32_t inColOffset);

int launch_mega_pre_dsa_copy_qpe(
    void* stream,
    void* qpeIn,
    void* qSfaOut,
    uint32_t numTokens,
    uint32_t inRowStride);

int launch_mega_pre_dsa_pack_ql(
    void* stream,
    void* qlNopeIn,
    void* qSfaOut,
    uint32_t numTokens);

}  // extern "C"
