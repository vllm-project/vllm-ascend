/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /*!
 * \file kv_quant_sparse_flash_attention_vllm.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "kv_quant_sparse_flash_attention_vllm_template_tiling_key.h"
#if (__CCE_AICORE__ == 310)
#include "arch35/kv_quant_sparse_flash_attention_vllm_kernel_mla.h"
#include "arch35/qsfa_a5_bsnd_kernel.h"
#else
#include "kv_quant_sparse_flash_attention_vllm_kernel_mla.h"
#endif

using namespace AscendC;

#if (__CCE_AICORE__ == 310)
#if defined(__DAV_C310_CUBE__)
#define QSFA_OP_IMPL(templateClass, tilingdataClass, ...)                                                 \
    do {                                                                                                  \
        using CubeBlockType = typename std::conditional<g_coreType == AscendC::AIC,                       \
            BaseApi::QSFAMatmulService<__VA_ARGS__>, BaseApi::QSFAMatmulServiceDummy<__VA_ARGS__>>::type; \
        using VecBlockType = typename std::conditional<g_coreType == AscendC::AIC,                        \
            BaseApi::QSFAVectorServiceDummy<__VA_ARGS__>, BaseApi::QSFAVectorService<__VA_ARGS__>>::type; \
        templateClass<CubeBlockType, VecBlockType> op;                                                    \
        op.Init(query, key, value, sparseIndices, keyScale, valueScale, blocktable,                       \
            actualSeqLengthsQuery, actualSeqLengthsKV,                                                    \
	    attentionOut, softmaxMax, softmaxSum, user, nullptr, &tPipe);                                                             \
        op.Process();                                                                                     \
    } while (0)
#else
#define QSFA_OP_IMPL(templateClass, tilingdataClass, ...)                                                 \
    do {                                                                                                  \
        using CubeBlockType = typename std::conditional<g_coreType == AscendC::AIC,                       \
            BaseApi::QSFAMatmulService<__VA_ARGS__>, BaseApi::QSFAMatmulServiceDummy<__VA_ARGS__>>::type; \
        using VecBlockType = typename std::conditional<g_coreType == AscendC::AIC,                        \
            BaseApi::QSFAVectorServiceDummy<__VA_ARGS__>, BaseApi::QSFAVectorService<__VA_ARGS__>>::type; \
        templateClass<CubeBlockType, VecBlockType> op;                                                    \
        GET_TILING_DATA_WITH_STRUCT(tilingdataClass, tilingDataIn, tiling);                               \
        const tilingdataClass *__restrict tilingData = &tilingDataIn;                                     \
        op.Init(query, key, value, sparseIndices, keyScale, valueScale, blocktable,                       \
            actualSeqLengthsQuery, actualSeqLengthsKV,                                                    \
	    attentionOut, softmaxMax, softmaxSum, user, tilingData, &tPipe);                                                          \
        op.Process();                                                                                     \
    } while (0)
#endif
#else
#define QSFA_OP_IMPL(templateClass, tilingdataClass, ...)                                         \
    do {                                                                                          \
        templateClass<QSFAType<__VA_ARGS__>> op;                                                  \
        GET_TILING_DATA_WITH_STRUCT(tilingdataClass, tiling_data_in, tiling);                     \
        const tilingdataClass *__restrict tiling_data = &tiling_data_in;                          \
        op.Init(query, key, value, sparseIndices, keyScale, valueScale, blocktable,               \
            actualSeqLengthsQuery, actualSeqLengthsKV,                                            \
	    attentionOut, softmaxMax, softmaxSum, user, tiling_data, tiling, &tPipe);                 \
        op.Process();                                                                             \
    } while (0)
#endif

#if (__CCE_AICORE__ == 310)
template<int FLASH_DECODE, int PAGE_ATTENTION, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int IS_SPLIT_G,
    bool NO_ROPE, bool IS_VEC_S2PHYADDR>
__aicore__ inline void DispatchKernelDtype310Impl(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
    __gm__ uint8_t *sparseIndices, __gm__ uint8_t *keyScale, __gm__ uint8_t *valueScale,
    __gm__ uint8_t *blocktable, __gm__ uint8_t *actualSeqLengthsQuery,
    __gm__ uint8_t *actualSeqLengthsKV, __gm__ uint8_t *attentionOut,
    __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum, __gm__ uint8_t *user, __gm__ uint8_t *tiling, TPipe &tPipe)
{
    if constexpr (ORIG_DTYPE_QUERY == DT_BF16 && ORIG_DTYPE_KEY == DT_FLOAT8_E4M3FN &&
                  ORIG_DTYPE_ATTENTION_OUT == DT_BF16) {
        QSFA_OP_IMPL(BaseApi::KvQuantSparseFlashAttentionVllmMla, KvQuantSparseFlashAttentionVllmTilingDataMla,
            bfloat16_t, fp8_e4m3fn_t, float, bfloat16_t, FLASH_DECODE, PAGE_ATTENTION,
            static_cast<QSFA_LAYOUT>(LAYOUT_T), static_cast<QSFA_LAYOUT>(KV_LAYOUT_T),
            static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G, NO_ROPE, IS_VEC_S2PHYADDR);
    } else if constexpr (ORIG_DTYPE_QUERY == DT_BF16 && ORIG_DTYPE_KEY == DT_HIFLOAT8 &&
                         ORIG_DTYPE_ATTENTION_OUT == DT_BF16) {
        QSFA_OP_IMPL(BaseApi::KvQuantSparseFlashAttentionVllmMla, KvQuantSparseFlashAttentionVllmTilingDataMla,
            bfloat16_t, hifloat8_t, float, bfloat16_t, FLASH_DECODE, PAGE_ATTENTION,
            static_cast<QSFA_LAYOUT>(LAYOUT_T), static_cast<QSFA_LAYOUT>(KV_LAYOUT_T),
            static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G, NO_ROPE, IS_VEC_S2PHYADDR);
    } else if constexpr (ORIG_DTYPE_QUERY == DT_BF16 && ORIG_DTYPE_KEY == DT_INT8 &&
                         ORIG_DTYPE_ATTENTION_OUT == DT_BF16) {
        QSFA_OP_IMPL(BaseApi::KvQuantSparseFlashAttentionVllmMla, KvQuantSparseFlashAttentionVllmTilingDataMla,
            bfloat16_t, int8_t, float, bfloat16_t, FLASH_DECODE, PAGE_ATTENTION,
            static_cast<QSFA_LAYOUT>(LAYOUT_T), static_cast<QSFA_LAYOUT>(KV_LAYOUT_T),
            static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G, NO_ROPE, IS_VEC_S2PHYADDR);
    } else if constexpr (ORIG_DTYPE_QUERY == DT_FLOAT16 && ORIG_DTYPE_KEY == DT_FLOAT8_E4M3FN &&
                         ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16) {
        QSFA_OP_IMPL(BaseApi::KvQuantSparseFlashAttentionVllmMla, KvQuantSparseFlashAttentionVllmTilingDataMla,
            half, fp8_e4m3fn_t, float, half, FLASH_DECODE, PAGE_ATTENTION,
            static_cast<QSFA_LAYOUT>(LAYOUT_T), static_cast<QSFA_LAYOUT>(KV_LAYOUT_T),
            static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G, NO_ROPE, IS_VEC_S2PHYADDR);
    } else if constexpr (ORIG_DTYPE_QUERY == DT_FLOAT16 && ORIG_DTYPE_KEY == DT_HIFLOAT8 &&
                         ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16) {
        QSFA_OP_IMPL(BaseApi::KvQuantSparseFlashAttentionVllmMla, KvQuantSparseFlashAttentionVllmTilingDataMla,
            half, hifloat8_t, float, half, FLASH_DECODE, PAGE_ATTENTION,
            static_cast<QSFA_LAYOUT>(LAYOUT_T), static_cast<QSFA_LAYOUT>(KV_LAYOUT_T),
            static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G, NO_ROPE, IS_VEC_S2PHYADDR);
    } else if constexpr (ORIG_DTYPE_QUERY == DT_FLOAT16 && ORIG_DTYPE_KEY == DT_INT8 &&
                         ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16) {
        QSFA_OP_IMPL(BaseApi::KvQuantSparseFlashAttentionVllmMla, KvQuantSparseFlashAttentionVllmTilingDataMla,
            half, int8_t, float, half, FLASH_DECODE, PAGE_ATTENTION,
            static_cast<QSFA_LAYOUT>(LAYOUT_T), static_cast<QSFA_LAYOUT>(KV_LAYOUT_T),
            static_cast<QSFATemplateMode>(TEMPLATE_MODE), IS_SPLIT_G, NO_ROPE, IS_VEC_S2PHYADDR);
    }
}

template<int FLASH_DECODE, int PAGE_ATTENTION, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int IS_SPLIT_G>
__aicore__ inline void DispatchKernelDtype310(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
    __gm__ uint8_t *sparseIndices, __gm__ uint8_t *keyScale, __gm__ uint8_t *valueScale,
    __gm__ uint8_t *blocktable, __gm__ uint8_t *actualSeqLengthsQuery,
    __gm__ uint8_t *actualSeqLengthsKV, __gm__ uint8_t *attentionOut,
    __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum, __gm__ uint8_t *user, __gm__ uint8_t *tiling, TPipe &tPipe)
{
    GET_TILING_DATA_WITH_STRUCT(KvQuantSparseFlashAttentionVllmTilingDataMla, dispatchTiling, tiling);
    const KvQuantSparseFlashAttentionVllmTilingDataMla *meta = &dispatchTiling;
    constexpr auto kvDtype = ORIG_DTYPE_KEY;
    constexpr bool isInt8 = kvDtype == DT_INT8;
    constexpr bool isFp8E4M3 = kvDtype == DT_FLOAT8_E4M3FN;
    const bool noRope = meta->baseParams.dSizeVInput == qsfa_a5::kNoRopePackedBytes;
    if constexpr (PAGE_ATTENTION && (isInt8 || isFp8E4M3)) {
        if (qsfa_a5::SupportsAddressPrecomputeKv(isInt8, isFp8E4M3, noRope) &&
            qsfa_a5::CanPrecomputeAddresses(meta->baseParams.blockSize, meta->baseParams.maxBlockNumPerBatch,
                meta->baseParams.sparseBlockCount, meta->baseParams.sparseMode, IS_SPLIT_G, noRope)) {
            if (noRope) {
                DispatchKernelDtype310Impl<FLASH_DECODE, PAGE_ATTENTION, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE,
                    IS_SPLIT_G, true, true>(query, key, value, sparseIndices, keyScale, valueScale, blocktable,
                    actualSeqLengthsQuery, actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling,
                    tPipe);
            } else if constexpr (isInt8) {
                DispatchKernelDtype310Impl<FLASH_DECODE, PAGE_ATTENTION, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE,
                    IS_SPLIT_G, false, true>(query, key, value, sparseIndices, keyScale, valueScale, blocktable,
                    actualSeqLengthsQuery, actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling,
                    tPipe);
            }
            return;
        }
    }
    if constexpr (isInt8 || isFp8E4M3) {
        if (noRope) {
            DispatchKernelDtype310Impl<FLASH_DECODE, PAGE_ATTENTION, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE,
                IS_SPLIT_G, true, false>(query, key, value, sparseIndices, keyScale, valueScale, blocktable,
                    actualSeqLengthsQuery, actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling,
                    tPipe);
            return;
        }
    }
    DispatchKernelDtype310Impl<FLASH_DECODE, PAGE_ATTENTION, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE,
        IS_SPLIT_G, false, false>(query, key, value, sparseIndices, keyScale, valueScale, blocktable,
                    actualSeqLengthsQuery, actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling,
                    tPipe);
}
#endif

#if (__CCE_AICORE__ != 310)
template <typename Q, int FLASH_DECODE, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE,
          bool NO_ROPE, bool ADAPTIVE_ADDRESSES>
__aicore__ inline void DispatchKernelArch22(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
    __gm__ uint8_t *sparseIndices, __gm__ uint8_t *keyScale, __gm__ uint8_t *valueScale,
    __gm__ uint8_t *blocktable, __gm__ uint8_t *actualSeqLengthsQuery, __gm__ uint8_t *actualSeqLengthsKV,
    __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum,
    __gm__ uint8_t *user, __gm__ uint8_t *tiling, TPipe &tPipe)
{
    using BaseType = QSFAType<Q, int8_t, Q, FLASH_DECODE, static_cast<QSFA_LAYOUT>(LAYOUT_T),
                              static_cast<QSFA_LAYOUT>(KV_LAYOUT_T), TEMPLATE_MODE, NO_ROPE>;
    using KernelType = typename QSFAAddressTableType<BaseType, ADAPTIVE_ADDRESSES>::type;
    KvQuantSparseFlashAttentionVllmMla<KernelType> op;
    GET_TILING_DATA_WITH_STRUCT(KvQuantSparseFlashAttentionVllmTilingDataMla, tilingData, tiling);
    op.Init(query, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,
            actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, &tilingData, tiling, &tPipe);
    op.Process();
}
#endif

template<int FLASH_DECODE, int PAGE_ATTENTION, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int IS_SPLIT_G>
 __global__ __aicore__ void
kv_quant_sparse_flash_attention_vllm(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                       __gm__ uint8_t *sparseIndices, __gm__ uint8_t* keyScale, __gm__ uint8_t* valueScale,
                       __gm__ uint8_t *blocktable, __gm__ uint8_t *actualSeqLengthsQuery,
                       __gm__ uint8_t *actualSeqLengthsKV, __gm__ uint8_t *sinks,
                       __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum,
                       __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    TPipe tPipe;
    __gm__ uint8_t *user = GetUserWorkspace(workspace);
#if (__CCE_AICORE__ == 310)
    if constexpr (TEMPLATE_MODE == QSFA_BSND_SINK_PREFILL_TEMPLATE ||
                  TEMPLATE_MODE == QSFA_BSND_SINK_DECODE_TEMPLATE) {
        GET_TILING_DATA_WITH_STRUCT(KvQuantSparseFlashAttentionVllmTilingDataMla, data, tiling);
        const auto &p = data.baseParams;
        if constexpr (TEMPLATE_MODE == QSFA_BSND_SINK_DECODE_TEMPLATE) {
            qsfa_a5_bsnd::Run<true, true, false, true>(query, key, sparseIndices, actualSeqLengthsKV, attentionOut, user,
                                                      p.batchSize, 1, p.seqSize, p.scaleValue, sinks);
        } else {
            qsfa_a5_bsnd::Run<false, false, false, true>(query, key, sparseIndices, nullptr, attentionOut, user,
                                                       1, p.qSeqSize, p.seqSize, p.scaleValue, sinks);
        }
        return;
    }
    if constexpr (TEMPLATE_MODE == QSFA_BSND_DECODE_TEMPLATE) {
        GET_TILING_DATA_WITH_STRUCT(KvQuantSparseFlashAttentionVllmTilingDataMla, bsndTiling, tiling);
        const auto &p = bsndTiling.baseParams;
        auto lengths = p.isActualLenDimsKVNull ? nullptr : actualSeqLengthsKV;
        // Short caches often leave whole trailing tiles empty. Full-capacity lists
        // still mask each sparse ID and use the live device length on every replay.
        if (p.seqSize < qsfa_a5_bsnd::TopK) {
            qsfa_a5_bsnd::Run<true, true>(query, key, sparseIndices, lengths, attentionOut, user,
                                          p.batchSize, 1, p.seqSize, p.scaleValue);
        } else {
            qsfa_a5_bsnd::Run<false, true>(query, key, sparseIndices, lengths, attentionOut, user,
                                           p.batchSize, 1, p.seqSize, p.scaleValue);
        }
        return;
    }
    if constexpr (TEMPLATE_MODE == QSFA_BSND_LONG_PACKED_TEMPLATE) {
        GET_TILING_DATA_WITH_STRUCT(KvQuantSparseFlashAttentionVllmTilingDataMla, bsndTiling, tiling);
        const auto &p = bsndTiling.baseParams;
        qsfa_a5_bsnd::Run<false, false, true>(query, key, sparseIndices, nullptr, attentionOut, user,
                                              1, p.qSeqSize, p.seqSize, p.scaleValue);
        return;
    }
    if constexpr (TEMPLATE_MODE == QSFA_BSND_SKIP_PREFIX_TEMPLATE) {
        GET_TILING_DATA_WITH_STRUCT(KvQuantSparseFlashAttentionVllmTilingDataMla, bsndTiling, tiling);
        const auto &p = bsndTiling.baseParams;
        const uint64_t emptyRows = p.qSeqSize - p.seqSize;
        constexpr uint64_t qRowBytes = 32 * 576 * sizeof(bfloat16_t);
        constexpr uint64_t idRowBytes = 2048 * sizeof(int32_t);
        constexpr uint64_t outputRowElements = 32 * 512;
        if ASCEND_IS_AIV {
            const uint64_t workers = 2 * GetBlockNum();
            const uint64_t rowsPerWorker = (emptyRows + workers - 1) / workers;
            const uint64_t first = static_cast<uint64_t>(GetBlockIdx()) * rowsPerWorker;
            if (first < emptyRows) {
                const uint64_t count = (rowsPerWorker < emptyRows - first) ? rowsPerWorker : emptyRows - first;
                GlobalTensor<bfloat16_t> zeros;
                zeros.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(attentionOut) + first * outputRowElements);
                AscendC::Fill<bfloat16_t>(zeros, count * outputRowElements, static_cast<bfloat16_t>(0));
                // Finish MTE3 reads before the suffix kernel reuses this worker's UB.
                auto event = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
                SetFlag<HardEvent::MTE3_V>(event);
                WaitFlag<HardEvent::MTE3_V>(event);
                GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(event);
            }
        }
        const int live = static_cast<int>(p.seqSize);
        // For local suffix row j, the original causal endpoint is j + 1.
        qsfa_a5_bsnd::Run<true>(query + emptyRows * qRowBytes, key, sparseIndices + emptyRows * idRowBytes,
                                nullptr, attentionOut + emptyRows * outputRowElements * sizeof(bfloat16_t),
                                user, 1, live, live, p.scaleValue);
        return;
    }
    if constexpr (TEMPLATE_MODE == QSFA_BSND_TRIM_TEMPLATE || TEMPLATE_MODE == QSFA_BSND_FULL_TEMPLATE) {
        GET_TILING_DATA_WITH_STRUCT(KvQuantSparseFlashAttentionVllmTilingDataMla, bsndTiling, tiling);
        const auto &p = bsndTiling.baseParams;
        qsfa_a5_bsnd::Run<TEMPLATE_MODE != QSFA_BSND_FULL_TEMPLATE>(query, key, sparseIndices,
            p.isActualLenDimsKVNull ? nullptr : actualSeqLengthsKV, attentionOut, user,
            p.batchSize, p.qSeqSize, p.seqSize, p.scaleValue);
        return;
    }
    DispatchKernelDtype310<FLASH_DECODE, PAGE_ATTENTION, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, IS_SPLIT_G>(
        query, key, value, sparseIndices, keyScale, valueScale, blocktable,
        actualSeqLengthsQuery, actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling, tPipe);
#else
    using Q = typename std::conditional<ORIG_DTYPE_QUERY == DT_FLOAT16, half, bfloat16_t>::type;
    GET_TILING_DATA_WITH_STRUCT(KvQuantSparseFlashAttentionVllmTilingDataMla, dispatchTiling, tiling);
    const KvQuantSparseFlashAttentionVllmTilingDataMla *meta = &dispatchTiling;
    if (meta->baseParams.dSizeVInput == 528) {
        if (meta->baseParams.sparseBlockCount >= 256 &&
            (meta->baseParams.maxBlockNumPerBatch > 256 || meta->baseParams.sparseBlockCount > 2560)) {
            DispatchKernelArch22<Q, FLASH_DECODE, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, true, true>(
                query, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,
                actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling, tPipe);
        } else {
            DispatchKernelArch22<Q, FLASH_DECODE, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, true, false>(
                query, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,
                actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling, tPipe);
        }
    } else {
        DispatchKernelArch22<Q, FLASH_DECODE, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, false, false>(
            query, key, value, sparseIndices, keyScale, valueScale, blocktable, actualSeqLengthsQuery,
            actualSeqLengthsKV, attentionOut, softmaxMax, softmaxSum, user, tiling, tPipe);
    }
#endif
}
