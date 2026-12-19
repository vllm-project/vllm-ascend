/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPARSE_FLASH_MLA_INT8_KV_TORCH_ADPT_H
#define SPARSE_FLASH_MLA_INT8_KV_TORCH_ADPT_H

namespace vllm_ascend {

std::tuple<at::Tensor, at::Tensor> npu_sparse_flash_mla_int8_kv(
    const at::Tensor &q, const c10::optional<at::Tensor> &oriKv, const c10::optional<at::Tensor> &cmpKv,
    const c10::optional<at::Tensor> &oriSparseIndices, const c10::optional<at::Tensor> &cmpSparseIndices,
    const c10::optional<at::Tensor> &oriBlockTable, const c10::optional<at::Tensor> &cmpBlockTable,
    const c10::optional<at::Tensor> &cuSeqlensQ, const c10::optional<at::Tensor> &cuSeqlensOriKv,
    const c10::optional<at::Tensor> &cuSeqlensCmpKv, const c10::optional<at::Tensor> &sequsedQ,
    const c10::optional<at::Tensor> &sequsedOriKv, const c10::optional<at::Tensor> &sequsedCmpKv,
    const c10::optional<at::Tensor> &cmpResidualKv, const c10::optional<at::Tensor> &oriTopkLength,
    const c10::optional<at::Tensor> &cmpTopkLength, const c10::optional<at::Tensor> &sinks,
    const c10::optional<at::Tensor> &metadata, double softmaxScale, int64_t cmpRatio, int64_t oriMaskMode,
    int64_t cmpMaskMode, int64_t oriWinLeft, int64_t oriWinRight, c10::string_view layoutQ, c10::string_view layoutKv,
    int64_t topkValueMode, bool returnSoftmaxLse)
{
    TORCH_CHECK(topkValueMode == 1, "Topk_value_mode must be 1 for SparseFlashMlaInt8Kv.");
    TORCH_CHECK(layoutQ == "TND" && layoutKv == "PA_BBND", "SparseFlashMlaInt8Kv requires TND query and PA_BBND KV.");
    std::string layoutQStr(layoutQ);
    std::string layoutKvStr(layoutKv);
    char *layoutQPtr = layoutQStr.data();
    char *layoutKvPtr = layoutKvStr.data();
    auto attnOut = at::empty_like(q, q.options(), at::MemoryFormat::Contiguous);
    auto lseOptions = q.options().dtype(at::kFloat);
    auto softmaxLse = returnSoftmaxLse ? at::empty({1, q.size(0), q.size(1)}, lseOptions) : at::empty({0}, lseOptions);
    EXEC_NPU_CMD(aclnnSparseFlashMlaInt8Kv, q, oriKv, cmpKv, oriSparseIndices, cmpSparseIndices, oriBlockTable,
                 cmpBlockTable, cuSeqlensQ, cuSeqlensOriKv, cuSeqlensCmpKv, sequsedQ, sequsedOriKv, sequsedCmpKv,
                 cmpResidualKv, oriTopkLength, cmpTopkLength, sinks, metadata, softmaxScale, cmpRatio,
                 oriMaskMode, cmpMaskMode, oriWinLeft, oriWinRight, layoutQPtr, layoutKvPtr,
                 topkValueMode, returnSoftmaxLse, attnOut, softmaxLse);
    return {attnOut, softmaxLse};
}

} // namespace vllm_ascend

#endif
