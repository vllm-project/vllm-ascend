/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_lightning_indexer_v2_metadata_aicpu.h"
#include <cstdio>
#include <cmath>
#include "status.h"

using namespace optiling;

namespace aicpu {
uint32_t QuantLightningIndexerV2MetadataCpuKernel::Compute(CpuKernelContext &ctx)
{
    bool success = Prepare(ctx);
    if (!success) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    SplitResult splitRes{aicCoreNum_, aivCoreNum_};
    success = BalanceSchedule(splitRes) && GenMetadata(splitRes);
    return success ? KERNEL_STATUS_OK : KERNEL_STATUS_PARAM_INVALID;
}

bool QuantLightningIndexerV2MetadataCpuKernel::Prepare(CpuKernelContext &ctx)
{
    // input
    cuSeqlensQ_ = ctx.Input(static_cast<uint32_t>(ParamId::actSeqLenQ));
    cuSeqlensK_ = ctx.Input(static_cast<uint32_t>(ParamId::actSeqLenK));
    sequsedQ_ = ctx.Input(static_cast<uint32_t>(ParamId::seqUsedQ));
    sequsedK_ = ctx.Input(static_cast<uint32_t>(ParamId::seqUsedK));
    cmpResidualK_ = ctx.Input(static_cast<uint32_t>(ParamId::cmpResidualK));
    candidateBlockLength_ = ctx.Input(static_cast<uint32_t>(ParamId::candidateBlockLength));
    causalSeqlensKvGlobal_ = ctx.Input(static_cast<uint32_t>(ParamId::causalSeqLensKvGlobal));
    // output
    metadata_ = ctx.Output(static_cast<uint32_t>(ParamId::metadata));

    bool requiredAttrs = GetAttrValue(ctx, "aic_core_num", aicCoreNum_) &&
                         GetAttrValue(ctx, "aiv_core_num", aivCoreNum_) &&
                         GetAttrValue(ctx, "soc_version", socVersion_) &&
                         GetAttrValue(ctx, "num_heads_q", numHeadsQ_) && GetAttrValue(ctx, "num_heads_k", numHeadsK_) &&
                         GetAttrValue(ctx, "head_dim", headDim_) && GetAttrValue(ctx, "topk", topk_);
    if (!requiredAttrs) {
        return false;
    }

    // attributes optional
    GetAttrValueOpt(ctx, "batch_size", batchSize_);
    GetAttrValueOpt(ctx, "max_seqlen_q", maxSeqlenQ_);
    GetAttrValueOpt(ctx, "max_seqlen_k", maxSeqlenK_);
    GetAttrValueOpt(ctx, "layout_q", layoutQ_);
    GetAttrValueOpt(ctx, "layout_k", layoutK_);
    GetAttrValueOpt(ctx, "mask_mode", maskMode_);
    GetAttrValueOpt(ctx, "cmp_ratio", cmpRatio_);
    GetAttrValueOpt(ctx, "enable_dcp", enableDcp_);
    GetAttrValueOpt(ctx, "cp_world", cpWorld_);
    GetAttrValueOpt(ctx, "cp_rank", cpRank_);
    GetAttrValueOpt(ctx, "cp_kv_cache_interleave_size", cpInterleaveSize_);

    return (ParamsCheck() && ParamsInit());
}

bool QuantLightningIndexerV2MetadataCpuKernel::ParamsCheck()
{
    if (metadata_ == nullptr) {
        KERNEL_LOG_ERROR("Output metadata is nullptr");
        return false;
    } else if (metadata_->GetData() == nullptr) {
        KERNEL_LOG_ERROR("Output metadata data is nullptr");
        return false;
    }
    const int32_t batchSize = GetQueryBatchSize();
    return CheckCuSeqlensQ(batchSize) && CheckCuSeqlensK(batchSize) && CheckSequsedQ(batchSize) &&
           CheckSequsedK(batchSize) && CheckCmpResidualK(batchSize) && CheckCandidateBlockLength() &&
           CheckCausalSeqlensKvGlobal(batchSize);
}

bool QuantLightningIndexerV2MetadataCpuKernel::CheckCausalSeqlensKvGlobal(int32_t batchSize) const
{
    if (enableDcp_ == 0) {
        return true;
    }
    // A2/A3: enable_dcp 仅用于打开 FD/LD, metadata 仍按本地 L 切分, C/P/r/S 不参与.
    if (socVersion_.find("Ascend950") == std::string::npos) {
        return true;
    }
    if (causalSeqlensKvGlobal_ == nullptr || causalSeqlensKvGlobal_->GetData() == nullptr) {
        KERNEL_LOG_ERROR("causal_seqlens_kv_global is required when enable_dcp=1 on A5");
        return false;
    }
    if ((causalSeqlensKvGlobal_->GetTensorShape() == nullptr) ||
        (causalSeqlensKvGlobal_->GetTensorShape()->GetDimSize(0) != batchSize)) {
        KERNEL_LOG_ERROR("The element num of causal_seqlens_kv_global should equal batch size %d", batchSize);
        return false;
    }
    if ((cpWorld_ < 1) || (cpRank_ < 0) || (cpRank_ >= cpWorld_) || (cpInterleaveSize_ < 1)) {
        KERNEL_LOG_ERROR("Invalid DCP params: cp_world=%d cp_rank=%d cp_interleave_size=%d", cpWorld_, cpRank_,
                         cpInterleaveSize_);
        return false;
    }
    return true;

}

bool QuantLightningIndexerV2MetadataCpuKernel::CheckCuSeqlensQ(int32_t batchSize) const
{
    if (layoutQ_ != "TND" || cuSeqlensQ_ == nullptr || cuSeqlensQ_->GetData() == nullptr) {
        return true;
    }
    const int32_t *cuSeqlensQPtr = static_cast<const int32_t *>(cuSeqlensQ_->GetData());
    if (cuSeqlensQPtr[0] != 0) {
        KERNEL_LOG_ERROR("The first element of cu_seqlens_q should be 0, but got %d", cuSeqlensQPtr[0]);
        return false;
    }
    for (int32_t i = 1; i < batchSize + 1; ++i) {
        if (cuSeqlensQPtr[i - 1] > cuSeqlensQPtr[i]) {
            KERNEL_LOG_ERROR("The elements in cu_seqlens_q must be in ascending order, "
                             "but got cu_seqlens_q[%d] = %d, cu_seqlens_q[%d] = %d",
                             i - 1, cuSeqlensQPtr[i - 1], i, cuSeqlensQPtr[i]);
            return false;
        }
    }
    return true;
}

bool QuantLightningIndexerV2MetadataCpuKernel::CheckCuSeqlensK(int32_t batchSize) const
{
    if (layoutK_ != "TND" || cuSeqlensK_ == nullptr || cuSeqlensK_->GetData() == nullptr) {
        return true;
    }
    const int32_t *cuSeqlensKPtr = static_cast<const int32_t *>(cuSeqlensK_->GetData());
    if (cuSeqlensKPtr[0] != 0) {
        KERNEL_LOG_ERROR("The first element of cu_seqlens_k should be 0, but got %d", cuSeqlensKPtr[0]);
        return false;
    }
    for (int32_t i = 1; i < batchSize + 1; ++i) {
        if (cuSeqlensKPtr[i - 1] > cuSeqlensKPtr[i]) {
            KERNEL_LOG_ERROR("The elements in cu_seqlens_k must be in ascending order, "
                             "but got cu_seqlens_k[%d] = %d, cu_seqlens_k[%d] = %d",
                             i - 1, cuSeqlensKPtr[i - 1], i, cuSeqlensKPtr[i]);
            return false;
        }
    }
    return true;
}

bool QuantLightningIndexerV2MetadataCpuKernel::CheckSequsedQ(int32_t batchSize) const
{
    if (sequsedQ_ == nullptr || sequsedQ_->GetData() == nullptr) {
        return true;
    }
    const int32_t *sequsedQPtr = static_cast<const int32_t *>(sequsedQ_->GetData());
    const int32_t *cuSeqlensQPtr = (layoutQ_ == "TND" && cuSeqlensQ_ != nullptr && cuSeqlensQ_->GetData() != nullptr) ?
                                       static_cast<const int32_t *>(cuSeqlensQ_->GetData()) :
                                       nullptr;
    for (int32_t i = 0; i < batchSize; ++i) {
        if (sequsedQPtr[i] < 0) {
            KERNEL_LOG_ERROR("The elements in seqused_q should be >= 0, but got seqused_q[%d] = %d", i, sequsedQPtr[i]);
            return false;
        }
        if (layoutQ_ == "BSND" && sequsedQPtr[i] > maxSeqlenQ_) {
            KERNEL_LOG_ERROR("The elements in seqused_q should not be greater than max_seqlen_q %d, "
                             "but got seqused_q[%d] = %d",
                             maxSeqlenQ_, i, sequsedQPtr[i]);
            return false;
        }
        if (cuSeqlensQPtr != nullptr) {
            const int32_t seqLen = cuSeqlensQPtr[i + 1] - cuSeqlensQPtr[i];
            if (sequsedQPtr[i] > seqLen) {
                KERNEL_LOG_ERROR("The elements in seqused_q should not be greater than the sequence length "
                                 "from cu_seqlens_q %d, but got seqused_q[%d] = %d",
                                 seqLen, i, sequsedQPtr[i]);
                return false;
            }
        }
    }
    return true;
}

bool QuantLightningIndexerV2MetadataCpuKernel::CheckSequsedK(int32_t batchSize) const
{
    if (sequsedK_ == nullptr || sequsedK_->GetData() == nullptr) {
        return true;
    }
    const int32_t *sequsedKPtr = static_cast<const int32_t *>(sequsedK_->GetData());
    const int32_t *cuSeqlensKPtr = (layoutK_ == "TND" && cuSeqlensK_ != nullptr && cuSeqlensK_->GetData() != nullptr) ?
                                       static_cast<const int32_t *>(cuSeqlensK_->GetData()) :
                                       nullptr;
    for (int32_t i = 0; i < batchSize; ++i) {
        if (sequsedKPtr[i] < 0) {
            KERNEL_LOG_ERROR("The elements in seqused_k should be >= 0, but got seqused_k[%d] = %d", i, sequsedKPtr[i]);
            return false;
        }
        if (layoutK_ == "BSND" && sequsedKPtr[i] > maxSeqlenK_) {
            KERNEL_LOG_ERROR("The elements in seqused_k should not be greater than max_seqlen_k %d, "
                             "but got seqused_k[%d] = %d",
                             maxSeqlenK_, i, sequsedKPtr[i]);
            return false;
        }
        if (cuSeqlensKPtr != nullptr) {
            const int32_t seqLen = cuSeqlensKPtr[i + 1] - cuSeqlensKPtr[i];
            if (sequsedKPtr[i] > seqLen) {
                KERNEL_LOG_ERROR("The elements in seqused_k should not be greater than the sequence length "
                                 "from cu_seqlens_k %d, but got seqused_k[%d] = %d",
                                 seqLen, i, sequsedKPtr[i]);
                return false;
            }
        }
    }
    return true;
}

// candidate_block_length（预留输入）的校验与统计：语义与 DSL 一致 —— 每行有效候选块数。
// 本期不参与 cost model：当前 mode=2 的 kernel 是"全量 S2 扫描"，每行工作量与候选数无关，
// 若按 L 估工作量会把核分给"行多但候选少"的 batch，反而失衡（设计见 prof_output/qli_v2_caseopt/DESIGN_window.md）。
// 这里只校验取值范围并把 max/sum 记录到成员，供后续"按候选块取工作量"的 kernel 使用。
bool QuantLightningIndexerV2MetadataCpuKernel::CheckCandidateBlockLength()
{
    if (candidateBlockLength_ == nullptr || candidateBlockLength_->GetData() == nullptr) {
        return true; // 可选输入，缺省不启用
    }
    // 预留输入：本期不参与调度，故取值问题只记录、不置失败（AICPU 里返回 false 会变成 507018 异常，
    // 对"暂时不消费的可选输入"代价过大；等它真正参与 cost model 时再收紧为硬校验）。
    if (candidateBlockLength_->GetDataType() != DataType::DT_INT32) {
        KERNEL_LOG_ERROR("candidate_block_length should be int32, ignored this time");
        return true;
    }
    const int64_t dimNum = candidateBlockLength_->GetTensorShape() == nullptr ?
                               0 :
                               static_cast<int64_t>(candidateBlockLength_->GetTensorShape()->GetDimSize(0));
    if (dimNum <= 0) {
        return true;
    }
    const int32_t *lenPtr = static_cast<const int32_t *>(candidateBlockLength_->GetData());
    for (int64_t i = 0; i < dimNum; ++i) {
        const int32_t len = lenPtr[i];
        if (len < 0) {
            KERNEL_LOG_ERROR("candidate_block_length[%ld] = %d should be >= 0, ignored", static_cast<long>(i), len);
            candLenMax_ = 0;
            candLenSum_ = 0;
            return true;
        }
        candLenMax_ = (len > candLenMax_) ? len : candLenMax_;
        candLenSum_ += len;
    }
    return true;
}

bool QuantLightningIndexerV2MetadataCpuKernel::CheckCmpResidualK(int32_t batchSize) const
{
    if (cmpResidualK_ == nullptr || cmpResidualK_->GetData() == nullptr) {
        return true;
    }
    const int32_t *cmpResidualKPtr = static_cast<const int32_t *>(cmpResidualK_->GetData());
    for (int32_t i = 0; i < batchSize; ++i) {
        if (cmpResidualKPtr[i] < 0 || cmpResidualKPtr[i] >= cmpRatio_) {
            KERNEL_LOG_ERROR("The elements in cmp_residual_k should be in [0, cmpRatio_(%d)), but got "
                             "cmp_residual_k[%d] = %d",
                             cmpRatio_, i, cmpResidualKPtr[i]);
            return false;
        }
    }
    return true;
}

int32_t QuantLightningIndexerV2MetadataCpuKernel::GetQueryBatchSize()
{
    // 1. 如果sequsedQ_传了，使用sequsedQ_获取BatchSize
    if (sequsedQ_ != nullptr && sequsedQ_->GetData() != nullptr) {
        if (sequsedQ_->GetTensorShape() != nullptr) {
            return sequsedQ_->GetTensorShape()->GetDimSize(0);
        }
    }
    // 2. sequsedQ_ 没传，判断 Layout
    if (layoutQ_ == "TND") {
        // 如果是 TND，尝试使用 cuSeqlensQ_获取BatchSize
        if (cuSeqlensQ_ != nullptr && cuSeqlensQ_->GetData() != nullptr) {
            if (cuSeqlensQ_->GetTensorShape() != nullptr) {
                return cuSeqlensQ_->GetTensorShape()->GetDimSize(0) - 1;
            }
        }
    }
    // 3. 如果不是 TND，或者 cuSeqlensQ_ 为空，使用batchSize_
    return batchSize_;
}

ValidSocVersion QuantLightningIndexerV2MetadataCpuKernel::ProcessSocVersion()
{
    const std::string ascend950 = "Ascend950";
    if (socVersion_.find(ascend950) != std::string::npos) {
        return ValidSocVersion::ASCEND950;
    } else {
        return ValidSocVersion::ASCEND910B;
    }
}

bool QuantLightningIndexerV2MetadataCpuKernel::ParamsInit()
{
    batchSize_ = GetQueryBatchSize();
    auto mode = static_cast<SparseMode>(maskMode_);
    if (mode == SparseMode::RIGHT_DOWN_CAUSAL) {
        attentionMode_ = 1;
        preToken_ = INT64_MAX;
    } else if (mode == SparseMode::DEFAULT_MASK) {
        attentionMode_ = 0;
    } else if (mode == SparseMode::BAND) {
        attentionMode_ = 1;
    }
    groupSize_ = static_cast<uint32_t>(numHeadsQ_) / static_cast<uint32_t>(numHeadsK_);
    ValidSocVersion validSocVersion = ProcessSocVersion();
    if (validSocVersion == ValidSocVersion::ASCEND910B) {
        mBaseSize_ = s1BaseSize_ * groupSize_;
        s2BaseSize_ = 2048U;
    } else if (validSocVersion == ValidSocVersion::ASCEND950) {
        if (static_cast<uint32_t>(topk_) > TOPK_6K) {
            s1BaseSize_ = S1_BASE_SIZE_SMALL;
        }
        mBaseSize_ = s1BaseSize_ * groupSize_;
        s2BaseSize_ = 128U;
    } else {
        mBaseSize_ = s1BaseSize_ * groupSize_;
        s2BaseSize_ = 128U;
    }
    return true;
}

uint32_t QuantLightningIndexerV2MetadataCpuKernel::GetS1SeqSize(uint32_t bIdx)
{
    // 1. 如果 sequsedQ_ 传了，直接使用
    if (sequsedQ_ != nullptr && sequsedQ_->GetData() != nullptr) {
        const int32_t *seqUsedPtr = static_cast<const int32_t *>(sequsedQ_->GetData());
        return static_cast<uint32_t>(seqUsedPtr[bIdx]);
    }
    // 2. sequsedQ_ 没传，判断 Layout
    if (layoutQ_ == "TND") {
        // 如果是 TND，尝试使用 cuSeqlensQ_
        if (cuSeqlensQ_ != nullptr && cuSeqlensQ_->GetData() != nullptr) {
            const int32_t *s1Ptr = static_cast<const int32_t *>(cuSeqlensQ_->GetData());
            return static_cast<uint32_t>(s1Ptr[bIdx + 1U] - s1Ptr[bIdx]);
        }
    }
    // 3. 如果不是 TND，或者 cuSeqlensQ_ 为空，使用 querySeqSize_
    return static_cast<uint32_t>(maxSeqlenQ_);
}

uint32_t QuantLightningIndexerV2MetadataCpuKernel::GetS2SeqSize(uint32_t bIdx)
{
    // 如果 seqUsedKv_ 传了，直接使用
    if (sequsedK_ != nullptr && sequsedK_->GetData() != nullptr) {
        const int32_t *seqUsedPtr = static_cast<const int32_t *>(sequsedK_->GetData());
        return static_cast<uint32_t>(seqUsedPtr[bIdx]);
    }
    // seqUsedKv_ 没传，判断 Layout
    if (layoutK_ == "TND") {
        // 如果是 TND，尝试使用 actSeqLenOriKv_
        if (cuSeqlensK_ != nullptr && cuSeqlensK_->GetData() != nullptr) {
            const int32_t *s2Ptr = static_cast<const int32_t *>(cuSeqlensK_->GetData());
            return static_cast<uint32_t>(s2Ptr[bIdx + 1U] - s2Ptr[bIdx]);
        }
    }
    // 使用 max_seqlen_k
    return static_cast<uint32_t>(maxSeqlenK_);
}

uint32_t QuantLightningIndexerV2MetadataCpuKernel::GetGlobalCausalLen(uint32_t bIdx)
{
    if (enableDcp_ == 0 || causalSeqlensKvGlobal_ == nullptr || causalSeqlensKvGlobal_->GetData() == nullptr) {
        return 0U;
    }
    const int32_t *causalPtr = static_cast<const int32_t *>(causalSeqlensKvGlobal_->GetData());
    int32_t value = causalPtr[bIdx];
    return (value <= 0) ? 0U : static_cast<uint32_t>(value);
}

uint64_t QuantLightningIndexerV2MetadataCpuKernel::GetRevertS2Size(uint32_t bIdx)
{
    uint32_t cmpS2Size = GetS2SeqSize(bIdx);
    if (cmpResidualK_ != nullptr && cmpResidualK_->GetData() != nullptr) {
        const int32_t *residualPtr = static_cast<const int32_t *>(cmpResidualK_->GetData());
        return static_cast<uint64_t>(cmpS2Size) * static_cast<uint64_t>(cmpRatio_) +
               static_cast<uint64_t>(residualPtr[bIdx]);
    } else {
        return static_cast<uint64_t>(cmpS2Size) * static_cast<uint64_t>(cmpRatio_);
    }
}

void QuantLightningIndexerV2MetadataCpuKernel::CalcSplitInfo(SplitContext &splitContext)
{
    // 计算每个batch的切分，统计是否为空batch，记录最后有效batch（每个batch的每个N2切分是一样的）
    SplitInfo &splitInfo = splitContext.splitInfo;
    for (uint32_t bIdx = 0; bIdx < static_cast<uint32_t>(batchSize_); bIdx++) {
        uint32_t s1Size = GetS1SeqSize(bIdx);
        uint32_t s2Size = GetS2SeqSize(bIdx);
        uint32_t effectiveS2Size = s2Size;
        if (enableDcp_ != 0 && attentionMode_ != 0 && cpWorld_ > 0 && cpInterleaveSize_ > 0) {
            // DCP: 可见长度对 u 单调, batch 内最大值在最后一行 (u = C)。FD 阈值必须用真实
            // 可见长度, 否则 seqused_k padding 很大、实际可见很小时会白白打开 FD 和 S2 切分。
            // arch22 (A2/A3) 与 arch35 共用该判据, 两边的 s2End 都已按 DCP 换算。
            uint32_t globalCausalLen = GetGlobalCausalLen(bIdx);
            uint32_t localS2Len = static_cast<uint32_t>(GetRevertS2Size(bIdx));
            effectiveS2Size = QLIV2Dcp::CalcDcpVisibleLen(globalCausalLen, localS2Len,
                                                          static_cast<uint32_t>(cpWorld_),
                                                          static_cast<uint32_t>(cpRank_),
                                                          static_cast<uint32_t>(cpInterleaveSize_));
        }
        maxS2Size_ = std::max(maxS2Size_, effectiveS2Size);
        splitInfo.s1GBaseNum[bIdx] = (static_cast<uint64_t>(s1Size) * groupSize_ + (mBaseSize_ - 1U)) / mBaseSize_;
        splitInfo.s1GTailSize[bIdx] = (static_cast<uint64_t>(s1Size) * groupSize_) % mBaseSize_;
        splitInfo.s2BaseNum[bIdx] = (s2Size + s2BaseSize_ - 1U) / s2BaseSize_;
        splitInfo.s2TailSize[bIdx] = s2Size % s2BaseSize_;
        if (splitInfo.s1GBaseNum[bIdx] != 0U && splitInfo.s2BaseNum[bIdx] != 0U) {
            splitInfo.isKvSeqAllZero = false;
        }
    }
    ValidSocVersion validSocVersion = ProcessSocVersion();
    // FD/LD (Flash Decode, 跨核 S2 切分 + TopK 归约) 的 SoC 门禁:
    // - 950 维持原有行为 (不区分场景);
    // - A2/A3 (910B/910_93) 仅在 DCP (Decode Context Parallel, 解码上下文并行) 场景打开。
    //   DCP 下每个核拿到的是本地完整 L 的一个连续 S2 段, 每行的可见前缀是绝对长度, 段内自行裁剪,
    //   因此切分与归约语义自洽; 非 DCP 的 S2 上界与 DCP 不同, 不在 A2/A3 上启用。
    // - 仅限 cmp_ratio==1: 压缩路径 + FD 尚未验证。
    // - 仅限 attentionMode_ != 0 (mask_mode=3 因果 / band): mask_mode=0 时 metadata 的
    //   CalcS2TokenRange 直接返回全本地 S2, 不做因果/DCP 上界换算, 且该组合的 LD 分支
    //   (尤其 A3 local-candidates 路径) 未做硬件验证, 强制开启会 aicore timeout。
    bool enableFdCurrentScene =
        (validSocVersion == ValidSocVersion::ASCEND950) ||
        ((validSocVersion == ValidSocVersion::ASCEND910B) && (enableDcp_ != 0) && (cmpRatio_ == 1U) &&
         (attentionMode_ != 0));
    if (enableFdCurrentScene) {
        if (validSocVersion == ValidSocVersion::ASCEND910B) {
            // 强制打开: A2/A3 的 DCP 场景不再套 fdToleranceRatio 阈值, 也不受 topk 下限约束,
            // 只要进入 DCP 场景就允许 S2 跨核切分与 QLD 归约 (950 行为保持原样)。
            supportFd_ = true;
            return;
        }
        if (maxS2Size_ < static_cast<uint32_t>(topk_)) {
            supportFd_ = false;
            return;
        }
        if (maxS2Size_ > fdToleranceRatio * s2BaseSize_) {
            supportFd_ = true;
            return;
        }
    } else {
        // 910B（arch22）：按用户要求放开 LD/归约（S2 跨核切分 + AIV 归约）开关，判定条件与 950 一致。
        // 前提：maxS2Size ≥ topk（每段都要能选出完整 topk 才能归约），且 S2 足够大以摊薄归约开销
        // （910B 的 s2BaseSize_=2048，阈值 = 5×2048 = 10240）。
        if (maxS2Size_ < static_cast<uint32_t>(topk_)) {
            supportFd_ = false;
            return;
        }
        if (maxS2Size_ > fdToleranceRatio * s2BaseSize_) {
            supportFd_ = true;
            return;
        }
    }
}

int64_t QuantLightningIndexerV2MetadataCpuKernel::CalcPreTokenLeftUp(uint32_t s1Size, uint64_t s2Size) const
{
    auto mode = static_cast<SparseMode>(maskMode_);
    if (mode == SparseMode::BAND) {
        return static_cast<int64_t>(s1Size) - static_cast<int64_t>(s2Size) + preToken_;
    }
    return preToken_;
}

int64_t QuantLightningIndexerV2MetadataCpuKernel::CalcNextTokenLeftUp(uint32_t s1Size, uint64_t s2Size) const
{
    auto mode = static_cast<SparseMode>(maskMode_);
    switch (mode) {
        case SparseMode::DEFAULT_MASK:
        case SparseMode::ALL_MASK:
        case SparseMode::LEFT_UP_CAUSAL:
            return nextToken_;
        case SparseMode::RIGHT_DOWN_CAUSAL:
            return static_cast<int64_t>(s2Size) - static_cast<int64_t>(s1Size);
        case SparseMode::BAND:
            return static_cast<int64_t>(s2Size) - static_cast<int64_t>(s1Size) + nextToken_;
        default:
            return nextToken_;
    }
}

int64_t QuantLightningIndexerV2MetadataCpuKernel::CalcCost(uint32_t basicM, uint32_t basicS2) const
{
    uint32_t alignCoefM = 16U;
    uint32_t alignCoefS2 = 64U;
    uint32_t alignBasicM = (basicM + alignCoefM - 1U) >> 4U; // 按alignCoefM对齐，向上取整，4：移位操作实现除16
    uint32_t alignBasicS2 = (basicS2 + alignCoefS2 - 1U) >> 6U; // 按alignCoefS2对齐，向上取整，6：移位操作实现除64
    return static_cast<int64_t>(COST_WEIGHT_M * alignBasicM + COST_WEIGHT_S2 * alignBasicS2);
}

BlockCost<int64_t> QuantLightningIndexerV2MetadataCpuKernel::CalcCostTable(uint32_t s1NormalSize, uint32_t s2NormalSize,
                                                                           uint32_t s1GTailSize,
                                                                           uint32_t s2TailSize) const
{
    BlockCost<int64_t> typeCost{};
    typeCost[NORMAL_BLOCK][NORMAL_BLOCK] = CalcCost(s1NormalSize, s2NormalSize);
    typeCost[TAIL_BLOCK][NORMAL_BLOCK] = (s1GTailSize == 0U) ? 0U : CalcCost(s1GTailSize, s2NormalSize);
    typeCost[NORMAL_BLOCK][TAIL_BLOCK] = (s2TailSize == 0U) ? 0U : CalcCost(s1NormalSize, s2TailSize);
    typeCost[TAIL_BLOCK][TAIL_BLOCK] = (s1GTailSize == 0U || s2TailSize == 0U) ? 0U : CalcCost(s1GTailSize, s2TailSize);
    return typeCost;
}

Range<int64_t> QuantLightningIndexerV2MetadataCpuKernel::CalcS2TokenRange(uint32_t s1GIdx, const BatchCache &batchCache)
{
    // no mask
    if (!attentionMode_) {
        return std::make_pair(0, static_cast<int64_t>(batchCache.revertS2Size));
    }

    // 1. calc index of s2FirstToken, s2LastToken by index of s1GFirstToken, s1GLastToken
    int64_t s1GFirstToken = static_cast<int64_t>(s1GIdx) * static_cast<int64_t>(mBaseSize_);
    int64_t s1GLastToken = std::min(s1GFirstToken + static_cast<int64_t>(mBaseSize_),
                                    static_cast<int64_t>(batchCache.s1Size) * static_cast<int64_t>(groupSize_)) -
                           1;
    int64_t s1FirstToken = 0;
    int64_t s1LastToken = 0;
    if (isS1G_) {
        s1FirstToken = s1GFirstToken / static_cast<int64_t>(groupSize_);
        s1LastToken = s1GLastToken / static_cast<int64_t>(groupSize_);
    } else {
        if (s1GFirstToken / batchCache.s1Size == s1GLastToken / batchCache.s1Size) {
            // start and end locate in one G
            s1FirstToken = s1GFirstToken % static_cast<int64_t>(batchCache.s1Size);
            s1LastToken = s1GLastToken % static_cast<int64_t>(batchCache.s1Size);
        } else {
            // start and end locate in two or more G, but working same as crossing a complete block
            s1FirstToken = 0;
            s1LastToken = batchCache.s1Size;
        }
    }

    // A2/A3 与 A5 共用 DCP-aware 的 S2 上界: metadata 和 kernel 必须用同一闭式,
    // 否则 FD 切分范围会超出真实可见前缀 (padding 场景白算, 或分片越界漏写 partial)。
    if (enableDcp_ != 0) {
        // A5 DCP-aware: 行组最后一行的全局 exclusive 上界, 与 arch35 kernel 的块级公式保持一致。
        int64_t signedCausalLimit = static_cast<int64_t>(batchCache.causalGlobalLen) - static_cast<int64_t>(batchCache.s1Size) +
                          s1LastToken + 1;
        uint32_t u = (signedCausalLimit <= 0) ? 0U : static_cast<uint32_t>(signedCausalLimit);
        uint32_t visible = QLIV2Dcp::CalcDcpVisibleLen(u, static_cast<uint32_t>(batchCache.revertS2Size),
                                                       static_cast<uint32_t>(cpWorld_), static_cast<uint32_t>(cpRank_),
                                                       static_cast<uint32_t>(cpInterleaveSize_));
        // 与 kernel 一致: 本地 L>0 时至少保留 1 个块, 避免 s2End==0 被误判为“需要重算”。
        if ((visible == 0U) && (batchCache.revertS2Size > 0U)) {
            visible = 1U;
        }
        if (visible == 0U) {
            return std::make_pair(0, static_cast<int64_t>(-1));
        }
        return std::make_pair(0, static_cast<int64_t>(visible - 1U));
    }

    int64_t s2FirstToken = s1FirstToken - batchCache.preTokenLeftUp;
    int64_t s2LastToken = s1LastToken + batchCache.nextTokenLeftUp;

    return std::make_pair(s2FirstToken, s2LastToken);
}

void QuantLightningIndexerV2MetadataCpuKernel::CalcBatchCache(uint32_t bIdx, const SplitContext &splitContext,
                                                              BatchCache &batchCache)
{
    const SplitInfo &splitInfo = splitContext.splitInfo;

    batchCache.bIdx = bIdx;
    batchCache.s1Size = GetS1SeqSize(bIdx);
    batchCache.revertS2Size = GetRevertS2Size(bIdx);
    batchCache.causalGlobalLen = GetGlobalCausalLen(bIdx);
    batchCache.preTokenLeftUp = CalcPreTokenLeftUp(batchCache.s1Size, batchCache.revertS2Size);
    batchCache.nextTokenLeftUp = CalcNextTokenLeftUp(batchCache.s1Size, batchCache.revertS2Size);
}

void QuantLightningIndexerV2MetadataCpuKernel::CalcS1GCache(uint32_t s1GIdx, const SplitContext &splitContext,
                                                            const BatchCache &batchCache, S1GCache &s1GCache)
{
    const SplitInfo &splitInfo = splitContext.splitInfo;

    s1GCache.bIdx = batchCache.bIdx;
    s1GCache.s1GIdx = s1GIdx;

    if (splitInfo.s1GBaseNum[batchCache.bIdx] == 0 || splitInfo.s2BaseNum[batchCache.bIdx] == 0) {
        s1GCache.s1GBlock = 0;
        s1GCache.s1GCost = 0;
        s1GCache.s1GLastBlockCost = 0;
        s1GCache.s1GNormalBlockCost = 0;
        return;
    }

    auto s2TokenRange = CalcS2TokenRange(s1GIdx, batchCache);
    if (s2TokenRange.second < 0) {
        // A5 DCP 下整组零可见: 不分配块, 由 kernel 的零可见行分支清理输出。
        s1GCache.s2Start = 0U;
        s1GCache.s2End = 0U;
        s1GCache.s1GBlock = 0;
        s1GCache.s1GCost = 0;
        s1GCache.s1GLastBlockCost = 0;
        s1GCache.s1GNormalBlockCost = 0;
        return;
    }
    int64_t s2FirstToken = s2TokenRange.first;
    int64_t s2LastToken = s2TokenRange.second;
    // get valid range
    s2FirstToken = Clip(s2FirstToken, static_cast<int64_t>(0), static_cast<int64_t>(batchCache.revertS2Size - 1U));
    s2LastToken = Clip(s2LastToken, static_cast<int64_t>(0), static_cast<int64_t>(batchCache.revertS2Size - 1U));

    // get block start & end
    int64_t s2CmpLength = (s2LastToken - s2FirstToken + 1) / cmpRatio_;
    if (s2CmpLength <= 0) {
        s1GCache.s2Start = 0U;
        s1GCache.s2End = 0U;
    } else {
        s1GCache.s2Start = 0U;
        // end of block index, Right-open interval
        s1GCache.s2End = (static_cast<uint32_t>(s2CmpLength) + s2BaseSize_ - 1) / s2BaseSize_;
    }

    if (s1GCache.s2Start >= s1GCache.s2End) {
        s1GCache.s1GBlock = 0;
        s1GCache.s1GCost = 0;
        s1GCache.s1GLastBlockCost = 0;
        s1GCache.s1GNormalBlockCost = 0;
        return;
    }

    uint32_t s2TailSize = static_cast<uint32_t>(s2CmpLength) % s2BaseSize_;

    // 计算S2方向满块、尾块数量
    s1GCache.s1GBlock = s1GCache.s2End - s1GCache.s2Start;
    uint32_t curTailS2Num = s2TailSize != 0 ? 1U : 0U;
    uint32_t curNormalS2Num = s1GCache.s1GBlock - curTailS2Num;

    BlockCost<int64_t> typeCost =
        CalcCostTable(mBaseSize_, s2BaseSize_, splitInfo.s1GTailSize[batchCache.bIdx], s2TailSize);

    if (s1GIdx == (splitInfo.s1GBaseNum[batchCache.bIdx] - 1U) && splitInfo.s1GTailSize[batchCache.bIdx] != 0U) {
        s1GCache.s1GCost =
            typeCost[TAIL_BLOCK][NORMAL_BLOCK] * curNormalS2Num + typeCost[TAIL_BLOCK][TAIL_BLOCK] * curTailS2Num;
        s1GCache.s1GLastBlockCost =
            curTailS2Num > 0U ? typeCost[TAIL_BLOCK][TAIL_BLOCK] : typeCost[TAIL_BLOCK][NORMAL_BLOCK];
        s1GCache.s1GNormalBlockCost = typeCost[TAIL_BLOCK][NORMAL_BLOCK];
    } else {
        s1GCache.s1GCost =
            typeCost[NORMAL_BLOCK][NORMAL_BLOCK] * curNormalS2Num + typeCost[NORMAL_BLOCK][TAIL_BLOCK] * curTailS2Num;
        s1GCache.s1GLastBlockCost =
            curTailS2Num > 0U ? typeCost[NORMAL_BLOCK][TAIL_BLOCK] : typeCost[NORMAL_BLOCK][NORMAL_BLOCK];
        s1GCache.s1GNormalBlockCost = typeCost[NORMAL_BLOCK][NORMAL_BLOCK];
    }
}

void QuantLightningIndexerV2MetadataCpuKernel::CalcBatchCost(uint32_t bIdx, const SplitContext &splitContext,
                                                             CostInfo &costInfo)
{
    const SplitInfo &splitInfo = splitContext.splitInfo;

    costInfo.bN2CostOfEachBatch[bIdx] = 0;
    costInfo.bN2BlockOfEachBatch[bIdx] = 0U;
    costInfo.bN2LastBlockCostOfEachBatch[bIdx] = 0U;

    if (GetS1SeqSize(bIdx) == 0U || GetS2SeqSize(bIdx) == 0U) {
        return;
    }

    BatchCache bCache;
    S1GCache s1GCache;
    CalcBatchCache(bIdx, splitContext, bCache);
    for (uint32_t s1GIdx = 0; s1GIdx < splitInfo.s1GBaseNum[bIdx]; s1GIdx++) {
        CalcS1GCache(s1GIdx, splitContext, bCache, s1GCache);
        costInfo.bN2CostOfEachBatch[bIdx] += s1GCache.s1GCost;
        costInfo.bN2BlockOfEachBatch[bIdx] += s1GCache.s1GBlock;
        // 更新最大S1G行开销
        if (s1GCache.s1GCost > costInfo.maxS1GCost) {
            costInfo.maxS1GCost = s1GCache.s1GCost;
        }

        if (s1GCache.s1GBlock > 0) {
            costInfo.bN2LastBlockCostOfEachBatch[bIdx] = s1GCache.s1GLastBlockCost;
        }
    }
}

void QuantLightningIndexerV2MetadataCpuKernel::CalcCostInfo(SplitContext &splitContext)
{
    const SplitInfo &splitInfo = splitContext.splitInfo;
    CostInfo &costInfo = splitContext.costInfo;

    if (splitInfo.isKvSeqAllZero) {
        costInfo.totalCost = 0;
        costInfo.totalBlockNum = 0U;
        return;
    }

    // 计算batch的负载并记录，用于按batch分配，需要按行计算起止点，统计块数、负载
    for (uint32_t bIdx = 0; bIdx < static_cast<uint32_t>(batchSize_); bIdx++) {
        CalcBatchCost(bIdx, splitContext, costInfo);
        costInfo.totalCost += costInfo.bN2CostOfEachBatch[bIdx] * numHeadsK_;
        costInfo.totalBlockNum += costInfo.bN2BlockOfEachBatch[bIdx] * static_cast<uint32_t>(numHeadsK_);
    }
}

void QuantLightningIndexerV2MetadataCpuKernel::UpdateCursor(const SplitContext &splitContext,
                                                            AssignContext &assignContext)
{
    const SplitInfo &splitInfo = splitContext.splitInfo;
    const CostInfo &costInfo = splitContext.costInfo;

    bool UpdateS1G = false;
    bool UpdateBatch = false;

    // Update S2
    if (assignContext.curS2Idx >= assignContext.s1GCache.s2End) { // 边界assignInfo.s2End是取不到的开区间
        assignContext.curS2Idx = 0U;
        assignContext.curS1GIdx++;
        UpdateS1G = true;
    }

    // Update S1G
    if (assignContext.curS1GIdx >= splitInfo.s1GBaseNum[assignContext.curBIdx]) {
        assignContext.curS1GIdx = 0U;
        assignContext.curBN2Idx++;
    }

    // Update Batch
    if (assignContext.curBN2Idx ==
        static_cast<uint32_t>(batchSize_) * static_cast<uint32_t>(numHeadsK_)) { // 所有负载全部分配完
        assignContext.curS1GIdx = 0U;
        assignContext.curS2Idx = 0U;
        assignContext.isFinished = true;
        return;
    }

    if (assignContext.curBN2Idx / static_cast<uint32_t>(numHeadsK_) != assignContext.curBIdx) {
        assignContext.curBIdx = assignContext.curBN2Idx / static_cast<uint32_t>(numHeadsK_);
        assignContext.curS1GIdx = 0U;
        UpdateBatch = true;
        UpdateS1G = true;
    }

    // Update Cache
    if (UpdateBatch) {
        CalcBatchCache(assignContext.curBIdx, splitContext, assignContext.batchCache);
        assignContext.bN2Cost = costInfo.bN2CostOfEachBatch[assignContext.curBIdx];
        assignContext.bN2Block = costInfo.bN2BlockOfEachBatch[assignContext.curBIdx];
    }
    if (UpdateS1G) {
        CalcS1GCache(assignContext.curS1GIdx, splitContext, assignContext.batchCache, assignContext.s1GCache);
        assignContext.curS2Idx = assignContext.s1GCache.s2Start;
    }
}

void QuantLightningIndexerV2MetadataCpuKernel::AssignByBatch(const SplitContext &splitContext,
                                                             AssignContext &assignContext)
{
    if (assignContext.isFinished) {
        return;
    }
    const CostInfo &costInfo = splitContext.costInfo;
    while (assignContext.bN2Cost == 0 ||
           IsWithinTolerance(assignContext.coreCache.costLimit,
                             costInfo.bN2LastBlockCostOfEachBatch[assignContext.curBIdx] / FA_TOLERANCE_RATIO,
                             assignContext.coreCache.cost + assignContext.bN2Cost)) {
        assignContext.coreCache.cost += assignContext.bN2Cost;
        assignContext.coreCache.block += assignContext.bN2Block;
        assignContext.curBN2Idx++;

        // to the end
        if (assignContext.curBN2Idx == static_cast<uint32_t>(batchSize_) * static_cast<uint32_t>(numHeadsK_)) {
            assignContext.curS1GIdx = 0U;
            assignContext.curS2Idx = 0U;
            assignContext.isFinished = true;
            return;
        }

        // next batch
        if (assignContext.curBN2Idx / static_cast<uint32_t>(numHeadsK_) != assignContext.curBIdx) {
            assignContext.curBIdx = assignContext.curBN2Idx / static_cast<uint32_t>(numHeadsK_);
            CalcBatchCache(assignContext.curBIdx, splitContext, assignContext.batchCache);
        }

        assignContext.bN2Cost = costInfo.bN2CostOfEachBatch[assignContext.curBIdx];
        assignContext.bN2Block = costInfo.bN2BlockOfEachBatch[assignContext.curBIdx];
        assignContext.curS1GIdx = 0U;
        CalcS1GCache(assignContext.curS1GIdx, splitContext, assignContext.batchCache, assignContext.s1GCache);
        assignContext.curS2Idx = assignContext.s1GCache.s2Start;
    }
}

void QuantLightningIndexerV2MetadataCpuKernel::AssignByRow(const SplitContext &splitContext,
                                                           AssignContext &assignContext)
{
    if (assignContext.isFinished) {
        return;
    }

    while (IsWithinTolerance(assignContext.coreCache.costLimit,
                             assignContext.s1GCache.s1GLastBlockCost / FA_TOLERANCE_RATIO,
                             assignContext.coreCache.cost + assignContext.s1GCache.s1GCost)) {
        assignContext.coreCache.cost += assignContext.s1GCache.s1GCost;
        assignContext.coreCache.block += assignContext.s1GCache.s1GBlock;

        // 当前batch被分配一行出去，更新剩余负载
        assignContext.bN2Cost = assignContext.bN2Cost > assignContext.s1GCache.s1GCost ?
                                    assignContext.bN2Cost - assignContext.s1GCache.s1GCost :
                                    0;
        assignContext.bN2Block = assignContext.bN2Block > assignContext.s1GCache.s1GBlock ?
                                     assignContext.bN2Block - assignContext.s1GCache.s1GBlock :
                                     0U;
        // 计算新一行的信息
        do {
            assignContext.curS1GIdx++;
            CalcS1GCache(assignContext.curS1GIdx, splitContext, assignContext.batchCache, assignContext.s1GCache);
        } while (assignContext.s1GCache.s1GBlock == 0);
        assignContext.curS2Idx = assignContext.s1GCache.s2Start;
    }
}

void QuantLightningIndexerV2MetadataCpuKernel::AssignByBlock(const SplitContext &splitContext,
                                                             AssignContext &assignContext)
{
    if (assignContext.isFinished) {
        return;
    }

    int64_t curCost = assignContext.s1GCache.s1GNormalBlockCost;
    if (assignContext.curS2Idx == (assignContext.s1GCache.s2End - 1U)) {
        curCost = assignContext.s1GCache.s1GLastBlockCost;
    }

    // (costLimit - curCostOnCore) * FA_TOLERANCE_RATIO > curCost；至少分配1块
    while (IsWithinTolerance(assignContext.coreCache.costLimit, curCost / FA_TOLERANCE_RATIO,
                             assignContext.coreCache.cost + curCost)) {
        assignContext.coreCache.cost += curCost;
        assignContext.coreCache.block++;
        assignContext.curS2Idx++;
        // 当前batch被分配一块出去，更新剩余负载
        assignContext.bN2Cost = assignContext.bN2Cost - curCost;
        // 当前行被分配一块出去，更新剩余负载
        assignContext.s1GCache.s1GCost = assignContext.s1GCache.s1GCost - curCost;
        assignContext.bN2Block--;
        assignContext.s1GCache.s1GBlock--;
    }
}

void QuantLightningIndexerV2MetadataCpuKernel::ForceAssign(const SplitContext &splitContext,
                                                           AssignContext &assignContext)
{
    if (assignContext.isFinished) {
        return;
    }

    int64_t curCost = assignContext.s1GCache.s1GNormalBlockCost;
    if (assignContext.curS2Idx == (assignContext.s1GCache.s2End - 1U)) {
        curCost = assignContext.s1GCache.s1GLastBlockCost;
    }

    assignContext.coreCache.cost += curCost;
    assignContext.coreCache.block++;
    assignContext.curS2Idx++;
    // 当前batch被分配一块出去，更新剩余负载
    assignContext.bN2Cost = assignContext.bN2Cost - curCost;
    assignContext.bN2Block--;
    // 当前行被分配一块出去，更新剩余负载
    assignContext.s1GCache.s1GCost = assignContext.s1GCache.s1GCost - curCost;
    assignContext.s1GCache.s1GBlock--;
    UpdateCursor(splitContext, assignContext);
}

bool QuantLightningIndexerV2MetadataCpuKernel::IsNeedRecordFDInfo(const AssignContext &assignContext,
                                                                  const SplitResult &splitRes)
{
    // 切分点大概率不会刚好在行尾，因此滞后处理归约信息的统计，到下一个切分点再判断是否需要归约
    // 核0无需处理
    if (assignContext.curCoreIdx == 0U) {
        return false;
    }
    // 无跨核行，无需处理
    if (assignContext.curKvSplitPart <= 1U) {
        return false;
    }
    // 需要归约的行还未处理完
    if (assignContext.curBN2Idx == splitRes.bN2End[assignContext.curCoreIdx - 1U] &&
        assignContext.curS1GIdx == splitRes.gS1End[assignContext.curCoreIdx - 1U]) {
        return false;
    }
    return true;
}

void QuantLightningIndexerV2MetadataCpuKernel::RecordFDInfo(const SplitContext &splitContext,
                                                            const AssignContext &assignContext, SplitResult &result)
{
    const SplitInfo &splitInfo = splitContext.splitInfo;
    // 需要规约的行是上一个核的切分点所在位置
    uint32_t splitBIdx = result.bN2End[assignContext.curCoreIdx - 1U] / static_cast<uint32_t>(numHeadsK_);
    uint32_t splitS1GIdx = result.gS1End[assignContext.curCoreIdx - 1U];
    uint32_t s1Size = GetS1SeqSize(splitBIdx);

    // 计算归约数据的FD均衡划分信息
    uint32_t curFdS1gSize =
        (splitS1GIdx == splitInfo.s1GBaseNum[splitBIdx] - 1U) ?
            (static_cast<uint64_t>(s1Size) * groupSize_ - static_cast<uint64_t>(splitS1GIdx) * mBaseSize_) :
            mBaseSize_;
    // 记录
    result.maxS2SplitNum = std::max(result.maxS2SplitNum, assignContext.curKvSplitPart);
    // 若存在头归约，则切分点一定为上一个核结束的位置
    result.fdRes.fdBN2Idx[result.numOfFdHead] = result.bN2End[assignContext.curCoreIdx - 1U];
    result.fdRes.fdMIdx[result.numOfFdHead] = result.gS1End[assignContext.curCoreIdx - 1U];
    result.fdRes.fdWorkspaceIdx[result.numOfFdHead] = assignContext.preFdDataNum;
    result.fdRes.fdS2SplitNum[result.numOfFdHead] = assignContext.curKvSplitPart;
    result.fdRes.fdMSize[result.numOfFdHead] = curFdS1gSize / groupSize_;
    result.numOfFdHead++;
}

void QuantLightningIndexerV2MetadataCpuKernel::AssignBlockToCore(const SplitContext &splitContext,
                                                                 AssignContext &assignContext, SplitResult &result)
{
    const CostInfo &costInfo = splitContext.costInfo;
    result.firstFdDataWorkspaceIdx[assignContext.curCoreIdx] =
        assignContext.preFdDataNum + assignContext.curKvSplitPart - 1U;
    assignContext.coreCache = {};
    assignContext.coreCache.costLimit = assignContext.unassignedCost / (aicCoreNum_ - assignContext.curCoreIdx);
    if (!supportFd_) {
        assignContext.coreCache.costLimit = costInfo.maxS1GCost > assignContext.coreCache.costLimit ?
                                                costInfo.maxS1GCost :
                                                assignContext.coreCache.costLimit;
    }
    // 1、按整batch分配
    AssignByBatch(splitContext, assignContext);
    // 2、按行分配
    AssignByRow(splitContext, assignContext);
    // 3、按块分配
    if (supportFd_) {
        AssignByBlock(splitContext, assignContext);
        // 4、强制分配
        if (assignContext.coreCache.block == 0) {
            ForceAssign(splitContext, assignContext);
        }
    }
    result.bN2End[assignContext.curCoreIdx] = assignContext.curBN2Idx;
    result.gS1End[assignContext.curCoreIdx] = assignContext.curS1GIdx;
    result.s2End[assignContext.curCoreIdx] = assignContext.curS2Idx;
    result.maxCost = std::max(result.maxCost, assignContext.coreCache.cost);
    assignContext.unassignedCost -= assignContext.coreCache.cost;
    // 对之前的归约信息进行记录并清理
    if (supportFd_ && IsNeedRecordFDInfo(assignContext, result)) {
        RecordFDInfo(splitContext, assignContext, result);
        assignContext.preFdDataNum += assignContext.curKvSplitPart;
        assignContext.curKvSplitPart = 1U;
    }
    // 更新S2切分信息
    if (supportFd_ && assignContext.curS2Idx > assignContext.s1GCache.s2Start &&
        assignContext.curS2Idx <= assignContext.s1GCache.s2End) {
        assignContext.curKvSplitPart++;
    }
}

void QuantLightningIndexerV2MetadataCpuKernel::CalcSplitPlan(int64_t costLimit, const SplitContext &splitContext,
                                                             SplitResult &result)
{
    const CostInfo &costInfo = splitContext.costInfo;
    if (aicCoreNum_ == 0U) {
        return;
    }
    result.maxCost = 0U;
    result.usedCoreNum = 0U;
    AssignContext assignContext{};
    assignContext.curBIdx = 0U;
    assignContext.curS1GIdx = 0U;
    assignContext.unassignedCost = costInfo.totalCost;
    assignContext.bN2Cost = costInfo.bN2CostOfEachBatch[assignContext.curBIdx];
    assignContext.bN2Block = costInfo.bN2BlockOfEachBatch[assignContext.curBIdx];
    CalcBatchCache(assignContext.curBIdx, splitContext, assignContext.batchCache);
    CalcS1GCache(assignContext.curS1GIdx, splitContext, assignContext.batchCache, assignContext.s1GCache);
    assignContext.curS2Idx = assignContext.s1GCache.s2Start;
    for (uint32_t i = 0; i < aicCoreNum_; ++i) {
        if (result.maxCost > costLimit) {
            return;
        }
        if (assignContext.isFinished || assignContext.unassignedCost <= 0) {
            break;
        }
        assignContext.curCoreIdx = i;
        AssignBlockToCore(splitContext, assignContext, result);
        // Keep trailing zero-cost batches in the last AIC range so their outputs are initialized.
        if (!assignContext.isFinished && assignContext.unassignedCost <= 0) {
            result.bN2End[i] = static_cast<uint32_t>(batchSize_) * static_cast<uint32_t>(numHeadsK_);
            result.gS1End[i] = 0U;
            result.s2End[i] = 0U;
            assignContext.isFinished = true;
        }
    }
    result.usedCoreNum = assignContext.curCoreIdx + 1;
}

void QuantLightningIndexerV2MetadataCpuKernel::SplitFD(SplitResult &splitRes)
{
    // 计算FD的总数据量
    uint64_t totalFDLoad = 0;
    for (uint32_t i = 0; i < splitRes.numOfFdHead; i++) {
        totalFDLoad += splitRes.fdRes.fdS2SplitNum[i] * splitRes.fdRes.fdMSize[i];
    }
    // 计算当前最大冗余vec核数
    uint32_t emptyVectorNum = aivCoreNum_ - splitRes.numOfFdHead;
    // 计算每个核处理的load
    // 向上取整，避免核负载为0
    uint64_t averageLoad = (totalFDLoad + aivCoreNum_ - 1U) / aivCoreNum_;
    uint32_t curCoreIndex = 0;
    for (uint32_t i = 0; i < splitRes.numOfFdHead; i++) {
        // 冗余vec核数为0，此时规约任务无法进行更小的切分，只能1个vec核计算1个规约任务
        if (emptyVectorNum == 0U) {
            splitRes.fdRes.fdIdx[curCoreIndex] = i;
            splitRes.fdRes.fdMStart[curCoreIndex] = 0U;
            splitRes.fdRes.fdMNum[curCoreIndex] = splitRes.fdRes.fdMSize[i];
            curCoreIndex++;
            continue;
        }
        // 计算当前归约任务所用核数，向下取整，避免使用核数超出总核数
        uint32_t curFDVectorNum = splitRes.fdRes.fdS2SplitNum[i] * splitRes.fdRes.fdMSize[i] / averageLoad;
        curFDVectorNum = std::max(1U, curFDVectorNum);
        // 计算当前归约任务每个核的行数，向上取整，避免行数为0
        uint32_t curAveMSize = (splitRes.fdRes.fdMSize[i] + curFDVectorNum - 1U) / curFDVectorNum;
        curFDVectorNum = (splitRes.fdRes.fdMSize[i] + curAveMSize - 1U) / curAveMSize;
        // 需要使用的vec核数与当前剩余可用vec核数取最小
        curFDVectorNum = std::min(curFDVectorNum, emptyVectorNum + 1U); // 1: Fd任务自身带一个核
        // FD负载分配
        for (uint32_t vid = 0; vid < curFDVectorNum; vid++) {
            splitRes.fdRes.fdIdx[curCoreIndex] = i;
            splitRes.fdRes.fdMStart[curCoreIndex] = vid * curAveMSize;
            splitRes.fdRes.fdMNum[curCoreIndex] =
                (vid < curFDVectorNum - 1) ? curAveMSize : (splitRes.fdRes.fdMSize[i] - vid * curAveMSize);
            curCoreIndex++;
        }
        // 更新冗余vec核数
        emptyVectorNum -= (curFDVectorNum - 1U); // 1: 空余核不包含FD自身的核，要-1
    }
    splitRes.fdRes.fdUsedVecNum = curCoreIndex;
}

bool QuantLightningIndexerV2MetadataCpuKernel::BalanceSchedule(SplitResult &splitRes)
{
    SplitContext splitContext(batchSize_);
    // 1、划分基本块，统计信息
    CalcSplitInfo(splitContext);
    // 全空case
    if (splitContext.splitInfo.isKvSeqAllZero) {
        splitRes.usedCoreNum = 1U;
        splitRes.bN2End[0] = static_cast<uint32_t>(batchSize_) * static_cast<uint32_t>(numHeadsK_);
        splitRes.gS1End[0] = 0U;
        splitRes.s2End[0] = 0U;
        return true;
    }
    CalcCostInfo(splitContext);

    splitRes.maxCost = INT64_MAX;
    splitRes.usedCoreNum = 1U;
    CalcSplitPlan(splitRes.maxCost, splitContext, splitRes);
    // 3、存在FD任务，对FD进行负载均衡分配
    if (supportFd_ && splitRes.numOfFdHead > 0U) {
        SplitFD(splitRes);
    }
    splitRes.usedCoreNum = std::max(splitRes.usedCoreNum, 1U); // 至少使用1个core
    return true;
}

bool QuantLightningIndexerV2MetadataCpuKernel::GenMetadata(SplitResult &splitRes)
{
    optiling::detail::QliV2Metadata *metadataPtr = static_cast<optiling::detail::QliV2Metadata *>(metadata_->GetData());
    constexpr uint64_t outputBytes = QLI_V2_METADATA_TOTAL_SIZE * sizeof(QLI_V2_METADATA_T);
    static_assert(sizeof(QLI_V2_METADATA_T) == sizeof(uint32_t));
    auto shape = metadata_->GetTensorShape();
    if (shape == nullptr || shape->GetDims() != 1 || shape->GetDimSize(0) != QLI_V2_METADATA_TOTAL_SIZE ||
        metadata_->GetDataType() != DT_INT32 || metadata_->GetDataSize() < outputBytes) {
        KERNEL_LOG_ERROR("QLI metadata output must be 1024 INT32 words with sufficient storage");
        return false;
    }
    // Clear idle-core slots and the reserved tail: the Torch binding allocates
    // uninitialized storage, while QliV2Metadata covers only 864 of 1024 words.
    auto outputWords = static_cast<QLI_V2_METADATA_T *>(metadata_->GetData());
    for (uint32_t i = 0; i < QLI_V2_METADATA_TOTAL_SIZE; ++i) {
        outputWords[i] = 0;
    }
    // LI Metadata Generate
    for (size_t i = 0; i < aicCoreNum_; ++i) {
        if (i >= splitRes.usedCoreNum) {
            metadataPtr->qliV2Metadata[i][QLI_V2_CORE_ENABLE_INDEX] = 0; // AIC disenable
            continue;
        }
        metadataPtr->qliV2Metadata[i][QLI_V2_CORE_ENABLE_INDEX] = 1; // AIC enable
        // FA START
        metadataPtr->qliV2Metadata[i][QLI_V2_BN2_START_INDEX] = i == 0 ? 0 : splitRes.bN2End[i - 1];
        metadataPtr->qliV2Metadata[i][QLI_V2_M_START_INDEX] = i == 0 ? 0 : splitRes.gS1End[i - 1];
        metadataPtr->qliV2Metadata[i][QLI_V2_S2_START_INDEX] = i == 0 ? 0 : splitRes.s2End[i - 1];
        // FA END
        metadataPtr->qliV2Metadata[i][QLI_V2_BN2_END_INDEX] = splitRes.bN2End[i];
        metadataPtr->qliV2Metadata[i][QLI_V2_M_END_INDEX] = splitRes.gS1End[i];
        metadataPtr->qliV2Metadata[i][QLI_V2_S2_END_INDEX] = splitRes.s2End[i];
        metadataPtr->qliV2Metadata[i][QLI_V2_FIRST_QLD_V2_DATA_WORKSPACE_IDX_INDEX] =
            splitRes.firstFdDataWorkspaceIdx[i];
    }

    // LD Metadata Generate
    for (size_t i = 0; i < aivCoreNum_; ++i) {
        if (i >= splitRes.fdRes.fdUsedVecNum) {
            metadataPtr->qldV2Metadata[i][QLD_V2_CORE_ENABLE_INDEX] = 0; // AIV disenable
            continue;
        }
        metadataPtr->qldV2Metadata[i][QLD_V2_CORE_ENABLE_INDEX] = 1; // AIV enable
        uint32_t curFdIdx = splitRes.fdRes.fdIdx[i];
        metadataPtr->qldV2Metadata[i][QLD_V2_BN2_IDX_INDEX] = splitRes.fdRes.fdBN2Idx[curFdIdx];
        metadataPtr->qldV2Metadata[i][QLD_V2_M_IDX_INDEX] = splitRes.fdRes.fdMIdx[curFdIdx];
        metadataPtr->qldV2Metadata[i][QLD_V2_WORKSPACE_IDX_INDEX] = splitRes.fdRes.fdWorkspaceIdx[curFdIdx];
        metadataPtr->qldV2Metadata[i][QLD_V2_WORKSPACE_NUM_INDEX] = splitRes.fdRes.fdS2SplitNum[curFdIdx];
        metadataPtr->qldV2Metadata[i][QLD_V2_M_START_INDEX] = splitRes.fdRes.fdMStart[i];
        metadataPtr->qldV2Metadata[i][QLD_V2_M_NUM_INDEX] = splitRes.fdRes.fdMNum[i];
    }
    return true;
}

namespace {
static const char *kernelType = "VllmAscendQuantLightningIndexerV2Metadata";
REGISTER_CPU_KERNEL(kernelType, QuantLightningIndexerV2MetadataCpuKernel);
} // namespace
}; // namespace aicpu
