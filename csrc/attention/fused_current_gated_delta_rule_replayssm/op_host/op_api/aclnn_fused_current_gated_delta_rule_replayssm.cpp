/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_fused_current_gated_delta_rule_replayssm.h"
#include "fused_current_gated_delta_rule_replayssm_l0.h"

#include <cmath>
#include <initializer_list>
#include <limits>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {

constexpr int64_t FUSED_MAX_HEAD_NUM = 256;
constexpr int64_t FUSED_MAX_HEAD_DIM = 512;
constexpr int64_t FUSED_MAX_WINDOW_LEN = 32;

static const std::initializer_list<DataType> FUSED_BF16_LIST = {DataType::DT_BF16};
static const std::initializer_list<DataType> FUSED_FP16_LIST = {DataType::DT_FLOAT16};
static const std::initializer_list<DataType> FUSED_FP32_LIST = {DataType::DT_FLOAT};
static const std::initializer_list<DataType> FUSED_INT32_LIST = {DataType::DT_INT32};
static const std::initializer_list<DataType> FUSED_STATE_LIST = {DataType::DT_BF16, DataType::DT_FLOAT};

struct FusedParams {
    const aclTensor *query{nullptr};
    const aclTensor *key{nullptr};
    const aclTensor *value{nullptr};
    const aclTensor *beta{nullptr};
    const aclTensor *stateRef{nullptr};
    const aclTensor *dWindowRef{nullptr};
    const aclTensor *kWindowRef{nullptr};
    const aclTensor *decayWindowRef{nullptr};
    const aclTensor *actualSeqLengths{nullptr};
    const aclTensor *ssmStateIndices{nullptr};
    const aclTensor *bufStateIndices{nullptr};
    const aclTensor *prevAcceptedTokens{nullptr};
    const aclTensor *prevBank{nullptr};
    const aclTensor *gOptional{nullptr};
    const aclTensor *gkOptional{nullptr};
    const aclTensor *aOptional{nullptr};
    const aclTensor *aLogOptional{nullptr};
    const aclTensor *dtBiasOptional{nullptr};
    float scaleValue{1.0f};
    bool useGateInKernel{false};
    const aclTensor *out{nullptr};
};

static bool CheckFusedTensorShape(const aclTensor *t, const char *name,
                                  const std::initializer_list<int64_t> &expected)
{
    const auto &shape = t->GetViewShape();
    if (shape.GetDimNum() != expected.size()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s rank must be %zu, got %zu.", name, expected.size(), shape.GetDimNum());
        return false;
    }
    size_t idx = 0;
    for (int64_t d : expected) {
        if (shape.GetDim(idx) != d) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s dim[%zu] must be %ld, got %ld.", name, idx, d, shape.GetDim(idx));
            return false;
        }
        ++idx;
    }
    return true;
}

static const aclTensor *PreserveInner3D(const aclTensor *t, aclOpExecutor *exec)
{
    const auto &sh = t->GetViewShape();
    if (IsContiguous(t)) {
        const auto &stShape = (t->GetViewOffset() == 0) ? sh : t->GetStorageShape();
        auto canonStrides = t->GetViewStrides();
        if (canonStrides.size() == 3) {
            canonStrides[0] = sh.GetDim(1) * sh.GetDim(2);
            canonStrides[1] = sh.GetDim(2);
            canonStrides[2] = 1;
        }
        return exec->CreateView(t, sh, stShape, canonStrides, t->GetViewOffset());
    }
    const auto &st = t->GetViewStrides();
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    const int64_t minS0 = sh.GetDim(1) * sh.GetDim(2);
    const int64_t effS0 = (sh.GetDim(0) == 1) ? minS0 : st[0];
    if (sh.GetDimNum() == 3 && st.size() == 3 && (sh.GetDim(2) == 1 || st[2] == 1) &&
        (sh.GetDim(1) == 1 || st[1] == sh.GetDim(2)) && effS0 >= minS0 &&
        (static_cast<uint64_t>(effS0 - 1) * sizeof(uint16_t)) <= kMaxU32) {
        return exec->CreateView(t, sh, t->GetStorageShape(), st, t->GetViewOffset());
    }
    return l0op::Contiguous(t, exec);
}

static const aclTensor *PreserveInner2D(const aclTensor *t, aclOpExecutor *exec)
{
    const auto &sh = t->GetViewShape();
    if (IsContiguous(t)) {
        const auto &stShape = (t->GetViewOffset() == 0) ? sh : t->GetStorageShape();
        auto canonStrides = t->GetViewStrides();
        if (canonStrides.size() == 2) {
            canonStrides[0] = sh.GetDim(1);
            canonStrides[1] = 1;
        }
        return exec->CreateView(t, sh, stShape, canonStrides, t->GetViewOffset());
    }
    const auto &st = t->GetViewStrides();
    constexpr uint64_t kMaxU32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    const int64_t effS0 = (sh.GetDim(0) == 1) ? sh.GetDim(1) : st[0];
    if (sh.GetDimNum() == 2 && st.size() == 2 && (sh.GetDim(1) == 1 || st[1] == 1) && effS0 >= sh.GetDim(1) &&
        (static_cast<uint64_t>(effS0 - 1) * sizeof(uint16_t)) <= kMaxU32) {
        return exec->CreateView(t, sh, t->GetStorageShape(), st, t->GetViewOffset());
    }
    return l0op::Contiguous(t, exec);
}

static aclnnStatus CheckFusedParams(const FusedParams &p)
{
    OP_CHECK_NULL(p.query, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.key, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.value, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.beta, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.stateRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.dWindowRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.kWindowRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.decayWindowRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.actualSeqLengths, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.ssmStateIndices, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.bufStateIndices, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.prevAcceptedTokens, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.prevBank, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(p.out, return ACLNN_ERR_PARAM_NULLPTR);

    OP_CHECK_DTYPE_NOT_SUPPORT(p.query, FUSED_BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.key, FUSED_BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.value, FUSED_BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.beta, FUSED_BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.stateRef, FUSED_STATE_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.dWindowRef, FUSED_FP16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.kWindowRef, FUSED_FP16_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.decayWindowRef, FUSED_FP32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.actualSeqLengths, FUSED_INT32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.ssmStateIndices, FUSED_INT32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.bufStateIndices, FUSED_INT32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.prevAcceptedTokens, FUSED_INT32_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(p.prevBank, FUSED_INT32_LIST, return ACLNN_ERR_PARAM_INVALID);
    if (p.gOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(p.gOptional, FUSED_FP32_LIST, return ACLNN_ERR_PARAM_INVALID);
    }
    if (p.gkOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(p.gkOptional, FUSED_FP32_LIST, return ACLNN_ERR_PARAM_INVALID);
    }
    if (p.useGateInKernel) {
        OP_CHECK(p.aOptional != nullptr && p.aLogOptional != nullptr && p.dtBiasOptional != nullptr,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                         "a, A_log, and dt_bias must all be provided when use_gate_in_kernel is true."),
                 return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK(p.gOptional == nullptr,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "g must be null when use_gate_in_kernel is true."),
                 return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_SUPPORT(p.aOptional, FUSED_BF16_LIST, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_SUPPORT(p.aLogOptional, FUSED_FP32_LIST, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_SUPPORT(p.dtBiasOptional, FUSED_STATE_LIST, return ACLNN_ERR_PARAM_INVALID);
    }
    OP_CHECK_DTYPE_NOT_SUPPORT(p.out, FUSED_BF16_LIST, return ACLNN_ERR_PARAM_INVALID);

    OP_CHECK(std::isfinite(p.scaleValue), OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleValue must be finite."),
             return ACLNN_ERR_PARAM_INVALID);

    if (p.query->GetViewShape().GetDimNum() != 3 || p.value->GetViewShape().GetDimNum() != 3 ||
        p.stateRef->GetViewShape().GetDimNum() != 4 || p.dWindowRef->GetViewShape().GetDimNum() != 5 ||
        p.actualSeqLengths->GetViewShape().GetDimNum() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Invalid rank for fused inputs.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const int64_t t = p.query->GetViewShape().GetDim(0);
    const int64_t nk = p.query->GetViewShape().GetDim(1);
    const int64_t dk = p.query->GetViewShape().GetDim(2);
    const int64_t nv = p.value->GetViewShape().GetDim(1);
    const int64_t dv = p.value->GetViewShape().GetDim(2);
    const int64_t blockNum = p.stateRef->GetViewShape().GetDim(0);
    const int64_t bufSlots = p.dWindowRef->GetViewShape().GetDim(0);
    const int64_t numBanks = p.dWindowRef->GetViewShape().GetDim(1);
    const int64_t windowLen = p.dWindowRef->GetViewShape().GetDim(3);
    const int64_t b = p.actualSeqLengths->GetViewShape().GetDim(0);

    constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    if (t <= 0 || t > kMaxU32 || b <= 0 || b > kMaxU32 || blockNum <= 0 || blockNum > kMaxU32 || bufSlots <= 0 ||
        bufSlots > kMaxU32 || numBanks != 2 || windowLen <= 0 || windowLen > FUSED_MAX_WINDOW_LEN || nk <= 0 ||
        nk > FUSED_MAX_HEAD_NUM || nv <= 0 || nv > FUSED_MAX_HEAD_NUM || dk <= 0 || dk > FUSED_MAX_HEAD_DIM ||
        dv <= 0 || dv > FUSED_MAX_HEAD_DIM || (nv % nk != 0)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Invalid fused dims: T=%ld B=%ld BlockNum=%ld BufSlots=%ld Banks=%ld W=%ld Nk=%ld Nv=%ld Dk=%ld Dv=%ld.",
                t, b, blockNum, bufSlots, numBanks, windowLen, nk, nv, dk, dv);
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (!CheckFusedTensorShape(p.query, "query", {t, nk, dk}) || !CheckFusedTensorShape(p.key, "key", {t, nk, dk}) ||
        !CheckFusedTensorShape(p.value, "value", {t, nv, dv}) || !CheckFusedTensorShape(p.beta, "beta", {t, nv}) ||
        !CheckFusedTensorShape(p.stateRef, "state_ref", {blockNum, nv, dv, dk}) ||
        !CheckFusedTensorShape(p.dWindowRef, "d_window_ref", {bufSlots, 2, nv, windowLen, dv}) ||
        !CheckFusedTensorShape(p.kWindowRef, "k_window_ref", {bufSlots, 2, nk, windowLen, dk}) ||
        !CheckFusedTensorShape(p.actualSeqLengths, "actual_seq_lengths", {b}) ||
        !CheckFusedTensorShape(p.ssmStateIndices, "ssm_state_indices", {b}) ||
        !CheckFusedTensorShape(p.bufStateIndices, "buf_state_indices", {b}) ||
        !CheckFusedTensorShape(p.prevAcceptedTokens, "prev_accepted_tokens", {b}) ||
        !CheckFusedTensorShape(p.prevBank, "prev_bank", {b}) || !CheckFusedTensorShape(p.out, "out", {t, nv, dv})) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    const size_t decRank = p.decayWindowRef->GetViewShape().GetDimNum();
    if (decRank == 4) {
        if (!CheckFusedTensorShape(p.decayWindowRef, "decay_window_ref", {bufSlots, 2, nv, windowLen})) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (p.gkOptional != nullptr) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "decay_window_ref must be 5D when gk is provided.");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (decRank == 5) {
        if (!CheckFusedTensorShape(p.decayWindowRef, "decay_window_ref", {bufSlots, 2, nv, windowLen, dk})) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "decay_window_ref rank must be 4 or 5, got %zu.", decRank);
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (p.gOptional != nullptr && !CheckFusedTensorShape(p.gOptional, "g", {t, nv})) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (p.gkOptional != nullptr && !CheckFusedTensorShape(p.gkOptional, "gk", {t, nv, dk})) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (p.useGateInKernel) {
        if (!CheckFusedTensorShape(p.aOptional, "a", {t, nv}) ||
            !CheckFusedTensorShape(p.aLogOptional, "A_log", {nv}) ||
            !CheckFusedTensorShape(p.dtBiasOptional, "dt_bias", {nv})) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    const auto &stStrides = p.stateRef->GetViewStrides();
    if (stStrides.size() == 4) {
        const int64_t minS1 = dv * dk;
        const int64_t effS1 = (nv == 1) ? minS1 : stStrides[1];
        const int64_t effS0 = (blockNum == 1) ? (nv * effS1) : stStrides[0];
        if ((dk > 1 && stStrides[3] != 1) || (dv > 1 && stStrides[2] != dk) || effS1 < minS1 ||
            effS0 < nv * effS1) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "state_ref strides invalid: [%ld, %ld, %ld, %ld] for nv=%ld dv=%ld dk=%ld.", stStrides[0],
                    stStrides[1], stStrides[2], stStrides[3], nv, dv, dk);
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static aclTensor *PrepareInPlaceNdTensor(aclTensor *tensor, aclOpExecutor *executor)
{
    if (IsContiguous(tensor) && tensor->GetViewOffset() == 0) {
        const auto &viewShape = tensor->GetViewShape();
        tensor->SetStorageShape(viewShape);
        tensor->SetOriginalShape(viewShape);
        tensor->SetStorageFormat(Format::FORMAT_ND);
        tensor->SetOriginalFormat(Format::FORMAT_ND);
        tensor->SetViewFormat(Format::FORMAT_ND);
        return tensor;
    }
    // Preserve caller's original aclTensor metadata for non-contiguous tensors or slices with viewOffset > 0.
    aclTensor *view = executor->CreateView(tensor, tensor->GetViewShape(), tensor->GetStorageShape(),
                                           tensor->GetViewStrides(), tensor->GetViewOffset());
    if (view != nullptr) {
        view->SetOriginalShape(tensor->GetViewShape());
        view->SetStorageFormat(Format::FORMAT_ND);
        view->SetOriginalFormat(Format::FORMAT_ND);
        view->SetViewFormat(Format::FORMAT_ND);
    }
    return view;
}

} // namespace

aclnnStatus aclnnFusedCurrentGatedDeltaRuleReplayssmGetWorkspaceSize(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *beta,
    aclTensor *stateRef, aclTensor *dWindowRef, aclTensor *kWindowRef, aclTensor *decayWindowRef,
    const aclTensor *actualSeqLengths, const aclTensor *ssmStateIndices, const aclTensor *bufStateIndices,
    const aclTensor *prevAcceptedTokens, const aclTensor *prevBank, const aclTensor *gOptional,
    const aclTensor *gkOptional, const aclTensor *aOptional, const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional, float scaleValue, bool useQkL2NormInKernel, bool useGateInKernel,
    bool useBetaSigmoidInKernel, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnFusedCurrentGatedDeltaRuleReplayssm,
                   DFX_IN(query, key, value, beta, stateRef, dWindowRef, kWindowRef, decayWindowRef, actualSeqLengths,
                          ssmStateIndices, bufStateIndices, prevAcceptedTokens, prevBank, gOptional, gkOptional,
                          aOptional, aLogOptional, dtBiasOptional, scaleValue, useQkL2NormInKernel, useGateInKernel,
                          useBetaSigmoidInKernel),
                   DFX_OUT(out, stateRef, dWindowRef, kWindowRef, decayWindowRef));
    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    FusedParams params{query,
                       key,
                       value,
                       beta,
                       stateRef,
                       dWindowRef,
                       kWindowRef,
                       decayWindowRef,
                       actualSeqLengths,
                       ssmStateIndices,
                       bufStateIndices,
                       prevAcceptedTokens,
                       prevBank,
                       gOptional,
                       gkOptional,
                       aOptional,
                       aLogOptional,
                       dtBiasOptional,
                       scaleValue,
                       useGateInKernel,
                       out};
    const aclnnStatus status = CheckFusedParams(params);
    CHECK_RET(status == ACLNN_SUCCESS, status);

    OP_CHECK(IsContiguous(dWindowRef) && IsContiguous(kWindowRef) && IsContiguous(decayWindowRef),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "d_window, k_window, and decay_window must be contiguous."),
             return ACLNN_ERR_PARAM_INVALID);

    auto exec = uniqueExecutor.get();
    const aclTensor *queryV = PreserveInner3D(query, exec);
    const aclTensor *keyV = PreserveInner3D(key, exec);
    const aclTensor *valueV = PreserveInner3D(value, exec);
    const aclTensor *betaV = PreserveInner2D(beta, exec);
    const aclTensor *slC = l0op::Contiguous(actualSeqLengths, exec);
    const aclTensor *sIdxC = l0op::Contiguous(ssmStateIndices, exec);
    const aclTensor *bIdxC = l0op::Contiguous(bufStateIndices, exec);
    const aclTensor *paC = l0op::Contiguous(prevAcceptedTokens, exec);
    const aclTensor *pbC = l0op::Contiguous(prevBank, exec);
    const aclTensor *gC = (gOptional != nullptr) ? l0op::Contiguous(gOptional, exec) : nullptr;
    const aclTensor *gkC = (gkOptional != nullptr) ? l0op::Contiguous(gkOptional, exec) : nullptr;
    const aclTensor *aV = (useGateInKernel && aOptional != nullptr) ? PreserveInner2D(aOptional, exec) : nullptr;
    const aclTensor *aLogC =
        (useGateInKernel && aLogOptional != nullptr) ? l0op::Contiguous(aLogOptional, exec) : nullptr;
    const aclTensor *dtBiasC =
        (useGateInKernel && dtBiasOptional != nullptr) ? l0op::Contiguous(dtBiasOptional, exec) : nullptr;
    CHECK_RET(queryV != nullptr && keyV != nullptr && valueV != nullptr && betaV != nullptr && slC != nullptr &&
                  sIdxC != nullptr && bIdxC != nullptr && paC != nullptr && pbC != nullptr &&
                  (gOptional == nullptr || gC != nullptr) && (gkOptional == nullptr || gkC != nullptr) &&
                  (!useGateInKernel || (aV != nullptr && aLogC != nullptr && dtBiasC != nullptr)),
              ACLNN_ERR_INNER_NULLPTR);

    aclTensor *dWindowLaunch = PrepareInPlaceNdTensor(dWindowRef, exec);
    aclTensor *kWindowLaunch = PrepareInPlaceNdTensor(kWindowRef, exec);
    aclTensor *decayWindowLaunch = PrepareInPlaceNdTensor(decayWindowRef, exec);
    aclTensor *stateLaunch = PrepareInPlaceNdTensor(stateRef, exec);
    CHECK_RET(dWindowLaunch != nullptr && kWindowLaunch != nullptr && decayWindowLaunch != nullptr &&
                  stateLaunch != nullptr,
              ACLNN_ERR_INNER_NULLPTR);

    const bool ok = l0op::FusedCurrentGatedDeltaRuleReplayssm(
        queryV, keyV, valueV, betaV, stateLaunch, dWindowLaunch, kWindowLaunch, decayWindowLaunch, slC, sIdxC, bIdxC,
        paC, pbC, gC, gkC, aV, aLogC, dtBiasC, scaleValue, useQkL2NormInKernel, useGateInKernel,
        useBetaSigmoidInKernel, out, exec);
    CHECK_RET(ok, ACLNN_ERR_INNER_TILING_ERROR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedCurrentGatedDeltaRuleReplayssm(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                                     aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedCurrentGatedDeltaRuleReplayssm);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
