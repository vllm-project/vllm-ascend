/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz.h"

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "gmm_tensor_storage_check.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {
constexpr char API_NAME[] = "aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize";
constexpr char EXECUTE_API_NAME[] = "aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz";
constexpr int64_t MAX_EXPERT_COUNT = 256;
constexpr int64_t MX_GROUP_SIZE = 32;

#define MIXED_W2_W4_CHECK(cond, code, ...) \
    do {                                      \
        if (!(cond)) {                        \
            OP_LOGE(code, __VA_ARGS__);       \
            return code;                      \
        }                                     \
    } while (0)

bool CheckedProduct(std::initializer_list<uint64_t> factors, uint64_t& result)
{
    result = 1;
    for (uint64_t factor : factors) {
        if (factor != 0 && result > std::numeric_limits<uint64_t>::max() / factor) {
            return false;
        }
        result *= factor;
    }
    return true;
}

bool IsNd(const aclTensor* tensor)
{
    return ge::GetPrimaryFormat(tensor->GetStorageFormat()) == op::Format::FORMAT_ND;
}

bool IsViewContiguous(const aclTensor* tensor)
{
    const auto& shape = tensor->GetViewShape();
    const auto strides = tensor->GetViewStrides();
    if (shape.GetDimNum() != strides.size()) {
        return false;
    }
    int64_t expectedStride = 1;
    for (int64_t index = static_cast<int64_t>(shape.GetDimNum()) - 1; index >= 0; --index) {
        const int64_t dim = shape.GetDim(static_cast<size_t>(index));
        if (dim < 0 || (dim > 1 && strides[static_cast<size_t>(index)] != expectedStride)) {
            return false;
        }
        if (dim > 0 && expectedStride > std::numeric_limits<int64_t>::max() / dim) {
            return false;
        }
        expectedStride *= dim;
    }
    return true;
}

aclnnStatus CheckRequiredInputs(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightAux,
    const aclTensor* gateUpNormScale, const aclTensor* downWeight, const aclTensor* downWeightAux,
    const aclTensor* downNormScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, const aclTensor* output, const aclTensor* intermediateScale)
{
    const aclTensor* tensors[] = {x,
                                  gateUpWeight,
                                  gateUpWeightAux,
                                  gateUpNormScale,
                                  downWeight,
                                  downWeightAux,
                                  downNormScale,
                                  xScale,
                                  groupList,
                                  isGateUpWeightW4,
                                  isDownWeightW4,
                                  output,
                                  intermediateScale};
    const char* names[] = {"x",
                           "gateUpWeight",
                           "gateUpWeightAux",
                           "gateUpNormScale",
                           "downWeight",
                           "downWeightAux",
                           "downNormScale",
                           "xScale",
                           "groupList",
                           "isGateUpWeightW4",
                           "isDownWeightW4",
                           "output",
                           "intermediateScale"};
    for (size_t index = 0; index < sizeof(tensors) / sizeof(tensors[0]); ++index) {
        MIXED_W2_W4_CHECK(tensors[index] != nullptr, ACLNN_ERR_PARAM_NULLPTR, "%s: %s must not be nullptr", API_NAME,
                          names[index]);
        MIXED_W2_W4_CHECK(gmm::CheckTensorStorageBounds(tensors[index], API_NAME, names[index]),
                          ACLNN_ERR_PARAM_INVALID, "%s: %s has an invalid view/storage layout", API_NAME,
                          names[index]);
        MIXED_W2_W4_CHECK(IsNd(tensors[index]), ACLNN_ERR_PARAM_INVALID, "%s: %s must use ND format", API_NAME,
                          names[index]);
        MIXED_W2_W4_CHECK(IsViewContiguous(tensors[index]), ACLNN_ERR_PARAM_INVALID,
                          "%s: %s must be contiguous", API_NAME, names[index]);
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckDtypes(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightAux,
    const aclTensor* gateUpNormScale, const aclTensor* downWeight, const aclTensor* downWeightAux,
    const aclTensor* downNormScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, const aclTensor* output, const aclTensor* intermediateScale)
{
    MIXED_W2_W4_CHECK(x->GetDataType() == DataType::DT_FLOAT8_E4M3FN, ACLNN_ERR_PARAM_INVALID,
                      "%s: x must be FLOAT8_E4M3FN", API_NAME);
    MIXED_W2_W4_CHECK(gateUpWeight->GetDataType() == DataType::DT_UINT8 &&
                          gateUpWeightAux->GetDataType() == DataType::DT_UINT8 &&
                          downWeight->GetDataType() == DataType::DT_UINT8 &&
                          downWeightAux->GetDataType() == DataType::DT_UINT8,
                      ACLNN_ERR_PARAM_INVALID, "%s: packed weights and auxiliaries must be UINT8", API_NAME);
    MIXED_W2_W4_CHECK(gateUpNormScale->GetDataType() == DataType::DT_UINT64 &&
                          downNormScale->GetDataType() == DataType::DT_UINT64,
                      ACLNN_ERR_PARAM_INVALID, "%s: norm scales must be UINT64", API_NAME);
    MIXED_W2_W4_CHECK(xScale->GetDataType() == DataType::DT_FLOAT8_E8M0, ACLNN_ERR_PARAM_INVALID,
                      "%s: xScale must be FLOAT8_E8M0", API_NAME);
    MIXED_W2_W4_CHECK(groupList->GetDataType() == DataType::DT_INT64, ACLNN_ERR_PARAM_INVALID,
                      "%s: groupList must be INT64", API_NAME);
    MIXED_W2_W4_CHECK(isGateUpWeightW4->GetDataType() == DataType::DT_UINT32 &&
                          isDownWeightW4->GetDataType() == DataType::DT_UINT32,
                      ACLNN_ERR_PARAM_INVALID, "%s: W4 route bitmaps must be UINT32", API_NAME);
    MIXED_W2_W4_CHECK(output->GetDataType() == DataType::DT_BF16, ACLNN_ERR_PARAM_INVALID,
                      "%s: output must be BFLOAT16", API_NAME);
    MIXED_W2_W4_CHECK(intermediateScale->GetDataType() == DataType::DT_UINT8, ACLNN_ERR_PARAM_INVALID,
                      "%s: intermediateScale must be UINT8", API_NAME);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckRanks(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightAux,
    const aclTensor* gateUpNormScale, const aclTensor* downWeight, const aclTensor* downWeightAux,
    const aclTensor* downNormScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, const aclTensor* output, const aclTensor* intermediateScale)
{
    MIXED_W2_W4_CHECK(x->GetViewShape().GetDimNum() == 2 && gateUpNormScale->GetViewShape().GetDimNum() == 2 &&
                          downNormScale->GetViewShape().GetDimNum() == 2 &&
                          output->GetViewShape().GetDimNum() == 2 &&
                          intermediateScale->GetViewShape().GetDimNum() == 2,
                      ACLNN_ERR_PARAM_INVALID, "%s: x, norm scales and output must be two-dimensional", API_NAME);
    MIXED_W2_W4_CHECK(xScale->GetViewShape().GetDimNum() == 3, ACLNN_ERR_PARAM_INVALID,
                      "%s: xScale must be three-dimensional", API_NAME);
    MIXED_W2_W4_CHECK(gateUpWeight->GetViewShape().GetDimNum() == 1 &&
                          gateUpWeightAux->GetViewShape().GetDimNum() == 1 &&
                          downWeight->GetViewShape().GetDimNum() == 1 &&
                          downWeightAux->GetViewShape().GetDimNum() == 1 &&
                          groupList->GetViewShape().GetDimNum() == 1 &&
                          isGateUpWeightW4->GetViewShape().GetDimNum() == 1 &&
                          isDownWeightW4->GetViewShape().GetDimNum() == 1,
                      ACLNN_ERR_PARAM_INVALID, "%s: packed buffers, groupList and bitmaps must be one-dimensional",
                      API_NAME);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckShapes(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightAux,
    const aclTensor* gateUpNormScale, const aclTensor* downWeight, const aclTensor* downWeightAux,
    const aclTensor* downNormScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, const aclTensor* output, const aclTensor* intermediateScale)
{
    const auto& xShape = x->GetViewShape();
    const auto& gateScaleShape = gateUpNormScale->GetViewShape();
    const auto& downScaleShape = downNormScale->GetViewShape();
    const int64_t m = xShape.GetDim(0);
    const int64_t k = xShape.GetDim(1);
    const int64_t expertCount = groupList->GetViewShape().GetDim(0);
    const int64_t n = gateScaleShape.GetDim(1);
    const int64_t d = downScaleShape.GetDim(1);
    MIXED_W2_W4_CHECK(m >= 0 && k > 0 && k % 64 == 0, ACLNN_ERR_PARAM_INVALID,
                      "%s: M must be nonnegative and K must be a positive multiple of 64", API_NAME);
    MIXED_W2_W4_CHECK(expertCount >= 1 && expertCount <= MAX_EXPERT_COUNT, ACLNN_ERR_PARAM_INVALID,
                      "%s: expert count must be in [1, 256]", API_NAME);
    MIXED_W2_W4_CHECK(n > 0 && n % 128 == 0 && d > 0 && d % 32 == 0, ACLNN_ERR_PARAM_INVALID,
                      "%s: N must be a positive multiple of 128 and D a positive multiple of 32", API_NAME);
    MIXED_W2_W4_CHECK(gateScaleShape.GetDim(0) == expertCount && downScaleShape.GetDim(0) == expertCount,
                      ACLNN_ERR_PARAM_INVALID, "%s: both norm scales must have E rows", API_NAME);

    const auto& xScaleShape = xScale->GetViewShape();
    MIXED_W2_W4_CHECK(xScaleShape.GetDim(0) == m && xScaleShape.GetDim(1) == k / 64 &&
                          xScaleShape.GetDim(2) == 2,
                      ACLNN_ERR_PARAM_INVALID, "%s: xScale shape must be [M, K/64, 2]", API_NAME);
    const int64_t bitmapWords = (expertCount + 31) / 32;
    MIXED_W2_W4_CHECK(isGateUpWeightW4->GetViewShape().GetDim(0) == bitmapWords &&
                          isDownWeightW4->GetViewShape().GetDim(0) == bitmapWords,
                      ACLNN_ERR_PARAM_INVALID, "%s: both bitmaps must have ceil(E/32) words", API_NAME);
    MIXED_W2_W4_CHECK(output->GetViewShape().GetDim(0) == m && output->GetViewShape().GetDim(1) == d,
                      ACLNN_ERR_PARAM_INVALID, "%s: output shape must be [M, D]", API_NAME);
    MIXED_W2_W4_CHECK(intermediateScale->GetViewShape().GetDim(0) == m &&
                          intermediateScale->GetViewShape().GetDim(1) == n / 64,
                      ACLNN_ERR_PARAM_INVALID, "%s: intermediateScale shape must be [M, N/64]", API_NAME);

    uint64_t gateBase = 0;
    uint64_t downBase = 0;
    uint64_t gateAuxBytes = 0;
    uint64_t downAuxBytes = 0;
    const uint64_t e = static_cast<uint64_t>(expertCount);
    const uint64_t h = static_cast<uint64_t>(n / 2);
    MIXED_W2_W4_CHECK(CheckedProduct({static_cast<uint64_t>(k), static_cast<uint64_t>(n)}, gateBase) &&
                          CheckedProduct({h, static_cast<uint64_t>(d)}, downBase),
                      ACLNN_ERR_PARAM_INVALID, "%s: weight size calculation overflow", API_NAME);
    gateBase /= 4;
    downBase /= 4;
    MIXED_W2_W4_CHECK(CheckedProduct({e, static_cast<uint64_t>(k), static_cast<uint64_t>(n) / 32}, gateAuxBytes) &&
                          CheckedProduct({e, h, static_cast<uint64_t>(d) / 32}, downAuxBytes),
                      ACLNN_ERR_PARAM_INVALID, "%s: auxiliary size calculation overflow", API_NAME);
    MIXED_W2_W4_CHECK(static_cast<uint64_t>(gateUpWeightAux->GetViewShape().GetDim(0)) == gateAuxBytes &&
                          static_cast<uint64_t>(downWeightAux->GetViewShape().GetDim(0)) == downAuxBytes,
                      ACLNN_ERR_PARAM_INVALID, "%s: packed auxiliary byte length is inconsistent with E/K/N/D",
                      API_NAME);

    uint64_t minGateWeightBytes = 0;
    uint64_t minDownWeightBytes = 0;
    MIXED_W2_W4_CHECK(CheckedProduct({e, gateBase}, minGateWeightBytes) &&
                          CheckedProduct({e, downBase}, minDownWeightBytes),
                      ACLNN_ERR_PARAM_INVALID, "%s: packed weight size calculation overflow", API_NAME);
    const uint64_t gateWeightBytes = static_cast<uint64_t>(gateUpWeight->GetViewShape().GetDim(0));
    const uint64_t downWeightBytes = static_cast<uint64_t>(downWeight->GetViewShape().GetDim(0));
    MIXED_W2_W4_CHECK(gateWeightBytes >= minGateWeightBytes &&
                          gateWeightBytes - minGateWeightBytes <= minGateWeightBytes &&
                          (gateWeightBytes - minGateWeightBytes) % gateBase == 0,
                      ACLNN_ERR_PARAM_INVALID, "%s: gateUpWeight byte length is not a valid W2/W4 mixture", API_NAME);
    MIXED_W2_W4_CHECK(downWeightBytes >= minDownWeightBytes &&
                          downWeightBytes - minDownWeightBytes <= minDownWeightBytes &&
                          (downWeightBytes - minDownWeightBytes) % downBase == 0,
                      ACLNN_ERR_PARAM_INVALID, "%s: downWeight byte length is not a valid W2/W4 mixture", API_NAME);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckHostGroupList(const aclTensor* x, const aclTensor* groupList)
{
    if (!gert::TensorPlacementUtils::IsOnHost(groupList->GetPlacement()) || groupList->GetData() == nullptr) {
        return ACLNN_SUCCESS;
    }
    const auto* values = static_cast<const int64_t*>(groupList->GetData());
    const int64_t expertCount = groupList->GetViewShape().GetDim(0);
    const int64_t m = x->GetViewShape().GetDim(0);
    int64_t sum = 0;
    for (int64_t index = 0; index < expertCount; ++index) {
        MIXED_W2_W4_CHECK(values[index] >= 0 && values[index] <= m - sum, ACLNN_ERR_PARAM_INVALID,
                          "%s: groupList values must be nonnegative and their sum must not exceed M", API_NAME);
        sum += values[index];
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckHostBitmaps(const aclTensor* gateUpWeight, const aclTensor* downWeight,
                             const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, int64_t expertCount,
                             uint64_t gateBase, uint64_t downBase)
{
    if (!gert::TensorPlacementUtils::IsOnHost(isGateUpWeightW4->GetPlacement()) ||
        !gert::TensorPlacementUtils::IsOnHost(isDownWeightW4->GetPlacement()) ||
        isGateUpWeightW4->GetData() == nullptr || isDownWeightW4->GetData() == nullptr) {
        return ACLNN_SUCCESS;
    }
    const auto* gateBitmap = static_cast<const uint32_t*>(isGateUpWeightW4->GetData());
    const auto* downBitmap = static_cast<const uint32_t*>(isDownWeightW4->GetData());
    const int64_t bitmapWords = (expertCount + 31) / 32;
    if ((expertCount & 31) != 0) {
        const uint32_t validMask = (uint32_t {1} << (expertCount & 31)) - 1U;
        MIXED_W2_W4_CHECK((gateBitmap[bitmapWords - 1] & ~validMask) == 0 &&
                              (downBitmap[bitmapWords - 1] & ~validMask) == 0,
                          ACLNN_ERR_PARAM_INVALID, "%s: unused high bits in route bitmaps must be zero", API_NAME);
    }
    uint64_t gateW4Count = 0;
    uint64_t downW4Count = 0;
    for (int64_t expert = 0; expert < expertCount; ++expert) {
        const bool gateW4 = ((gateBitmap[expert >> 5] >> (expert & 31)) & 1U) != 0;
        const bool downW4 = ((downBitmap[expert >> 5] >> (expert & 31)) & 1U) != 0;
        MIXED_W2_W4_CHECK(!gateW4 || downW4, ACLNN_ERR_PARAM_INVALID,
                          "%s: W4 Gate/Up plus W2 Down is not supported", API_NAME);
        gateW4Count += gateW4;
        downW4Count += downW4;
    }
    uint64_t expectedGateBytes = 0;
    uint64_t expectedDownBytes = 0;
    MIXED_W2_W4_CHECK(
        CheckedProduct({gateBase, static_cast<uint64_t>(expertCount) + gateW4Count}, expectedGateBytes) &&
            CheckedProduct({downBase, static_cast<uint64_t>(expertCount) + downW4Count}, expectedDownBytes),
        ACLNN_ERR_PARAM_INVALID, "%s: host bitmap weight size calculation overflow", API_NAME);
    MIXED_W2_W4_CHECK(static_cast<uint64_t>(gateUpWeight->GetViewShape().GetDim(0)) == expectedGateBytes &&
                          static_cast<uint64_t>(downWeight->GetViewShape().GetDim(0)) == expectedDownBytes,
                      ACLNN_ERR_PARAM_INVALID, "%s: weight byte lengths do not match host route bitmaps", API_NAME);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckHostE8m0(const aclTensor* tensor, const char* name)
{
    if (!gert::TensorPlacementUtils::IsOnHost(tensor->GetPlacement()) || tensor->GetData() == nullptr) {
        return ACLNN_SUCCESS;
    }
    const auto* data = static_cast<const uint8_t*>(tensor->GetData());
    uint64_t elements = 1;
    const auto& shape = tensor->GetViewShape();
    for (size_t index = 0; index < shape.GetDimNum(); ++index) {
        const uint64_t dim = static_cast<uint64_t>(shape.GetDim(index));
        MIXED_W2_W4_CHECK(dim == 0 || elements <= std::numeric_limits<uint64_t>::max() / dim,
                          ACLNN_ERR_PARAM_INVALID, "%s: %s element count overflows uint64_t", API_NAME, name);
        elements *= dim;
    }
    for (uint64_t index = 0; index < elements; ++index) {
        MIXED_W2_W4_CHECK(data[index] != 0xFFU, ACLNN_ERR_PARAM_INVALID,
                          "%s: %s contains invalid E8M0 code 0xFF", API_NAME, name);
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckHostW4AuxE8m0(const aclTensor* aux, const aclTensor* bitmap, int64_t expertCount,
                               uint64_t bytesPerExpert, const char* name)
{
    if (!gert::TensorPlacementUtils::IsOnHost(aux->GetPlacement()) ||
        !gert::TensorPlacementUtils::IsOnHost(bitmap->GetPlacement()) || aux->GetData() == nullptr ||
        bitmap->GetData() == nullptr) {
        return ACLNN_SUCCESS;
    }
    const auto* data = static_cast<const uint8_t*>(aux->GetData());
    const auto* route = static_cast<const uint32_t*>(bitmap->GetData());
    for (int64_t expert = 0; expert < expertCount; ++expert) {
        if (((route[expert >> 5] >> (expert & 31)) & 1U) == 0) {
            continue;
        }
        const uint64_t begin = static_cast<uint64_t>(expert) * bytesPerExpert;
        for (uint64_t offset = 0; offset < bytesPerExpert; ++offset) {
            MIXED_W2_W4_CHECK(data[begin + offset] != 0xFFU, ACLNN_ERR_PARAM_INVALID,
                              "%s: %s W4 expert %ld contains invalid E8M0 code 0xFF", API_NAME, name, expert);
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckHostNormScale(const aclTensor* tensor, const char* name)
{
    if (!gert::TensorPlacementUtils::IsOnHost(tensor->GetPlacement()) || tensor->GetData() == nullptr) {
        return ACLNN_SUCCESS;
    }
    const auto* data = static_cast<const uint64_t*>(tensor->GetData());
    const auto& shape = tensor->GetViewShape();
    uint64_t elements = 0;
    MIXED_W2_W4_CHECK(CheckedProduct({static_cast<uint64_t>(shape.GetDim(0)),
                                      static_cast<uint64_t>(shape.GetDim(1))},
                                     elements),
                      ACLNN_ERR_PARAM_INVALID, "%s: %s element count overflows uint64_t", API_NAME, name);
    for (uint64_t index = 0; index < elements; ++index) {
        const uint64_t packed = data[index];
        const uint32_t bits = static_cast<uint32_t>(packed);
        const bool finite = (bits & 0x7F800000U) != 0x7F800000U;
        MIXED_W2_W4_CHECK((packed >> 32) == 0 && (bits & 0x1FFFU) == 0 && finite,
                          ACLNN_ERR_PARAM_INVALID, "%s: %s contains an invalid packed FP32 scale", API_NAME, name);
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckParams(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightAux,
    const aclTensor* gateUpNormScale, const aclTensor* downWeight, const aclTensor* downWeightAux,
    const aclTensor* downNormScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, int64_t swigluVariant, const aclTensor* output, const aclTensor* intermediateScale)
{
    CHECK_RET(CheckDtypes(x, gateUpWeight, gateUpWeightAux, gateUpNormScale, downWeight, downWeightAux,
                          downNormScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, output, intermediateScale) ==
                  ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckRanks(x, gateUpWeight, gateUpWeightAux, gateUpNormScale, downWeight, downWeightAux,
                         downNormScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, output, intermediateScale) ==
                  ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapes(x, gateUpWeight, gateUpWeightAux, gateUpNormScale, downWeight, downWeightAux,
                          downNormScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, output, intermediateScale) ==
                  ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    MIXED_W2_W4_CHECK(swigluVariant >= 0 && swigluVariant <= 2, ACLNN_ERR_PARAM_INVALID,
                      "%s: swigluVariant must be 0, 1 or 2", API_NAME);
    MIXED_W2_W4_CHECK(op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510, ACLNN_ERR_PARAM_INVALID,
                      "%s: only Ascend 950 is supported", API_NAME);
    CHECK_RET(CheckHostGroupList(x, groupList) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    const uint64_t k = static_cast<uint64_t>(x->GetViewShape().GetDim(1));
    const uint64_t n = static_cast<uint64_t>(gateUpNormScale->GetViewShape().GetDim(1));
    const uint64_t d = static_cast<uint64_t>(downNormScale->GetViewShape().GetDim(1));
    uint64_t gateBase = 0;
    uint64_t downBase = 0;
    MIXED_W2_W4_CHECK(CheckedProduct({k, n}, gateBase) && CheckedProduct({n / 2, d}, downBase),
                      ACLNN_ERR_PARAM_INVALID, "%s: host bitmap weight size calculation overflow", API_NAME);
    gateBase /= 4;
    downBase /= 4;
    CHECK_RET(CheckHostBitmaps(gateUpWeight, downWeight, isGateUpWeightW4, isDownWeightW4,
                               groupList->GetViewShape().GetDim(0), gateBase, downBase) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckHostE8m0(xScale, "xScale") == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckHostW4AuxE8m0(gateUpWeightAux, isGateUpWeightW4, groupList->GetViewShape().GetDim(0),
                                 gateBase / 8, "gateUpWeightAux") == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckHostW4AuxE8m0(downWeightAux, isDownWeightW4, groupList->GetViewShape().GetDim(0), downBase / 8,
                                 "downWeightAux") == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckHostNormScale(gateUpNormScale, "gateUpNormScale") == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckHostNormScale(downNormScale, "downNormScale") == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightAux,
    const aclTensor* gateUpNormScale, const aclTensor* downWeight, const aclTensor* downWeightAux,
    const aclTensor* downNormScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, int64_t swigluVariant, aclTensor* output, aclTensor* intermediateScale,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    aclnnStatus status = CheckRequiredInputs(x, gateUpWeight, gateUpWeightAux, gateUpNormScale, downWeight,
                                             downWeightAux, downNormScale, xScale, groupList, isGateUpWeightW4,
                                             isDownWeightW4, output, intermediateScale);
    if (status != ACLNN_SUCCESS) {
        return status;
    }

    L2_DFX_PHASE_1(aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz,
                   DFX_IN(x, gateUpWeight, gateUpWeightAux, gateUpNormScale, downWeight, downWeightAux,
                          downNormScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, swigluVariant),
                   DFX_OUT(output, intermediateScale));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    CHECK_RET(CheckParams(x, gateUpWeight, gateUpWeightAux, gateUpNormScale, downWeight, downWeightAux,
                          downNormScale, xScale, groupList, isGateUpWeightW4, isDownWeightW4, swigluVariant,
                          output, intermediateScale) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_INVALID);

    aclTensor* result = l0op::MixedW2W4GroupedMatmulSwigluQuantDownWeightNz(
        x, gateUpWeight, gateUpWeightAux, gateUpNormScale, downWeight, downWeightAux, downNormScale, xScale,
        groupList, isGateUpWeightW4, isDownWeightW4, swigluVariant, output, intermediateScale, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz(void* workspace, uint64_t workspaceSize,
                                                               aclOpExecutor* executor, aclrtStream stream)
{
    MIXED_W2_W4_CHECK(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR, "%s: executor must not be nullptr",
                      EXECUTE_API_NAME);
    MIXED_W2_W4_CHECK(workspaceSize == 0 || workspace != nullptr, ACLNN_ERR_PARAM_NULLPTR,
                      "%s: workspace must not be nullptr when workspaceSize is nonzero", EXECUTE_API_NAME);
    L2_DFX_PHASE_2(aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz);
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "failed to launch MixedW2W4GroupedMatmulSwigluQuantDownWeightNz");
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif

#undef MIXED_W2_W4_CHECK
