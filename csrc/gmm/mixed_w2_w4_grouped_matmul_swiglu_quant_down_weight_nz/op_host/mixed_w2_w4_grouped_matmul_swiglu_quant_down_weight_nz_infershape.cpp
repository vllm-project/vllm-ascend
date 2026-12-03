/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_infershape.cpp
 * \brief Infer the final [M, D] output and validate the packed input shapes.
 */

#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace ops {
namespace {
constexpr size_t X_INDEX = 0;
constexpr size_t GATE_UP_WEIGHT_INDEX = 1;
constexpr size_t GATE_UP_WEIGHT_AUX_INDEX = 2;
constexpr size_t GATE_UP_NORM_SCALE_INDEX = 3;
constexpr size_t DOWN_WEIGHT_INDEX = 4;
constexpr size_t DOWN_WEIGHT_AUX_INDEX = 5;
constexpr size_t DOWN_NORM_SCALE_INDEX = 6;
constexpr size_t X_SCALE_INDEX = 7;
constexpr size_t GROUP_LIST_INDEX = 8;
constexpr size_t IS_GATE_UP_WEIGHT_W4_INDEX = 9;
constexpr size_t IS_DOWN_WEIGHT_W4_INDEX = 10;
constexpr size_t INPUT_COUNT = 11;
constexpr size_t OUTPUT_INDEX = 0;
constexpr int64_t UNKNOWN_DIM = -1;
constexpr int64_t K_ALIGNMENT = 64;
constexpr int64_t N_ALIGNMENT = 128;
constexpr int64_t D_ALIGNMENT = 32;
constexpr int64_t MX_GROUP_SIZE = 32;
constexpr int64_t BITMAP_WORD_BITS = 32;

struct InputSpec {
    const char* name;
    size_t rank;
    ge::DataType dtype;
};

// The order matches the eleven REQUIRED inputs in the operator definition.
constexpr std::array<InputSpec, INPUT_COUNT> INPUT_SPECS {{
    {"x", 2, ge::DT_FLOAT8_E4M3FN},
    {"gate_up_weight", 1, ge::DT_UINT8},
    {"gate_up_weight_aux", 1, ge::DT_UINT8},
    {"gate_up_norm_scale", 2, ge::DT_UINT64},
    {"down_weight", 1, ge::DT_UINT8},
    {"down_weight_aux", 1, ge::DT_UINT8},
    {"down_norm_scale", 2, ge::DT_UINT64},
    {"x_scale", 3, ge::DT_FLOAT8_E8M0},
    {"group_list", 1, ge::DT_INT64},
    {"is_gate_up_weight_w4", 1, ge::DT_UINT32},
    {"is_down_weight_w4", 1, ge::DT_UINT32},
}};

ge::graphStatus GetInputShapes(
    gert::InferShapeContext* context, std::array<const gert::Shape*, INPUT_COUNT>& shapes)
{
    for (size_t inputIndex = 0; inputIndex < INPUT_COUNT; ++inputIndex) {
        const auto& spec = INPUT_SPECS[inputIndex];
        shapes[inputIndex] = context->GetInputShape(inputIndex);
        OP_CHECK_NULL_WITH_CONTEXT(context, shapes[inputIndex]);
        OP_CHECK_IF(shapes[inputIndex]->GetDimNum() != spec.rank,
                    OP_LOGE(context->GetNodeName(), "%s must have rank %zu, but got %zu.",
                            spec.name, spec.rank, shapes[inputIndex]->GetDimNum()),
                    return ge::GRAPH_FAILED);
        for (size_t axis = 0; axis < spec.rank; ++axis) {
            const int64_t dim = shapes[inputIndex]->GetDim(axis);
            OP_CHECK_IF(dim != UNKNOWN_DIM && dim <= 0,
                        OP_LOGE(context->GetNodeName(), "%s dimension %zu must be positive or -1, but got %ld.",
                                spec.name, axis, dim),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

bool MergeDim(gert::InferShapeContext* context, int64_t value, const char* name, int64_t& merged)
{
    OP_CHECK_IF(merged != UNKNOWN_DIM && value != UNKNOWN_DIM && merged != value,
                OP_LOGE(context->GetNodeName(), "Inconsistent %s dimensions, got %ld and %ld.",
                        name, merged, value), return false);
    if (value != UNKNOWN_DIM) {
        merged = value;
    }
    return true;
}

bool CheckAlignedDim(gert::InferShapeContext* context, int64_t value, int64_t alignment, const char* name)
{
    OP_CHECK_IF(value != UNKNOWN_DIM && value % alignment != 0,
                OP_LOGE(context->GetNodeName(), "%s must be a multiple of %ld, but got %ld.",
                        name, alignment, value), return false);
    return true;
}

bool CheckedShapeProduct(
    gert::InferShapeContext* context, std::initializer_list<int64_t> factors, const char* name, int64_t& product)
{
    product = 1;
    for (int64_t factor : factors) {
        if (factor == UNKNOWN_DIM) {
            product = UNKNOWN_DIM;
            return true;
        }
        OP_CHECK_IF(product > std::numeric_limits<int64_t>::max() / factor,
                    OP_LOGE(context->GetNodeName(), "%s size calculation exceeds INT64_MAX.", name), return false);
        product *= factor;
    }
    return true;
}

bool CheckPackedWeight(gert::InferShapeContext* context, const gert::Shape& shape,
                       int64_t experts, int64_t w2ExpertBytes, const char* name)
{
    int64_t allW2Bytes = UNKNOWN_DIM;
    if (!CheckedShapeProduct(context, {experts, w2ExpertBytes}, name, allW2Bytes)) {
        return false;
    }
    const int64_t weightBytes = shape.GetDim(0);
    if (weightBytes == UNKNOWN_DIM || allW2Bytes == UNKNOWN_DIM) {
        return true;
    }
    // Replacing one W2 expert by W4 adds exactly one w2ExpertBytes segment.
    // Subtractions avoid overflowing when comparing with twice allW2Bytes.
    OP_CHECK_IF(weightBytes < allW2Bytes || weightBytes - allW2Bytes > allW2Bytes ||
                    (weightBytes - allW2Bytes) % w2ExpertBytes != 0,
                OP_LOGE(context->GetNodeName(), "%s byte length is inconsistent with E/K/N/D.", name), return false);
    return true;
}

bool CheckWeightShapes(gert::InferShapeContext* context,
                       const std::array<const gert::Shape*, INPUT_COUNT>& shapes,
                       int64_t experts, int64_t k, int64_t n, int64_t d)
{
    const int64_t kDiv4 = k == UNKNOWN_DIM ? UNKNOWN_DIM : k / 4;
    const int64_t nDiv8 = n == UNKNOWN_DIM ? UNKNOWN_DIM : n / 8;
    const int64_t kGroups = k == UNKNOWN_DIM ? UNKNOWN_DIM : k / MX_GROUP_SIZE;
    const int64_t hiddenGroups = n == UNKNOWN_DIM ? UNKNOWN_DIM : n / (2 * MX_GROUP_SIZE);
    int64_t gateW2Bytes = UNKNOWN_DIM;
    int64_t downW2Bytes = UNKNOWN_DIM;
    int64_t gateAuxBytes = UNKNOWN_DIM;
    int64_t downAuxBytes = UNKNOWN_DIM;
    if (!CheckedShapeProduct(context, {kDiv4, n}, "gate_up_weight", gateW2Bytes) ||
        !CheckedShapeProduct(context, {nDiv8, d}, "down_weight", downW2Bytes) ||
        !CheckedShapeProduct(context, {experts, n, kGroups}, "gate_up_weight_aux", gateAuxBytes) ||
        !CheckedShapeProduct(context, {experts, d, hiddenGroups}, "down_weight_aux", downAuxBytes)) {
        return false;
    }
    return CheckPackedWeight(context, *shapes[GATE_UP_WEIGHT_INDEX], experts, gateW2Bytes, "gate_up_weight") &&
        CheckPackedWeight(context, *shapes[DOWN_WEIGHT_INDEX], experts, downW2Bytes, "down_weight") &&
        MergeDim(context, shapes[GATE_UP_WEIGHT_AUX_INDEX]->GetDim(0), "gate_up_weight_aux length", gateAuxBytes) &&
        MergeDim(context, shapes[DOWN_WEIGHT_AUX_INDEX]->GetDim(0), "down_weight_aux length", downAuxBytes);
}

ge::graphStatus InferShape4MixedW2W4GroupedMatmulSwigluQuantDownWeightNz(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    gert::Shape* outputShape = context->GetOutputShape(OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    std::array<const gert::Shape*, INPUT_COUNT> shapes {};
    if (GetInputShapes(context, shapes) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // x [M,K], Gate/Up norm [E,N], Down norm [E,D], group_list [E].
    // H=N/2 is the internal SwiGLU width; the final output width is D.
    int64_t m = shapes[X_INDEX]->GetDim(0);
    int64_t k = shapes[X_INDEX]->GetDim(1);
    int64_t experts = shapes[GROUP_LIST_INDEX]->GetDim(0);
    const int64_t n = shapes[GATE_UP_NORM_SCALE_INDEX]->GetDim(1);
    const int64_t d = shapes[DOWN_NORM_SCALE_INDEX]->GetDim(1);
    int64_t kFromScale = UNKNOWN_DIM;
    if (!MergeDim(context, shapes[X_SCALE_INDEX]->GetDim(0), "M", m) ||
        !MergeDim(context, shapes[GATE_UP_NORM_SCALE_INDEX]->GetDim(0), "E", experts) ||
        !MergeDim(context, shapes[DOWN_NORM_SCALE_INDEX]->GetDim(0), "E", experts) ||
        !CheckedShapeProduct(context, {shapes[X_SCALE_INDEX]->GetDim(1), K_ALIGNMENT}, "x_scale K", kFromScale) ||
        !MergeDim(context, kFromScale, "K", k) ||
        !CheckAlignedDim(context, k, K_ALIGNMENT, "K") ||
        !CheckAlignedDim(context, n, N_ALIGNMENT, "N") ||
        !CheckAlignedDim(context, d, D_ALIGNMENT, "D")) {
        return ge::GRAPH_FAILED;
    }

    int64_t scalePairs = 2;
    if (!MergeDim(context, shapes[X_SCALE_INDEX]->GetDim(2), "x_scale last axis", scalePairs)) {
        return ge::GRAPH_FAILED;
    }
    // x_scale [M,K/64,2]; each bitmap has ceil(E/32) UINT32 elements.
    int64_t bitmapWords = experts == UNKNOWN_DIM ? UNKNOWN_DIM :
        experts / BITMAP_WORD_BITS + static_cast<int64_t>(experts % BITMAP_WORD_BITS != 0);
    if (!MergeDim(context, shapes[IS_GATE_UP_WEIGHT_W4_INDEX]->GetDim(0), "W4 bitmap length", bitmapWords) ||
        !MergeDim(context, shapes[IS_DOWN_WEIGHT_W4_INDEX]->GetDim(0), "W4 bitmap length", bitmapWords) ||
        !CheckWeightShapes(context, shapes, experts, k, n, d)) {
        return ge::GRAPH_FAILED;
    }

    // Unknown dimensions remain -1 until an associated input resolves them.
    // E=8, x=[8,4096], Down norm=[8,4096] gives output=[8,4096].
    outputShape->SetDimNum(2);
    outputShape->SetDim(0, m);
    outputShape->SetDim(1, d);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4MixedW2W4GroupedMatmulSwigluQuantDownWeightNz(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    for (size_t inputIndex = 0; inputIndex < INPUT_COUNT; ++inputIndex) {
        const auto& spec = INPUT_SPECS[inputIndex];
        const ge::DataType dtype = context->GetInputDataType(inputIndex);
        OP_CHECK_IF(dtype != spec.dtype,
                    OP_LOGE(context->GetNodeName(), "%s dtype must be %s, but got %s.", spec.name,
                            ge::TypeUtils::DataTypeToSerialString(spec.dtype).c_str(),
                            ge::TypeUtils::DataTypeToSerialString(dtype).c_str()),
                    return ge::GRAPH_FAILED);
    }
    return context->SetOutputDataType(OUTPUT_INDEX, ge::DT_BF16);
}
} // namespace

IMPL_OP_INFERSHAPE(MixedW2W4GroupedMatmulSwigluQuantDownWeightNz)
    .InferShape(InferShape4MixedW2W4GroupedMatmulSwigluQuantDownWeightNz)
    .InferDataType(InferDataType4MixedW2W4GroupedMatmulSwigluQuantDownWeightNz);
} // namespace ops
