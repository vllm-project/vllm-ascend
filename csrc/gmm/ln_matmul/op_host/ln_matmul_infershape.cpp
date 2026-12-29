// SPDX-License-Identifier: Apache-2.0
/*!
 * \file ln_matmul_infershape.cpp
 * \brief LNMatmul 的 shape / dtype 推导
 *
 * 输出 y 形状为 [M, N], 其中 M 来自 x 的行, K = x 最后一维, N = weight 的相应维。
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t IN_X = 0;
constexpr size_t IN_WEIGHT = 1;
constexpr size_t IN_BIAS = 2;
constexpr size_t IN_GAMMA = 3;
constexpr size_t IN_BETA = 4;
constexpr size_t OUT_Y = 0;
constexpr size_t ATTR_TRANSPOSE_WEIGHT = 0;
}  // namespace

static ge::graphStatus InferShapeLNMatmul(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShapeLNMatmul");

    const gert::Shape* xShape = context->GetInputShape(IN_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* wShape = context->GetInputShape(IN_WEIGHT);
    OP_CHECK_NULL_WITH_CONTEXT(context, wShape);
    gert::Shape* yShape = context->GetOutputShape(OUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    const auto attrs = context->GetAttrs();
    const bool* transW = (attrs == nullptr) ? nullptr : attrs->GetAttrPointer<bool>(ATTR_TRANSPOSE_WEIGHT);
    const bool transposeWeight = (transW == nullptr) ? false : *transW;

    const size_t xDimNum = xShape->GetDimNum();
    const size_t wDimNum = wShape->GetDimNum();
    OP_CHECK_IF(xDimNum < 2 || wDimNum != 2,
        OP_LOGE(context, "LNMatmul: x dim must be >=2 and weight dim must be 2, got x=%zu w=%zu",
                xDimNum, wDimNum),
        return ge::GRAPH_FAILED);

    const int64_t k = xShape->GetDim(xDimNum - 1);
    const int64_t n = transposeWeight ? wShape->GetDim(0) : wShape->GetDim(1);
    const int64_t wK = transposeWeight ? wShape->GetDim(1) : wShape->GetDim(0);
    OP_CHECK_IF(wK != k,
        OP_LOGE(context, "LNMatmul: K mismatch x.K=%ld weight.K=%ld", k, wK),
        return ge::GRAPH_FAILED);

    // y 与 x 同 rank, 最后一维替换为 N, 其余沿用 x
    yShape->SetDimNum(xDimNum);
    for (size_t i = 0; i + 1 < xDimNum; i++) {
        yShape->SetDim(i, xShape->GetDim(i));
    }
    yShape->SetDim(xDimNum - 1, n);

    OP_LOGD(context->GetNodeName(), "End InferShapeLNMatmul");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLNMatmul(gert::InferDataTypeContext* context)
{
    const ge::DataType dtype = context->GetInputDataType(IN_X);
    context->SetOutputDataType(OUT_Y, dtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LNMatmul)
    .InferShape(InferShapeLNMatmul)
    .InferDataType(InferDataTypeLNMatmul);
}  // namespace ops
