// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/mla_prolog_qc_qr_split_serial_const.h"

using namespace gert;

namespace ops {
using namespace MlaPrologQcQrSplitSerial;
constexpr size_t QC_RANK = 3;

static ge::graphStatus InferShapeMlaPrologQcQrSplitSerial(InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto input = context->GetInputShape(INPUT_MM_UQ_QR);
    auto qc = context->GetOutputShape(OUTPUT_QC);
    auto qr = context->GetOutputShape(OUTPUT_QUERY_ROPE);
    auto attrs = context->GetAttrs();
    if (input == nullptr || qc == nullptr || qr == nullptr || attrs == nullptr || input->GetDimNum() < 2) {
        return ge::GRAPH_FAILED;
    }
    const auto numHeads = attrs->GetAttrPointer<int64_t>(ATTR_NUM_HEADS);
    const auto dimHead = attrs->GetAttrPointer<int64_t>(ATTR_DIM_HEAD);
    const auto dimRope = attrs->GetAttrPointer<int64_t>(ATTR_DIM_ROPE);
    if (numHeads == nullptr || dimHead == nullptr || dimRope == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const size_t rank = input->GetDimNum();
    qc->SetDimNum(QC_RANK);
    qr->SetDimNum(rank + 1);
    int64_t totalTokens = 1;
    for (size_t i = 0; i + 1 < rank; ++i) {
        const int64_t dim = input->GetDim(i);
        qr->SetDim(i, dim);
        if (dim < 0) {
            totalTokens = -1;
        } else if (totalTokens >= 0) {
            totalTokens *= dim;
        }
    }
    qc->SetDim(0, *numHeads);
    qc->SetDim(1, totalTokens);
    qc->SetDim(2, *dimHead);
    qr->SetDim(rank - 1, *numHeads);
    qr->SetDim(rank, *dimRope);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMlaPrologQcQrSplitSerial(InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_QC, ge::DT_BF16);
    context->SetOutputDataType(OUTPUT_QUERY_ROPE, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlaPrologQcQrSplitSerial)
    .InferShape(InferShapeMlaPrologQcQrSplitSerial)
    .InferDataType(InferDataTypeMlaPrologQcQrSplitSerial);
} // namespace ops
