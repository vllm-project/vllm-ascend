#include "qlih_shapes.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
ge::graphStatus InferHitShape(gert::InferShapeContext *context)
{
    using namespace qlih;
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto *query = context->GetInputShape(QUERY);
    const auto *table = context->GetInputShape(INDEX_TABLE);
    const auto *pool = context->GetInputShape(FORWARD);
    const auto *bitmap = context->GetInputShape(USED_BITMAP);
    if (!query || !table || !pool || !bitmap || query->GetDimNum() != 3 ||
        table->GetDimNum() != 2 || pool->GetDimNum() != 2 || bitmap->GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
        if (context->GetOutputShape(i) == nullptr) return ge::GRAPH_FAILED;
    }
    const int64_t b = table->GetDim(0);
    const int64_t t = query->GetDim(0);
    *context->GetOutputShape(BITMAP_OUT) = *bitmap;
    *context->GetOutputShape(SCORE_KEYS) = gert::Shape({b, MAX_ROUTES, pool->GetDim(1)});
    *context->GetOutputShape(SNAPSHOT) = gert::Shape({b, 8});
    *context->GetOutputShape(TOPK_SRC) = gert::Shape({t, 1, TOPK});
    *context->GetOutputShape(TOPK_DST) = gert::Shape({t, 1, TOPK});
    *context->GetOutputShape(TOPK_COUNTS) = gert::Shape({t});
    *context->GetOutputShape(MISS_SRC) = gert::Shape({b, MAX_PLAN});
    *context->GetOutputShape(MISS_DST) = gert::Shape({b, MAX_PLAN});
    *context->GetOutputShape(MISS_COUNTS) = gert::Shape({b});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferHitDtype(gert::InferDataTypeContext *context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < qlih::OUTPUT_COUNT; ++i)
        context->SetOutputDataType(i, i == qlih::SCORE_KEYS ? ge::DT_UINT16 : ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(HisparseFusedQuantLightningIndexerHit)
    .InferShape(InferHitShape)
    .InferDataType(InferHitDtype);
} // namespace ops
