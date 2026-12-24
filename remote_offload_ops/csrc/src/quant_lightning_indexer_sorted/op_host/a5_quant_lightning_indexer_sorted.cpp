#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include "../op_kernel/a5_quant_lightning_indexer_sorted_tiling.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
enum InputIndex : size_t {
    QUERY = 0,
    KEY,
    WEIGHTS,
    QUERY_DEQUANT_SCALE,
    KEY_DEQUANT_SCALE,
    ACTUAL_SEQ_LENGTHS_QUERY,
    ACTUAL_SEQ_LENGTHS_KEY,
    BLOCK_TABLE,
};

constexpr int64_t QUERY_COUNT = 4;
constexpr int64_t BLOCK_SIZE = 128;
constexpr int64_t HEADS = 32;
constexpr int64_t HEAD_DIM = 128;
constexpr int64_t SPARSE_COUNT = 2048;
constexpr int64_t MAX_SOURCE_CAPACITY = 1 << 18;

bool IsShape(
    const gert::Shape &shape, std::initializer_list<int64_t> dimensions)
{
    if (shape.GetDimNum() != dimensions.size()) {
        return false;
    }
    size_t index = 0;
    for (const int64_t expected : dimensions) {
        if (expected >= 0 && shape.GetDim(index) != expected) {
            return false;
        }
        ++index;
    }
    return true;
}
} // namespace

namespace optiling {
static ge::graphStatus TilingA5QuantLightningIndexerSorted(
    gert::TilingContext *context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t index = QUERY; index <= BLOCK_TABLE; ++index) {
        if (context->GetInputShape(index) == nullptr ||
            context->GetInputDesc(index) == nullptr) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto dtype = [context](size_t index) {
        return context->GetInputDesc(index)->GetDataType();
    };
    if (dtype(QUERY) != ge::DT_FLOAT8_E4M3FN ||
        dtype(KEY) != ge::DT_FLOAT8_E4M3FN ||
        dtype(WEIGHTS) != ge::DT_BF16 ||
        dtype(QUERY_DEQUANT_SCALE) != ge::DT_FLOAT ||
        dtype(KEY_DEQUANT_SCALE) != ge::DT_FLOAT ||
        dtype(ACTUAL_SEQ_LENGTHS_QUERY) != ge::DT_INT32 ||
        dtype(ACTUAL_SEQ_LENGTHS_KEY) != ge::DT_INT32 ||
        dtype(BLOCK_TABLE) != ge::DT_INT32) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape query =
        context->GetInputShape(QUERY)->GetStorageShape();
    const gert::Shape key =
        context->GetInputShape(KEY)->GetStorageShape();
    const gert::Shape weights =
        context->GetInputShape(WEIGHTS)->GetStorageShape();
    const gert::Shape queryScale =
        context->GetInputShape(QUERY_DEQUANT_SCALE)->GetStorageShape();
    const gert::Shape keyScale =
        context->GetInputShape(KEY_DEQUANT_SCALE)->GetStorageShape();
    const gert::Shape actualQ = context->GetInputShape(
        ACTUAL_SEQ_LENGTHS_QUERY)->GetStorageShape();
    const gert::Shape actualK = context->GetInputShape(
        ACTUAL_SEQ_LENGTHS_KEY)->GetStorageShape();
    const gert::Shape blockTable =
        context->GetInputShape(BLOCK_TABLE)->GetStorageShape();
    if (!IsShape(query, {-1, HEADS, HEAD_DIM}) ||
        !IsShape(key, {-1, BLOCK_SIZE, 1, HEAD_DIM}) ||
        !IsShape(weights, {-1, HEADS}) ||
        !IsShape(queryScale, {-1, HEADS}) ||
        !IsShape(keyScale, {-1, BLOCK_SIZE, 1}) ||
        !IsShape(actualQ, {-1}) || !IsShape(actualK, {-1}) ||
        !IsShape(blockTable, {-1, -1})) {
        return ge::GRAPH_FAILED;
    }

    const int64_t packedQueries = query.GetDim(0);
    const int64_t batch = actualQ.GetDim(0);
    const int64_t maxBlocks = blockTable.GetDim(1);
    const int64_t sourceCapacity = maxBlocks * BLOCK_SIZE;
    if (batch <= 0 || packedQueries != batch * QUERY_COUNT ||
        actualK.GetDim(0) != batch || blockTable.GetDim(0) != batch ||
        weights.GetDim(0) != packedQueries ||
        queryScale.GetDim(0) != packedQueries || key.GetDim(0) <= 0 ||
        keyScale.GetDim(0) != key.GetDim(0) || maxBlocks <= 0 ||
        sourceCapacity < SPARSE_COUNT ||
        sourceCapacity > MAX_SOURCE_CAPACITY) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t aicCount = platform.GetCoreNumAic();
    const uint32_t aivCount = platform.GetCoreNumAiv();
    if (aicCount == 0U || aivCount < 2U) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t blockDim = platform.CalcTschBlockDim(
        aivCount, aicCount, aivCount);
    auto *tiling = context->GetTilingData<
        A5QuantLightningIndexerSortedTilingData>();
    if (tiling == nullptr || context->GetWorkspaceSizes(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->bSize = static_cast<uint32_t>(batch);
    tiling->tSize = static_cast<uint32_t>(packedQueries);
    tiling->n2Size = 1U;
    tiling->gSize = HEADS;
    tiling->s1Size = 0U;
    tiling->s2Size = static_cast<uint32_t>(sourceCapacity);
    tiling->sparseCount = SPARSE_COUNT;
    tiling->keyStride0 = BLOCK_SIZE * HEAD_DIM;
    tiling->keyDequantScaleStride0 = BLOCK_SIZE;
    tiling->usedCoreNum = blockDim;
    tiling->blockSize = BLOCK_SIZE;
    tiling->maxBlockNumPerBatch = static_cast<uint32_t>(maxBlocks);
    tiling->sparseMode = 3U;
    const uint64_t scoreWorkspace = static_cast<uint64_t>(QUERY_COUNT) *
        sourceCapacity * sizeof(uint16_t) * aicCount;
    context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize() +
        scoreWorkspace;
    context->SetBlockDim(blockDim);
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferA5QuantLightningIndexerSortedShape(
    gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetInputShape(QUERY) == nullptr ||
        context->GetOutputShape(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = gert::Shape({
        context->GetInputShape(QUERY)->GetDim(0), 1, SPARSE_COUNT});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferA5QuantLightningIndexerSortedDataType(
    gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

class A5QuantLightningIndexerSorted : public OpDef {
public:
    explicit A5QuantLightningIndexerSorted(const char *name) : OpDef(name)
    {
        const std::vector<ge::Format> formats = {ge::FORMAT_ND};
        const std::vector<ge::DataType> ints = {ge::DT_INT32};
        this->Input("query").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN}).Format(formats);
        this->Input("key").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN}).Format(formats);
        this->Input("weights").ParamType(REQUIRED)
            .DataType({ge::DT_BF16}).Format(formats);
        this->Input("query_dequant_scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT}).Format(formats);
        this->Input("key_dequant_scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT}).Format(formats);
        this->Input("actual_seq_lengths_query").ParamType(REQUIRED)
            .DataType(ints).Format(formats);
        this->Input("actual_seq_lengths_key").ParamType(REQUIRED)
            .DataType(ints).Format(formats);
        this->Input("block_table").ParamType(REQUIRED)
            .DataType(ints).Format(formats);
        this->Output("sorted_indices").ParamType(REQUIRED)
            .DataType(ints).Format(formats);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore()
            .SetTiling(optiling::TilingA5QuantLightningIndexerSorted)
            .AddConfig("ascend950", config);
    }
};
OP_ADD(A5QuantLightningIndexerSorted);

IMPL_OP_INFERSHAPE(A5QuantLightningIndexerSorted)
    .InferShape(InferA5QuantLightningIndexerSortedShape)
    .InferDataType(InferA5QuantLightningIndexerSortedDataType);
} // namespace ops
