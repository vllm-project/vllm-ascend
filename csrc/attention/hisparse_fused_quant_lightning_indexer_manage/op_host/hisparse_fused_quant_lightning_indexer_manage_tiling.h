/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_TILING_H_
#define HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_TILING_H_

#include "error/ops_error.h"
#include "exe_graph/runtime/tiling_context.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace optiling {

struct MtpC8RequiredParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::StorageShape *shape;
};

struct MtpC8TensorParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::StorageShape *shape;
};

constexpr uint32_t WEIGHTS_INDEX = 0;
constexpr uint32_t QUERY_DEQUANT_SCALE_INDEX = 1;
constexpr uint32_t QUERY_INDEX = 2;
constexpr uint32_t KEY_DEQUANT_SCALE_INDEX = 3;
constexpr uint32_t KEY_INDEX = 4;
constexpr uint32_t BLOCK_TABLE_INDEX = 5;
constexpr uint32_t RESIDENT_TABLE_INDEX = 6;
constexpr uint32_t HOT_TABLE_INDEX = 7;
constexpr uint32_t ACTUAL_SEQ_Q_INDEX = 8;
constexpr uint32_t ACTUAL_SEQ_K_INDEX = 9;
constexpr uint32_t VALID_ROWS_INDEX = 10;
constexpr uint32_t FIRST_FILL_INDEX = 11;
constexpr uint32_t REQ_POOL_ENTRIES_INDEX = 12;
constexpr uint32_t CACHE_SLOTS_INDEX = 13;
constexpr uint32_t TOPK_INDEX = 0;
constexpr uint32_t TOPK_SLOTS_INDEX = 1;
constexpr uint32_t MISS_COUNT_INDEX = 2;
constexpr uint32_t CACHE_SLOTS_OUT_INDEX = 3;

constexpr uint32_t DIM_IDX_ONE = 1;
constexpr uint32_t DIM_IDX_TWO = 2;
constexpr uint32_t DIM_IDX_THREE = 3;
constexpr uint32_t DIM_NUM_ONE = 1;
constexpr uint32_t DIM_NUM_TWO = 2;
constexpr uint32_t DIM_NUM_THREE = 3;
constexpr uint32_t DIM_NUM_FOUR = 4;

constexpr uint32_t DECODE_N2 = 1;
constexpr uint32_t DECODE_HEAD_DIM = 128;
constexpr uint32_t DECODE_SPARSE_COUNT = 2048;
constexpr uint32_t DECODE_OUTPUT_CAPACITY = 2048;

BEGIN_TILING_DATA_DEF(HisparseFusedQuantLightningIndexerManageTilingData)
TILING_DATA_FIELD_DEF(uint32_t, bSize)
TILING_DATA_FIELD_DEF(uint32_t, tSize)
TILING_DATA_FIELD_DEF(uint32_t, s2Size)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint32_t, blockSize)
TILING_DATA_FIELD_DEF(uint32_t, maxBlockNumPerBatch)
TILING_DATA_FIELD_DEF(uint32_t, poolSize)
TILING_DATA_FIELD_DEF(uint32_t, n1Size)
TILING_DATA_FIELD_DEF(uint32_t, cacheSlotsSize)
TILING_DATA_FIELD_DEF(uint32_t, scheduleMode)
TILING_DATA_FIELD_DEF(uint32_t, kvBlockSize)
TILING_DATA_FIELD_DEF(int32_t, nullBlock)
TILING_DATA_FIELD_DEF(uint32_t, residentBlocks)
TILING_DATA_FIELD_DEF(uint32_t, hotBlocks)
TILING_DATA_FIELD_DEF(uint32_t, keyStride)
TILING_DATA_FIELD_DEF(uint32_t, scaleStride)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(HisparseFusedQuantLightningIndexerManage, HisparseFusedQuantLightningIndexerManageTilingData)

struct HisparseFusedQuantLightningIndexerManageCompileInfo {};

struct HisparseFusedQuantLightningIndexerManageParaInfo {
    MtpC8RequiredParaInfo query = {nullptr, nullptr};
    MtpC8RequiredParaInfo key = {nullptr, nullptr};
    MtpC8RequiredParaInfo weights = {nullptr, nullptr};
    MtpC8TensorParaInfo reqPoolEntries = {nullptr, nullptr};
    MtpC8RequiredParaInfo cacheSlots = {nullptr, nullptr};
    MtpC8TensorParaInfo blockTable = {nullptr, nullptr};
    MtpC8RequiredParaInfo topkIndexOut = {nullptr, nullptr};
    MtpC8RequiredParaInfo topkSlotsOut = {nullptr, nullptr};
    MtpC8RequiredParaInfo topkMissCountOut = {nullptr, nullptr};
    MtpC8RequiredParaInfo missCountOut = {nullptr, nullptr};
    MtpC8RequiredParaInfo missSrcOut = {nullptr, nullptr};
    MtpC8RequiredParaInfo missSlotsOut = {nullptr, nullptr};
    MtpC8RequiredParaInfo cacheSlotsOut = {nullptr, nullptr};
};

class HisparseFusedQuantLightningIndexerManageTilingInfo {
public:
    const char *opName = nullptr;
    fe::PlatFormInfos *platformInfo = nullptr;
    platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
    HisparseFusedQuantLightningIndexerManageParaInfo opParamInfo;

    uint32_t bSize = 0;
    uint32_t tSize = 0;
    uint32_t n1Size = 32;
    uint32_t n2Size = DECODE_N2;
    uint32_t s2Size = 0;
    uint32_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint32_t poolSize = 0;
    uint32_t cacheSlotsSize = 0;
    uint32_t usedCoreNum = 0;
    uint32_t kvBlockSize = 0;
    int32_t nullBlock = 0;
    uint32_t residentBlocks = 0;
    uint32_t hotBlocks = 0;
    uint32_t keyStride = 0;
    uint32_t scaleStride = 0;

    ge::DataType inputQType = ge::DT_FLOAT16;
};

class HisparseFusedQuantLightningIndexerManageTiling {
public:
    explicit HisparseFusedQuantLightningIndexerManageTiling(gert::TilingContext *context, bool mtp = true)
        : context_(context), mtp_(mtp) {};
    ge::graphStatus ParseAndCheck(HisparseFusedQuantLightningIndexerManageTilingInfo &tilingInfo);
    ge::graphStatus DoTiling(HisparseFusedQuantLightningIndexerManageTilingInfo *tilingInfo);

private:
    ge::graphStatus GetNpuInfo(HisparseFusedQuantLightningIndexerManageTilingInfo &tilingInfo) const;
    ge::graphStatus GetTensorInfo(HisparseFusedQuantLightningIndexerManageTilingInfo &tilingInfo) const;
    ge::graphStatus CheckDtype(const HisparseFusedQuantLightningIndexerManageTilingInfo &tilingInfo) const;
    ge::graphStatus CheckShape(HisparseFusedQuantLightningIndexerManageTilingInfo &tilingInfo) const;

    gert::TilingContext *context_ = nullptr;
    HisparseFusedQuantLightningIndexerManageTilingData tilingData_;
    bool mtp_ = true;
};

} // namespace optiling
#endif // HISPARSE_FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_TILING_H_
