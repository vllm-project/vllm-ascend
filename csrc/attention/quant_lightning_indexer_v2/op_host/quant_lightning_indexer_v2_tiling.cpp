/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_lightning_indexer_v2_tiling.cpp
 * \brief
 */

#include "quant_lightning_indexer_v2_tiling.h"

#include <algorithm>
#include <limits>

#include "../op_kernel/quant_lightning_indexer_v2_template_tiling_key.h"

using namespace ge;
using namespace AscendC;
using std::map;
using std::string;
namespace optiling {

static const std::map<ge::DataType, std::string> DATATYPE_TO_STRING_MAP = {
    {ge::DT_UNDEFINED, "DT_UNDEFINED"},           // Used to indicate a DataType field has not been set.
    {ge::DT_FLOAT, "DT_FLOAT"},                   // float type
    {ge::DT_FLOAT16, "DT_FLOAT16"},               // fp16 type
    {ge::DT_INT8, "DT_INT8"},                     // int8 type
    {ge::DT_INT16, "DT_INT16"},                   // int16 type
    {ge::DT_UINT16, "DT_UINT16"},                 // uint16 type
    {ge::DT_UINT8, "DT_UINT8"},                   // uint8 type
    {ge::DT_INT32, "DT_INT32"},                   // uint32 type
    {ge::DT_INT64, "DT_INT64"},                   // int64 type
    {ge::DT_UINT32, "DT_UINT32"},                 // unsigned int32
    {ge::DT_UINT64, "DT_UINT64"},                 // unsigned int64
    {ge::DT_BOOL, "DT_BOOL"},                     // bool type
    {ge::DT_DOUBLE, "DT_DOUBLE"},                 // double type
    {ge::DT_DUAL, "DT_DUAL"},                     // dual output type
    {ge::DT_DUAL_SUB_INT8, "DT_DUAL_SUB_INT8"},   // dual output int8 type
    {ge::DT_DUAL_SUB_UINT8, "DT_DUAL_SUB_UINT8"}, // dual output uint8 type
    {ge::DT_COMPLEX32, "DT_COMPLEX32"},           // complex32 type
    {ge::DT_COMPLEX64, "DT_COMPLEX64"},           // complex64 type
    {ge::DT_COMPLEX128, "DT_COMPLEX128"},         // complex128 type
    {ge::DT_QINT8, "DT_QINT8"},                   // qint8 type
    {ge::DT_QINT16, "DT_QINT16"},                 // qint16 type
    {ge::DT_QINT32, "DT_QINT32"},                 // qint32 type
    {ge::DT_QUINT8, "DT_QUINT8"},                 // quint8 type
    {ge::DT_QUINT16, "DT_QUINT16"},               // quint16 type
    {ge::DT_RESOURCE, "DT_RESOURCE"},             // resource type
    {ge::DT_STRING_REF, "DT_STRING_REF"},         // string ref type
    {ge::DT_STRING, "DT_STRING"},                 // string type
    {ge::DT_VARIANT, "DT_VARIANT"},               // dt_variant type
    {ge::DT_BF16, "DT_BFLOAT16"},                 // dt_bfloat16 type
    {ge::DT_INT4, "DT_INT4"},                     // dt_variant type
    {ge::DT_UINT1, "DT_UINT1"},                   // dt_variant type
    {ge::DT_INT2, "DT_INT2"},                     // dt_variant type
    {ge::DT_UINT2, "DT_UINT2"},                   // dt_variant type
    {ge::DT_HIFLOAT8, "DT_HIFLOAT8"},
    {ge::DT_FLOAT8_E4M3FN, "DT_FLOAT8_E4M3FN"},
    {ge::DT_FLOAT8_E8M0, "DT_FLOAT8_E8M0"},
    {ge::DT_FLOAT4_E2M1, "DT_FLOAT4_E2M1"}};

std::string QLIV2DataTypeToSerialString(ge::DataType type)
{
    const auto it = DATATYPE_TO_STRING_MAP.find(type);
    if (it != DATATYPE_TO_STRING_MAP.end()) {
        return it->second;
    } else {
        OP_LOGE("QLIV2DataTypeToSerialString ", "datatype %d not support", type);
        return "UNDEFINED";
    }
}

static std::vector<int64_t> ToVector(const gert::Shape &shape)
{
    size_t shapeSize = shape.GetDimNum();
    std::vector<int64_t> shapeVec(shapeSize, 0);

    for (size_t i = 0; i < shapeSize; i++) {
        shapeVec[i] = shape.GetDim(i);
    }
    return shapeVec;
}

static std::string ToStringRaw(const gert::Shape &shape)
{
    std::ostringstream oss;
    auto v = ToVector(shape);
    if (v.size() > 0) {
        for (size_t i = 0; i < v.size() - 1; ++i) {
            oss << v[i] << ", ";
        }
        oss << v[v.size() - 1];
    }
    return oss.str();
}

// A5 Host tiling libraries must not depend on the external opsbase formatter.
// Preserve its bracketed diagnostics using the existing local formatter.
static std::string ShapeToStringForLog(const gert::Shape &shape)
{
    return "[" + ToStringRaw(shape) + "]";
}

// --------------------------QLIV2InfoParser类成员函数定义-------------------------------------
ge::graphStatus QLIV2InfoParser::CheckRequiredInOutExistence() const
{
    OP_CHECK_IF(opParamInfo_.query.shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "q", "The shape of q is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.query.desc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "q", "The desc of q is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.key.shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "k", "The shape of k is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.key.desc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "k", "The desc of k is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.weights.shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "w", "The shape of w is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.weights.desc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "w", "The desc of w is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.query_dequant_scale.shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "query_dequant_scale",
                                                         "The shape of query_dequant_scale is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.query_dequant_scale.desc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "query_dequant_scale",
                                                         "The desc of query_dequant_scale is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.key_dequant_scale.shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "key_dequant_scale",
                                                         "The shape of key_dequant_scale is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.key_dequant_scale.desc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "key_dequant_scale",
                                                         "The desc of key_dequant_scale is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        opParamInfo_.attenOut.shape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "sparse_indices", "The shape of sparse_indices is nullptr"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        opParamInfo_.attenOut.desc == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "sparse_indices", "The desc of sparse_indices is nullptr"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::CheckRequiredAttrExistence() const
{
    OP_CHECK_IF(opParamInfo_.layOutQuery == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "layout_q", "Layout_q is nullptr"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(opParamInfo_.layOutKey == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "layout_k", "Layout_k is nullptr"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(opParamInfo_.sparseCount == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "sparse_count", "Sparse_count is nullptr"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(opParamInfo_.sparseMode == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "sparse_mode", "Sparse_mode is nullptr"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(opParamInfo_.quantMode == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "query_quant_mode", "Query_quant_mode is nullptr"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::CheckRequiredParaExistence() const
{
    if (CheckRequiredInOutExistence() != ge::GRAPH_SUCCESS || CheckRequiredAttrExistence() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetOpName()
{
    if (context_->GetNodeName() == nullptr) {
        OP_LOGE("LightningIndexerV2", "opName got from TilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }
    opName_ = context_->GetNodeName();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetNpuInfo()
{
    platformInfo_ = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo_ == nullptr, OP_LOGE(opName_, "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo_);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(aicNum == 0 || aivNum == 0, OP_LOGE(opName_, "num of core obtained is 0."), return GRAPH_FAILED);

    socVersion_ = ascendcPlatform.GetSocVersion();
    npuArch_ = ascendcPlatform.GetCurNpuArch();
    if ((npuArch_ != NpuArch::DAV_2201) && (npuArch_ != NpuArch::DAV_3510)) {
        OP_LOGE(opName_, "NpuArch[%d] is not support.", static_cast<int32_t>(npuArch_));
        return GRAPH_FAILED;
    }
    OP_CHECK_IF(context_->GetWorkspaceSizes(1) == nullptr, OP_LOGE(opName_, "workSpaceSize got from ge is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->GetRawTilingData() == nullptr,
                OP_LOGE(context_->GetNodeName(), "RawTilingData got from GE context is nullptr."),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

void QLIV2InfoParser::GetOptionalInputParaInfo()
{
    opParamInfo_.cuSeqLensQ.tensor = context_->GetOptionalInputTensor(CU_SEQLENS_Q_INDEX);
    opParamInfo_.cuSeqLensQ.desc = context_->GetOptionalInputDesc(CU_SEQLENS_Q_INDEX);
    opParamInfo_.cuSeqLensK.tensor = context_->GetOptionalInputTensor(CU_SEQLENS_K_INDEX);
    opParamInfo_.cuSeqLensK.desc = context_->GetOptionalInputDesc(CU_SEQLENS_K_INDEX);
    opParamInfo_.sequsedQ.tensor = context_->GetOptionalInputTensor(SEQUSED_Q_INDEX);
    opParamInfo_.sequsedQ.desc = context_->GetOptionalInputDesc(SEQUSED_Q_INDEX);
    opParamInfo_.sequsedK.tensor = context_->GetOptionalInputTensor(SEQUSED_K_INDEX);
    opParamInfo_.sequsedK.desc = context_->GetOptionalInputDesc(SEQUSED_K_INDEX);
    opParamInfo_.cmpResidualK.tensor = context_->GetOptionalInputTensor(CMP_RESIDUAL_K_INDEX);
    opParamInfo_.cmpResidualK.desc = context_->GetOptionalInputDesc(CMP_RESIDUAL_K_INDEX);
    opParamInfo_.blockTable.tensor = context_->GetOptionalInputTensor(BLOCK_TABLE_INDEX);
    opParamInfo_.blockTable.desc = context_->GetOptionalInputDesc(BLOCK_TABLE_INDEX);
    opParamInfo_.outputIdxOffset.tensor = context_->GetOptionalInputTensor(OUTPUT_IDX_OFFSET_INDEX);
    opParamInfo_.outputIdxOffset.desc = context_->GetOptionalInputDesc(OUTPUT_IDX_OFFSET_INDEX);
    opParamInfo_.metadata.tensor = context_->GetOptionalInputTensor(METADATA_INDEX);
    opParamInfo_.metadata.desc = context_->GetOptionalInputDesc(METADATA_INDEX);
    opParamInfo_.candidateTopkIndex.tensor = context_->GetOptionalInputTensor(CANDIDATE_TOPK_INDEX_INPUT_INDEX);
    opParamInfo_.candidateTopkIndex.desc = context_->GetOptionalInputDesc(CANDIDATE_TOPK_INDEX_INPUT_INDEX);
    opParamInfo_.candidateBlockLength.tensor = context_->GetOptionalInputTensor(CANDIDATE_BLOCK_LENGTH_INDEX);
    opParamInfo_.candidateBlockLength.desc = context_->GetOptionalInputDesc(CANDIDATE_BLOCK_LENGTH_INDEX);
    // DCP (Decode Context Parallel, 解码上下文并行): 每请求全局 exclusive 上界 C
    opParamInfo_.causalSeqLensKvGlobal.tensor = context_->GetOptionalInputTensor(CAUSAL_SEQLENS_KV_GLOBAL_INDEX);
    opParamInfo_.causalSeqLensKvGlobal.desc = context_->GetOptionalInputDesc(CAUSAL_SEQLENS_KV_GLOBAL_INDEX);
}

void QLIV2InfoParser::GetInputParaInfo()
{
    opParamInfo_.query.desc = context_->GetInputDesc(QUERY_INDEX);
    opParamInfo_.query.shape = context_->GetInputShape(QUERY_INDEX);
    opParamInfo_.key.desc = context_->GetInputDesc(KEY_INDEX);
    opParamInfo_.key.shape = context_->GetInputShape(KEY_INDEX);
    opParamInfo_.weights.desc = context_->GetInputDesc(WEIGTHS_INDEX);
    opParamInfo_.weights.shape = context_->GetInputShape(WEIGTHS_INDEX);
    opParamInfo_.query_dequant_scale.desc = context_->GetInputDesc(QUERY_DEQUANT_SCALE_INDEX);
    opParamInfo_.query_dequant_scale.shape = context_->GetInputShape(QUERY_DEQUANT_SCALE_INDEX);
    opParamInfo_.key_dequant_scale.desc = context_->GetInputDesc(KEY_DEQUANT_SCALE_INDEX);
    opParamInfo_.key_dequant_scale.shape = context_->GetInputShape(KEY_DEQUANT_SCALE_INDEX);
    GetOptionalInputParaInfo();
}

void QLIV2InfoParser::GetOutputParaInfo()
{
    opParamInfo_.attenOut.desc = context_->GetOutputDesc(SPARSE_INDICES_INDEX);
    opParamInfo_.attenOut.shape = context_->GetOutputShape(SPARSE_INDICES_INDEX);
    opParamInfo_.sparseValues.desc = context_->GetOutputDesc(SPARSE_VALUES_INDEX);
    opParamInfo_.sparseValues.shape = context_->GetOutputShape(SPARSE_VALUES_INDEX);
}

ge::graphStatus QLIV2InfoParser::GetAttrParaInfo()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context_->GetNodeName(), "attrs got from ge is nullptr"),
                return ge::GRAPH_FAILED);

    OP_LOGI(context_->GetNodeName(), "GetAttrParaInfo start");

    opParamInfo_.quantMode = attrs->GetAttrPointer<int32_t>(ATTR_QUANT_MODE_INDEX);
    opParamInfo_.maxSeqlenQ = attrs->GetAttrPointer<int32_t>(ATTR_MAX_SEQLEN_Q_INDEX);
    opParamInfo_.layOutQuery = attrs->GetStr(ATTR_QUERY_LAYOUT_INDEX);
    opParamInfo_.layOutKey = attrs->GetStr(ATTR_KEY_LAYOUT_INDEX);
    opParamInfo_.sparseCount = attrs->GetAttrPointer<int32_t>(ATTR_TOPK_INDEX);
    opParamInfo_.sparseMode = attrs->GetAttrPointer<int32_t>(ATTR_MASK_MODE_INDEX);
    opParamInfo_.cmpRatio = attrs->GetAttrPointer<int32_t>(ATTR_CMP_RATIO_INDEX);
    opParamInfo_.returnValue = attrs->GetAttrPointer<int32_t>(ATTR_RETURN_VALUE_INDEX);
    opParamInfo_.candidateMode = attrs->GetAttrPointer<int32_t>(ATTR_CANDIDATE_MODE_INDEX);
    opParamInfo_.candidateTopkBlocks = attrs->GetAttrPointer<int32_t>(ATTR_CANDIDATE_TOPK_BLOCKS_INDEX);
    opParamInfo_.candidateBlockSize = attrs->GetAttrPointer<int32_t>(ATTR_CANDIDATE_BLOCK_SIZE_INDEX);
    // A11: key 0 轴非连续 — tiling 侧 stride 来源优先级:
    // 1) GetDynamicInputStride (仅 TensorV2/图模式携带非连续描述时有值)
    // 2) 显式属性 key_stride0/key_dequant_scale_stride0 (aclnn 动态调用下 1) 恒为空, csrc 从 tensor.stride() 自动传入)
    // 两路都空 = 紧凑存储
    opParamInfo_.keyStride0Attr = attrs->GetAttrPointer<int32_t>(ATTR_KEY_STRIDE0_INDEX);
    opParamInfo_.keyDequantScaleStride0Attr = attrs->GetAttrPointer<int32_t>(ATTR_KEY_DEQUANT_SCALE_STRIDE0_INDEX);
    // ---- DCP (Decode Context Parallel, 解码上下文并行) ----
    opParamInfo_.enableDcp = attrs->GetAttrPointer<bool>(ATTR_ENABLE_DCP_INDEX);
    opParamInfo_.cpWorld = attrs->GetAttrPointer<int32_t>(ATTR_CP_WORLD_INDEX);
    opParamInfo_.cpRank = attrs->GetAttrPointer<int32_t>(ATTR_CP_RANK_INDEX);
    opParamInfo_.cpInterleaveSize = attrs->GetAttrPointer<int32_t>(ATTR_CP_KV_CACHE_INTERLEAVE_SIZE_INDEX);
    auto keyStrides = context_->GetDynamicInputStride(KEY_INDEX, 0);
    auto keyDequantScaleStrides = context_->GetDynamicInputStride(KEY_DEQUANT_SCALE_INDEX, 0);
    if (keyStrides != nullptr && keyStrides->GetDimNum() > 0) {
        for (size_t i = 0; i < keyStrides->GetDimNum(); i++) {
            keyStridesVec_.push_back(keyStrides->GetStride(i));
        }
    }
    if (keyDequantScaleStrides != nullptr && keyDequantScaleStrides->GetDimNum() > 0) {
        for (size_t i = 0; i < keyDequantScaleStrides->GetDimNum(); i++) {
            keyDequantScaleStridesVec_.push_back(keyDequantScaleStrides->GetStride(i));
        }
    }

    if (opParamInfo_.layOutQuery != nullptr) {
        OP_LOGI(context_->GetNodeName(), "layout_query is:%s", opParamInfo_.layOutQuery);
    }
    if (opParamInfo_.layOutKey != nullptr) {
        OP_LOGI(context_->GetNodeName(), "layout_key is:%s", opParamInfo_.layOutKey);
    }
    if (opParamInfo_.sparseCount != nullptr) {
        OP_LOGI(context_->GetNodeName(), "selscted count is:%d", *opParamInfo_.sparseCount);
    }
    if (opParamInfo_.sparseMode != nullptr) {
        OP_LOGI(context_->GetNodeName(), "sparse mode is:%d", *opParamInfo_.sparseMode);
    }
    if (opParamInfo_.cmpRatio != nullptr) {
        OP_LOGI(context_->GetNodeName(), "cmpRatio is:%d", *opParamInfo_.cmpRatio);
    }
    if (opParamInfo_.returnValue != nullptr) {
        OP_LOGI(context_->GetNodeName(), "returnValue is:%s", *opParamInfo_.returnValue ? "true" : "false");
    }
    if (opParamInfo_.maxSeqlenQ != nullptr) {
        OP_LOGI(context_->GetNodeName(), "maxSeqlenQ  is:%d", *opParamInfo_.maxSeqlenQ);
    }
    if (opParamInfo_.quantMode != nullptr) {
        OP_LOGI(context_->GetNodeName(), "query_quant_mode mode is:%d", *opParamInfo_.quantMode);
    }
    OP_LOGI(context_->GetNodeName(), "GetAttrParaInfo end");

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::CheckAttrParaInfo()
{
    std::string layout_key(opParamInfo_.layOutKey);
    std::string layout_query(opParamInfo_.layOutQuery);

    if (npuArch_ == NpuArch::DAV_2201) {
        OP_CHECK_IF((std::string(opParamInfo_.layOutKey) != "PA_BBND"),
                    OP_LOGE(opName_,
                            "input attr layout_key only supported PA_BBND,"
                            "but now layout_key is %s.",
                            layout_key.c_str()),
                    return ge::GRAPH_FAILED);
    } else if (npuArch_ == NpuArch::DAV_3510) {
        OP_CHECK_IF(
            ((std::string(opParamInfo_.layOutKey) != "PA_BBND") && (std::string(opParamInfo_.layOutKey) != "BSND") &&
             (std::string(opParamInfo_.layOutKey) != "TND")),
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "layout_k", std::string(opParamInfo_.layOutKey).c_str(),
                                                  "Layout_k only supports PA_BBND, BSND or TND"),
            return ge::GRAPH_FAILED);
    }

    if (npuArch_ == NpuArch::DAV_2201) {
        OP_CHECK_IF(!((*opParamInfo_.sparseCount > 0) && (*opParamInfo_.sparseCount <= SPARSE_LIMIT)),
                    OP_LOGE(opName_, "input attr sparse_count must > 0 and <= %d, but now sparse_count is %d",
                            SPARSE_LIMIT, *opParamInfo_.sparseCount),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF((*opParamInfo_.cmpRatio <= 0) || (*opParamInfo_.cmpRatio > 128) ||
                        ((*opParamInfo_.cmpRatio & (*opParamInfo_.cmpRatio - 1)) != 0),
                    OP_LOGE(opName_,
                            "input attr cmpRatio must > 0 and <= 128 and should be powers of 2,"
                            " but now cmpRatio is %ld.",
                            *opParamInfo_.cmpRatio),
                    return ge::GRAPH_FAILED);
    } else if (npuArch_ == NpuArch::DAV_3510) {
        OP_CHECK_IF(
            !((*opParamInfo_.sparseCount > 0) && (*opParamInfo_.sparseCount <= SPARSE_LIMIT_8K)),
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "topk", std::to_string(*opParamInfo_.sparseCount),
                                                  "Sparse_count must > 0 and <= " + std::to_string(SPARSE_LIMIT_8K)),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF((*opParamInfo_.cmpRatio <= 0) || (*opParamInfo_.cmpRatio > 128),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "cmp_ratio", std::to_string(*opParamInfo_.cmpRatio),
                                                          "Cmp_ratio must > 0 and <= 128"),
                    return ge::GRAPH_FAILED);
    }

    OP_CHECK_IF(
        ((std::string(opParamInfo_.layOutQuery) != "BSND") && (std::string(opParamInfo_.layOutQuery) != "TND")),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "layout_q", std::string(opParamInfo_.layOutQuery).c_str(),
                                              "Layout_q only supports BSND or TND"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ((std::string(opParamInfo_.layOutKey) != "PA_BBND") &&
         (std::string(opParamInfo_.layOutQuery)) != (std::string(opParamInfo_.layOutKey))),
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(opName_, "layout_q and layout_k", layout_query + " and " + layout_key,
                                               "Outside of PA, layout_q and layout_k must be the same"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !((*opParamInfo_.sparseMode == 0) || (*opParamInfo_.sparseMode == SPARSE_MODE_LOWER)),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "sparse_mode", std::to_string(*opParamInfo_.sparseMode).c_str(),
                                              "Sparse_mode only supports 0 or 3"),
        return ge::GRAPH_FAILED);
    if (npuArch_ == NpuArch::DAV_2201) {
        OP_CHECK_IF(*opParamInfo_.quantMode != 2, OP_LOGE(opName_, "input attr quant_mode only supported 2."),
                    return ge::GRAPH_FAILED);
    } else if (npuArch_ == NpuArch::DAV_3510) {
        OP_CHECK_IF((*opParamInfo_.quantMode != QUANT_MODE_FP8) && (*opParamInfo_.quantMode != QUANT_MODE_INT8) &&
                        (*opParamInfo_.quantMode != QUANT_MODE_MXFP8) &&
                        (*opParamInfo_.quantMode != QUANT_MODE_HIFLOAT8) &&
                        (*opParamInfo_.quantMode != QUANT_MODE_MXFP4),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "sparse_mode",
                                                          std::to_string(*opParamInfo_.quantMode).c_str(),
                                                          "Quant_mode only supports 1, 2, 3, 4 and 5"),
                    return ge::GRAPH_FAILED);
    }

    if (npuArch_ == NpuArch::DAV_2201) {
        // return_value: 1 = DCP/普通 score 输出 (BF16, 无效槽 -inf); 2 = A3 本地候选模式 (FP32)。
        OP_CHECK_IF((*opParamInfo_.returnValue != 0) && (*opParamInfo_.returnValue != 1) &&
                        (*opParamInfo_.returnValue != 2),
                    OP_LOGE(opName_, "Arch22 return_value supports 0, 1 (DCP score) or 2 (local candidates)."),
                    return ge::GRAPH_FAILED);
    } else if (npuArch_ == NpuArch::DAV_3510) {
        OP_CHECK_IF((*opParamInfo_.returnValue < 0) || (*opParamInfo_.returnValue > 2),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "return_value",
                                                          std::to_string(*opParamInfo_.returnValue).c_str(),
                                                          "Return_value only supports 0, 1 or private local-candidate mode 2"),
                    return ge::GRAPH_FAILED);
        if (*opParamInfo_.returnValue == 2) {
            OP_CHECK_IF(*opParamInfo_.sparseMode != 0 || *opParamInfo_.cmpRatio != 1 ||
                            *opParamInfo_.quantMode != QUANT_MODE_FP8 ||
                            opParamInfo_.outputIdxOffset.tensor == nullptr,
                        OP_LOGE(opName_, "Local candidates require FP8, mask_mode=0, cmp_ratio=1 and local visible lengths."),
                        return ge::GRAPH_FAILED);
        }
    }
    if (npuArch_ == NpuArch::DAV_2201 && *opParamInfo_.returnValue == 2) {
        OP_CHECK_IF(*opParamInfo_.sparseMode != 0 || *opParamInfo_.cmpRatio != 1 ||
                        opParamInfo_.outputIdxOffset.tensor == nullptr,
                    OP_LOGE(opName_, "Local candidates require mask_mode=0, cmp_ratio=1 and local visible lengths."),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(
        (*opParamInfo_.maxSeqlenQ < -1),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "max_seqlen_q", std::to_string(*opParamInfo_.maxSeqlenQ).c_str(),
                                              "Max_seqlen_q must >= -1"),
        return ge::GRAPH_FAILED);

    // -------------------candidate (two-level topk) 校验-------------------
    uint32_t candidateMode = (opParamInfo_.candidateMode != nullptr) ?
                                 static_cast<uint32_t>(*opParamInfo_.candidateMode) : CANDIDATE_MODE_OFF;
    OP_CHECK_IF(npuArch_ == NpuArch::DAV_2201 && *opParamInfo_.returnValue == 2 &&
                    candidateMode != CANDIDATE_MODE_OFF,
                OP_LOGE(opName_, "Local candidates require candidate_mode=3 (off)."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((candidateMode != CANDIDATE_MODE_SOURCE) && (candidateMode != CANDIDATE_MODE_CONSUMER) &&
                    (candidateMode != CANDIDATE_MODE_OFF),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "candidate_mode",
                                                      std::to_string(candidateMode),
                                                      "Candidate_mode only supports 1(source), 2(consumer) or 3(off)"),
                return ge::GRAPH_FAILED);
    if (candidateMode != CANDIDATE_MODE_OFF) {
        // candidate 功能当前仅在 arch22 (910b/910_93) 实现
        OP_CHECK_IF(npuArch_ == NpuArch::DAV_3510,
                    OP_LOGE(opName_, "candidate_mode only supported on ascend910b/ascend910_93."),
                    return ge::GRAPH_FAILED);
        // A12: layout_q 支持 BSND 与 TND (TND 需 cu_seqlens_q; layout_k 固定 PA_BBND — K 仅支持分页布局)
        OP_CHECK_IF(std::string(opParamInfo_.layOutQuery) != "BSND" && std::string(opParamInfo_.layOutQuery) != "TND",
                    OP_LOGE(opName_, "candidate_mode only supports layout_q=BSND/TND, but got %s.",
                            layout_query.c_str()),
                    return ge::GRAPH_FAILED);
        if (std::string(opParamInfo_.layOutQuery) == "TND") {
            OP_CHECK_IF(std::string(opParamInfo_.layOutKey) != "PA_BBND",
                        OP_LOGE(opName_, "candidate_mode with layout_q=TND requires layout_k=PA_BBND, but got %s.",
                                layout_key.c_str()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(opParamInfo_.cuSeqLensQ.tensor == nullptr,
                        OP_LOGE(opName_, "candidate_mode with layout_q=TND requires cu_seqlens_q."),
                        return ge::GRAPH_FAILED);
        }
        uint32_t candBlocks = (opParamInfo_.candidateTopkBlocks != nullptr) ?
                                  static_cast<uint32_t>(*opParamInfo_.candidateTopkBlocks) :
                                  CANDIDATE_TOPK_BLOCKS_FIX;
        // 放宽为 (0, 2048] 内 64 的倍数: 累加器/抽取/拷出逻辑均按 64 对齐设计
        OP_CHECK_IF(candBlocks == 0 || candBlocks > CANDIDATE_TOPK_BLOCKS_FIX || (candBlocks % 64) != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "candidate_topk_blocks",
                                                          std::to_string(candBlocks),
                                                          "Candidate_topk_blocks must be a multiple of 64 in (0, 2048]"),
                    return ge::GRAPH_FAILED);
        uint32_t candBlkSize = (opParamInfo_.candidateBlockSize != nullptr) ?
                                   static_cast<uint32_t>(*opParamInfo_.candidateBlockSize) :
                                   CANDIDATE_BLOCK_SIZE_DEFAULT;
        // 当前仅支持 8: BlockReduceMax 以 32B 块 (8 fp32) 为归约粒度
        OP_CHECK_IF(candBlkSize != CANDIDATE_BLOCK_SIZE_DEFAULT,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "candidate_block_size",
                                                          std::to_string(candBlkSize),
                                                          "Candidate_block_size only supports 8 currently"),
                    return ge::GRAPH_FAILED);
        if (candidateMode == CANDIDATE_MODE_CONSUMER) {
            OP_CHECK_IF(opParamInfo_.candidateTopkIndex.tensor == nullptr,
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "candidate_topk_index",
                                                                 "candidate_topk_index input is required when "
                                                                 "candidate_mode=2(consumer)"),
                        return ge::GRAPH_FAILED);
        }
        // candidate_block_length（候选块长度，DSL 契约）：int32，元素数 = query 行数
        //   TND → query 0 轴（所有序列拼接的 token 总数）；BSND → B × S1。
        //   取值上界（≤ candidate_topk_blocks）由 kernel 侧钳位（host 读不到 device 张量数值）。
        if (opParamInfo_.candidateBlockLength.tensor != nullptr) {
            OP_CHECK_IF(opParamInfo_.candidateBlockLength.desc == nullptr ||
                            opParamInfo_.candidateBlockLength.desc->GetDataType() != ge::DT_INT32,
                        OP_LOGE(opName_, "candidate_block_length dtype only supports int32."),
                        return ge::GRAPH_FAILED);
            const gert::StorageShape *candLenStorageShape =
                context_->GetOptionalInputShape(CANDIDATE_BLOCK_LENGTH_INDEX);
            OP_CHECK_IF(candLenStorageShape == nullptr,
                        OP_LOGE(opName_, "candidate_block_length shape is nullptr."), return ge::GRAPH_FAILED);
            const gert::Shape &candLenShape = candLenStorageShape->GetStorageShape();
            int64_t expectRows = 0;
            if (std::string(opParamInfo_.layOutQuery) == "TND") {
                expectRows = opParamInfo_.query.shape->GetStorageShape().GetDim(0);
            } else {
                expectRows = opParamInfo_.query.shape->GetStorageShape().GetDim(0) *
                             opParamInfo_.query.shape->GetStorageShape().GetDim(1);
            }
            OP_CHECK_IF(candLenShape.GetShapeSize() != expectRows,
                        OP_LOGE(opName_,
                                "candidate_block_length numel (%s) must equal query row count (%s).",
                                std::to_string(candLenShape.GetShapeSize()).c_str(),
                                std::to_string(expectRows).c_str()),
                        return ge::GRAPH_FAILED);
        }
        // candidate_block_length_out（mode=1 输出，DSL candidate_length 语义：每行有效候选块数）：
        //   int32、形状 [行数, N2]。可选：调用方未传时 kernel 侧指针为空、跳过写入。
        if (candidateMode == CANDIDATE_MODE_SOURCE) {
            const gert::CompileTimeTensorDesc *candLenOutDesc =
                context_->GetOutputDesc(CANDIDATE_BLOCK_LENGTH_OUTPUT_INDEX);
            if (candLenOutDesc != nullptr) {
                OP_CHECK_IF(candLenOutDesc->GetDataType() != ge::DT_INT32,
                            OP_LOGE(opName_, "candidate_block_length_out dtype only supports int32."),
                            return ge::GRAPH_FAILED);
                const gert::StorageShape *candLenOutShape =
                    context_->GetOutputShape(CANDIDATE_BLOCK_LENGTH_OUTPUT_INDEX);
                if (candLenOutShape != nullptr && candLenOutShape->GetStorageShape().GetShapeSize() > 0) {
                    int64_t expectRows = 0;
                    if (std::string(opParamInfo_.layOutQuery) == "TND") {
                        expectRows = opParamInfo_.query.shape->GetStorageShape().GetDim(0);
                    } else {
                        expectRows = opParamInfo_.query.shape->GetStorageShape().GetDim(0) *
                                     opParamInfo_.query.shape->GetStorageShape().GetDim(1);
                    }
                    // N2 口径与 infershape 一致：layout_k=TND 取 key.dim1，PA_BBND 取 key.dim2
                    const int64_t keyHeadNum = (std::string(opParamInfo_.layOutKey) == "TND") ?
                        opParamInfo_.key.shape->GetStorageShape().GetDim(1) :
                        opParamInfo_.key.shape->GetStorageShape().GetDim(2);
                    const int64_t expectNumel = expectRows * keyHeadNum;
                    OP_CHECK_IF(candLenOutShape->GetStorageShape().GetShapeSize() != expectNumel,
                                OP_LOGE(opName_,
                                        "candidate_block_length_out numel (%s) must equal rows x N2 (%s).",
                                        std::to_string(candLenOutShape->GetStorageShape().GetShapeSize()).c_str(),
                                        std::to_string(expectNumel).c_str()),
                                return ge::GRAPH_FAILED);
                }
            }
        }
    }

    // -------------------DCP (Decode Context Parallel, 解码上下文并行) 校验-------------------
    // 关闭时做反向严格校验, 保证既有调用零变化; 开启时开放 arch22/arch35 的 TND + PA 路径。
    bool enableDcp = (opParamInfo_.enableDcp != nullptr) ? *opParamInfo_.enableDcp : false;
    int32_t cpWorld = (opParamInfo_.cpWorld != nullptr) ? *opParamInfo_.cpWorld : 1;
    int32_t cpRank = (opParamInfo_.cpRank != nullptr) ? *opParamInfo_.cpRank : 0;
    int32_t cpInterleaveSize =
        (opParamInfo_.cpInterleaveSize != nullptr) ? *opParamInfo_.cpInterleaveSize : 1;
    if (enableDcp) {
        OP_CHECK_IF((npuArch_ != NpuArch::DAV_2201) && (npuArch_ != NpuArch::DAV_3510),
                    OP_LOGE(opName_,
                            "enable_dcp is only supported on ascend910b/ascend910_93/ascend950, but got "
                            "NpuArch[%d].",
                            static_cast<int32_t>(npuArch_)),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(std::string(opParamInfo_.layOutQuery) != "TND",
                    OP_LOGE(opName_, "enable_dcp requires layout_q=TND, but got %s.",
                            std::string(opParamInfo_.layOutQuery).c_str()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(std::string(opParamInfo_.layOutKey) != "PA_BBND",
                    OP_LOGE(opName_, "enable_dcp requires layout_k=PA_BBND, but got %s.",
                            std::string(opParamInfo_.layOutKey).c_str()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(*opParamInfo_.cmpRatio != 1,
                    OP_LOGE(opName_, "enable_dcp requires cmp_ratio=1, but got %ld.", *opParamInfo_.cmpRatio),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            candidateMode != CANDIDATE_MODE_OFF,
            OP_LOGE(opName_, "enable_dcp is mutually exclusive with candidate_mode, but got %u.", candidateMode),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(*opParamInfo_.returnValue != 1,
                    OP_LOGE(opName_, "enable_dcp requires return_value=1 (cross-rank global TopK needs scores)."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(opParamInfo_.causalSeqLensKvGlobal.tensor == nullptr,
                    OP_LOGE(opName_, "causal_seqlens_kv_global is required when enable_dcp=true."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(cpWorld < 1, OP_LOGE(opName_, "cp_world must >= 1, but got %d.", cpWorld), return ge::GRAPH_FAILED);
        OP_CHECK_IF((cpRank < 0) || (cpRank >= cpWorld),
                    OP_LOGE(opName_, "cp_rank must be in [0, cp_world), but got rank=%d world=%d.", cpRank, cpWorld),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(cpInterleaveSize < 1,
                    OP_LOGE(opName_, "cp_kv_cache_interleave_size must >= 1, but got %d.", cpInterleaveSize),
                    return ge::GRAPH_FAILED);
        // kernel 用 32 位 period = cp_world * cp_kv_cache_interleave_size 做可见长度计算;
        // 限制在 int32 内, 保证 rem / rankOffset 的 int32 转换不溢出
        OP_CHECK_IF(static_cast<int64_t>(cpWorld) * static_cast<int64_t>(cpInterleaveSize) > 0x7FFFFFFFLL,
                    OP_LOGE(opName_, "cp_world * cp_kv_cache_interleave_size must fit in int32, but got %d * %d.",
                            cpWorld, cpInterleaveSize),
                    return ge::GRAPH_FAILED);
        // DCP 下索引保持本地逻辑序号, 由框架统一转全局; 再叠加 output_idx_offset 会重复偏移。
        OP_CHECK_IF(opParamInfo_.outputIdxOffset.tensor != nullptr,
                    OP_LOGE(opName_, "output_idx_offset must be null when enable_dcp=true."), return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF((cpWorld != 1) || (cpRank != 0) || (cpInterleaveSize != 1),
                    OP_LOGE(opName_, "cp_world/cp_rank/cp_kv_cache_interleave_size must be 1/0/1 when "
                                     "enable_dcp=false, but got %d/%d/%d.",
                            cpWorld, cpRank, cpInterleaveSize),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(opParamInfo_.causalSeqLensKvGlobal.tensor != nullptr,
                    OP_LOGE(opName_, "causal_seqlens_kv_global must be null when enable_dcp=false."),
                    return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetOpParaInfo()
{
    GetInputParaInfo();
    GetOutputParaInfo();
    if (ge::GRAPH_SUCCESS != GetAttrParaInfo()) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GRAPH_SUCCESS != CheckAttrParaInfo()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetAndCheckInOutDataType()
{
    inputQType_ = opParamInfo_.query.desc->GetDataType();
    inputKType_ = opParamInfo_.key.desc->GetDataType();
    weightsType_ = opParamInfo_.weights.desc->GetDataType();
    inputQueryScaleType_ = opParamInfo_.query_dequant_scale.desc->GetDataType();
    inputKeyScaleType_ = opParamInfo_.key_dequant_scale.desc->GetDataType();
    outputType_ = opParamInfo_.attenOut.desc->GetDataType();
    valuesOutType_ = opParamInfo_.sparseValues.desc->GetDataType();

    OP_CHECK_IF(!(inputQType_ == inputKType_),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    opName_, "q and k",
                    QLIV2DataTypeToSerialString(inputQType_) + " and " + QLIV2DataTypeToSerialString(inputKType_),
                    "The dtype of q and k must be same"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(!(inputQueryScaleType_ == inputKeyScaleType_),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName_, "q_descale and k_descale",
                                                       QLIV2DataTypeToSerialString(inputQueryScaleType_) + " and " +
                                                           QLIV2DataTypeToSerialString(inputKeyScaleType_),
                                                       "The dtype of q_descale and k_descale must be same"),
                return ge::GRAPH_FAILED);
    if (npuArch_ == NpuArch::DAV_2201) {
        OP_CHECK_IF(inputQType_ != ge::DT_INT8,
                    OP_LOGE(opName_, "The data types of the input query and key must be int8."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            inputQueryScaleType_ != ge::DT_FLOAT16,
            OP_LOGE(opName_, "The data types of the input query_dequant_scale and key_dequant_scale must be float16."),
            return ge::GRAPH_FAILED);
    } else if (npuArch_ == NpuArch::DAV_3510) {
        ge::DataType expectQType = ge::DT_FLOAT8_E4M3FN;
        ge::DataType expectScaleType = ge::DT_FLOAT;
        if (*opParamInfo_.quantMode == QUANT_MODE_MXFP8) {
            expectScaleType = ge::DT_FLOAT8_E8M0;
        } else if (*opParamInfo_.quantMode == QUANT_MODE_HIFLOAT8) {
            expectQType = ge::DT_HIFLOAT8;
        } else if (*opParamInfo_.quantMode == QUANT_MODE_MXFP4) {
            expectQType = ge::DT_FLOAT4_E2M1;
            expectScaleType = ge::DT_FLOAT8_E8M0;
        } else if (*opParamInfo_.quantMode == QUANT_MODE_INT8) {
            expectQType = ge::DT_INT8;
            expectScaleType = ge::DT_FLOAT16;
        }
        OP_CHECK_IF(inputQType_ != expectQType,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        opName_, "q and k",
                        QLIV2DataTypeToSerialString(inputQType_) + " and " + QLIV2DataTypeToSerialString(inputKType_),
                        "The dtype of q and k must match quant_mode"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            inputQueryScaleType_ != expectScaleType,
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName_, "q_descale and k_descale",
                                                   QLIV2DataTypeToSerialString(inputQueryScaleType_) + " and " +
                                                       QLIV2DataTypeToSerialString(inputKeyScaleType_),
                                                   "The dtype of q_descale and k_descale must match quant_mode"),
            return ge::GRAPH_FAILED);
    }

    if (npuArch_ == NpuArch::DAV_2201) {
        OP_CHECK_IF(weightsType_ != ge::DT_FLOAT16,
                    OP_LOGE(opName_, "The data types of the input weights must be float16."), return ge::GRAPH_FAILED);
    } else if (npuArch_ == NpuArch::DAV_3510) {
        if (inputQType_ == ge::DT_INT8) {
            OP_CHECK_IF(weightsType_ != ge::DT_FLOAT16,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            opName_, "w", QLIV2DataTypeToSerialString(weightsType_).c_str(),
                            "When the dtype of query is int8, the dtype of w must be float16"),
                        return ge::GRAPH_FAILED);
        } else {
            OP_CHECK_IF(weightsType_ != ge::DT_FLOAT,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            opName_, "w", QLIV2DataTypeToSerialString(weightsType_).c_str(),
                            "When the dtype of query is not int8, the dtype of w must be float"),
                        return ge::GRAPH_FAILED);
        }
    }

    OP_CHECK_IF(outputType_ != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, "sparse_indices",
                                                      QLIV2DataTypeToSerialString(outputType_).c_str(),
                                                      "The dtype of sparse_indices must be int32"),
                return ge::GRAPH_FAILED);
    const ge::DataType expectedValuesType =
        npuArch_ == NpuArch::DAV_2201 && *opParamInfo_.returnValue == 2 ? ge::DT_FLOAT : ge::DT_BF16;
    OP_CHECK_IF(valuesOutType_ != expectedValuesType,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, "sparse_values",
                                                      QLIV2DataTypeToSerialString(valuesOutType_).c_str(),
                                                      expectedValuesType == ge::DT_FLOAT ? "A3 local sparse_values must be float32" :
                                                          "The dtype of sparse_values must be bfloat16"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetQueryKeyAndOutLayout()
{
    // 获取query,key的Layout基准值
    const map<string, DataLayout> layoutQueryMap = {{"BSND", DataLayout::BSND}, {"TND", DataLayout::TND}};

    std::string layout_query(opParamInfo_.layOutQuery);
    auto QLayout_ = layoutQueryMap.find(layout_query);
    if (QLayout_ != layoutQueryMap.end()) {
        qLayout_ = QLayout_->second;
    }

    const map<string, DataLayout> layoutKeyMap = {{"BSND", DataLayout::BSND},
                                                  {"TND", DataLayout::TND},
                                                  {"PA_BSND", DataLayout::PA_BBND},
                                                  {"PA_BBND", DataLayout::PA_BBND}};
    std::string layout_key(opParamInfo_.layOutKey);
    auto KLayout = layoutKeyMap.find(layout_key);
    if (KLayout != layoutKeyMap.end()) {
        kLayout_ = KLayout->second;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetAndCheckOptionalInput()
{
    // =============== K 侧校验 ===============
    if (kLayout_ == DataLayout::PA_BBND) {
        // PA_BBND: block_table 必传, seqused_k 必传, cu_seqlens_k 不传
        OP_CHECK_IF(opParamInfo_.blockTable.tensor == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "block_table",
                                                             "When layout_k is PA_BBND, block_table must not be null"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(opParamInfo_.sequsedK.tensor == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "seqused_k",
                                                             "When layout_k is PA_BBND, seqused_k must not be null"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(opParamInfo_.cuSeqLensK.tensor != nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        opName_, "cu_seqlens_k", "When layout_k is PA_BBND, cu_seqlens_k must not be provided"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(opParamInfo_.blockTable.desc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        opName_, "block_table",
                        QLIV2DataTypeToSerialString(opParamInfo_.blockTable.desc->GetDataType()).c_str(),
                        "The dtype of block_table only supports int32"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            opParamInfo_.sequsedK.desc->GetDataType() != ge::DT_INT32,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                opName_, "seqused_k", QLIV2DataTypeToSerialString(opParamInfo_.sequsedK.desc->GetDataType()).c_str(),
                "The dtype of seqused_k only supports int32"),
            return ge::GRAPH_FAILED);
    } else if (kLayout_ == DataLayout::TND) {
        // TND: cu_seqlens_k 必传, seqused_k 可选, cu_seqlens_k 不传
        OP_CHECK_IF(opParamInfo_.cuSeqLensK.tensor == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "cu_seqlens_k",
                                                             "When layout_k is TND, cu_seqlens_k must not be null"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(opParamInfo_.cuSeqLensK.desc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        opName_, "cu_seqlens_k",
                        QLIV2DataTypeToSerialString(opParamInfo_.cuSeqLensK.desc->GetDataType()).c_str(),
                        "The dtype of cu_seqlens_k only supports int32"),
                    return ge::GRAPH_FAILED);
        // seqused_k 可选 - 仅校验数据类型
        if (opParamInfo_.sequsedK.tensor != nullptr) {
            OP_CHECK_IF(opParamInfo_.sequsedK.desc->GetDataType() != ge::DT_INT32,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            opName_, "seqused_k",
                            QLIV2DataTypeToSerialString(opParamInfo_.sequsedK.desc->GetDataType()).c_str(),
                            "The dtype of seqused_k only supports int32"),
                        return ge::GRAPH_FAILED);
        }
    } else {
        // BSND: cu_seqlens_k 不传, seqused_k 可选
        OP_CHECK_IF(opParamInfo_.cuSeqLensK.tensor != nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "cu_seqlens_k",
                                                             "When layout_k is BSND, cu_seqlens_k must not be null"),
                    return ge::GRAPH_FAILED);
        if (opParamInfo_.sequsedK.tensor != nullptr) {
            OP_CHECK_IF(opParamInfo_.sequsedK.desc->GetDataType() != ge::DT_INT32,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            opName_, "seqused_k",
                            QLIV2DataTypeToSerialString(opParamInfo_.sequsedK.desc->GetDataType()).c_str(),
                            "The dtype of seqused_k only supports int32"),
                        return ge::GRAPH_FAILED);
        }
    }

    // block_table 非 PA 场景必须为空
    if (kLayout_ != DataLayout::PA_BBND) {
        OP_CHECK_IF(opParamInfo_.blockTable.tensor != nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        opName_, "block_table", "When layout_k is not PA_BBND, block_table must not be null"),
                    return ge::GRAPH_FAILED);
    }

    // =============== cmpResidualK 校验 ===============
    // cmpRatio 不等于 1 且 sparseMode 不等于 0 时 cmpResidualK 必传
    if (opParamInfo_.cmpRatio != nullptr && *opParamInfo_.cmpRatio != 1 && opParamInfo_.sparseMode != nullptr &&
        *opParamInfo_.sparseMode != 0) {
        OP_CHECK_IF(opParamInfo_.cmpResidualK.tensor == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        opName_, "cmp_residual_k",
                        "Cmp_ratio is not 1 and sparse_mode is not 0, cmp_residual_k must not be null"),
                    return ge::GRAPH_FAILED);
        // cmpResidualK 传入时校验维度 & 数据类型
        if (qLayout_ == DataLayout::BSND) {
            OP_CHECK_IF(
                opParamInfo_.query.shape->GetStorageShape().GetDim(DIM_IDX_ZERO) !=
                    opParamInfo_.cmpResidualK.tensor->GetStorageShape().GetShapeSize(),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    opName_, "cmp_residual_k", ToStringRaw(opParamInfo_.cmpResidualK.tensor->GetStorageShape()).c_str(),
                    "When layout_q is BSND, the shape of cmp_residual_k must be (B,)"),
                return ge::GRAPH_FAILED);
        } else if (qLayout_ == DataLayout::TND) {
            OP_CHECK_IF(opParamInfo_.cmpResidualK.tensor->GetStorageShape().GetShapeSize() !=
                            opParamInfo_.cuSeqLensQ.tensor->GetStorageShape().GetShapeSize() - 1,
                        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                            opName_, "cmp_residual_k",
                            std::to_string(opParamInfo_.cmpResidualK.tensor->GetStorageShape().GetShapeSize()),
                            "When layout_q is TND, the shape size of cmp_residual_k "
                            "must equal the shape size - 1 of cu_seqlens_q"),
                        return ge::GRAPH_FAILED);
        }
    } else {
        OP_CHECK_IF(opParamInfo_.cmpResidualK.tensor != nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        opName_, "cmp_residual_k", "Cmp_ratio is 1 or sparse_mode is 0, cmp_residual_k must be null"),
                    return ge::GRAPH_FAILED);
    }
    // cmpResidualK 传入时校验数据类型
    if (opParamInfo_.cmpResidualK.tensor != nullptr) {
        OP_CHECK_IF(opParamInfo_.cmpResidualK.desc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        opName_, "cmp_residual_k",
                        QLIV2DataTypeToSerialString(opParamInfo_.cmpResidualK.desc->GetDataType()).c_str(),
                        "The dtype of cmp_residual_k supports int32"),
                    return ge::GRAPH_FAILED);
    }

    // =============== Q 侧校验 ===============
    if (qLayout_ == DataLayout::TND) {
        // TND: cu_seqlens_q 必传, seqused_q 可选
        OP_CHECK_IF(opParamInfo_.cuSeqLensQ.tensor == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "cu_seqlens_q",
                                                             "When layout_q is TND, cu_seqlens_q must not be null"),
                    return ge::GRAPH_FAILED);
        if (kLayout_ == DataLayout::PA_BBND) {
            // k为PA_BBND必传sequsedK, 用sequsedK的维度校验
            OP_CHECK_IF(opParamInfo_.cuSeqLensQ.tensor->GetStorageShape().GetShapeSize() !=
                            opParamInfo_.sequsedK.tensor->GetStorageShape().GetShapeSize() + 1,
                        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                            opName_, "cmp_residual_k",
                            std::to_string(opParamInfo_.cmpResidualK.tensor->GetStorageShape().GetShapeSize()),
                            "When layout_q is TND and layout_k is PA_BBND, "
                            "the shape size of cu_seqlens_q must equal the shape size + 1 of seqused_k"),
                        return ge::GRAPH_FAILED);
        } else if (kLayout_ == DataLayout::TND) {
            // q、k都为TND, cuSeqlensQ与cuSeqlensK维度一致校验
            OP_CHECK_IF(opParamInfo_.cuSeqLensQ.tensor->GetStorageShape().GetShapeSize() !=
                            opParamInfo_.cuSeqLensK.tensor->GetStorageShape().GetShapeSize(),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName_, "cu_seqlens_q and cu_seqlens_k",
                            ShapeToStringForLog(opParamInfo_.cuSeqLensQ.tensor->GetStorageShape()) + " and " +
                                ShapeToStringForLog(opParamInfo_.cuSeqLensK.tensor->GetStorageShape()),
                            "When layout_q is TND and layout_k is TND, "
                            "the shape of cu_seqlens_q must equal the shape of cu_seqlens_k"),
                        return ge::GRAPH_FAILED);
        }
        OP_CHECK_IF(opParamInfo_.cuSeqLensQ.desc->GetDataType() != ge::DT_INT32,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        opName_, "cu_seqlens_q",
                        QLIV2DataTypeToSerialString(opParamInfo_.cuSeqLensK.desc->GetDataType()).c_str(),
                        "The dtype of cu_seqlens_q only supports int32"),
                    return ge::GRAPH_FAILED);
        // seqused_q 可选 - 仅校验数据类型
        if (opParamInfo_.sequsedQ.tensor != nullptr) {
            OP_CHECK_IF(opParamInfo_.sequsedQ.desc->GetDataType() != ge::DT_INT32,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            opName_, "seqused_q",
                            QLIV2DataTypeToSerialString(opParamInfo_.sequsedQ.desc->GetDataType()).c_str(),
                            "The dtype of seqused_q only supports int32"),
                        return ge::GRAPH_FAILED);
        }
    } else {
        // BSND: cu_seqlens_q 不传, seqused_q 可选
        OP_CHECK_IF(opParamInfo_.cuSeqLensQ.tensor != nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        opName_, "cu_seqlens_q", "When layout_q is BSND, cu_seqlens_q must not be provided"),
                    return ge::GRAPH_FAILED);
        if (opParamInfo_.sequsedQ.tensor != nullptr) {
            OP_CHECK_IF(opParamInfo_.sequsedQ.desc->GetDataType() != ge::DT_INT32,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            opName_, "seqused_q",
                            QLIV2DataTypeToSerialString(opParamInfo_.sequsedQ.desc->GetDataType()).c_str(),
                            "The dtype of seqused_q only supports int32"),
                        return ge::GRAPH_FAILED);
        }
    }
    if (npuArch_ == NpuArch::DAV_3510) {
        if (opParamInfo_.outputIdxOffset.tensor != nullptr) {
            OP_CHECK_IF(opParamInfo_.outputIdxOffset.desc->GetDataType() != ge::DT_INT32,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            opName_, "output_idx_offset",
                            QLIV2DataTypeToSerialString(opParamInfo_.sequsedQ.desc->GetDataType()).c_str(),
                            "The dtype of output_idx_offset only supports int32"),
                        return ge::GRAPH_FAILED);
        }
    }
    if (npuArch_ == NpuArch::DAV_2201 && *opParamInfo_.returnValue == 2) {
        if (opParamInfo_.outputIdxOffset.tensor != nullptr) {
            OP_CHECK_IF(opParamInfo_.outputIdxOffset.desc->GetDataType() != ge::DT_INT32,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                            opName_, "output_idx_offset",
                            QLIV2DataTypeToSerialString(opParamInfo_.outputIdxOffset.desc->GetDataType()).c_str(),
                            "The dtype of output_idx_offset only supports int32"),
                        return ge::GRAPH_FAILED);
        }
    }
    // metadata 必传
    OP_CHECK_IF(opParamInfo_.metadata.tensor == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName_, "metadata", "Metadata must not be null"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::CheckShapeDim()
{
    OP_CHECK_IF((opParamInfo_.blockTable.tensor != nullptr) &&
                    (opParamInfo_.blockTable.tensor->GetStorageShape().GetDimNum() != DIM_NUM_TWO),
                OP_LOGE_FOR_INVALID_SHAPEDIM(
                    opName_, "block_table",
                    std::to_string(opParamInfo_.blockTable.tensor->GetStorageShape().GetDimNum()).c_str(), "2"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(((kLayout_ == DataLayout::PA_BBND) || (kLayout_ == DataLayout::BSND)) &&
                    (opParamInfo_.key.shape->GetStorageShape().GetDimNum() != DIM_NUM_FOUR),
                OP_LOGE_FOR_INVALID_SHAPEDIM(
                    opName_, "k", std::to_string(opParamInfo_.key.shape->GetStorageShape().GetDimNum()).c_str(), "4"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (kLayout_ == DataLayout::TND) && (opParamInfo_.key.shape->GetStorageShape().GetDimNum() != DIM_NUM_THREE),
        OP_LOGE_FOR_INVALID_SHAPEDIM(
            opName_, "k", std::to_string(opParamInfo_.key.shape->GetStorageShape().GetDimNum()).c_str(), "3"),
        return ge::GRAPH_FAILED);

    uint32_t qShapeDim = opParamInfo_.query.shape->GetStorageShape().GetDimNum();
    uint32_t weightsShapeDim = opParamInfo_.weights.shape->GetStorageShape().GetDimNum();
    uint32_t outShapeDim = opParamInfo_.attenOut.shape->GetStorageShape().GetDimNum();
    uint32_t expectShapeDim = DIM_NUM_FOUR;
    if (qLayout_ == DataLayout::TND) {
        expectShapeDim = DIM_NUM_THREE;
    }
    OP_CHECK_IF(qShapeDim != expectShapeDim,
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName_, "q", std::to_string(qShapeDim).c_str(),
                                             std::to_string(expectShapeDim).c_str()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(outShapeDim != expectShapeDim,
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName_, "sparse_indices", std::to_string(outShapeDim).c_str(),
                                             std::to_string(expectShapeDim).c_str()),
                return ge::GRAPH_FAILED);
    if (opParamInfo_.outputIdxOffset.tensor != nullptr) {
        uint32_t outputIdxOffsetShapeDim = opParamInfo_.outputIdxOffset.tensor->GetStorageShape().GetDimNum();
        OP_CHECK_IF(
            (outputIdxOffsetShapeDim != expectShapeDim - 1),
            OP_LOGE_FOR_INVALID_SHAPEDIM(opName_, "output_idx_offset", std::to_string(outputIdxOffsetShapeDim).c_str(),
                                         std::to_string(expectShapeDim - 1).c_str()),
            return ge::GRAPH_FAILED);
    }
    if (npuArch_ == NpuArch::DAV_3510 && *opParamInfo_.returnValue != 0) {
        uint32_t sparseValuesShapeDim = opParamInfo_.sparseValues.shape->GetStorageShape().GetDimNum();
        OP_CHECK_IF(sparseValuesShapeDim != expectShapeDim,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(opName_, "sparse_values", std::to_string(sparseValuesShapeDim).c_str(),
                                                 std::to_string(expectShapeDim).c_str()),
                    return ge::GRAPH_FAILED);
    }
    if (npuArch_ == NpuArch::DAV_2201 && *opParamInfo_.returnValue == 2) {
        // The Arch22 private mode writes one score per index and reads one visible
        // length per output row. Validate every dimension before GM access.
        uint32_t sparseValuesShapeDim = opParamInfo_.sparseValues.shape->GetStorageShape().GetDimNum();
        OP_CHECK_IF(sparseValuesShapeDim != expectShapeDim,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(opName_, "sparse_values", std::to_string(sparseValuesShapeDim).c_str(),
                                                 std::to_string(expectShapeDim).c_str()),
                    return ge::GRAPH_FAILED);
        const auto &indexShape = opParamInfo_.attenOut.shape->GetStorageShape();
        const auto &valueShape = opParamInfo_.sparseValues.shape->GetStorageShape();
        const auto &visibleShape = opParamInfo_.outputIdxOffset.tensor->GetStorageShape();
        for (uint32_t dim = 0; dim < expectShapeDim; dim++) {
            OP_CHECK_IF(valueShape.GetDim(dim) != indexShape.GetDim(dim),
                        OP_LOGE(opName_, "Local candidate score shape must match sparse_indices."),
                        return ge::GRAPH_FAILED);
            if (dim + 1 < expectShapeDim) {
                OP_CHECK_IF(visibleShape.GetDim(dim) != indexShape.GetDim(dim),
                            OP_LOGE(opName_, "Local visible lengths must match sparse_indices row dimensions."),
                            return ge::GRAPH_FAILED);
            }
        }
    }
    OP_CHECK_IF(!(weightsShapeDim == expectShapeDim - 1),
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName_, "w", std::to_string(weightsShapeDim).c_str(),
                                             std::to_string(expectShapeDim - 1).c_str()),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetN1Size()
{
    if (qLayout_ == DataLayout::BSND) {
        n1Size_ = static_cast<uint32_t>(opParamInfo_.query.shape->GetStorageShape().GetDim(DIM_IDX_TWO));
    } else {
        // TND
        n1Size_ = static_cast<uint32_t>(opParamInfo_.query.shape->GetStorageShape().GetDim(DIM_IDX_ONE));
    }
    OP_LOGI(context_->GetNodeName(), "n1Size is %d", n1Size_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetActualSeqLenSize(uint32_t &size, const gert::Tensor *tensor,
                                                     const std::string &actualSeqLenName) const
{
    size = static_cast<uint32_t>(tensor->GetShapeSize());
    if (size <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
            opName_, actualSeqLenName.c_str(), std::to_string(size).c_str(),
            "The shape size of " + actualSeqLenName + " should be greater than 0");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetAndCheckN2Size()
{
    // PA_BBND
    if (kLayout_ == DataLayout::TND) {
        n2Size_ = static_cast<uint32_t>(opParamInfo_.key.shape->GetStorageShape().GetDim(DIM_IDX_ONE));
    } else {
        n2Size_ = static_cast<uint32_t>(opParamInfo_.key.shape->GetStorageShape().GetDim(DIM_IDX_TWO));
    }
    OP_LOGI(context_->GetNodeName(), "N2 is %d", n2Size_);
    OP_CHECK_IF(n2Size_ != 1,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, "k",
                                                      ToStringRaw(opParamInfo_.key.shape->GetStorageShape()).c_str(),
                                                      "The head num of k only supports 1"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetGSize()
{
    if (n1Size_ % n2Size_ != 0) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName_, "q and k",
                                               ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) +
                                                   " and " +
                                                   ShapeToStringForLog(opParamInfo_.key.shape->GetStorageShape()),
                                               "The head num of q can not be a multiple of the head num of k");
        return ge::GRAPH_FAILED;
    }
    gSize_ = n1Size_ / n2Size_;

    if (npuArch_ == NpuArch::DAV_3510) {
        OP_CHECK_IF(gSize_ > G_SIZE_LIMIT,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName_, "q and k",
                        ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) + " and " +
                            ShapeToStringForLog(opParamInfo_.key.shape->GetStorageShape()),
                        "The value of (the head num of q divided by the head num of k) must <= 64"),
                    return ge::GRAPH_FAILED);
    } else {
        // 910b/910_93: 支持 gSize=64/32 (32 参照 v1 quant_lightning_indexer) 与 fast 模板的 24
        OP_CHECK_IF((gSize_ != G_SIZE_LIMIT) && (gSize_ != G_SIZE_LIMIT_32_950) && (gSize_ != GSIZE_FAST_24),
                    OP_LOGE(opName_, "N1 is %u, N2 is %u, N1 divided by N2 must equal 64, 32, or 24.", n1Size_, n2Size_),
                    return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetBatchSize()
{
    // 获取B基准值
    // 1、非TND时, 以query的batch_size维度为基准;
    // 2、TND时, 以cu_seqlens_q的shape[0]-1为B轴大小
    if (qLayout_ == DataLayout::BSND) {
        bSize_ = opParamInfo_.query.shape->GetStorageShape().GetDim(DIM_IDX_ZERO);
        OP_LOGI(context_->GetNodeName(), "b: %d, s: %d, n: %d,d :%d",
                opParamInfo_.query.shape->GetStorageShape().GetDim(DIM_IDX_ZERO),
                opParamInfo_.query.shape->GetStorageShape().GetDim(DIM_IDX_ONE),
                opParamInfo_.query.shape->GetStorageShape().GetDim(DIM_IDX_TWO),
                opParamInfo_.query.shape->GetStorageShape().GetDim(DIM_IDX_THREE));
        return ge::GRAPH_SUCCESS;
    } else { // TND
        // cu_seqlens_q shape is [B+1], batch_size = shape[0] - 1
        uint32_t cuSeqLensQSize = 0;
        if (GetActualSeqLenSize(cuSeqLensQSize, opParamInfo_.cuSeqLensQ.tensor, "input cu_seqlens_q") !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        OP_CHECK_IF(
            cuSeqLensQSize <= 1,
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName_, "cu_seqlens_q", std::to_string(cuSeqLensQSize).c_str(),
                                                      "The shape size of cu_seqlens_q should be greater than  1 (B+1)"),
            return ge::GRAPH_FAILED);
        bSize_ = cuSeqLensQSize - 1;

        // Validate key side batch size consistency
        if (kLayout_ == DataLayout::TND) {
            uint32_t cuSeqLensKSize = 0;
            if (GetActualSeqLenSize(cuSeqLensKSize, opParamInfo_.cuSeqLensK.tensor, "cu_seqlens_k") !=
                ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }
            OP_CHECK_IF((cuSeqLensKSize - 1) != bSize_,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName_, "cu_seqlens_q and cu_seqlens_k",
                            ShapeToStringForLog(opParamInfo_.cuSeqLensK.tensor->GetStorageShape()) + " and " +
                                ShapeToStringForLog(opParamInfo_.cuSeqLensK.tensor->GetStorageShape()),
                            "The batch sizes derived from cu_seqlens_q and cu_seqlens_k must be same"),
                        return ge::GRAPH_FAILED);
        }
        return ge::GRAPH_SUCCESS;
    }
}

ge::graphStatus QLIV2InfoParser::GetHeadDim()
{
    // 以query的D维度为基准
    uint32_t dIndex = DIM_IDX_TWO;
    // 根据layout确定D维度在shape中的位置
    switch (qLayout_) {
        case DataLayout::TND:
            // TND格式: [Total, N, D] -> D是第2维(索引2)
            dIndex = DIM_IDX_TWO;
            break;
        case DataLayout::BSND:
            // BSND格式: [Batch, SeqLen, N, D] -> D是第3维(索引3)
            dIndex = DIM_IDX_THREE;
            break;
        default:
            OP_LOGE(opName_, "unsupported layout for getting head dim.");
            return ge::GRAPH_FAILED;
    }
    headDim_ = opParamInfo_.query.shape->GetStorageShape().GetDim(dIndex);
    OP_CHECK_IF(
        headDim_ != HEAD_DIM_LIMIT,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, "q", ToStringRaw(opParamInfo_.query.shape->GetStorageShape()),
                                              "The head dim of q only supports 128"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetS1Size()
{
    if (qLayout_ == DataLayout::BSND) {
        s1Size_ = opParamInfo_.query.shape->GetStorageShape().GetDim(1);
    } else if (qLayout_ == DataLayout::TND) {
        // A12: TND 的 q 为 [T, G, D] 拼接, s1Size = 总行数 T。
        // 注意: TND 主路径的批前缀/行数均由 kernel 从 cu_seqlens_q(GM) 逐批读取, 不消费 s1Size;
        // tiling 阶段禁止读 tensor 数据 (gert::Tensor data 未就绪, 读取直接段错误);
        // consumer shape 校验式已用 TND 专分支 (query.shape[0] x N2 x candBlocks), 与 s1Size 解耦
        s1Size_ = opParamInfo_.query.shape->GetStorageShape().GetDim(0);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetAndCheckBlockSize()
{
    blockSize_ = static_cast<uint32_t>(opParamInfo_.key.shape->GetStorageShape().GetDim(1));
    OP_LOGI(context_->GetNodeName(), "blockSize_ is %d", blockSize_);

    OP_CHECK_IF(
        ((blockSize_ % BLOCK_SIZE_FACTOR != 0) || (blockSize_ == 0) || (blockSize_ > BLOCK_SIZE_LIMIT)),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, "k", ToStringRaw(opParamInfo_.key.shape->GetStorageShape()),
                                              "The block_size of k must be a multiple of 16 and belong to (0, 1024]"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetS2SizeForPageAttention()
{
    if (GetAndCheckBlockSize() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int32_t blockCount_ = static_cast<uint32_t>(opParamInfo_.key.shape->GetStorageShape().GetDim(0));
    OP_CHECK_IF(
        (blockCount_ == 0),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_, "k", ToStringRaw(opParamInfo_.key.shape->GetStorageShape()),
                                              "The block_count of k cannot be 0"),
        return ge::GRAPH_FAILED);

    maxBlockNumPerBatch_ = opParamInfo_.blockTable.tensor->GetStorageShape().GetDim(1);
    s2Size_ = static_cast<int64_t>(maxBlockNumPerBatch_) * static_cast<int64_t>(blockSize_);
    OP_LOGI(context_->GetNodeName(), "maxBlockNumPerBatch_ is %d, blockSize_ is %d, s2Size_ is %d",
            maxBlockNumPerBatch_, blockSize_, s2Size_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetS2SizeForBatchContinuous()
{
    std::string layout_key(opParamInfo_.layOutKey);
    if (kLayout_ == DataLayout::BSND) {
        s2Size_ = opParamInfo_.key.shape->GetStorageShape().GetDim(DIM_IDX_ONE);
    } else if (kLayout_ == DataLayout::TND) {
        s2Size_ = opParamInfo_.key.shape->GetStorageShape().GetDim(DIM_IDX_ZERO);
    }
    OP_CHECK_IF((kLayout_ != DataLayout::BSND) && (kLayout_ != DataLayout::TND),
                OP_LOGE_FOR_INVALID_VALUE(opName_, "layout_k", layout_key.c_str(), "BSND or TND"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::GetS2Size()
{
    // 获取S2基准值
    // 1、BATCH_CONTINUOUS时, 从key的S轴获取
    // 3、PAGE_ATTENTION时, S2 = block_table.dim1 * block_size
    if (kLayout_ == DataLayout::PA_BBND) {
        return GetS2SizeForPageAttention();
    }
    return GetS2SizeForBatchContinuous();
}

ge::graphStatus QLIV2InfoParser::ValidateInputShapesMatch()
{
    /*
    TND:
    query [T,N1,D],
    key [BlockNum,BlockSize,N2,D],
    weight [T,N1],
    block_table [BatchSize, BatchMaxBlockNum],
    act_seq_k [BatchSize]
    act_seq_q [BatchSize],
    out [T,N2,topk]
    ----------------------
    BSND:
    query [BatchSize,S1,N1,D],
    key [BlockNum,BlockSize,N2,D],
    weight [BatchSize,S1,N1],
    block_table [BatchSize, BatchMaxBlockNum],
    act_seq_k [BatchSize]
    act_seq_q [BatchSize] 可选
    out [BatchSize,S1,N2,topk]
    */
    uint32_t queryWeightsN1Dim = 1;
    uint32_t outN2Dim = 1;

    if (qLayout_ == DataLayout::TND) {
        // -----------------------check BatchSize-------------------
        // bSize_ 来源于cu_seqlens_q (shape=[B+1], bSize_=B)
        OP_CHECK_IF((kLayout_ == DataLayout::PA_BBND) &&
                        ((opParamInfo_.sequsedK.tensor->GetShapeSize() != bSize_) ||
                         (opParamInfo_.blockTable.tensor != nullptr &&
                          opParamInfo_.blockTable.tensor->GetStorageShape().GetDim(0) != bSize_)),
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName_, "cu_seqlens_q, seqused_k and block_table",
                        ShapeToStringForLog(opParamInfo_.cuSeqLensQ.tensor->GetStorageShape()) + ", " +
                            ShapeToStringForLog(opParamInfo_.sequsedK.tensor->GetStorageShape()) + " and " +
                            ShapeToStringForLog(opParamInfo_.blockTable.tensor->GetStorageShape()),
                        "TND case, the dim 0 of cu_seqlens_q, seqused_k and block_table must be same"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF((kLayout_ == DataLayout::TND) && (opParamInfo_.cuSeqLensK.tensor->GetShapeSize() != bSize_ + 1),
                    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                        opName_, "cu_seqlens_q and cu_seqlens_k",
                        std::to_string(opParamInfo_.cuSeqLensQ.tensor->GetStorageShape().GetShapeSize()) + " and " +
                            std::to_string(opParamInfo_.cuSeqLensK.tensor->GetStorageShape().GetShapeSize()),
                        "TND case, the shape size of cu_seqlens_q and cu_seqlens_k must be same"),
                    return ge::GRAPH_FAILED);
        // -----------------------check T-------------------
        uint32_t qTsize = opParamInfo_.query.shape->GetStorageShape().GetDim(0);
        OP_CHECK_IF((opParamInfo_.weights.shape->GetStorageShape().GetDim(0) != qTsize) ||
                        (opParamInfo_.attenOut.shape->GetStorageShape().GetDim(0) != qTsize),
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName_, "q, w and sparse_indices",
                        ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) + ", " +
                            ShapeToStringForLog(opParamInfo_.weights.shape->GetStorageShape()) + " and " +
                            ShapeToStringForLog(opParamInfo_.attenOut.shape->GetStorageShape()),
                        "TND case q, w, sparse_values dim 0 are " + std::to_string(qTsize) + ", " +
                            std::to_string(opParamInfo_.weights.shape->GetStorageShape().GetDim(0)) + ", " +
                            std::to_string(opParamInfo_.attenOut.shape->GetStorageShape().GetDim(0)) +
                            " respectively, they must be same"),
                    return ge::GRAPH_FAILED);
        if (npuArch_ == NpuArch::DAV_3510) {
            if (*opParamInfo_.returnValue != 0 && opParamInfo_.sparseValues.shape != nullptr) {
                OP_CHECK_IF((opParamInfo_.sparseValues.shape->GetStorageShape().GetDim(0) != qTsize),
                            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                                opName_, "q and sparse_values",
                                ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) + " and " +
                                    ShapeToStringForLog(opParamInfo_.sparseValues.shape->GetStorageShape()),
                                "TND case q and sparse_values dim 0 are " + std::to_string(qTsize) + ", " +
                                    std::to_string(opParamInfo_.sparseValues.shape->GetStorageShape().GetDim(0)) +
                                    " respectively, they must be same"),
                            return ge::GRAPH_FAILED);
            }
            if (opParamInfo_.outputIdxOffset.tensor != nullptr) {
                OP_CHECK_IF((opParamInfo_.outputIdxOffset.tensor->GetStorageShape().GetDim(0) != qTsize),
                            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                                opName_, "q and output_idx_offset",
                                ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) + " and " +
                                    ShapeToStringForLog(opParamInfo_.outputIdxOffset.tensor->GetStorageShape()),
                                "TND case q and output_idx_offset dim 0 are " + std::to_string(qTsize) + " and " +
                                    std::to_string(opParamInfo_.outputIdxOffset.tensor->GetStorageShape().GetDim(0)) +
                                    " respectively, they must be same"),
                            return ge::GRAPH_FAILED);
            }
        }
    } else {
        // -----------------------check BatchSize-------------------
        // bSize_ 来源于query
        OP_CHECK_IF((kLayout_ == DataLayout::PA_BBND) &&
                        ((opParamInfo_.weights.shape->GetStorageShape().GetDim(0) != bSize_) ||
                         (opParamInfo_.blockTable.tensor != nullptr &&
                          opParamInfo_.blockTable.tensor->GetStorageShape().GetDim(0) != bSize_) ||
                         (opParamInfo_.sequsedK.tensor->GetShapeSize() != bSize_) ||
                         (opParamInfo_.attenOut.shape->GetStorageShape().GetDim(0) != bSize_)),
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName_, "q, w, seqused_k, block_table and sparse_indices",
                        ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) + ", " +
                            ShapeToStringForLog(opParamInfo_.weights.shape->GetStorageShape()) + ", " +
                            ShapeToStringForLog(opParamInfo_.sequsedK.tensor->GetStorageShape()) + ", " +
                            ShapeToStringForLog(opParamInfo_.blockTable.tensor->GetStorageShape()) + " and " +
                            ShapeToStringForLog(opParamInfo_.attenOut.shape->GetStorageShape()),
                        "BSND case q, w, seqused_k, block_table, sparse_indices dim 0 are " + std::to_string(bSize_) +
                            ", " + std::to_string(opParamInfo_.weights.shape->GetStorageShape().GetDim(0)) + ", " +
                            std::to_string(opParamInfo_.sequsedK.tensor->GetStorageShape().GetDim(0)) + ", " +
                            std::to_string(opParamInfo_.blockTable.tensor->GetStorageShape().GetDim(0)) + ", " +
                            std::to_string(opParamInfo_.attenOut.shape->GetStorageShape().GetDim(0)) +
                            " respectively, they must be same"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            (kLayout_ != DataLayout::PA_BBND) &&
                ((opParamInfo_.weights.shape->GetStorageShape().GetDim(0) != bSize_) ||
                 (opParamInfo_.sequsedK.tensor != nullptr && opParamInfo_.sequsedK.tensor->GetShapeSize() != bSize_) ||
                 (opParamInfo_.attenOut.shape->GetStorageShape().GetDim(0) != bSize_)),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName_, "q, w, seqused_k and sparse_indices",
                ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) + ", " +
                    ShapeToStringForLog(opParamInfo_.weights.shape->GetStorageShape()) + ", " +
                    ShapeToStringForLog(opParamInfo_.sequsedK.tensor->GetStorageShape()) + " and " +
                    ShapeToStringForLog(opParamInfo_.attenOut.shape->GetStorageShape()),
                "BSND case q, w, seqused_k, sparse_indices dim 0 are " + std::to_string(bSize_) + ", " +
                    std::to_string(opParamInfo_.weights.shape->GetStorageShape().GetDim(0)) + ", " +
                    std::to_string(opParamInfo_.sequsedK.tensor->GetStorageShape().GetDim(0)) + ", " +
                    std::to_string(opParamInfo_.attenOut.shape->GetStorageShape().GetDim(0)) +
                    " respectively, they must be same"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            (opParamInfo_.sequsedQ.tensor != nullptr) && (opParamInfo_.sequsedQ.tensor->GetShapeSize() != bSize_),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName_, "q and seqused_q",
                ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) + " and " +
                    ShapeToStringForLog(opParamInfo_.sequsedQ.tensor->GetStorageShape()),
                "BSND case q, seqused_q dim 0 are " + std::to_string(bSize_) + ", " +
                    std::to_string(opParamInfo_.sequsedQ.tensor->GetStorageShape().GetDim(0)) +
                    " respectively, they must be same"),
            return ge::GRAPH_FAILED);
        // -----------------------check S1-------------------
        OP_CHECK_IF((opParamInfo_.weights.shape->GetStorageShape().GetDim(1) != s1Size_) ||
                        (opParamInfo_.attenOut.shape->GetStorageShape().GetDim(1) != s1Size_),
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName_, "q, w and sparse_indices",
                        ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) + ", " +
                            ShapeToStringForLog(opParamInfo_.weights.shape->GetStorageShape()) + " and " +
                            ShapeToStringForLog(opParamInfo_.attenOut.shape->GetStorageShape()),
                        "BSND case q, w and sparse_indices dim 1 are " + std::to_string(s1Size_) + ", " +
                            std::to_string(opParamInfo_.weights.shape->GetStorageShape().GetDim(1)) + ", " +
                            std::to_string(opParamInfo_.attenOut.shape->GetStorageShape().GetDim(1)) +
                            " respectively, they must be same"),
                    return ge::GRAPH_FAILED);
        queryWeightsN1Dim = DIM_IDX_TWO;
        outN2Dim = DIM_IDX_TWO;
    }
    // -----------------------check N1-------------------
    OP_CHECK_IF((opParamInfo_.weights.shape->GetStorageShape().GetDim(queryWeightsN1Dim) != n1Size_),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName_, "q and w",
                    ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) + " and " +
                        ShapeToStringForLog(opParamInfo_.weights.shape->GetStorageShape()),
                    "BSND case the head num of q, w are " + std::to_string(n1Size_) + ", " +
                        std::to_string(opParamInfo_.weights.shape->GetStorageShape().GetDim(queryWeightsN1Dim)) +
                        " respectively, they must be same"),
                return ge::GRAPH_FAILED);
    // -----------------------check D-------------------
    OP_CHECK_IF(
        ((kLayout_ != DataLayout::TND && opParamInfo_.key.shape->GetStorageShape().GetDim(DIM_IDX_THREE) != headDim_) ||
         (kLayout_ == DataLayout::TND && opParamInfo_.key.shape->GetStorageShape().GetDim(DIM_IDX_TWO) != headDim_)),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName_, "q and k",
                                               ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) +
                                                   " and " +
                                                   ShapeToStringForLog(opParamInfo_.key.shape->GetStorageShape()),
                                               "BSND case q, k last dim are " + std::to_string(headDim_) + ", " +
                                                   std::to_string(opParamInfo_.key.shape->GetStorageShape().GetDim(
                                                       (kLayout_ == DataLayout::TND) ? DIM_IDX_TWO : DIM_IDX_THREE)) +
                                                   " respectively, they must be same"),
        return ge::GRAPH_FAILED);
    // -----------------------check N2-------------------
    OP_CHECK_IF((opParamInfo_.attenOut.shape->GetStorageShape().GetDim(outN2Dim) != n2Size_),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName_, "k and sparse_indices",
                    ShapeToStringForLog(opParamInfo_.key.shape->GetStorageShape()) + " and " +
                        ShapeToStringForLog(opParamInfo_.attenOut.shape->GetStorageShape()),
                    "BSND case the head num of k, sparse_indices are " + std::to_string(n2Size_) + ", " +
                        std::to_string(opParamInfo_.attenOut.shape->GetStorageShape().GetDim(outN2Dim)) +
                        " respectively, they must be same"),
                return ge::GRAPH_FAILED);
    // -----------------------check sparse_count-------------------
    OP_CHECK_IF((opParamInfo_.attenOut.shape->GetStorageShape().GetDim(outN2Dim + 1) != *opParamInfo_.sparseCount),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName_, "sparse_count and sparse_indices",
                    ShapeToStringForLog(opParamInfo_.key.shape->GetStorageShape()) + " and " +
                        ShapeToStringForLog(opParamInfo_.attenOut.shape->GetStorageShape()),
                    "BSND case sparse_count, sparse_indices last dim are " + std::to_string(*opParamInfo_.sparseCount) +
                        ", " + std::to_string(opParamInfo_.attenOut.shape->GetStorageShape().GetDim(outN2Dim + 1)) +
                        " respectively, they must be same"),
                return ge::GRAPH_FAILED);
    // -----------------------check cmp_residual_k-------------------
    if (opParamInfo_.cmpResidualK.tensor != nullptr) {
        OP_CHECK_IF(
            (opParamInfo_.cmpResidualK.tensor->GetShapeSize() != bSize_),
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                opName_, "cmp_residual_k", std::to_string(opParamInfo_.cmpResidualK.tensor->GetShapeSize()),
                "The shape size of cmp_residual_k must be equal to batch_size (" + std::to_string(bSize_) + ")"),
            return ge::GRAPH_FAILED);
    }
    // -----------------------check causal_seqlens_kv_global (DCP)-------------------
    if (opParamInfo_.causalSeqLensKvGlobal.tensor != nullptr) {
        OP_CHECK_IF(
            (opParamInfo_.causalSeqLensKvGlobal.desc == nullptr) ||
                (opParamInfo_.causalSeqLensKvGlobal.desc->GetDataType() != ge::DT_INT32),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName_, "causal_seqlens_kv_global", "not int32",
                                                  "The dtype of causal_seqlens_kv_global only supports int32"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            (opParamInfo_.causalSeqLensKvGlobal.tensor->GetShapeSize() != bSize_),
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                opName_, "causal_seqlens_kv_global",
                std::to_string(opParamInfo_.causalSeqLensKvGlobal.tensor->GetShapeSize()),
                "The shape size of causal_seqlens_kv_global must be equal to batch_size (" +
                    std::to_string(bSize_) + ")"),
            return ge::GRAPH_FAILED);
    }
    // -----------------------check sparse_values------------------
    if (npuArch_ == NpuArch::DAV_3510) {
        if (*opParamInfo_.returnValue != 0) {
            OP_CHECK_IF((opParamInfo_.sparseValues.shape->GetStorageShape().GetDim(outN2Dim) != n2Size_),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName_, "k and sparse_values",
                            ShapeToStringForLog(opParamInfo_.key.shape->GetStorageShape()) + " and " +
                                ShapeToStringForLog(opParamInfo_.sparseValues.shape->GetStorageShape()),
                            "The head num of k and sparse_values must be same"),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                (opParamInfo_.sparseValues.shape->GetStorageShape().GetDim(outN2Dim + 1) != *opParamInfo_.sparseCount),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName_, "topk and sparse_values",
                    std::to_string(*opParamInfo_.sparseCount) + " and " +
                        ShapeToStringForLog(opParamInfo_.sparseValues.shape->GetStorageShape()),
                    "The last dim of sparse_values must be same as topk"),
                return ge::GRAPH_FAILED);
        }
    }
    // -----------------------check metadata-------------------
    OP_CHECK_IF((opParamInfo_.metadata.tensor->GetShapeSize() != METADATA_LIMIT),
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    opName_, "metadata", std::to_string(opParamInfo_.metadata.tensor->GetShapeSize()).c_str(),
                    "The shape size of metadata must be " + std::to_string(METADATA_LIMIT)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QLIV2InfoParser::CheckScaleShape()
{
    uint32_t qShapeDim = opParamInfo_.query.shape->GetStorageShape().GetDimNum();
    uint32_t kShapeDim = opParamInfo_.key.shape->GetStorageShape().GetDimNum();
    uint32_t qDequantScaleShapeDim = opParamInfo_.query_dequant_scale.shape->GetStorageShape().GetDimNum();
    uint32_t kDequantScaleShapeDim = opParamInfo_.key_dequant_scale.shape->GetStorageShape().GetDimNum();
    bool isMxQuantMode = (*opParamInfo_.quantMode == QUANT_MODE_MXFP8) || (*opParamInfo_.quantMode == QUANT_MODE_MXFP4);

    if (*opParamInfo_.quantMode == QUANT_MODE_HIFLOAT8) {
        OP_CHECK_IF(qDequantScaleShapeDim != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        opName_, "q_descale", std::to_string(qDequantScaleShapeDim).c_str(),
                        "When quant_mode is 4, the dim num of q_descale should be 1"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(kDequantScaleShapeDim != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        opName_, "k_descale", std::to_string(kDequantScaleShapeDim).c_str(),
                        "When quant_mode is 4, the dim num of k_descale should be 1"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            opParamInfo_.query_dequant_scale.shape->GetStorageShape().GetDim(0) != 1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName_, "q_descale", ToStringRaw(opParamInfo_.query_dequant_scale.shape->GetStorageShape()).c_str(),
                "When quant_mode is 4, q_descale's shape[0] should be 1, but now is " +
                    std::to_string(opParamInfo_.query_dequant_scale.shape->GetStorageShape().GetDim(0))),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            opParamInfo_.key_dequant_scale.shape->GetStorageShape().GetDim(0) != 1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName_, "k_descale", ToStringRaw(opParamInfo_.key_dequant_scale.shape->GetStorageShape()).c_str(),
                "When quant_mode is 4, k_descale's shape[0] should be 1, but now is " +
                    std::to_string(opParamInfo_.key_dequant_scale.shape->GetStorageShape().GetDim(0))),
            return ge::GRAPH_FAILED);
    } else if (isMxQuantMode) {
        OP_CHECK_IF(headDim_ % MX_SCALE_SHAPE_ALIGN != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName_, "q", ToStringRaw(opParamInfo_.query.shape->GetStorageShape()).c_str(),
                        "When quant_mode is " + std::to_string(*opParamInfo_.quantMode) +
                            ", head_dim should be a multiple of " + std::to_string(MX_SCALE_SHAPE_ALIGN) +
                            ", but now is " + std::to_string(headDim_)),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(qDequantScaleShapeDim != (qShapeDim + 1),
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        opName_, "q_descale", std::to_string(qDequantScaleShapeDim).c_str(),
                        "When quant_mode is " + std::to_string(*opParamInfo_.quantMode) +
                            ", the dim num of q_descale should be " + std::to_string(qShapeDim + 1)),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(kDequantScaleShapeDim != (kShapeDim + 1),
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        opName_, "k_descale", std::to_string(qDequantScaleShapeDim).c_str(),
                        "When quant_mode is " + std::to_string(*opParamInfo_.quantMode) +
                            ", the dim num of k_descale should be " + std::to_string(kShapeDim + 1)),
                    return ge::GRAPH_FAILED);
        for (uint32_t i = 0; i < (qShapeDim - 1); i++) {
            uint32_t dimValueQueryScale = opParamInfo_.query_dequant_scale.shape->GetStorageShape().GetDim(i);
            uint32_t dimValueQuery = opParamInfo_.query.shape->GetStorageShape().GetDim(i);
            OP_CHECK_IF(
                dimValueQueryScale != dimValueQuery,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName_, "q and q_descale",
                    ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()) + " and " +
                        ShapeToStringForLog(opParamInfo_.query_dequant_scale.shape->GetStorageShape()),
                    "Q_descale's shape[" + std::to_string(i) + "] " + std::to_string(dimValueQueryScale) +
                        " and q's shape[" + std::to_string(i) + "] " + std::to_string(dimValueQuery) + " are not same"),
                return ge::GRAPH_FAILED);
        }
        for (uint32_t i = 0; i < (kShapeDim - 1); i++) {
            uint32_t dimValueKeyScale = opParamInfo_.key_dequant_scale.shape->GetStorageShape().GetDim(i);
            uint32_t dimValueKey = opParamInfo_.key.shape->GetStorageShape().GetDim(i);
            OP_CHECK_IF(dimValueKeyScale != dimValueKey,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName_, "k and k_descale",
                            ShapeToStringForLog(opParamInfo_.key.shape->GetStorageShape()) + " and " +
                                ShapeToStringForLog(opParamInfo_.key_dequant_scale.shape->GetStorageShape()),
                            "K_descale's shape[" + std::to_string(i) + "] " + std::to_string(dimValueKeyScale) +
                                " and k's shape[" + std::to_string(i) + "] " + std::to_string(dimValueKey) +
                                " are not the same"),
                        return ge::GRAPH_FAILED);
        }
        uint32_t expectScaleD = headDim_ / MX_SCALE_SHAPE_ALIGN;
        OP_CHECK_IF(
            (opParamInfo_.query_dequant_scale.shape->GetStorageShape().GetDim(qShapeDim - 1) != expectScaleD) ||
                (opParamInfo_.query_dequant_scale.shape->GetStorageShape().GetDim(qShapeDim) != MX_E8M0_SCALE_PACK_NUM),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName_, "q_descale", ShapeToStringForLog(opParamInfo_.query_dequant_scale.shape->GetStorageShape()),
                "When quant_mode is " + std::to_string(*opParamInfo_.quantMode) +
                    ", q_descale's last dims should be [" + std::to_string(expectScaleD) + ", " +
                    std::to_string(MX_E8M0_SCALE_PACK_NUM) + "]"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            (opParamInfo_.key_dequant_scale.shape->GetStorageShape().GetDim(kShapeDim - 1) != expectScaleD) ||
                (opParamInfo_.key_dequant_scale.shape->GetStorageShape().GetDim(kShapeDim) != MX_E8M0_SCALE_PACK_NUM),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName_, "k_descale", ShapeToStringForLog(opParamInfo_.key_dequant_scale.shape->GetStorageShape()),
                "When quant_mode is " + std::to_string(*opParamInfo_.quantMode) +
                    ", k_descale's last dims should be [" + std::to_string(expectScaleD) + ", " +
                    std::to_string(MX_E8M0_SCALE_PACK_NUM) + "]"),
            return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(qDequantScaleShapeDim != (qShapeDim - 1),
                    OP_LOGE_FOR_INVALID_SHAPEDIM(opName_, "q_descale", std::to_string(qDequantScaleShapeDim).c_str(),
                                                 std::to_string(qShapeDim - 1).c_str()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(kDequantScaleShapeDim != (kShapeDim - 1),
                    OP_LOGE_FOR_INVALID_SHAPEDIM(opName_, "k_descale", std::to_string(kDequantScaleShapeDim).c_str(),
                                                 std::to_string(kShapeDim - 1).c_str()),
                    return ge::GRAPH_FAILED);
        // check q scale
        for (uint32_t i = 0; i < (qShapeDim - 1); i++) {
            uint32_t dimValueQueryScale = opParamInfo_.query_dequant_scale.shape->GetStorageShape().GetDim(i);
            uint32_t dimValueQuery = opParamInfo_.query.shape->GetStorageShape().GetDim(i);
            OP_CHECK_IF(dimValueQueryScale != dimValueQuery,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName_, "q_descale and q",
                            ShapeToStringForLog(opParamInfo_.query_dequant_scale.shape->GetStorageShape()) + " and " +
                                ShapeToStringForLog(opParamInfo_.query.shape->GetStorageShape()),
                            "q_descale's shape[" + std::to_string(i) + "] and q's shape[" + std::to_string(i) +
                                "] are not the same"),
                        return ge::GRAPH_FAILED);
        }
        // check k scale
        for (uint32_t i = 0; i < (kShapeDim - 1); i++) {
            uint32_t dimValueKeyScale = opParamInfo_.key_dequant_scale.shape->GetStorageShape().GetDim(i);
            uint32_t dimValueKey = opParamInfo_.key.shape->GetStorageShape().GetDim(i);
            OP_CHECK_IF(dimValueKeyScale != dimValueKey,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName_, "k_descale and k",
                            ShapeToStringForLog(opParamInfo_.key_dequant_scale.shape->GetStorageShape()) + " and " +
                                ShapeToStringForLog(opParamInfo_.key.shape->GetStorageShape()),
                            "k_descale's shape[" + std::to_string(i) + "] and k's shape[" + std::to_string(i) +
                                "] are not the same"),
                        return ge::GRAPH_FAILED);
        }
    }

    return ge::GRAPH_SUCCESS;
}

// key非连续校验：通过shape计算expected stride进行校验
// PA_BBND时，只允许0轴非连续，其余轴必须连续
// 非PA_BBND时，所有轴都必须连续
ge::graphStatus QLIV2InfoParser::CheckKeyContiguous() const
{
    bool keyNonContiguous = false;
    bool scaleNonContiguous = false;
    // A5/A11 PA_BBND: 0轴允许非连续，从1轴开始检查；非PA_BBND: 从0轴开始检查
    // (A11 起不限 arch35 — arch22 kernel 已按 keyStride0/keyDequantScaleStride0 寻址, 紧凑值兜底)
    // PA_BBND: axis 0 allows non-contiguous, check starts from axis 1
    // Non-PA_BBND: check starts from axis 0
    size_t checkStartIdx = (kLayout_ == DataLayout::PA_BBND) ? 1 : 0;
    if (!keyStridesVec_.empty() && opParamInfo_.key.shape != nullptr) {
        auto &shape = opParamInfo_.key.shape->GetStorageShape();
        std::vector<uint32_t> expectedStrides;
        if (kLayout_ == DataLayout::BSND || kLayout_ == DataLayout::PA_BBND) {
            expectedStrides = {shape.GetDim(1) * shape.GetDim(2) * shape.GetDim(3), shape.GetDim(2) * shape.GetDim(3),
                               shape.GetDim(3), 1};
        } else if (kLayout_ == DataLayout::TND) {
            expectedStrides = {shape.GetDim(1) * shape.GetDim(2), shape.GetDim(2), 1};
        }
        for (size_t i = checkStartIdx; i < expectedStrides.size(); ++i) {
            if (i < keyStridesVec_.size() && keyStridesVec_[i] != expectedStrides[i]) {
                keyNonContiguous = true;
                break;
            }
        }
    }
    bool isMxQuantMode = (*opParamInfo_.quantMode == QUANT_MODE_MXFP8) || (*opParamInfo_.quantMode == QUANT_MODE_MXFP4);
    if ((*opParamInfo_.quantMode != QUANT_MODE_HIFLOAT8) && !keyDequantScaleStridesVec_.empty() &&
        opParamInfo_.key_dequant_scale.shape != nullptr) {
        auto &shape = opParamInfo_.key_dequant_scale.shape->GetStorageShape();
        std::vector<uint32_t> expectedStrides;
        if (isMxQuantMode) {
            if (kLayout_ == DataLayout::BSND || kLayout_ == DataLayout::PA_BBND) {
                expectedStrides = {shape.GetDim(1) * shape.GetDim(2) * shape.GetDim(3) * shape.GetDim(4),
                                   shape.GetDim(2) * shape.GetDim(3) * shape.GetDim(4),
                                   shape.GetDim(3) * shape.GetDim(4), shape.GetDim(4), 1};
            } else if (kLayout_ == DataLayout::TND) {
                expectedStrides = {shape.GetDim(1) * shape.GetDim(2) * shape.GetDim(3),
                                   shape.GetDim(2) * shape.GetDim(3), shape.GetDim(3), 1};
            }
        } else {
            if (kLayout_ == DataLayout::BSND || kLayout_ == DataLayout::PA_BBND) {
                expectedStrides = {shape.GetDim(1) * shape.GetDim(2), shape.GetDim(2), 1};
            } else if (kLayout_ == DataLayout::TND) {
                expectedStrides = {shape.GetDim(1), 1};
            }
        }
        for (size_t i = checkStartIdx; i < expectedStrides.size(); ++i) {
            if (i < keyDequantScaleStridesVec_.size() && keyDequantScaleStridesVec_[i] != expectedStrides[i]) {
                scaleNonContiguous = true;
                break;
            }
        }
    }
    if (kLayout_ == DataLayout::PA_BBND) {
        if (!keyStridesVec_.empty()) {
            if (*opParamInfo_.quantMode == QUANT_MODE_MXFP4) {
                OP_CHECK_IF(
                    keyStridesVec_[0] <= 0 || keyStridesVec_[0] % MXFP4_PACK_NUM != 0,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        opName_, "k",
                        "When quant_mode is 5 and layout_k is PA_BBND, key stride0 must be positive and satisfy "
                        "2-element FP4 packing alignment, but got " +
                            std::to_string(keyStridesVec_[0])),
                    return ge::GRAPH_FAILED);
            } else {
                OP_CHECK_IF(keyStridesVec_[0] <= 0,
                            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                                opName_, "k",
                                "When layout_k is PA_BBND, key stride0 must be positive, but got " +
                                    std::to_string(keyStridesVec_[0])),
                    return ge::GRAPH_FAILED);
            }
        }
        // A11 校验: 显式属性 stride0 不得小于紧凑值 (0 轴只允许 padding 型非连续)
        if (opParamInfo_.keyStride0Attr != nullptr && *opParamInfo_.keyStride0Attr > 0) {
            uint64_t compactKey0 = static_cast<uint64_t>(blockSize_) * n2Size_ * headDim_;
            OP_CHECK_IF(static_cast<uint64_t>(*opParamInfo_.keyStride0Attr) < compactKey0,
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                            opName_, "key_stride0",
                            "key_stride0 (" + std::to_string(*opParamInfo_.keyStride0Attr) +
                                ") is smaller than the compact value (" + std::to_string(compactKey0) +
                                "); only 0-axis padding (stride >= compact) is supported"),
                        return ge::GRAPH_FAILED);
        }
        if (opParamInfo_.keyDequantScaleStride0Attr != nullptr && *opParamInfo_.keyDequantScaleStride0Attr > 0) {
            uint64_t compactScale0 = static_cast<uint64_t>(blockSize_) * n2Size_;
            OP_CHECK_IF(static_cast<uint64_t>(*opParamInfo_.keyDequantScaleStride0Attr) < compactScale0,
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                            opName_, "key_dequant_scale_stride0",
                            "key_dequant_scale_stride0 (" + std::to_string(*opParamInfo_.keyDequantScaleStride0Attr) +
                                ") is smaller than the compact value (" + std::to_string(compactScale0) + ")"),
                        return ge::GRAPH_FAILED);
        }
        if (isMxQuantMode && !keyDequantScaleStridesVec_.empty()) {
            OP_CHECK_IF(
                keyDequantScaleStridesVec_[0] <= 0 || keyDequantScaleStridesVec_[0] % MX_E8M0_SCALE_PACK_NUM != 0,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    opName_, "k_descale",
                    "When quant_mode is 3 or 5 and layout_k is PA_BBND, key_dequant_scale stride0 must be positive "
                    "and satisfy 2-element E8M0 packing alignment, but got " +
                        std::to_string(keyDequantScaleStridesVec_[0])),
                return ge::GRAPH_FAILED);
        }
    }
    OP_CHECK_IF(keyNonContiguous || scaleNonContiguous,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    opName_, "k and k_descale", "k and k_descale only support non-continuous keying on the 0-axis"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

void QLIV2InfoParser::GenerateInfo(QLIV2TilingInfo &QLIV2Info)
{
    QLIV2Info.opName = opName_;
    QLIV2Info.platformInfo = platformInfo_;
    QLIV2Info.opParamInfo = opParamInfo_;
    QLIV2Info.socVersion = socVersion_;
    QLIV2Info.npuArch = npuArch_;

    QLIV2Info.bSize = bSize_;
    QLIV2Info.n1Size = n1Size_;
    QLIV2Info.n2Size = n2Size_;
    QLIV2Info.s1Size = s1Size_;
    QLIV2Info.s2Size = s2Size_;
    QLIV2Info.gSize = gSize_;

    QLIV2Info.inputQType = inputQType_;
    QLIV2Info.inputKType = inputKType_;
    QLIV2Info.outputType = outputType_;

    QLIV2Info.blockSize = blockSize_;
    QLIV2Info.maxBlockNumPerBatch = maxBlockNumPerBatch_;

    QLIV2Info.pageAttentionFlag = (kLayout_ == DataLayout::PA_BBND);
    QLIV2Info.sparseMode = *opParamInfo_.sparseMode;
    QLIV2Info.sparseCount = *opParamInfo_.sparseCount;
    QLIV2Info.cmpRatio = *opParamInfo_.cmpRatio;
    QLIV2Info.returnValue = *opParamInfo_.returnValue;
    QLIV2Info.maxSeqlenQ = (opParamInfo_.maxSeqlenQ != nullptr) ? *opParamInfo_.maxSeqlenQ : -1;
    QLIV2Info.candidateMode = (opParamInfo_.candidateMode != nullptr) ?
                                  static_cast<uint32_t>(*opParamInfo_.candidateMode) : CANDIDATE_MODE_OFF;
    QLIV2Info.candidateTopkBlocks = (opParamInfo_.candidateTopkBlocks != nullptr) ?
                                        static_cast<uint32_t>(*opParamInfo_.candidateTopkBlocks) :
                                        CANDIDATE_TOPK_BLOCKS_FIX;
    QLIV2Info.candidateBlockSize = (opParamInfo_.candidateBlockSize != nullptr) ?
                                       static_cast<uint32_t>(*opParamInfo_.candidateBlockSize) :
                                       CANDIDATE_BLOCK_SIZE_DEFAULT;
    // ---- DCP (Decode Context Parallel, 解码上下文并行) ----
    QLIV2Info.dcpEnable = (opParamInfo_.enableDcp != nullptr) ? *opParamInfo_.enableDcp : false;
    QLIV2Info.cpWorld = (opParamInfo_.cpWorld != nullptr) ?
                            static_cast<uint32_t>(*opParamInfo_.cpWorld) : 1U;
    QLIV2Info.cpRank = (opParamInfo_.cpRank != nullptr) ?
                           static_cast<uint32_t>(*opParamInfo_.cpRank) : 0U;
    QLIV2Info.cpInterleaveSize = (opParamInfo_.cpInterleaveSize != nullptr) ?
                                     static_cast<uint32_t>(*opParamInfo_.cpInterleaveSize) : 1U;

    QLIV2Info.keyStridesVec = keyStridesVec_;
    QLIV2Info.keyDequantScaleStridesVec = keyDequantScaleStridesVec_;
    if (!keyStridesVec_.empty()) {
        uint32_t keyStride0 = static_cast<uint32_t>(keyStridesVec_[0]);
        if (*opParamInfo_.quantMode == QUANT_MODE_MXFP4) {
            // FP4 shape stride以逻辑元素计数，kernel侧以打包后的uint8为寻址单位。
            keyStride0 /= MXFP4_PACK_NUM;
        }
        QLIV2Info.keyStride0 = keyStride0;
    } else if (opParamInfo_.keyStride0Attr != nullptr && *opParamInfo_.keyStride0Attr > 0) {
        // A11: aclnn 动态调用下 GetDynamicInputStride 恒空, 由显式属性兜底 (csrc 自动取 tensor.stride(0) 传入)
        QLIV2Info.keyStride0 = static_cast<uint32_t>(*opParamInfo_.keyStride0Attr);
    } else {
        QLIV2Info.keyStride0 = 0; // 紧凑存储
    }
    if (!keyDequantScaleStridesVec_.empty()) {
        QLIV2Info.keyDequantScaleStride0 = static_cast<uint32_t>(keyDequantScaleStridesVec_[0]);
    } else if (opParamInfo_.keyDequantScaleStride0Attr != nullptr &&
               *opParamInfo_.keyDequantScaleStride0Attr > 0) {
        QLIV2Info.keyDequantScaleStride0 = static_cast<uint32_t>(*opParamInfo_.keyDequantScaleStride0Attr);
    } else if ((*opParamInfo_.quantMode == QUANT_MODE_MXFP8) || (*opParamInfo_.quantMode == QUANT_MODE_MXFP4)) {
        QLIV2Info.keyDequantScaleStride0 = static_cast<uint32_t>(blockSize_) * (headDim_ / MX_SCALE_GROUP_SIZE);
    } else {
        QLIV2Info.keyDequantScaleStride0 = 0;
    }
    // A11 校验: 显式/描述的 stride0 不得小于紧凑值 (1 轴起必须连续, 由 CheckKeyContiguous 保证;
    // 0 轴 stride < 块紧凑值意味着块内跨块, 不支持) — 见 CheckKeyContiguous 内 PA_BBND 段

    QLIV2Info.inputQLayout = qLayout_;
    QLIV2Info.inputKLayout = kLayout_;
}

ge::graphStatus QLIV2InfoParser::ParseAndCheck(QLIV2TilingInfo &QLIV2Info)
{
    if (ge::GRAPH_SUCCESS != GetOpName() || ge::GRAPH_SUCCESS != GetNpuInfo() || ge::GRAPH_SUCCESS != GetOpParaInfo() ||
        ge::GRAPH_SUCCESS != CheckRequiredParaExistence()) {
        return ge::GRAPH_FAILED;
    }

    if (ge::GRAPH_SUCCESS != GetAndCheckInOutDataType() || ge::GRAPH_SUCCESS != GetQueryKeyAndOutLayout() ||
        ge::GRAPH_SUCCESS != GetAndCheckOptionalInput()) {
        return ge::GRAPH_FAILED;
    }

    if (ge::GRAPH_SUCCESS != CheckShapeDim() || ge::GRAPH_SUCCESS != GetN1Size() ||
        ge::GRAPH_SUCCESS != GetAndCheckN2Size() || ge::GRAPH_SUCCESS != GetGSize()) {
        return ge::GRAPH_FAILED;
    }

    if (ge::GRAPH_SUCCESS != GetBatchSize() || ge::GRAPH_SUCCESS != GetS1Size() || ge::GRAPH_SUCCESS != GetHeadDim() ||
        ge::GRAPH_SUCCESS != GetS2Size()) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GRAPH_SUCCESS != ValidateInputShapesMatch() || ge::GRAPH_SUCCESS != CheckScaleShape() ||
        ge::GRAPH_SUCCESS != CheckKeyContiguous()) {
        return ge::GRAPH_FAILED;
    }

    GenerateInfo(QLIV2Info);

    return ge::GRAPH_SUCCESS;
}

// --------------------------TilingPrepare函数定义-------------------------------------
static ge::graphStatus TilingPrepareForQuantLightningIndexerV2(gert::TilingParseContext * /* context */)
{
    return ge::GRAPH_SUCCESS;
}

namespace {
constexpr uint64_t FAST_S1_TILE_ROWS = 384ULL;

bool IsFastTemplateEligible(uint32_t gSize, DataLayout layoutQ, DataLayout layoutK, int32_t sparseMode,
                            uint32_t cmpRatio, uint32_t returnValue, bool isArch22, bool isInt8)
{
    return isArch22 && isInt8 && ((gSize == GSIZE_FAST_24) || (gSize == GSIZE_FAST_32)) &&
           (layoutQ == DataLayout::TND) && (layoutK == DataLayout::PA_BBND) && (sparseMode == SPARSE_MODE_LOWER) &&
           ((cmpRatio == 1U) || (cmpRatio == 2U)) && (returnValue == 0U);
}

uint64_t FastS1Tile(uint32_t gSize)
{
    return gSize == 0U ? 0ULL : FAST_S1_TILE_ROWS / static_cast<uint64_t>(gSize);
}

uint64_t FastTileCountUpper(uint64_t t1Size, uint32_t bSize, uint32_t gSize)
{
    const uint64_t tile = FastS1Tile(gSize);
    if ((tile == 0ULL) || (bSize == 0U)) {
        return 0ULL;
    }
    return ((t1Size + tile - 1U) / tile) + static_cast<uint64_t>(bSize) - 1ULL;
}
} // namespace

// --------------------------QuantLightningIndexerV2Tiling类成员函数定义-----------------------
ge::graphStatus QuantLightningIndexerV2Tiling::DoTiling(QLIV2TilingInfo *tilingInfo)
{
    // -------------set blockdim-----------------
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(tilingInfo->platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();

    const bool isArch22 = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_2201;
    const bool candidateOff = (tilingInfo->candidateMode == CANDIDATE_MODE_OFF);
    const bool fastTemplate =
        isArch22 && candidateOff && !tilingInfo->dcpEnable && (tilingInfo->opParamInfo.sequsedQ.tensor == nullptr) &&
        (tilingInfo->opParamInfo.outputIdxOffset.tensor == nullptr) && (tilingInfo->s2Size >= 0) &&
        (tilingInfo->s2Size <= static_cast<int64_t>(std::numeric_limits<int32_t>::max() - 512)) &&
        IsFastTemplateEligible(tilingInfo->gSize, tilingInfo->inputQLayout, tilingInfo->inputKLayout,
                               tilingInfo->sparseMode, tilingInfo->cmpRatio, tilingInfo->returnValue, true,
                               tilingInfo->inputQType == ge::DT_INT8);
    if (isArch22 && (tilingInfo->gSize == GSIZE_FAST_24) && !fastTemplate) {
        OP_LOGE(tilingInfo->opName,
                "gSize=24 on arch22 requires fast template (candidate_mode=3, dcp disabled, seqused_q=None, "
                "output_idx_offset=None, int8, layout_q=TND, layout_k=PA_BBND, mask_mode=3, cmp_ratio=1/2, "
                "return_value=0).");
        return ge::GRAPH_FAILED;
    }

    constexpr uint32_t FAST_AIV_PER_GROUP = 2U;
    uint32_t blockDim = 0;
    uint32_t fastTemplateAicNum = 0;
    uint64_t fastS1Tile = 0;
    uint64_t fastTileCountUpper = 0;
    uint64_t fastWorkspaceGroupStride = 0;
    if (fastTemplate) {
        const uint64_t t1Size =
            static_cast<uint64_t>(tilingInfo->opParamInfo.query.shape->GetStorageShape().GetDim(DIM_IDX_ZERO));
        fastS1Tile = FastS1Tile(tilingInfo->gSize);
        fastTileCountUpper = FastTileCountUpper(t1Size, tilingInfo->bSize, tilingInfo->gSize);
        const uint64_t workGroupCount = fastTileCountUpper * tilingInfo->n2Size;
        fastTemplateAicNum = static_cast<uint32_t>(std::min<uint64_t>(aicNum, workGroupCount));
        if (fastTemplateAicNum == 0U) {
            OP_LOGE(tilingInfo->opName, "Fast template has no executable S1 tile.");
            return ge::GRAPH_FAILED;
        }
        blockDim = ascendcPlatform.CalcTschBlockDim(fastTemplateAicNum * FAST_AIV_PER_GROUP, fastTemplateAicNum,
                                                    fastTemplateAicNum * FAST_AIV_PER_GROUP);
    } else {
        blockDim = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum);
    }
    context_->SetBlockDim(blockDim);

    // -------------set workspacesize-----------------
    constexpr uint32_t MM1_RES_ELEM_SIZE = 4;         // 4: fp32
    constexpr uint32_t DOUBLE_BUFFER = 2;             // 双Buffer
    constexpr uint32_t M_BASE_SIZE = 256;             // m轴基本块大小
    constexpr uint32_t S2_BASE_SIZE = 2048;           // S2轴基本块大小
    constexpr uint32_t V1_RES_ELEM_SIZE = 4;          // 4: int32
    constexpr uint32_t V1_RES_ELEM_TYPE = 2;          // 保留Index和Value 2种数据
    constexpr uint32_t V1_DECODE_PARAM_ELEM_SIZE = 8; // 8: int64
    constexpr uint32_t V1_DECODE_PARAM_NUM = 16;      // Decode参数个数
    constexpr uint32_t V1_DECODE_DATA_NUM = 2;        // Decode每个核需要存储头和尾部两块数据
    constexpr uint32_t S1_BASE_SIZE = 4;              // S1轴基本块的大小
    constexpr uint32_t TOPK_MAX_SIZE = 2048;          // TopK选取个数
    constexpr uint32_t TOPK_MAX_SIZE_950 = 8192;      // A5 TopK最大选取个数
    uint64_t workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    // 主流程需Workspace大小
    if (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3510) {
        constexpr uint32_t S1_BASE_SIZE_950 = 4;
        constexpr uint32_t S2_BASE_SIZE_950 = 128;
        workspaceSize += S1_BASE_SIZE_950 * ((tilingInfo->s2Size + S2_BASE_SIZE_950 - 1) / S2_BASE_SIZE_950) *
                         S2_BASE_SIZE_950 * sizeof(uint16_t) * aicNum;
        // 临时存储Decode中间结果大小: 2(头/尾)*8(s1Base)*2(idx/value)*2048(K)*sizeof(int32)*24=6M
        workspaceSize +=
            V1_DECODE_DATA_NUM * S1_BASE_SIZE * V1_RES_ELEM_TYPE * TOPK_MAX_SIZE_950 * V1_RES_ELEM_SIZE * aicNum;
        // 临时存储Decode中间参数信息大小: 2(头/尾)*8(s1Base)*16(paramNum)*sizeof(int64_t)*24=48k
        workspaceSize += V1_DECODE_DATA_NUM * S1_BASE_SIZE * V1_DECODE_PARAM_NUM * V1_DECODE_PARAM_ELEM_SIZE * aicNum;
    } else if (fastTemplate) {
        constexpr uint64_t SCORE_RING_DEPTH = 56;
        constexpr uint64_t SCORE_ROWS = 512;
        constexpr uint64_t SCORE_STORAGE_COLS = 16;
        constexpr uint64_t TOPK_STATE_ELEM_NUM = 2;
        constexpr uint64_t WEIGHT_ELEM_BYTES = sizeof(uint16_t);
        constexpr uint64_t WORKSPACE_RESERVE = 64ULL * 1024ULL;
        constexpr uint64_t GROUP_ALIGN = 512ULL * 1024ULL;
        constexpr uint64_t FAST_WEIGHT_ROW_STRIDE_G24 = 40ULL;
        constexpr uint64_t FAST_WEIGHT_ROW_STRIDE_G32 = 32ULL;

        const uint64_t sequencePerAiv = fastS1Tile / FAST_AIV_PER_GROUP;
        const uint64_t scoreRingBytes = SCORE_RING_DEPTH * SCORE_ROWS * SCORE_STORAGE_COLS * sizeof(float);
        const uint64_t topkStateBytes =
            FAST_AIV_PER_GROUP * sequencePerAiv * TOPK_MAX_SIZE * TOPK_STATE_ELEM_NUM * sizeof(float);
        const uint64_t residentStateBytes = scoreRingBytes + topkStateBytes;

        const uint64_t weightRowStride =
            (tilingInfo->gSize == GSIZE_FAST_24) ? FAST_WEIGHT_ROW_STRIDE_G24 : FAST_WEIGHT_ROW_STRIDE_G32;
        const uint64_t weightWorkspaceBytes = fastTileCountUpper * fastS1Tile * weightRowStride * WEIGHT_ELEM_BYTES;

        if ((residentStateBytes > std::numeric_limits<uint64_t>::max() - weightWorkspaceBytes) ||
            (residentStateBytes + weightWorkspaceBytes > std::numeric_limits<uint64_t>::max() - WORKSPACE_RESERVE)) {
            OP_LOGE(tilingInfo->opName, "Fast template workspace size overflows uint64.");
            return ge::GRAPH_FAILED;
        }
        const uint64_t groupBytes = residentStateBytes + weightWorkspaceBytes + WORKSPACE_RESERVE;
        if (groupBytes > std::numeric_limits<uint64_t>::max() - (GROUP_ALIGN - 1ULL)) {
            OP_LOGE(tilingInfo->opName, "Fast template workspace alignment overflows uint64.");
            return ge::GRAPH_FAILED;
        }
        fastWorkspaceGroupStride = ((groupBytes + GROUP_ALIGN - 1ULL) / GROUP_ALIGN) * GROUP_ALIGN;
        if (fastWorkspaceGroupStride > std::numeric_limits<uint64_t>::max() / fastTemplateAicNum) {
            OP_LOGE(tilingInfo->opName, "Fast template total workspace size overflows uint64.");
            return ge::GRAPH_FAILED;
        }
        workspaceSize += fastWorkspaceGroupStride * fastTemplateAicNum;
    } else {
        uint32_t mm1ResSize = M_BASE_SIZE * S2_BASE_SIZE;
        workspaceSize += mm1ResSize * MM1_RES_ELEM_SIZE * DOUBLE_BUFFER * aicNum;
        // W 区（AIV 写、AIC 读）：对应 kernel Init 的 weightWorkspaceGm，
        // 每核 BLOCK_CUBE × mBaseSize(=S1_BASE_SIZE×gSize) × 2(双缓冲) × 2B。
        // 此前 host 漏算该区，kernel 的 offset 累计比 host 大 8~16KB/核，尾部候选区会越界。
        {
            constexpr uint32_t BLOCK_CUBE = 16;
            uint64_t weightMemSize = static_cast<uint64_t>(BLOCK_CUBE) *
                                     (static_cast<uint64_t>(S1_BASE_SIZE) * tilingInfo->gSize) * DOUBLE_BUFFER *
                                     sizeof(uint16_t);
            workspaceSize += weightMemSize * aicNum;
        }
        // Decode流程(LD)需要Workspace大小
        // 临时存储Decode中间结果大小: 2(头/尾)*8(s1Base)*2(idx/value)*2048(K)*sizeof(int32)*24=6M
        workspaceSize +=
            V1_DECODE_DATA_NUM * S1_BASE_SIZE * V1_RES_ELEM_TYPE * TOPK_MAX_SIZE * V1_RES_ELEM_SIZE * aicNum;
        // 临时存储Decode中间参数信息大小: 2(头/尾)*8(s1Base)*16(paramNum)*sizeof(int64_t)*24=48k
        workspaceSize += V1_DECODE_DATA_NUM * S1_BASE_SIZE * V1_DECODE_PARAM_NUM * V1_DECODE_PARAM_ELEM_SIZE * aicNum;
        // mode=1（candidate source）+ LD：块级 topk 分段结果备份区（与上面位置级那项同构，
        // 但每行槽位宽 = 2 × candidate_topk_blocks 个 float，是位置级的 2 倍）
        if (tilingInfo->candidateMode == CANDIDATE_MODE_SOURCE) {
            constexpr uint32_t CAND_TOPK_BLOCKS_MAX = 2048;       // 块级 topk 最大块数
            uint64_t candPairWidth = 2ULL * CAND_TOPK_BLOCKS_MAX; // 每行 value+index 对宽 (float 个数)
            workspaceSize += V1_DECODE_DATA_NUM * S1_BASE_SIZE * V1_RES_ELEM_TYPE * candPairWidth *
                             V1_RES_ELEM_SIZE * aicNum;
        }
        // D3a: 候选驱动 staging（mode=2 且传入 candidate_block_length 时）：
        // v4 单 id 计数信号量，槽数不再受 flag id 限制（8 槽流水深度），与 kernel Init 一致
        if (tilingInfo->candidateMode == CANDIDATE_MODE_CONSUMER &&
            tilingInfo->opParamInfo.candidateBlockLength.tensor != nullptr) {
            constexpr uint32_t CAND_STAGING_SLOTS = 8;    // v4 ring 深度（CAND_RING_SLOTS）
            constexpr uint32_t CAND_STAGING_TOKENS = 512; // tile = 64 块 × 8 token
            constexpr uint32_t CAND_HEAD_DIM = 128;
            // staging scale 区已删（V1 探针残留：AIC 不消费 staging scale，kscale 由 AIV 消费侧乘）
            workspaceSize += static_cast<uint64_t>(aicNum) * CAND_STAGING_SLOTS *
                             (CAND_STAGING_TOKENS * CAND_HEAD_DIM);
            // D3b: 候选分数区（s1Base 行 × 32 tile × 512 float = 256KB/核；v4 按任务奇偶双缓冲 = 512KB/核）
            constexpr uint32_t CAND_SCORE_TILES_MAX = 32; // ceil(2048 块 × 8 / 512)
            constexpr uint32_t CAND_SCORE_DOUBLE_BUF = 2; // v4 跨任务延迟消费
            workspaceSize += static_cast<uint64_t>(aicNum) * CAND_SCORE_DOUBLE_BUF * S1_BASE_SIZE *
                             CAND_SCORE_TILES_MAX * 256 * sizeof(float);
            // v22: 候选 kscale 辅助区奇偶周期 2→4（X6 根因：produce 侧单 AIV 可越过对侧
            // drain-read 覆写同 parity aux，score 区无此问题因 AIC 写被 READY 链拴住）。
            // 512KB → 1MB/核，与 kernel Init 的 CAND_AUX_SCALE_BYTES 保持一致。
            constexpr uint32_t CAND_AUX_SCALE_TILES = 128; // 4 行 × 32 tile
            constexpr uint32_t CAND_AUX_SCALE_BYTES_PER_TILE = 64 * 16 * sizeof(uint16_t); // 2KB
            constexpr uint32_t CAND_AUX_SCALE_QUAD_BUF = 4;  // aux 奇偶周期（score 仍为 2）
            workspaceSize += static_cast<uint64_t>(aicNum) * CAND_AUX_SCALE_QUAD_BUF * CAND_AUX_SCALE_TILES *
                             CAND_AUX_SCALE_BYTES_PER_TILE;
        }
    }
    size_t *workSpaces = context_->GetWorkspaceSizes(1);
    workSpaces[0] = workspaceSize;

    // -------------set tilingdata-----------------
    // candidate (two-level topk) 输入校验: mode=2 时 candidate_topk_index 必须为 [B, S1, N2, candBlocks] int32
    if (tilingInfo->candidateMode == CANDIDATE_MODE_CONSUMER) {
        OP_CHECK_IF(tilingInfo->opParamInfo.candidateTopkIndex.desc == nullptr ||
                        tilingInfo->opParamInfo.candidateTopkIndex.desc->GetDataType() != ge::DT_INT32,
                    OP_LOGE("QuantLightningIndexerV2", "candidate_topk_index dtype only supports int32."),
                    return ge::GRAPH_FAILED);
        int64_t expectSize = 0;
        if (tilingInfo->inputQLayout == DataLayout::TND) {
            // A12 修正: TND 输出布局为 [T, N2, K], T = query.shape[0], 非 B x s1Size (会双重计数)
            expectSize = tilingInfo->opParamInfo.query.shape->GetStorageShape().GetDim(0) *
                         tilingInfo->n2Size * tilingInfo->candidateTopkBlocks;
        } else {
            expectSize = static_cast<int64_t>(tilingInfo->bSize) * tilingInfo->s1Size * tilingInfo->n2Size *
                         tilingInfo->candidateTopkBlocks;
        }
        int64_t actualSize = tilingInfo->opParamInfo.candidateTopkIndex.tensor->GetShapeSize();
        OP_CHECK_IF(actualSize != expectSize,
                    OP_LOGE("QuantLightningIndexerV2",
                            "candidate_topk_index shape size must be %ld, but got %ld.", expectSize, actualSize),
                    return ge::GRAPH_FAILED);
    }
    tilingData_.set_bSize(tilingInfo->bSize);
    tilingData_.set_n2Size(tilingInfo->n2Size);
    tilingData_.set_s2Size(tilingInfo->s2Size);
    tilingData_.set_s1Size(tilingInfo->s1Size);
    tilingData_.set_sparseCount(tilingInfo->sparseCount);
    tilingData_.set_gSize(tilingInfo->gSize);
    tilingData_.set_blockSize(tilingInfo->blockSize);
    tilingData_.set_maxBlockNumPerBatch(tilingInfo->maxBlockNumPerBatch);
    tilingData_.set_sparseMode(tilingInfo->sparseMode);
    tilingData_.set_cmpRatio(tilingInfo->cmpRatio);
    tilingData_.set_returnValue(tilingInfo->returnValue);
    tilingData_.set_maxSeqlenQ(tilingInfo->maxSeqlenQ);
    tilingData_.set_keyStride0(tilingInfo->keyStride0);
    tilingData_.set_keyDequantScaleStride0(tilingInfo->keyDequantScaleStride0);
    tilingData_.set_quantMode(*tilingInfo->opParamInfo.quantMode);
    tilingData_.set_usedCoreNum(blockDim);
    // ---- candidate (two-level topk) ----
    tilingData_.set_candidateMode(tilingInfo->candidateMode);
    tilingData_.set_candidateTopkBlocks(tilingInfo->candidateTopkBlocks);
    tilingData_.set_candidateBlockSize(tilingInfo->candidateBlockSize);
    // ---- DCP (Decode Context Parallel, 解码上下文并行) ----
    tilingData_.set_dcpEnable(static_cast<uint32_t>(tilingInfo->dcpEnable));
    tilingData_.set_cpWorld(tilingInfo->cpWorld);
    tilingData_.set_cpRank(tilingInfo->cpRank);
    tilingData_.set_cpInterleaveSize(tilingInfo->cpInterleaveSize);
    tilingData_.set_fastUsedCoreNum(fastTemplateAicNum);
    tilingData_.set_fastWorkspaceGroupStride(fastWorkspaceGroupStride);
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    // -------------set tilingkey-----------------
    // DT_Q, DT_KV, DT_OUT, PAGE_ATTENTION, FLASH_DECODE, LAYOUT_T, KV_LAYOUT_T
    uint32_t inputQType = static_cast<uint32_t>(tilingInfo->inputQType);
    uint32_t inputKType = static_cast<uint32_t>(tilingInfo->inputKType);
    uint32_t outputType = static_cast<uint32_t>(tilingInfo->outputType);
    uint32_t pageAttentionFlag = static_cast<uint32_t>(tilingInfo->pageAttentionFlag);
    uint32_t inputQLayout = static_cast<uint32_t>(tilingInfo->inputQLayout);
    uint32_t inputKLayout = static_cast<uint32_t>(tilingInfo->inputKLayout);
    uint64_t tilingKey =
        GET_TPL_TILING_KEY(inputQType, inputKType, outputType, pageAttentionFlag, inputQLayout, inputKLayout);
    context_->SetTilingKey(tilingKey);
    context_->SetScheduleMode(1);

    return ge::GRAPH_SUCCESS;
}

// --------------------------Tiling函数定义---------------------------
ge::graphStatus TilingForQuantLightningIndexerV2(gert::TilingContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("QuantLightningIndexerV2", "Tiling context is null."),
                return ge::GRAPH_FAILED);
    QLIV2TilingInfo QLIV2Info;
    QLIV2InfoParser QLIV2InfoParser(context);
    if (QLIV2InfoParser.ParseAndCheck(QLIV2Info) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    QuantLightningIndexerV2Tiling QLIV2Tiling(context);
    return QLIV2Tiling.DoTiling(&QLIV2Info);
}

// --------------------------Tiling及函数TilingPrepare函数注册--------
IMPL_OP_OPTILING(VllmAscendQuantLightningIndexerV2)
    .Tiling(TilingForQuantLightningIndexerV2)
    .TilingParse<QLIV2CompileInfo>(TilingPrepareForQuantLightningIndexerV2);

} // namespace optiling
