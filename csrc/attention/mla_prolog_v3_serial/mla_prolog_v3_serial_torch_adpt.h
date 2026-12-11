/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
 */
#ifndef MLA_PROLOG_V3_SERIAL_TORCH_ADPT_H
#define MLA_PROLOG_V3_SERIAL_TORCH_ADPT_H

#include <string>
#include <vector>

#include "mla_prolog_matmul_v3_serial/op_api/aclnn_mla_prolog_matmul_v3_serial.h"
#include "mla_prolog_norm_serial/op_api/aclnn_mla_prolog_norm_serial.h"
#include "mla_prolog_qc_qr_split_serial/op_api/aclnn_mla_prolog_qc_qr_split_serial.h"

namespace vllm_ascend {
namespace {
constexpr int64_t WEIGHT_QUANT_FULL = 2;
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_mla_prolog_norm_serial(
    const at::Tensor &x, const at::Tensor &gammaQ, const at::Tensor &gammaKv,
    const c10::optional<at::Tensor> &sin, const c10::optional<at::Tensor> &cos,
    const c10::optional<at::Tensor> &index, const c10::optional<at::Tensor> &clipAlpha,
    const c10::optional<at::Tensor> &smoothScales, at::Tensor &kvCache, at::Tensor &krCache,
    const c10::optional<at::Tensor> &dequantScaleW, const c10::optional<at::Tensor> &dequantScaleX,
    int64_t weightQuantMode, int64_t kvCacheQuantMode, int64_t tileSize,
    double epsQ, double epsKv, c10::string_view cacheMode, double qcQrScale, double kcScale)
{
    TORCH_CHECK(x.dim() >= 2, "npu_mla_prolog_norm_serial expects x.dim() >= 2, got ", x.dim());
    TORCH_CHECK(gammaQ.dim() == 1, "npu_mla_prolog_norm_serial expects 1D gamma_q, got ", gammaQ.dim());
    TORCH_CHECK(gammaKv.dim() == 1, "npu_mla_prolog_norm_serial expects 1D gamma_kv, got ", gammaKv.dim());
    const bool fullQuant = weightQuantMode == WEIGHT_QUANT_FULL;
    int64_t rows = 1;
    for (int64_t axis = 0; axis + 1 < x.dim(); ++axis) {
        rows *= x.size(axis);
    }
    std::vector<int64_t> normalizedShape(x.sizes().begin(), x.sizes().end());
    normalizedShape.back() = gammaQ.numel();
    auto normalized = at::empty(fullQuant ? std::vector<int64_t>{0} : normalizedShape,
                                x.options().dtype(at::kBFloat16));
    auto quantized = at::empty(fullQuant ? std::vector<int64_t>{rows, gammaQ.numel()}
                                         : std::vector<int64_t>{0},
                               x.options().dtype(at::kChar));
    auto quantScale = at::empty(fullQuant ? std::vector<int64_t>{rows} : std::vector<int64_t>{0},
                                x.options().dtype(at::kFloat));
    at::Tensor sinTensor = sin.value_or(at::Tensor());
    at::Tensor cosTensor = cos.value_or(at::Tensor());
    at::Tensor indexTensor = index.value_or(at::Tensor());
    at::Tensor clipTensor = clipAlpha.value_or(at::Tensor());
    at::Tensor smoothTensor = smoothScales.value_or(at::Tensor());
    at::Tensor scaleWTensor = dequantScaleW.value_or(at::Tensor());
    at::Tensor scaleXTensor = dequantScaleX.value_or(at::Tensor());
    std::string cacheModeStr(cacheMode);
    const char *cacheModePtr = cacheModeStr.c_str();
    EXEC_NPU_CMD(aclnnMlaPrologNormSerial,
                 x, gammaQ, gammaKv, sinTensor, cosTensor, indexTensor, clipTensor, smoothTensor,
                 kvCache, krCache, scaleWTensor, scaleXTensor,
                 normalized, quantized, quantScale, weightQuantMode, kvCacheQuantMode, tileSize,
                 epsQ, epsKv, cacheModePtr, qcQrScale, kcScale);
    return {normalized, quantized, quantScale};
}

std::tuple<at::Tensor, at::Tensor> npu_mla_prolog_qc_qr_split_serial(
    const at::Tensor &input, const c10::optional<at::Tensor> &ropeSin,
    const c10::optional<at::Tensor> &ropeCos, const c10::optional<at::Tensor> &dequantScaleW,
    const c10::optional<at::Tensor> &dequantScaleX,
    int64_t numHeads, int64_t dimHead, int64_t dimRope, int64_t tokenGroup)
{
    TORCH_CHECK(input.dim() >= 2, "npu_mla_prolog_qc_qr_split_serial expects input.dim() >= 2, got ", input.dim());
    int64_t totalTokens = 1;
    for (int64_t axis = 0; axis + 1 < input.dim(); ++axis) {
        totalTokens *= input.size(axis);
    }
    std::vector<int64_t> qrShape(input.sizes().begin(), input.sizes().end());
    qrShape.back() = numHeads;
    qrShape.push_back(dimRope);
    auto qc = at::empty({numHeads, totalTokens, dimHead}, input.options().dtype(at::kBFloat16));
    auto queryRope = at::empty(qrShape, input.options().dtype(at::kBFloat16));
    at::Tensor sinTensor = ropeSin.value_or(at::Tensor());
    at::Tensor cosTensor = ropeCos.value_or(at::Tensor());
    at::Tensor scaleWTensor = dequantScaleW.value_or(at::Tensor());
    at::Tensor scaleXTensor = dequantScaleX.value_or(at::Tensor());
    EXEC_NPU_CMD(aclnnMlaPrologQcQrSplitSerial,
                 input, sinTensor, cosTensor, scaleWTensor, scaleXTensor,
                 qc, queryRope, numHeads, dimHead, dimRope, tokenGroup);
    return {qc, queryRope};
}

at::Tensor npu_mla_prolog_matmul_v3_serial(const at::Tensor &x, const at::Tensor &weight)
{
    TORCH_CHECK(x.dim() >= 2, "npu_mla_prolog_matmul_v3_serial expects x.dim() >= 2, got ", x.dim());
    TORCH_CHECK(weight.dim() == 2, "npu_mla_prolog_matmul_v3_serial expects 2D weight, got ", weight.dim());
    std::vector<int64_t> outputShape(x.sizes().begin(), x.sizes().end());
    outputShape.back() = weight.size(1);
    auto output = at::empty(outputShape, x.options());
    EXEC_NPU_CMD(aclnnMlaPrologMatmulV3Serial, x, weight, output);
    return output;
}

} // namespace vllm_ascend

#endif // MLA_PROLOG_V3_SERIAL_TORCH_ADPT_H
