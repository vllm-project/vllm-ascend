/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_H
#define ACLNN_MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz 的第一段接口，用于校验参数、
 * 计算 Device 侧 workspace 大小并构造算子执行器。
 * @domain aclnn_ops_infer
 * @details 算子融合 Gate/Up GroupedMatmul、SwiGLU、MXFP8 动态量化和 Down GroupedMatmul。
 * E 为专家数，M 为 token 总数，K 为输入宽度，N 为 Gate/Up 的总输出宽度，
 * H = N / 2 为 SwiGLU 输出宽度，D 为 Down 输出宽度。所有张量参数均为必传，采用连续 ND 格式。
 *
 * @param [in] x
 * 输入激活，类型为 FLOAT8_E4M3FN，形状为 [M, K]。M 大于 0，K 为 64 的正整数倍。
 * 同一专家的 token 连续存放。
 * @param [in] gateUpWeight
 * 按专家编号拼接的 Gate/Up 预打包 zN 权重，为一维 UINT8 字节张量。
 * 专家段内按 Gate32、Up32 交错排列。每个 W2 专家占 K * N / 4 字节，每个 W4 专家占 K * N / 2 字节。
 * @param [in] gateUpWeightAux
 * 按专家编号拼接的 Gate/Up 权重辅助数据，类型为 UINT8，形状为 [E * N * K / 32]。
 * W2 段保存每个 32×32 权重块的 pair LUT。W4 段在每个输出通道内沿 K 维每 32 个权重保存一个 E8M0 scale。
 * @param [in] gateUpNormScale
 * W2 Gate/Up 累加结果的逐输出通道缩放因子，类型为 UINT64，形状为 [E, N]。
 * N 为 128 的正整数倍，列顺序为 [Gate, Up]。每个元素的低 32 位保存有限 FP32 的位模式，
 * 高 32 位及最低 13 位须为 0。W4 专家对应的行也须保留。
 * @param [in] downWeight
 * 按专家编号拼接的 Down 预打包 zN 权重，为一维 UINT8 字节张量。
 * 每个 W2 专家占 H * D / 4 字节，每个 W4 专家占 H * D / 2 字节。
 * @param [in] downWeightAux
 * 按专家编号拼接的 Down 权重辅助数据，类型为 UINT8，形状为 [E * D * H / 32]。
 * W2 段保存每个 32×32 权重块的 pair LUT。W4 段在每个输出通道内沿 H 维每 32 个权重保存一个 E8M0 scale。
 * @param [in] downNormScale
 * W2 Down 累加结果的逐输出通道缩放因子，类型为 UINT64，形状为 [E, D]。
 * 编码与 gateUpNormScale 相同，W4 专家对应的行也须保留。
 * @param [in] xScale
 * 输入激活的 MXFP8 分组缩放因子，类型为 FLOAT8_E8M0，形状为 [M, K / 64, 2]。
 * 沿 K 维每 32 个元素共享一个 scale，每 64 个元素对应两个连续 scale。0xFF 为无效编码。
 * @param [in] groupList
 * 按专家编号排列的 token 数量，类型为 INT64，形状为 [E]。E 必须为正数。
 * 每个元素须为非负数，所有元素之和须等于 M。
 * @param [in] isGateUpWeightW4
 * Gate/Up 权重的专家位图，类型为 UINT32，形状为 [ceil(E / 32)]。
 * 从 0 开始编号，专家 e 对应第 floor(e / 32) 个元素的第 e % 32 位。
 * 0 表示 W2，1 表示 W4，末尾未用位须为 0。
 * @param [in] isDownWeightW4
 * Down 权重的专家位图，类型为 UINT32，形状及位编码与 isGateUpWeightW4 相同。
 * Gate/Up 使用 W4 的专家，其 Down 也须使用 W4。
 * @param [in] swigluVariant
 * SwiGLU 变种，对本次调用的所有专家生效。0 表示标准 SwiGLU，1 表示 DeepSeek-V4 限幅 SwiGLU，
 * 2 表示 Kimi SiTU-GLU。
 * @param [out] output
 * Down GroupedMatmul 的最终输出，由调用方创建并传入。类型为 BFLOAT16，形状为 [M, D]，
 * D 为 32 的正整数倍。
 * @param [out] workspaceSize 返回 Device 侧所需的 workspace 大小，单位为字节。
 * @param [out] executor 返回算子执行器，供第二段接口使用。
 * @return aclnnStatus 状态码。
 */
ACLNN_API aclnnStatus aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNzGetWorkspaceSize(
    const aclTensor* x, const aclTensor* gateUpWeight, const aclTensor* gateUpWeightAux,
    const aclTensor* gateUpNormScale, const aclTensor* downWeight, const aclTensor* downWeightAux,
    const aclTensor* downNormScale, const aclTensor* xScale, const aclTensor* groupList,
    const aclTensor* isGateUpWeightW4, const aclTensor* isDownWeightW4, int64_t swigluVariant, aclTensor* output,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz 的第二段接口，用于在指定的 ACL stream 上执行计算。
 *
 * @param [in] workspace Device 侧 workspace 的起始地址。workspaceSize 为 0 时可传 nullptr。
 * @param [in] workspaceSize 第一段接口返回的 workspace 大小，单位为字节。
 * @param [in] executor 第一段接口返回的算子执行器。
 * @param [in] stream 执行算子计算的 ACL stream。
 * @return aclnnStatus 状态码。
 */
ACLNN_API aclnnStatus aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
