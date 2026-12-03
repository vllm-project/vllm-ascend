/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if defined(__CCE_KT_TEST__) && !defined(__aicore__)
#define __aicore__
#endif

#include "kernel_operator.h"
#include "kernel_tensor.h"
#include "gate_w2_tiling.h"
#include "gate_w2_post_tiling.h"
#include "gate_w2_swiglu_quant.h"
#include "../../mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_route.h"

using namespace AscendC;
using namespace MicroAPI;

static_assert(kFusedWorkspaceBytes == ::MixedW2W4Post::kWorkspaceBytes,
              "post workspace size mismatch");
static_assert(kFusedPostOffset + kFusedPostBytes == kFusedUbBytes,
              "post UB must occupy the top 60 KiB");
static_assert(kFusedMaxQuantBytes + ::MixedW2W4Post::kWorkspaceBytes <= kFusedMatrixBytes,
              "quant output and workspace exceed the Up slot");
static_assert(kMixedW2W4MaxTileM <= kFusedPostRows,
              "one-tile delayed Post requires one M post block per MatMul tile");

#ifdef __DAV_C310_VEC__

class ComponentKernel {
private:
    static constexpr uint64_t kInputBufferCount = 3;
    static constexpr uint64_t kOutputBufferCount = 2;
    static constexpr uint64_t kDataBlockBytes = 32;

    struct PendingPost {
        FusedPostTile post;
        uint64_t global_row;
        uint64_t hidden_column;
        bool valid;
    };

    // 使用 DIST_UNPACK4_B8 解码动态 KxN tile。
    // 每个 N32xK32 块共享一个 LUT；每个 K1 后保留一行输出 padding，避免 UB bank conflict。
    __aicore__ inline void DecodeW2Lut(__ubuf__ void *a, __ubuf__ void *table,
                                      __ubuf__ void *out, uint16_t n1_blocks,
                                      uint16_t k1_blocks)
    {
        constexpr uint16_t kK0 = 16;
        constexpr uint16_t kPackedN0Bytes = 8;
        constexpr uint16_t kK1BlocksPerLut = 2;
        constexpr uint16_t kPackedBytesPerRepeat = 64;
        constexpr uint16_t kDecodedBytesPerRepeat = 256;
        constexpr uint16_t kRepeatsPerK1 = 2;
        constexpr uint16_t kBankStrideRows = 1;

        __VEC_SCOPE__ {
            MaskReg mask_all32 = CreateMask<uint32_t, MaskPattern::ALL>();
            MaskReg mask_all8 = CreateMask<uint8_t, MaskPattern::ALL>();

            RegTensor<uint16_t> reg_table;
            RegTensor<uint32_t> reg_packed_w32;
            RegTensor<uint32_t> reg_high_nibble;
            RegTensor<uint32_t> reg_high_index;
            RegTensor<uint32_t> reg_index_word;
            RegTensor<uint32_t> reg_index_mask;
            RegTensor<int32_t> reg_shift_right4;
            RegTensor<int32_t> reg_shift_left16;
            RegTensor<uint16_t> reg_value;

            Duplicate(reg_shift_right4, static_cast<int32_t>(4), mask_all32);
            Duplicate(reg_shift_left16, static_cast<int32_t>(16), mask_all32);
            Duplicate(reg_index_mask, static_cast<uint32_t>(0x000F000F), mask_all32);

            for (uint16_t n1 = 0; n1 < n1_blocks; ++n1) {
                for (uint16_t lut_k = 0; lut_k < static_cast<uint16_t>(k1_blocks / kK1BlocksPerLut); ++lut_k) {
                    // 本地 LUT 为 [N/32,K/32,32 Byte]，每个 LUT 对应 2 个 K1 分形。
                    const uint16_t table_index = n1 * (k1_blocks / kK1BlocksPerLut) + lut_k;
                    // Gather 只使用前 16 个 uint16 项，其余读入内容不参与结果，无需 LUT 尾部 padding。
                    DataCopy(reg_table, (__ubuf__ uint16_t *)table + table_index * 16);

                    for (uint16_t local_k1 = 0; local_k1 < kK1BlocksPerLut; ++local_k1) {
                        const uint16_t k1 = lut_k * kK1BlocksPerLut + local_k1;
                        const uint64_t packed_k1_offset =
                            (static_cast<uint64_t>(n1) * k1_blocks + k1) * kK0 * kPackedN0Bytes;
                        const uint64_t output_k1_offset =
                            (static_cast<uint64_t>(n1) * k1_blocks + k1) * (kK0 + kBankStrideRows) * 32;

                        for (uint16_t repeat = 0; repeat < kRepeatsPerK1; ++repeat) {
                            // 每次将 64 个 packed Byte 零扩展为 64 个 uint32 lane。
                            DataCopy<uint32_t, MicroAPI::LoadDist::DIST_UNPACK4_B8>(
                                reg_packed_w32, (__ubuf__ uint32_t *)a +
                                                    (packed_k1_offset + repeat * kPackedBytesPerRepeat) / sizeof(uint32_t));

                            // 在 uint32 的低/高 16 bit 中直接构造两个 pair-LUT 索引。
                            ShiftRight(reg_high_nibble, reg_packed_w32, reg_shift_right4, mask_all32);
                            ShiftLeft(reg_high_index, reg_high_nibble, reg_shift_left16, mask_all32);
                            Or(reg_index_word, reg_packed_w32, reg_high_index, mask_all32);
                            And(reg_index_word, reg_index_word, reg_index_mask, mask_all32);

                            Gather(reg_value, reg_table, (RegTensor<uint16_t> &)reg_index_word);
                            DataCopy((__ubuf__ uint8_t *)out + output_k1_offset + repeat * kDecodedBytesPerRepeat,
                                     (RegTensor<uint8_t> &)reg_value, mask_all8);
                        }
                    }
                }
            }
        }
    }

    // GM->UB包装层使用Byte length和相邻block起点间的Byte pitch；
    // Ascend C DataCopyParams使用32 Byte blockLen和块尾gap。
    __aicore__ inline void CopyGmToUb(__ubuf__ void *ub, __gm__ void *gm, uint64_t burst_count,
                                uint64_t burst_bytes, uint64_t destination_pitch_bytes,
                                uint64_t source_pitch_bytes)
    {
        const uint64_t source_gap_bytes =
            burst_count > 1 ? source_pitch_bytes - burst_bytes : 0;
        const uint64_t destination_gap_bytes =
            burst_count > 1 ? destination_pitch_bytes - burst_bytes : 0;
        const uint64_t destination_span_bytes = burst_count > 1 ?
            (burst_count - 1) * destination_pitch_bytes + burst_bytes : burst_bytes;

        AscendC::GlobalTensor<uint8_t> source;
        source.SetGlobalBuffer((__gm__ uint8_t *)gm);
        AscendC::LocalTensor<uint8_t> destination(
            AscendC::TPosition::VECIN, static_cast<uint64_t>((uint64_t)ub), destination_span_bytes);
        AscendC::DataCopyParams params;
        params.blockCount = static_cast<uint16_t>(burst_count);
        params.blockLen = static_cast<uint16_t>(burst_bytes / kDataBlockBytes);
        params.srcGap = static_cast<uint16_t>(source_gap_bytes / kDataBlockBytes);
        params.dstGap = static_cast<uint16_t>(destination_gap_bytes / kDataBlockBytes);
        AscendC::DataCopy(destination, source, params);
    }

    // UB->L1包装层与Ascend C高维DataCopy均使用32 Byte block/gap。
    __aicore__ inline void CopyUbToL1(__cbuf__ void *l1, __ubuf__ void *ub, uint64_t burst_count,
                                uint64_t burst_length_blocks, uint64_t destination_gap_blocks,
                                uint64_t source_gap_blocks)
    {
        const uint64_t block_bytes = burst_length_blocks * kDataBlockBytes;
        const uint64_t source_pitch_bytes = block_bytes + source_gap_blocks * kDataBlockBytes;
        const uint64_t destination_pitch_bytes = block_bytes + destination_gap_blocks * kDataBlockBytes;
        const uint64_t source_span_bytes = (burst_count - 1) * source_pitch_bytes + block_bytes;
        const uint64_t destination_span_bytes =
            (burst_count - 1) * destination_pitch_bytes + block_bytes;

        AscendC::LocalTensor<uint8_t> source(
            AscendC::TPosition::VECOUT, static_cast<uint64_t>((uint64_t)ub), source_span_bytes);
        AscendC::LocalTensor<uint8_t> destination(
            AscendC::TPosition::B1, static_cast<uint64_t>((uint64_t)l1), destination_span_bytes);
        AscendC::DataCopyParams params;
        params.blockCount = static_cast<uint16_t>(burst_count);
        params.blockLen = static_cast<uint16_t>(burst_length_blocks);
        params.srcGap = static_cast<uint16_t>(source_gap_blocks);
        params.dstGap = static_cast<uint16_t>(destination_gap_blocks);
        AscendC::DataCopy(destination, source, params);
    }

    __aicore__ inline void InitBuffer()
    {
        const uint64_t small_elements = narrow_nbs * small_aiv_kbs;
        const uint64_t middle_elements = narrow_nbs * middle_aiv_kbs;
        const uint64_t wide_elements = wide_nbs * middle_aiv_kbs;
        const uint64_t narrow_elements = small_elements > middle_elements ? small_elements : middle_elements;
        const uint64_t max_elements = narrow_elements > wide_elements ? narrow_elements : wide_elements;
        const uint64_t packed_bytes = max_elements / 4;
        const uint64_t decoded_bytes = max_elements * 17 / 16;
        const uint64_t small_lut_count = (small_aiv_kbs / 32) * (narrow_nbs / 32);
        const uint64_t middle_lut_count = (middle_aiv_kbs / 32) * (narrow_nbs / 32);
        const uint64_t wide_lut_count = (middle_aiv_kbs / 32) * (wide_nbs / 32);
        const uint64_t narrow_lut_count = small_lut_count > middle_lut_count ? small_lut_count : middle_lut_count;
        const uint64_t lut_count = narrow_lut_count > wide_lut_count ? narrow_lut_count : wide_lut_count;
        const uint64_t table_bytes = lut_count * 32;
        const uint64_t ub_bytes = kInputBufferCount * packed_bytes +
            kOutputBufferCount * decoded_bytes + kInputBufferCount * table_bytes;
        AscendC::LocalTensor<uint8_t> ub_storage(AscendC::TPosition::VECCALC, 0, ub_bytes);
        __ubuf__ uint8_t *ub_base = (__ubuf__ uint8_t *)ub_storage.GetPhyAddr();

        // packed W 与 LUT 使用3 buffer，decoded输出保持ping-pong双缓冲。
        // 所有反量化buffer都位于低196KiB，不能进入独立Post区。
        a[0] = (__ubuf__ void *)ub_base;
        a[1] = (__ubuf__ void *)(ub_base + packed_bytes);
        a[2] = (__ubuf__ void *)(ub_base + 2 * packed_bytes);
        b[0] = (__ubuf__ void *)(ub_base + kInputBufferCount * packed_bytes);
        b[1] = (__ubuf__ void *)(ub_base + kInputBufferCount * packed_bytes + decoded_bytes);
        table[0] = (__ubuf__ void *)(ub_base + kInputBufferCount * packed_bytes +
                                     kOutputBufferCount * decoded_bytes);
        table[1] = (__ubuf__ void *)((__ubuf__ uint8_t *)table[0] + table_bytes);
        table[2] = (__ubuf__ void *)((__ubuf__ uint8_t *)table[1] + table_bytes);

        // 与 AIC 共用两个 256 KiB L1 槽，B 起点按当前档位的 A 容量计算。
        AscendC::LocalTensor<uint8_t> l1_storage(
            AscendC::TPosition::B1, 0, 2 * kMixedW2W4L1SlotBytes);
        l1_base = (__cbuf__ void *)l1_storage.GetPhyAddr();
    }

    __aicore__ inline void ProcessTile(__gm__ uint8_t *group_b, __gm__ uint8_t *group_table,
                                       MixedW2W4NTileDesc n_tile, uint64_t mode, uint64_t &cnt_k)
    {
        const uint64_t k0 = 16;
        const uint64_t n0 = 32;
        const uint64_t codebook_k = 32;
        const uint64_t codebook_n = 32;
        const bool small_tile = mode == MIXED_W2_W4_SMALL;
        const bool wide_tile = mode == MIXED_W2_W4_WIDE;
        const uint64_t tile_n = n_tile.extent;
        const uint64_t n_begin = n_tile.offset;
        const uint64_t aic_kbs = small_tile ? small_aic_kbs : middle_aic_kbs;
        const uint64_t a1_m_capacity =
            small_tile ? small_m_limit : (wide_tile ? wide_m_limit : kMixedW2W4MaxTileM);
        const uint64_t a1_bytes = a1_m_capacity * aic_kbs;
        const uint64_t n1_blocks = tile_n / n0;
        const uint64_t kb = MixedW2W4KTileCount(K, aic_kbs);
        const uint64_t k_codebook_count = K / codebook_k;

        for (uint64_t ki = 0; ki < kb; ++ki) {
            const MixedW2W4KTileDesc k_tile = MixedW2W4GetKTile(K, aic_kbs, ki);
            const uint64_t actual_aiv_k = k_tile.extent / 2;
            const uint64_t k0_blocks = actual_aiv_k / k0;
            const uint64_t codebook_k_blocks = actual_aiv_k / codebook_k;
            const uint64_t input_id = cnt_k % kInputBufferCount;
            const uint64_t output_id = cnt_k & (kOutputBufferCount - 1);
            const uint64_t aiv_k_begin = k_tile.offset + static_cast<uint64_t>(subid) * actual_aiv_k;
            const uint64_t k0_block_begin = aiv_k_begin / k0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(input_id);

            // 两个 AIV 读取同一 N tile 的相邻 K 半区。
            const uint64_t n1_begin = n_begin / n0;
            __gm__ uint8_t *packed_source =
                group_b + (n1_begin * (K / k0) + k0_block_begin) * k0 * (n0 / 4);
            CopyGmToUb(a[input_id], packed_source, n1_blocks, actual_aiv_k * (n0 / 4),
                  actual_aiv_k * (n0 / 4),
                  K * (n0 / 4));

            // LUT 全局排布 [N/32,K/32,32]；每个 N32 内连续搬运当前 K tile 的码表。
            const uint64_t n_group = n_begin / codebook_n;
            const uint64_t codebook_k_block_begin = k0_block_begin / (codebook_k / k0);
            __gm__ uint8_t *table_source =
                group_table + (n_group * k_codebook_count + codebook_k_block_begin) * 32;
            CopyGmToUb(table[input_id], table_source, n1_blocks, codebook_k_blocks * 32, codebook_k_blocks * 32,
                  k_codebook_count * 32);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(input_id);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(input_id);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(output_id);

            DecodeW2Lut(a[input_id], table[input_id], b[output_id],
                        static_cast<uint16_t>(n1_blocks), static_cast<uint16_t>(k0_blocks));

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(output_id);
            // W/table 在 V 完成后即可释放，不需要等待 decoded 输出完成 MTE3。
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(input_id);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(output_id);

            // 等待 AIC 释放对应的 L1B ping-pong buffer。
            AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE3>(output_id * 2);

            // 两个 AIV 写入共享 L1B 的相邻 K1 半区，MTE3 同时去除 UB padding。
            for (uint64_t n1 = 0; n1 < n1_blocks; ++n1) {
                __cbuf__ uint8_t *l1_destination = (__cbuf__ uint8_t *)l1_base +
                    output_id * kMixedW2W4L1SlotBytes + a1_bytes +
                    (n1 * (2 * k0_blocks) + static_cast<uint64_t>(subid) * k0_blocks) * k0 * n0;
                __ubuf__ uint8_t *ub_source =
                    (__ubuf__ uint8_t *)b[output_id] + n1 * k0_blocks * (k0 + 1) * n0;
                CopyUbToL1(l1_destination, ub_source, k0_blocks, k0, 0, 1);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(output_id);
            // 通知 AIC：当前 B 半区已就绪。
            AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE3>(output_id * 2 + 1);
            ++cnt_k;
        }
    }

    __aicore__ inline void CopyAlignedRowsToGm(
        __gm__ uint8_t *destination, __ubuf__ uint8_t *source,
        uint64_t rows, uint64_t row_bytes,
        uint64_t destination_pitch_bytes, uint64_t source_pitch_bytes)
    {
        if (rows == 0) return;
        const uint64_t source_gap_bytes = source_pitch_bytes - row_bytes;
        const uint64_t destination_gap_bytes = destination_pitch_bytes - row_bytes;
        const uint64_t source_span_bytes =
            (rows - 1) * source_pitch_bytes + row_bytes;

        AscendC::GlobalTensor<uint8_t> destination_tensor;
        destination_tensor.SetGlobalBuffer(destination);
        AscendC::LocalTensor<uint8_t> source_tensor(
            AscendC::TPosition::VECOUT, static_cast<uint64_t>((uint64_t)source), source_span_bytes);
        AscendC::DataCopyParams params;
        params.blockCount = static_cast<uint16_t>(rows);
        params.blockLen = static_cast<uint16_t>(row_bytes / kDataBlockBytes);
        params.srcGap = static_cast<uint16_t>(source_gap_bytes / kDataBlockBytes);
        params.dstGap = static_cast<uint16_t>(destination_gap_bytes / kDataBlockBytes);
        AscendC::DataCopy(destination_tensor, source_tensor, params);
    }

    __aicore__ inline void CopyCompactRowsToGm(
        __gm__ uint8_t *destination, __ubuf__ uint8_t *source,
        uint64_t rows, uint64_t row_bytes,
        uint64_t destination_pitch_bytes, uint64_t source_pitch_bytes)
    {
        if (rows == 0) return;
        // scale 每行只有 1~6 Byte，UB 中按实际字节紧密排列。Compact 模式只在
        // 整批末尾补齐；srcStride 的单位是 32 Byte，dstStride 的单位是 Byte。
        const uint64_t source_gap_bytes = source_pitch_bytes - row_bytes;
        const uint64_t destination_gap_bytes = destination_pitch_bytes - row_bytes;
        const uint64_t source_span_bytes =
            (rows - 1) * source_pitch_bytes + row_bytes;

        AscendC::GlobalTensor<uint8_t> destination_tensor;
        destination_tensor.SetGlobalBuffer(destination);
        AscendC::LocalTensor<uint8_t> source_tensor(
            AscendC::TPosition::VECOUT, static_cast<uint64_t>((uint64_t)source), source_span_bytes);
        const AscendC::DataCopyExtParams params {
            static_cast<uint16_t>(rows),
            static_cast<uint32_t>(row_bytes),
            static_cast<int64_t>(source_gap_bytes / kDataBlockBytes),
            static_cast<int64_t>(destination_gap_bytes),
            0
        };
        AscendC::DataCopyPad<uint8_t, AscendC::PaddingMode::Compact>(
            destination_tensor, source_tensor, params);
    }

    __aicore__ inline void ProcessPost(FusedPostTile post, uint64_t global_row,
                                       uint64_t hidden_column)
    {
        AscendC::LocalTensor<uint8_t> post_storage(
            AscendC::TPosition::VECCALC, kFusedPostOffset, kFusedPostBytes);
        __ubuf__ uint8_t *post_ub = (__ubuf__ uint8_t *)post_storage.GetPhyAddr();
        __ubuf__ bfloat16_t *gate =
            (__ubuf__ bfloat16_t *)(post_ub + kFusedGateOffset);
        __ubuf__ bfloat16_t *up =
            (__ubuf__ bfloat16_t *)(post_ub + kFusedUpOffset);
        const uint64_t rows = FusedSubRows(
            post.rows, post.columns, static_cast<uint64_t>(subid));
        const uint64_t row_begin = global_row + post.row +
            FusedSubRowBegin(post.rows, post.columns, static_cast<uint64_t>(subid));
        const uint64_t column_begin = hidden_column + post.column;
        const uint64_t hidden = N / 2;
        const uint64_t workspace_offset = FusedWorkspaceOffset(rows, post.columns);
        __ubuf__ uint8_t *workspace =
            (__ubuf__ uint8_t *)up + workspace_offset;

        // ready保证延迟一拍的Gate/Up已经写入独立Post区；event 2保证
        // 上一次H/scale写回完成后才由V复用Up/workspace。反量化ring位于
        // 独立的低196KiB，这里不排空它们。
        AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_V>(kFusedPostReady);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
        ::MixedW2W4Post::RunSwigluQuant<true>(gate, up, workspace, static_cast<uint32_t>(rows),
                      static_cast<uint32_t>(post.columns), swiglu_variant);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
        __gm__ uint8_t *h = (__gm__ uint8_t *)h_gm;
        __gm__ uint8_t *scale = (__gm__ uint8_t *)h_scale_gm;
        if (rows != 0) {
            // FP8输出已复用Up区；H和scale目的地址独立，分别发出一次多行搬运。
            CopyAlignedRowsToGm(h + row_begin * hidden + column_begin,
                                (__ubuf__ uint8_t *)up, rows, post.columns,
                                hidden, post.columns);
            CopyCompactRowsToGm(scale + row_begin * (hidden / 32) + column_begin / 32,
                                workspace + ::MixedW2W4Post::kScaleOffset, rows,
                                post.columns / 32, hidden / 32,
                                post.columns / 32);
        }
        // free和完成事件都排在两次GM写回之后。AIV不在这里等待MTE3，
        // 下一tile可以先执行MTE2/V，借其反量化准备阶段隐藏Post写回。
        AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE3>(kFusedPostFree);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
    }

    __aicore__ inline void ProcessFusedTile(__gm__ uint8_t *group_b,
                                            __gm__ uint8_t *group_table,
                                            MixedW2W4NTileDesc n_tile,
                                            MixedW2W4TileDesc m_tile,
                                            uint64_t group_row, uint64_t &cnt_k,
                                            PendingPost &pending_post)
    {
        // 先完成当前tile全部K段的反量化。随后才提交上一tile的Post，
        // 因而同一PIPE_MTE3上当前UB->L1一定排在上一tile的H/scale写回之前。
        ProcessTile(group_b, group_table, n_tile, m_tile.mode, cnt_k);
        if (pending_post.valid) {
            ProcessPost(pending_post.post, pending_post.global_row,
                        pending_post.hidden_column);
        }

        // Host保证M tile<=256且hidden N tile<=192，所以每个MatMul tile
        // 恰好对应一个Post tile；仅保存描述符，不增加UB数据buffer。
        pending_post.post = FusedGetPost(m_tile.rows, n_tile.extent, 0);
        pending_post.global_row = group_row + m_tile.offset;
        pending_post.hidden_column = n_tile.offset / 2;
        pending_post.valid = true;
    }

public:
    __aicore__ inline void Init(uint64_t g, uint64_t k, uint64_t n, __gm__ void *group_list, __gm__ void *a,
                               __gm__ void *a_scale, __gm__ void *b, __gm__ void *table, __gm__ void *quant_scale, __gm__ void *h, __gm__ void *h_scale,
                               __gm__ void *tiling, __gm__ void *is_weight_w4,
                               uint64_t swiglu_variant_value)
    {
        G = g;
        K = k;
        N = n;
        group_list_gm = group_list;
        a_gm = a;
        a_scale_gm = a_scale;
        b_gm = b;
        table_gm = table;
        (void)quant_scale;
        h_gm = h;
        h_scale_gm = h_scale;
        is_weight_w4_gm = is_weight_w4;
        swiglu_variant = swiglu_variant_value;
        __gm__ MixedW2W4TilingData *tiling_data = (__gm__ MixedW2W4TilingData *)tiling;
        narrow_nbs = tiling_data->narrow_nbs;
        wide_nbs = tiling_data->wide_nbs;
        small_m_limit = tiling_data->small_m_limit;
        n_only_mode = tiling_data->n_only_mode;
        wide_m_start = tiling_data->wide_m_start;
        wide_m_limit = tiling_data->wide_m_limit;
        small_aiv_kbs = tiling_data->small_aiv_kbs;
        small_aic_kbs = tiling_data->small_aic_kbs;
        middle_aiv_kbs = tiling_data->middle_aiv_kbs;
        middle_aic_kbs = tiling_data->middle_aic_kbs;
        // In mix(1, 2), GetBlockIdx() is the flattened AIV logical index.
        // Convert it back to the AIC/AIV group index so both sides select
        // exactly the same M/N tile before exchanging cross-core flags.
        coreid = static_cast<int32_t>(AscendC::GetBlockIdx() / AscendC::GetSubBlockNum());
        subid = AscendC::GetSubBlockIdx() & 1;
        InitBuffer();
    }

    __aicore__ inline void Process()
    {
        // AIC/AIV 使用同一组 M/N 映射，subid 选择相邻 K 半区。
        const uint64_t codebook_k = 32;
        const uint64_t codebook_n = 32;
        const uint64_t n_group_count = N / codebook_n;

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
        // 独立Post区初始为空。free让AIC可以写入第一个Gate/Up；
        // 完成事件为第一次run_post提供初始token。
        AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE3>(kFusedPostFree);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);

        __gm__ uint8_t *b_base = (__gm__ uint8_t *)b_gm;
        __gm__ uint8_t *table_base = (__gm__ uint8_t *)table_gm;
        __gm__ int64_t *group_list = (__gm__ int64_t *)group_list_gm;
        const uint64_t w2_b_group_bytes = N * K / 4;
        const uint64_t w4_b_group_bytes = N * K / 2;
        const uint64_t w2_table_group_bytes = (K / codebook_k) * n_group_count * 32;
        const uint64_t w4_table_group_bytes = N * K / 32;

        uint64_t row_begin = 0;
        uint64_t b_offset = 0;
        uint64_t table_offset = 0;
        // 动态核数：AIC 与 AIV 使用同一组 M/N 映射，block_num 为逻辑 Block 数。
        const uint64_t block_num = static_cast<uint64_t>(AscendC::GetBlockNum());
        // 跨 expert 轮转游标：决定本 expert 内本核的第一个任务编号。
        uint64_t task_base_mod = 0;
        // Pending跨group保存，使单tile expert也能用下一expert的反量化
        // 隐藏上一expert的Post；输出地址完整保存在描述符中。
        PendingPost pending_post {};
        // AIC/AIV 同步跳过空组，event 保护跨组复用的共享 L1B。
        for (uint64_t group_id = 0; group_id < G; ++group_id) {
            const bool is_weight_w4 = ::MixedW2W4IsWeightW4((__gm__ uint32_t *)is_weight_w4_gm, group_id);
            __gm__ uint8_t *group_b = b_base + b_offset;
            __gm__ uint8_t *group_table = table_base + table_offset;
            b_offset += is_weight_w4 ? w4_b_group_bytes : w2_b_group_bytes;
            table_offset += is_weight_w4 ? w4_table_group_bytes : w2_table_group_bytes;
            const int64_t signed_group_m = group_list[group_id];
            if (signed_group_m <= 0) {
                continue;
            }
            const uint64_t group_m = static_cast<uint64_t>(signed_group_m);
            if (is_weight_w4) {
                row_begin += group_m;
                continue;
            }
            const bool wide_group = MixedW2W4IsWideGroup(group_m, n_only_mode, wide_m_start);
            uint64_t cnt_k = 0;
            if (n_only_mode != 0) {
                const uint64_t nb = MixedW2W4NTileCount(N, narrow_nbs);
                const uint64_t first_task = (static_cast<uint64_t>(coreid) + block_num - task_base_mod) % block_num;
                task_base_mod = (task_base_mod + nb % block_num) % block_num;
                const uint64_t m_tile_count = MixedW2W4NOnlyTileCount(group_m);
                for (uint64_t ni = first_task; ni < nb; ni += block_num) {
                    const MixedW2W4NTileDesc n_tile = MixedW2W4GetNTile(N, narrow_nbs, ni);
                    for (uint64_t mi = 0; mi < m_tile_count; ++mi) {
                        ProcessFusedTile(group_b, group_table, n_tile,
                                         MixedW2W4GetNOnlyTile(group_m, mi, small_m_limit),
                                         row_begin, cnt_k, pending_post);
                    }
                }
            } else if (!wide_group) {
                const uint64_t nb = MixedW2W4NTileCount(N, narrow_nbs);
                const uint64_t first_task = (static_cast<uint64_t>(coreid) + block_num - task_base_mod) % block_num;
                task_base_mod = (task_base_mod + nb % block_num) % block_num;
                const uint64_t m_tile_count = MixedW2W4NarrowTileCount(group_m);
                for (uint64_t ni = first_task; ni < nb; ni += block_num) {
                    const MixedW2W4NTileDesc n_tile = MixedW2W4GetNTile(N, narrow_nbs, ni);
                    for (uint64_t mi = 0; mi < m_tile_count; ++mi) {
                        ProcessFusedTile(group_b, group_table, n_tile,
                                         MixedW2W4GetNarrowTile(group_m, mi, small_m_limit),
                                         row_begin, cnt_k, pending_post);
                    }
                }
            } else {
                const uint64_t nb = MixedW2W4NTileCount(N, wide_nbs);
                const uint64_t first_task = (static_cast<uint64_t>(coreid) + block_num - task_base_mod) % block_num;
                task_base_mod = (task_base_mod + (2 * nb) % block_num) % block_num;
                for (uint64_t task = first_task; task < 2 * nb; task += block_num) {
                    const uint64_t m_lane = task / nb;
                    const uint64_t ni = task % nb;
                    const uint64_t first_local_m = MixedW2W4SplitNearHalf16(group_m);
                    const uint64_t local_m = m_lane == 0 ? first_local_m : group_m - first_local_m;
                    const uint64_t local_begin = m_lane == 0 ? 0 : first_local_m;
                    const uint64_t m_tile_count = MixedW2W4WideTileCount(local_m, wide_m_limit);
                    for (uint64_t mi = 0; mi < m_tile_count; ++mi) {
                        const MixedW2W4NTileDesc n_tile = MixedW2W4GetNTile(N, wide_nbs, ni);
                        ProcessFusedTile(group_b, group_table, n_tile,
                                         MixedW2W4GetWideTile(local_m, mi, wide_m_limit),
                                         row_begin + local_begin, cnt_k, pending_post);
                    }
                }
            }
            row_begin += group_m;
        }

        // 最后一个tile没有后继反量化负责触发，kernel结束前单独完成Post。
        if (pending_post.valid) {
            ProcessPost(pending_post.post, pending_post.global_row,
                        pending_post.hidden_column);
        }

        // 仅在kernel结束时统一排空各自的ring，保证最后一次L1/GM写回完成。
        for (uint64_t input_id = 0; input_id < kInputBufferCount; ++input_id) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(input_id);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
        AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE3>(0);
        AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE3>(2);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

public:
    uint64_t G = 0;
    uint64_t K = 0;
    uint64_t N = 0;
    uint64_t narrow_nbs = 0;
    uint64_t wide_nbs = 0;
    uint64_t small_m_limit = 0;
    uint64_t n_only_mode = 0;
    uint64_t wide_m_start = 0;
    uint64_t wide_m_limit = 0;
    uint64_t small_aiv_kbs = 0;
    uint64_t small_aic_kbs = 0;
    uint64_t middle_aiv_kbs = 0;
    uint64_t middle_aic_kbs = 0;
    uint64_t swiglu_variant = 0;
    int32_t coreid = 0;
    int32_t subid = 0;

    __gm__ void *group_list_gm = nullptr;
    __gm__ void *a_gm = nullptr;
    __gm__ void *a_scale_gm = nullptr;
    __gm__ void *b_gm = nullptr;
    __gm__ void *table_gm = nullptr;
    __gm__ void *h_gm = nullptr;
    __gm__ void *h_scale_gm = nullptr;
    __gm__ void *is_weight_w4_gm = nullptr;
    __ubuf__ void *a[kInputBufferCount] {};
    __ubuf__ void *b[kOutputBufferCount] {};
    __ubuf__ void *table[kInputBufferCount] {};
    __cbuf__ void *l1_base = nullptr;
};
#endif
