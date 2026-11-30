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
#include "gate_w4_tiling.h"
#include "../../mx_scale_window.h"
#include "gate_w4_post_tiling.h"
#include "../../mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_route.h"

#ifdef __DAV_C310_CUBE__

static constexpr AscendC::FixpipeConfig kW4FixpipeRowMajorUb = {
    AscendC::CO2Layout::ROW_MAJOR, true};

class ComponentKernel {
private:
    static constexpr uint64_t kMxScaleGroupSize = 32;

    __aicore__ inline void CopyGmToL1Nd2Nz(__cbuf__ void *l1, __gm__ void *gm, uint64_t actual_rows,
                                           uint64_t aligned_rows, uint64_t reduction,
                                           uint64_t source_row_stride)
    {
        AscendC::GlobalTensor<fp8_e4m3fn_t> source;
        source.SetGlobalBuffer((__gm__ fp8_e4m3fn_t *)gm);
        AscendC::LocalTensor<fp8_e4m3fn_t> destination(
            AscendC::TPosition::A1, static_cast<uint64_t>((uint64_t)l1), aligned_rows * reduction);
        AscendC::Nd2NzParams params(
            1, actual_rows, reduction, 0, source_row_stride, aligned_rows, 1, 0);
        AscendC::DataCopy(destination, source, params);
    }

    // A-scale 在 GM 中为 [M,K/64,2] E8M0；相邻两个 E8M0 reinterpret 为一个 BF16 后执行 DN2NZ。
    // source_row_stride_bytes 是相邻两行首地址之间的 Byte stride，不是行尾 gap。
    __aicore__ inline void CopyGmToL1ScaleDn2Nz(__cbuf__ void *l1, __gm__ void *gm,
                                                uint64_t actual_rows, uint64_t aligned_rows,
                                                uint64_t tile_k, uint64_t source_row_stride_bytes)
    {
        const uint64_t scale_n_b16 = tile_k >> 6;
        AscendC::GlobalTensor<bfloat16_t> source;
        source.SetGlobalBuffer((__gm__ bfloat16_t *)gm);
        AscendC::LocalTensor<bfloat16_t> destination(
            AscendC::TPosition::A1, static_cast<uint64_t>((uint64_t)l1), aligned_rows * scale_n_b16);

        // DN视角：N是K64分组数，D是实际M；srcDValue的单位由Byte换成BF16元素。
        AscendC::Dn2NzParams params(
            1, scale_n_b16, actual_rows, 0, source_row_stride_bytes / sizeof(bfloat16_t),
            scale_n_b16, 1, 0);
        AscendC::DataCopy(destination, source, params);
    }

    __aicore__ inline void CopyL1ToL0A(__ca__ void *l0a, __cbuf__ void *l1,
                                      uint64_t row_offset, uint64_t reduction_offset,
                                      uint64_t rows, uint64_t reduction, uint64_t source_row_stride)
    {
        AscendC::LocalTensor<fp8_e4m3fn_t> destination(
            AscendC::TPosition::A2, static_cast<uint64_t>((uint64_t)l0a), rows * reduction);
        AscendC::LocalTensor<fp8_e4m3fn_t> source(
            AscendC::TPosition::A1, static_cast<uint64_t>((uint64_t)l1),
            source_row_stride * (reduction_offset + reduction));
        AscendC::LoadData2DParamsV2 params(
            row_offset >> 4, reduction_offset >> 5, rows >> 4, reduction >> 5,
            source_row_stride >> 4, rows >> 4, false, 0);
        AscendC::LoadData(destination, source, params);
    }

    __aicore__ inline void CopyL1ToL0B(__cb__ void *l0b, __cbuf__ void *l1, uint64_t k_offset,
                                      uint64_t n_offset, uint64_t k_extent, uint64_t n_extent,
                                      uint64_t source_k_stride)
    {
        // MTE1 将 L1B zN [K0=16,N0=32] 转为 L0B nZ [K0=32,N0=16]。
        AscendC::LocalTensor<fp8_e4m3fn_t> destination(
            AscendC::TPosition::B2, static_cast<uint64_t>((uint64_t)l0b), k_extent * n_extent);
        AscendC::LocalTensor<fp8_e4m3fn_t> source(
            AscendC::TPosition::B1, static_cast<uint64_t>((uint64_t)l1), source_k_stride * n_extent);
        AscendC::LoadData2DParamsV2 params(
            k_offset >> 4, n_offset >> 5, k_extent >> 4, n_extent >> 5,
            source_k_stride >> 4, n_extent >> 4, true, 0);
        AscendC::LoadData(destination, source, params);
    }

    __aicore__ inline void CopyL1ToL0AMx(__cbuf__ void *l1mx, __ca__ void *l0a,
                                         uint64_t m, uint64_t k, uint64_t source_k,
                                         uint64_t k_offset)
    {
#ifdef test_sync
        return;
#endif
        // 主矩阵已由 CopyL1ToL0A 搬入；零参数令主搬运为 NOP，本调用只搬 A-scale。
        AscendC::LocalTensor<fp8_e4m3fn_t> destination(
            AscendC::TPosition::A2, static_cast<uint64_t>((uint64_t)l0a), 1);
        AscendC::LocalTensor<fp8_e4m3fn_t> source(
            AscendC::TPosition::A1, static_cast<uint64_t>((uint64_t)l1mx), 1);
        AscendC::LocalTensor<fp8_e8m0_t> scale(
            AscendC::TPosition::A1, static_cast<uint64_t>((uint64_t)l1mx),
            m * source_k / kMxScaleGroupSize);
        AscendC::LoadData2DParamsV2 data_params {};
        AscendC::LoadData2DMxParams scale_params(
            0, k_offset >> 6, m >> 4, k >> 6, source_k >> 6, k >> 6);
        AscendC::LoadData(destination, source, scale, data_params, scale_params);
    }

    __aicore__ inline void CopyL1ToL0BMx(__cbuf__ void *l1mx, __cb__ void *l0b,
                                         uint64_t n, uint64_t k, uint64_t source_k,
                                         uint64_t k_offset)
    {
#ifdef test_sync
        return;
#endif
        // 主矩阵已由 CopyL1ToL0B 搬入；零参数令主搬运为 NOP，本调用只搬 B-scale。
        AscendC::LocalTensor<fp8_e4m3fn_t> destination(
            AscendC::TPosition::B2, static_cast<uint64_t>((uint64_t)l0b), 1);
        AscendC::LocalTensor<fp8_e4m3fn_t> source(
            AscendC::TPosition::B1, static_cast<uint64_t>((uint64_t)l1mx), 1);
        AscendC::LocalTensor<fp8_e8m0_t> scale(
            AscendC::TPosition::B1, static_cast<uint64_t>((uint64_t)l1mx),
            n * source_k / kMxScaleGroupSize);
        AscendC::LoadData2DParamsV2 data_params {};
        AscendC::LoadData2DMxParams scale_params(
            0, k_offset >> 6, n >> 4, k >> 6, source_k >> 6, k >> 6);
        AscendC::LoadData(destination, source, scale, data_params, scale_params);
    }

    __aicore__ inline void CopyL0CToUb(__ubuf__ bfloat16_t *destination, __cc__ float *source,
                                      uint64_t rows, uint64_t aligned_rows, uint64_t subid,
                                      uint64_t destination_stride)
    {
        // Bit dequant produces W/64; restore x64 in FP32 before BF16 RNE.
        AscendC::LocalTensor<bfloat16_t> destination_tensor(
            AscendC::TPosition::VECOUT, static_cast<uint64_t>((uint64_t)destination),
            rows * destination_stride);
        AscendC::LocalTensor<float> source_tensor(
            AscendC::TPosition::CO1, static_cast<uint64_t>((uint64_t)source), aligned_rows * destination_stride);
        AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> params {};
        params.params.ndNum = 1;
        params.mSize = rows;
        params.nSize = destination_stride;
        params.srcStride = aligned_rows;
        params.dstStride = destination_stride;
        params.quantPre = QuantMode_t::QF322BF16_PRE;
        params.deqScalar = 0x42800000ULL; // IEEE754 bits of 64.0f, not integer 64.
        params.dualDstCtl = 0;
        params.subBlockId = static_cast<bool>(subid);
        AscendC::Fixpipe<bfloat16_t, float, kW4FixpipeRowMajorUb>(
            destination_tensor, source_tensor, params);
    }

    __aicore__ inline void CopyPostSub(__cc__ float *source, uint64_t aligned_rows,
                                       FusedPostTile post, uint64_t subid)
    {
        const uint64_t rows = FusedSubRows(
            post.rows, post.columns, post_ub_bytes, subid);
        if (rows == 0) return;
        const uint64_t row_begin = post.row + FusedSubRowBegin(
            post.rows, post.columns, post_ub_bytes, subid);
        AscendC::LocalTensor<uint8_t> post_storage(
            AscendC::TPosition::VECOUT, post_ub_offset, post_ub_bytes);
        __ubuf__ uint8_t *post_ub = (__ubuf__ uint8_t *)post_storage.GetPhyAddr();
        __ubuf__ bfloat16_t *interleaved =
            (__ubuf__ bfloat16_t *)(post_ub + kFusedGateOffset);
        // L0C NZ and UB use the same G32/U32 physical-N order.
        __cc__ float *paired_source =
            source + (post.column * 2) * aligned_rows + row_begin * 16;
        CopyL0CToUb(interleaved, paired_source, rows, aligned_rows, subid, post.columns * 2);
    }

    __aicore__ inline void ProcessPostTile(__cc__ void *source, uint64_t rows,
                                           uint64_t aligned_rows, uint64_t paired_columns)
    {
        const uint64_t count = FusedPostCount(rows, paired_columns);
        for (uint64_t id = 0; id < count; ++id) {
            AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_FIX>(kFusedPostFree);
            AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_FIX>(kFusedPostFree + 16);
            const FusedPostTile post = FusedGetPost(rows, paired_columns, id);
            CopyPostSub((__cc__ float *)source, aligned_rows, post, 0);
            CopyPostSub((__cc__ float *)source, aligned_rows, post, 1);
            AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_FIX>(kFusedPostReady);
            AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_FIX>(kFusedPostReady + 16);
        }
    }
    __aicore__ inline void MmadMxTile(__cc__ void *l0c, __ca__ void *l0a, __cb__ void *l0b,
                                     uint64_t rows, uint64_t reduction, uint64_t columns,
                                     bool clear_accumulator)
    {
        const uint64_t aligned_rows = (rows + 15) / 16 * 16;
        AscendC::LocalTensor<float> destination(
            AscendC::TPosition::CO1, static_cast<uint64_t>((uint64_t)l0c), aligned_rows * columns);
        AscendC::LocalTensor<fp8_e4m3fn_t> left(
            AscendC::TPosition::A2, static_cast<uint64_t>((uint64_t)l0a), aligned_rows * reduction);
        AscendC::LocalTensor<fp8_e4m3fn_t> right(
            AscendC::TPosition::B2, static_cast<uint64_t>((uint64_t)l0b), reduction * columns);
        AscendC::MmadParams params {};
        params.m = rows;
        params.n = columns;
        params.k = reduction;
        params.unitFlag = 0;
        params.disableGemv = true;
        params.cmatrixSource = false;
        params.cmatrixInitVal = clear_accumulator;
        AscendC::MmadMx(destination, left, right, params);
    }

    __aicore__ inline void InitBuffer()
    {
        // 两个 256 KiB 槽分别作为 ping/pong，槽内 A/B 分界由当前 tiling 档位决定。
        AscendC::LocalTensor<uint8_t> l1_storage(
            AscendC::TPosition::A1, 0, 2 * kMixedW2W4L1SlotBytes);
        l1_base = (__cbuf__ void *)l1_storage.GetPhyAddr();

        const uint64_t small_a0_bytes = small_m_limit * small_mad_k;
        const uint64_t middle_a0_bytes = kMixedW2W4MaxTileM * middle_mad_k;
        const uint64_t a0_bytes = small_a0_bytes > middle_a0_bytes ? small_a0_bytes : middle_a0_bytes;
        AscendC::LocalTensor<uint8_t> l0a_storage(AscendC::TPosition::A2, 0, 2 * a0_bytes);
        __ca__ uint8_t *l0a_base = (__ca__ uint8_t *)l0a_storage.GetPhyAddr();
        a0[0] = (__ca__ void *)l0a_base;
        a0[1] = (__ca__ void *)(l0a_base + a0_bytes);

        const uint64_t small_b0_bytes = narrow_nbs * small_mad_k;
        const uint64_t middle_b0_bytes = narrow_nbs * middle_mad_k;
        const uint64_t wide_b0_bytes = wide_nbs * middle_mad_k;
        const uint64_t narrow_b0_bytes = small_b0_bytes > middle_b0_bytes ? small_b0_bytes : middle_b0_bytes;
        const uint64_t b0_bytes = narrow_b0_bytes > wide_b0_bytes ? narrow_b0_bytes : wide_b0_bytes;
        AscendC::LocalTensor<uint8_t> l0b_storage(AscendC::TPosition::B2, 0, 2 * b0_bytes);
        __cb__ uint8_t *l0b_base = (__cb__ uint8_t *)l0b_storage.GetPhyAddr();
        b0[0] = (__cb__ void *)l0b_base;
        b0[1] = (__cb__ void *)(l0b_base + b0_bytes);

        // Small使用双L0C，Wide使用c0[0]单缓冲；容量由Host统一计算。
        const uint64_t c0_bytes = double_l0c_m * narrow_nbs * sizeof(float);
        AscendC::LocalTensor<uint8_t> l0c_storage(AscendC::TPosition::CO1, 0, 2 * c0_bytes);
        __cc__ uint8_t *l0c_base = (__cc__ uint8_t *)l0c_storage.GetPhyAddr();
        c0[0] = (__cc__ void *)l0c_base;
        c0[1] = (__cc__ void *)(l0c_base + c0_bytes);
    }

    __aicore__ inline void SyncL0CMode()
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(1);
    }

    __aicore__ inline void ProcessTile(__gm__ uint8_t *group_a, __gm__ uint8_t *group_a_scale,
                                       __gm__ uint8_t *group_b_scale,
                                       MixedW2W4NTileDesc n_tile, MixedW2W4TileDesc tile,
                                       uint64_t &cnt_c, uint64_t &cnt_k)
    {
        const bool small_tile = tile.mode == MIXED_W2_W4_SMALL;
        const bool wide_tile = tile.mode == MIXED_W2_W4_WIDE;
        const uint64_t tile_n = n_tile.extent;
        const uint64_t aic_kbs = small_tile ? small_aic_kbs : middle_aic_kbs;
        const uint64_t mad_k = small_tile ? small_mad_k : middle_mad_k;
        const uint64_t a1_m_capacity =
            small_tile ? small_m_limit : (wide_tile ? wide_m_limit : kMixedW2W4MaxTileM);
        const uint64_t a1_bytes = a1_m_capacity * aic_kbs;
        const uint64_t act_m = (tile.rows + 15) / 16 * 16;
        // Scale lives above every mode data prefix, independently of data id.
        const uint64_t scale_k = ::MixedMxScale::SelectK(
            K, aic_kbs, act_m, tile_n, scale_l1_offset, true);
        const uint64_t a_scale_reserved = act_m * scale_k / kMxScaleGroupSize;
        const uint64_t kb = MixedW2W4KTileCount(K, aic_kbs);
        const bool single_l0c = wide_tile || (n_only_mode != 0 && !small_tile);
        const uint64_t id_c = single_l0c ? 0 : (cnt_c & 1);

        for (uint64_t ki = 0; ki < kb; ++ki) {
            const MixedW2W4KTileDesc k_tile = MixedW2W4GetKTile(K, aic_kbs, ki);
            const uint64_t actual_aic_k = k_tile.extent;
            const uint64_t mad_kb = actual_aic_k / mad_k;
            const uint64_t id = cnt_k & 1;
            const auto scale_window = ::MixedMxScale::GetWindow(K, scale_k, k_tile.offset);
            const bool enter_scale_window = k_tile.offset == scale_window.begin;
            const int32_t scale_event = static_cast<int32_t>(4 + scale_window.slot);
            const uint64_t scale_k_offset = k_tile.offset - scale_window.begin;
            __cbuf__ uint8_t *scale_slot = (__cbuf__ uint8_t *)l1_base +
                scale_window.slot * kMixedW2W4L1SlotBytes + scale_l1_offset;
            __cbuf__ uint8_t *l1_slot = (__cbuf__ uint8_t *)l1_base + id * kMixedW2W4L1SlotBytes;
            __cbuf__ void *a1_addr = (__cbuf__ void *)l1_slot;
            __cbuf__ void *b1_addr = (__cbuf__ void *)(l1_slot + a1_bytes);
            __cbuf__ void *a1_scale_addr = (__cbuf__ void *)scale_slot;
            __cbuf__ void *b1_scale_addr = (__cbuf__ void *)(scale_slot + a_scale_reserved);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(id);

            CopyGmToL1Nd2Nz(a1_addr, (__gm__ void *)(group_a + tile.offset * K + k_tile.offset),
                             tile.rows, act_m, actual_aic_k, K);
            if (enter_scale_window) {
                // Acquire this scale slot only when its previous final MX read is done.
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(scale_event);
                __gm__ uint8_t *scale_source = group_a_scale +
                    tile.offset * (K / kMxScaleGroupSize) + scale_window.begin / kMxScaleGroupSize;
                CopyGmToL1ScaleDn2Nz(a1_scale_addr, (__gm__ void *)scale_source,
                                     tile.rows, act_m, scale_window.extent, K / kMxScaleGroupSize);
                __gm__ uint8_t *b_scale_source = group_b_scale +
                    n_tile.offset * (K / kMxScaleGroupSize) + scale_window.begin / kMxScaleGroupSize;
                CopyGmToL1ScaleDn2Nz(b1_scale_addr, (__gm__ void *)b_scale_source,
                                     tile_n, tile_n, scale_window.extent, K / kMxScaleGroupSize);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(id);

            // 等待两个 AIV 完成同一 N tile 的相邻 K 半区。
            AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(id * 2 + 1);
            AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(id * 2 + 1 + 16);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(id);

            if (ki == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(id_c);
            }

            for (uint64_t ki2 = 0; ki2 < mad_kb; ++ki2) {
                const uint64_t cnt = ki2 & 1;
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(cnt);

                CopyL1ToL0A(a0[cnt], a1_addr, 0, ki2 * mad_k, act_m, mad_k, act_m);
                CopyL1ToL0B(b0[cnt], b1_addr, ki2 * mad_k, 0, mad_k, tile_n, actual_aic_k);

                // Source pitch and offset use the actual scale window, including its tail.
                CopyL1ToL0AMx(a1_scale_addr, a0[cnt], act_m, mad_k,
                                 scale_window.extent, scale_k_offset + ki2 * mad_k);
                CopyL1ToL0BMx(b1_scale_addr, b0[cnt], tile_n, mad_k,
                                 scale_window.extent, scale_k_offset + ki2 * mad_k);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(cnt);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(cnt);

                __cc__ void *c0_addr = c0[id_c];
                const bool clear_accumulator = ki == 0 && ki2 == 0;
                // 操作数按 16 对齐存放，MAD 的 mbs 使用当前 tile 的实际 M。
                MmadMxTile(c0_addr, a0[cnt], b0[cnt], tile.rows, mad_k, tile_n,
                           clear_accumulator);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(cnt);

                const bool final_reduction = ki + 1 == kb && ki2 + 1 == mad_kb;
                if (final_reduction) {
                    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cnt);
                    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cnt);

                    ProcessPostTile(c0_addr, tile.rows, act_m, tile_n);
                }
            }

            if (ki + 1 == kb) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(id_c);
            }

            if (::MixedMxScale::IsLastBlock(scale_window, k_tile.offset, actual_aic_k)) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(scale_event);
            }
            // 释放共享 L1B，允许两个 AIV 覆盖写入。
            AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(id * 2);
            AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(id * 2 + 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(id);
            ++cnt_k;
        }
        ++cnt_c;
    }

public:
    __aicore__ inline void Init(uint64_t g, uint64_t k, uint64_t n, __gm__ void *group_list, __gm__ void *a,
                               __gm__ void *a_scale, __gm__ void *b, __gm__ void *b_scale,
                               __gm__ void *h, __gm__ void *h_scale, __gm__ void *tiling,
                               __gm__ void *is_weight_w4)
    {
        G = g;
        K = k;
        N = n;
        group_list_gm = group_list;
        a_gm = a;
        a_scale_gm = a_scale;
        b_gm = b;
        b_scale_gm = b_scale;
        is_weight_w4_gm = is_weight_w4;
        (void)h;
        (void)h_scale;
        __gm__ MixedW2W4TilingData *tiling_data = (__gm__ MixedW2W4TilingData *)tiling;
        narrow_nbs = tiling_data->narrow_nbs;
        wide_nbs = tiling_data->wide_nbs;
        small_m_limit = tiling_data->small_m_limit;
        n_only_mode = tiling_data->n_only_mode;
        wide_m_start = tiling_data->wide_m_start;
        wide_m_limit = tiling_data->wide_m_limit;
        double_l0c_m = tiling_data->double_l0c_m;
        post_ub_offset = tiling_data->post_ub_offset;
        post_ub_bytes = tiling_data->post_ub_bytes;
        small_aic_kbs = tiling_data->small_aic_kbs;
        small_mad_k = tiling_data->small_mad_k;
        middle_aic_kbs = tiling_data->middle_aic_kbs;
        middle_mad_k = tiling_data->middle_mad_k;
        coreid = AscendC::GetBlockIdx();
        scale_l1_offset = ::MixedMxScale::DataPrefixEnd(*tiling_data, true);
        InitBuffer();
    }

    __aicore__ inline void Process()
    {
        // 初始化两个 AIV 对 L1B ping-pong buffer 的写权限；+16 表示第二个 AIV。
        AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(0);
        AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(2);
        AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(16);
        AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE1>(18);

        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(5);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
        for (uint64_t event_id = 0; event_id < 8; ++event_id) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(event_id);
        }

        __gm__ int64_t *group_list = (__gm__ int64_t *)group_list_gm;
        __gm__ uint8_t *a_base = (__gm__ uint8_t *)a_gm;
        __gm__ uint8_t *a_scale_base = (__gm__ uint8_t *)a_scale_gm;
        __gm__ uint8_t *b_scale_base = (__gm__ uint8_t *)b_scale_gm;
        const uint64_t w2_scale_group_bytes = N * K / kMxScaleGroupSize;
        const uint64_t w4_scale_group_bytes = N * K / kMxScaleGroupSize;
        uint64_t row_begin = 0;
        uint64_t scale_offset = 0;
        bool has_previous_mode = false;
        bool previous_single_l0c = false;
        // 动态核数：AIC 与 AIV 使用同一组 M/N 映射，block_num 为逻辑 Block 数。
        const uint64_t block_num = static_cast<uint64_t>(AscendC::GetBlockNum());
        // 跨 expert 轮转游标：决定本 expert 内本核的第一个任务编号。
        uint64_t task_base_mod = 0;

        // group_list保存非累计M_i；A_i/H_i起点为之前各组M_i之和。
        for (uint64_t group_id = 0; group_id < G; ++group_id) {
            const bool is_weight_w4 = ::MixedW2W4IsWeightW4((__gm__ uint32_t *)is_weight_w4_gm, group_id);
            __gm__ uint8_t *group_b_scale = b_scale_base + scale_offset;
            scale_offset += is_weight_w4 ? w4_scale_group_bytes : w2_scale_group_bytes;
            const int64_t signed_group_m = group_list[group_id];
            if (signed_group_m <= 0) {
                continue;
            }
            const uint64_t group_m = static_cast<uint64_t>(signed_group_m);
            if (!is_weight_w4) {
                row_begin += group_m;
                continue;
            }
            const bool wide_group = MixedW2W4IsWideGroup(group_m, n_only_mode, wide_m_start);
            const bool single_l0c_group = wide_group || (n_only_mode != 0 && group_m > small_m_limit);
            if (has_previous_mode && previous_single_l0c != single_l0c_group) {
                // 单缓冲会覆盖双缓冲区域，切档前等待所有 Fixpipe 完成。
                SyncL0CMode();
            }
            has_previous_mode = true;
            previous_single_l0c = single_l0c_group;
            uint64_t cnt_c = 0;
            uint64_t cnt_k = 0;
            __gm__ uint8_t *group_a = a_base + row_begin * K;
            __gm__ uint8_t *group_a_scale = a_scale_base + row_begin * (K / kMxScaleGroupSize);

            if (n_only_mode != 0) {
                const uint64_t nb = MixedW2W4NTileCount(N, narrow_nbs);
                const uint64_t first_task = (static_cast<uint64_t>(coreid) + block_num - task_base_mod) % block_num;
                task_base_mod = (task_base_mod + nb % block_num) % block_num;
                const uint64_t m_tile_count = MixedW2W4NOnlyTileCount(group_m);
                for (uint64_t ni = first_task; ni < nb; ni += block_num) {
                    for (uint64_t mi = 0; mi < m_tile_count; ++mi) {
                        ProcessTile(group_a, group_a_scale, group_b_scale,
                                    MixedW2W4GetNTile(N, narrow_nbs, ni),
                                    MixedW2W4GetNOnlyTile(group_m, mi, small_m_limit), cnt_c, cnt_k);
                    }
                }
            } else if (!wide_group) {
                const uint64_t nb = MixedW2W4NTileCount(N, narrow_nbs);
                const uint64_t first_task = (static_cast<uint64_t>(coreid) + block_num - task_base_mod) % block_num;
                task_base_mod = (task_base_mod + nb % block_num) % block_num;
                const uint64_t m_tile_count = MixedW2W4NarrowTileCount(group_m);
                for (uint64_t ni = first_task; ni < nb; ni += block_num) {
                    for (uint64_t mi = 0; mi < m_tile_count; ++mi) {
                        ProcessTile(group_a, group_a_scale, group_b_scale,
                                    MixedW2W4GetNTile(N, narrow_nbs, ni),
                                    MixedW2W4GetNarrowTile(group_m, mi, small_m_limit), cnt_c, cnt_k);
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
                    const uint64_t local_begin = m_lane == 0 ? 0 : first_local_m;
                    const uint64_t local_m = m_lane == 0 ? first_local_m : group_m - first_local_m;
                    const uint64_t m_tile_count = MixedW2W4WideTileCount(local_m, wide_m_limit);
                    for (uint64_t mi = 0; mi < m_tile_count; ++mi) {
                        MixedW2W4TileDesc tile = MixedW2W4GetWideTile(local_m, mi, wide_m_limit);
                        tile.offset += local_begin;
                        ProcessTile(group_a, group_a_scale, group_b_scale,
                                    MixedW2W4GetNTile(N, wide_nbs, ni), tile, cnt_c, cnt_k);
                    }
                }
            }
            row_begin += group_m;
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(5);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
        for (uint64_t event_id = 0; event_id < 8; ++event_id) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(event_id);
        }
        AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_FIX>(kFusedPostFree);
        AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_FIX>(kFusedPostFree + 16);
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
    uint64_t double_l0c_m = 0;
    uint64_t post_ub_offset = 0;
    uint64_t post_ub_bytes = 0;
    uint64_t small_aic_kbs = 0;
    uint64_t small_mad_k = 0;
    uint64_t middle_aic_kbs = 0;
    uint64_t middle_mad_k = 0;
    int32_t coreid = 0;
    __gm__ void *group_list_gm = nullptr;
    __gm__ void *a_gm = nullptr;
    __gm__ void *a_scale_gm = nullptr;
    __gm__ void *b_gm = nullptr;
    __gm__ void *b_scale_gm = nullptr;
    __gm__ void *is_weight_w4_gm = nullptr;
    uint64_t scale_l1_offset = 0;
    __cbuf__ void *l1_base = nullptr;
    __ca__ void *a0[2] {};
    __cb__ void *b0[2] {};
    __cc__ void *c0[2] {};
};
#endif
