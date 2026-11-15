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

#include "gate_w2_tiling.h"
#include "../../mx_scale_window.h"
#include "gate_w2_post_tiling.h"
#include "../../mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_route.h"

#ifdef __DAV_C310_CUBE__

static constexpr AscendC::FixpipeConfig kW2FixpipeRowMajorUb = {
    AscendC::CO2Layout::ROW_MAJOR, true};

class ComponentKernel {
private:
    static constexpr uint64_t kMxScaleGroupSize = 32;
    static constexpr uint32_t kMxE8m0OneU32 = 0x7F7F7F7F;
    // Ascend 950 上 L0B_MX 对当前 AIC 可见的映射窗口为 4 KiB：64 KiB L0B / 16。
    static constexpr uint64_t kL0bMxMappedBytes = 4 * 1024;
    static constexpr uint64_t kL0bMxFillN = 128;
    static constexpr uint64_t kL0bMxFillK = 1024;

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

    // Data k_offset selects the current Kb; MX pitch/offset select its independent scale window.
    __aicore__ inline void CopyL1ToL0AMx(__ca__ void *l0a, __cbuf__ void *l1, __cbuf__ void *l1mx,
                                         uint64_t row_offset, uint64_t k_offset, uint64_t m, uint64_t k,
                                         uint64_t source_row_stride, uint64_t scale_source_k,
                                         uint64_t scale_k_offset)
    {
        AscendC::LocalTensor<fp8_e4m3fn_t> destination(
            AscendC::TPosition::A2, static_cast<uint64_t>((uint64_t)l0a), m * k);
        AscendC::LocalTensor<fp8_e4m3fn_t> source(
            AscendC::TPosition::A1, static_cast<uint64_t>((uint64_t)l1), source_row_stride * (k_offset + k));
        AscendC::LoadData2DParamsV2 data_params(
            row_offset >> 4, k_offset >> 5, m >> 4, k >> 5,
            source_row_stride >> 4, m >> 4, false, 0);
#ifdef test_sync
        AscendC::LoadData(destination, source, data_params);
        return;
#endif
        AscendC::LocalTensor<fp8_e8m0_t> scale(
            AscendC::TPosition::A1, static_cast<uint64_t>((uint64_t)l1mx), m * scale_source_k / kMxScaleGroupSize);
        AscendC::LoadData2DMxParams scale_params(
            0, scale_k_offset >> 6, m >> 4, k >> 6, scale_source_k >> 6, k >> 6);
        AscendC::LoadData(destination, source, scale, data_params, scale_params);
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

    __aicore__ inline void CopyL1ToL0BMx(__cbuf__ void *l1mx, __cb__ void *l0b,
                                         uint64_t n, uint64_t k)
    {
#ifdef test_sync
        return;
#endif
        // mStep/kStep均为0时主矩阵搬运为NOP，只初始化常驻的L0B_MX全1 scale。
        AscendC::LocalTensor<fp8_e4m3fn_t> destination(
            AscendC::TPosition::B2, static_cast<uint64_t>((uint64_t)l0b), 1);
        AscendC::LocalTensor<fp8_e4m3fn_t> source(
            AscendC::TPosition::B1, static_cast<uint64_t>((uint64_t)l1mx), 1);
        AscendC::LocalTensor<fp8_e8m0_t> scale(
            AscendC::TPosition::B1, static_cast<uint64_t>((uint64_t)l1mx), n * k / kMxScaleGroupSize);
        AscendC::LoadData2DParamsV2 data_params {};
        AscendC::LoadData2DMxParams scale_params(0, 0, n >> 4, k >> 6, k >> 6, k >> 6);
        AscendC::LoadData(destination, source, scale, data_params, scale_params);
    }

    __aicore__ inline void FillL1(__cbuf__ uint32_t *destination_address,
                                  uint64_t block_count, uint32_t value)
    {
#ifdef test_sync
        return;
#endif
        AscendC::LocalTensor<uint32_t> destination(
            AscendC::TPosition::A1, static_cast<uint64_t>((uint64_t)destination_address),
            block_count * 32 / sizeof(uint32_t));
        const AscendC::InitConstValueParams<uint32_t> params(
            1, static_cast<uint16_t>(block_count), 0, value);
        AscendC::Fill(destination, params);
    }

    __aicore__ inline void InitL0BMxScaleOne()
    {
        // 一次填满完整的 4 KiB L0B_MX 映射窗口。之后无论 L0B 数据使用 b0[0]
        // 还是 b0[1]，其通过 l0b_addr / 16 推导出的 scale 地址都落在这份常驻全 1 区域内。
        // 128 * 1024 / 32 = 4096 Byte；对应 x_step=8、y_step=16。
        FillL1((__cbuf__ uint32_t *)l1_base, kL0bMxMappedBytes / 32, kMxE8m0OneU32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2);

        CopyL1ToL0BMx(l1_base, b0[0], kL0bMxFillN, kL0bMxFillK);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(2);
    }

    __aicore__ inline void CopyGmToL1QuantScaleInterleaved(
        __cbuf__ uint64_t *l1, __gm__ uint64_t *gate_gm, __gm__ uint64_t *up_gm,
        uint64_t hidden)
    {
        AscendC::GlobalTensor<uint64_t> gate_source;
        AscendC::GlobalTensor<uint64_t> up_source;
        gate_source.SetGlobalBuffer(gate_gm);
        up_source.SetGlobalBuffer(up_gm);
        AscendC::LocalTensor<uint64_t> destination(
            AscendC::TPosition::A1, static_cast<uint64_t>((uint64_t)l1), hidden * 2);
        // Two strided copies reorder [Gate hidden,Up hidden] into G32,U32,... .
        // A 32-element uint64 segment is eight 32-byte blocks; skip its paired half.
        AscendC::DataCopyParams params {};
        params.blockCount = static_cast<uint16_t>(hidden / 32);
        params.blockLen = 8;
        params.srcGap = 0;
        params.dstGap = 8;
        AscendC::DataCopy(destination, gate_source, params);
        AscendC::DataCopy(destination[32], up_source, params);
    }

    __aicore__ inline void CopyL1ToFixpipeBuffer(__cbuf__ uint64_t *l1, uint64_t elements)
    {
        // 覆盖FB前，先等上一个N段/expert的L0C->UB输出消费完旧系数。
        AscendC::PipeBarrier<PIPE_FIX>();
        const uint64_t aligned_elements =
            ((elements * sizeof(uint64_t) + 127) / 128) * 128 / sizeof(uint64_t);
        AscendC::LocalTensor<uint64_t> source(
            AscendC::TPosition::C1, static_cast<uint64_t>((uint64_t)l1), aligned_elements);
        AscendC::LocalTensor<uint64_t> destination(
            AscendC::TPosition::C2PIPE2GM, 0, aligned_elements);
        // Public L1->FB DataCopy uses 128B units; it doubles the raw 64B burst count.
        AscendC::DataCopyParams params(1, aligned_elements * sizeof(uint64_t) / 128, 0, 0);
        AscendC::DataCopy(destination, source, params);
        AscendC::SetFixPipeConfig(destination);
        AscendC::PipeBarrier<PIPE_FIX>();
    }

    __aicore__ inline void SetFixpipeQuantScale(uint64_t element_offset, uint64_t elements)
    {
        // FB matches physical G32/U32 columns; select the post submatrix once.
        const uint64_t address = element_offset * sizeof(uint64_t);
        AscendC::LocalTensor<uint64_t> scale(
            AscendC::TPosition::C2PIPE2GM, address, elements);
        AscendC::SetFixPipeConfig(scale);
        AscendC::PipeBarrier<PIPE_FIX>();
    }

    __aicore__ inline void CopyL0CToUb(__ubuf__ bfloat16_t *destination, __cc__ float *source,
                                      uint64_t rows, uint64_t aligned_rows, uint64_t subid,
                                      uint64_t destination_stride)
    {
        // One physical-N block, explicit receiving AIV; UB keeps G32/U32 order.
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
        params.quantPre = QuantMode_t::VQF322BF16_PRE;
        params.dualDstCtl = 0;
        params.subBlockId = static_cast<bool>(subid);
        AscendC::Fixpipe<bfloat16_t, float, kW2FixpipeRowMajorUb>(
            destination_tensor, source_tensor, params);
    }

    __aicore__ inline void CopyPostSub(__cc__ float *source, uint64_t aligned_rows,
                                       FusedPostTile post, uint64_t subid)
    {
        const uint64_t rows = FusedSubRows(post.rows, post.columns, subid);
        if (rows == 0) return;
        const uint64_t row_begin = post.row +
            FusedSubRowBegin(post.rows, post.columns, subid);
        AscendC::LocalTensor<uint8_t> post_storage(
            AscendC::TPosition::VECOUT, kFusedPostOffset, kFusedPostBytes);
        __ubuf__ uint8_t *post_ub = (__ubuf__ uint8_t *)post_storage.GetPhyAddr();
        __ubuf__ bfloat16_t *interleaved =
            (__ubuf__ bfloat16_t *)(post_ub + kFusedGateOffset);
        // L0C NZ and UB use the same G32/U32 physical-N order.
        __cc__ float *paired_source =
            source + (post.column * 2) * aligned_rows + row_begin * 16;
        SetFixpipeQuantScale(post.column * 2, post.columns * 2);
        CopyL0CToUb(interleaved, paired_source, rows, aligned_rows, subid, post.columns * 2);
    }

    __aicore__ inline void ProcessPostTile(__cc__ void *source, uint64_t rows,
                                           uint64_t aligned_rows, uint64_t paired_columns)
    {
        const uint64_t count = FusedPostCount(rows, paired_columns);
        for (uint64_t id = 0; id < count; ++id) {
            // AIV 已完成本 tile 的全部权重解码和上一tile写回，UB可以覆盖。
            AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_FIX>(kFusedPostFree);
            AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_FIX>(kFusedPostFree + 16);
            const FusedPostTile post = FusedGetPost(rows, paired_columns, id);
            CopyPostSub((__cc__ float *)source, aligned_rows, post, 0);
            CopyPostSub((__cc__ float *)source, aligned_rows, post, 1);
            // 零行 AIV 也要收到 ready，保证两个子核按同一顺序归还缓冲。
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

        // 小档双缓冲、宽档单缓冲；N160/N192 的双缓冲按小档容量预留。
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
                                       __gm__ uint64_t *group_quant_scale, MixedW2W4NTileDesc n_tile,
                                       MixedW2W4TileDesc tile, bool load_quant_scale,
                                       uint64_t &cnt_c, uint64_t &cnt_k)
    {
        const bool small_tile = tile.mode == MIXED_W2_W4_SMALL;
        const bool wide_tile = tile.mode == MIXED_W2_W4_WIDE;
        const uint64_t n_capacity = wide_tile ? wide_nbs : narrow_nbs;
        const uint64_t tile_n = n_tile.extent;
        const uint64_t aic_kbs = small_tile ? small_aic_kbs : middle_aic_kbs;
        const uint64_t mad_k = small_tile ? small_mad_k : middle_mad_k;
        const uint64_t a1_m_capacity =
            small_tile ? small_m_limit : (wide_tile ? wide_m_limit : kMixedW2W4MaxTileM);
        const uint64_t a1_bytes = a1_m_capacity * aic_kbs;
        // W2 norm scratch remains in the data prefix; MX scale is independent.
        const uint64_t b1_bytes = n_capacity * aic_kbs;
        const uint64_t act_m = (tile.rows + 15) / 16 * 16;
        const uint64_t scale_k = ::MixedMxScale::SelectK(
            K, aic_kbs, act_m, tile_n, scale_l1_offset, false);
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
            const bool load_scale_this_k = load_quant_scale && ki == 0;
            const uint64_t quant_event = 2 + id;
            __cbuf__ uint8_t *l1_slot = (__cbuf__ uint8_t *)l1_base + id * kMixedW2W4L1SlotBytes;
            __cbuf__ void *a1_addr = (__cbuf__ void *)l1_slot;
            __cbuf__ void *b1_addr = (__cbuf__ void *)(l1_slot + a1_bytes);
            __cbuf__ void *a1_scale_addr = (__cbuf__ void *)scale_slot;
            __cbuf__ uint64_t *quant_scale_addr = (__cbuf__ uint64_t *)(l1_slot + a1_bytes + b1_bytes);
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
            }
            if (load_scale_this_k) {
                const uint64_t tile_hidden = tile_n / 2;
                const uint64_t logical_hidden_offset = n_tile.offset / 2;
                CopyGmToL1QuantScaleInterleaved(
                    quant_scale_addr, group_quant_scale + logical_hidden_offset,
                    group_quant_scale + N / 2 + logical_hidden_offset, tile_hidden);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(quant_event);
            }
            if (load_scale_this_k) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(quant_event);
                CopyL1ToFixpipeBuffer(quant_scale_addr, tile_n);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(quant_event);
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

                CopyL1ToL0AMx(a0[cnt], a1_addr, a1_scale_addr, 0, ki2 * mad_k,
                              act_m, mad_k, act_m, scale_window.extent,
                              scale_k_offset + ki2 * mad_k);
                CopyL1ToL0B(b0[cnt], b1_addr, ki2 * mad_k, 0, mad_k, tile_n, actual_aic_k);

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

            if (load_scale_this_k) AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(quant_event);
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
                               __gm__ void *a_scale, __gm__ void *b, __gm__ void *table, __gm__ void *quant_scale, __gm__ void *h, __gm__ void *h_scale,
                               __gm__ void *tiling, __gm__ void *is_weight_w4)
    {
        G = g;
        K = k;
        N = n;
        group_list_gm = group_list;
        a_gm = a;
        a_scale_gm = a_scale;
        b_gm = b;
        table_gm = table;
        quant_scale_gm = quant_scale;
        is_weight_w4_gm = is_weight_w4;
        // H/scale 由配对 AIV 写回；AIC 保持同一 kernel ABI。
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
        small_aic_kbs = tiling_data->small_aic_kbs;
        small_mad_k = tiling_data->small_mad_k;
        middle_aic_kbs = tiling_data->middle_aic_kbs;
        middle_mad_k = tiling_data->middle_mad_k;
        coreid = AscendC::GetBlockIdx();
        scale_l1_offset = ::MixedMxScale::DataPrefixEnd(*tiling_data, false);
        InitBuffer();
    }

    __aicore__ inline void Process()
    {
        // 每个 AIC 在进入 expert/K 循环前一次性填满 4 KiB L0B_MX 映射窗口。
        InitL0BMxScaleOne();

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
        uint64_t row_begin = 0;
        bool has_previous_mode = false;
        bool previous_single_l0c = false;

        // group_list 保存非累计 M_i；A_i/C_i 起点为之前各组 M_i 之和。
        for (uint64_t group_id = 0; group_id < G; ++group_id) {
            const int64_t signed_group_m = group_list[group_id];
            if (signed_group_m <= 0) {
                continue;
            }
            const uint64_t group_m = static_cast<uint64_t>(signed_group_m);
            if (::MixedW2W4IsWeightW4((__gm__ uint32_t *)is_weight_w4_gm, group_id)) {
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
            __gm__ uint64_t *group_quant_scale = (__gm__ uint64_t *)quant_scale_gm + group_id * N;

            if (n_only_mode != 0) {
                const uint64_t nb = MixedW2W4NTileCount(N, narrow_nbs);
                const uint64_t m_tile_count = MixedW2W4NOnlyTileCount(group_m);
                for (uint64_t ni = static_cast<uint64_t>(coreid); ni < nb; ni += kMixedW2W4NarrowNCoreCount) {
                    for (uint64_t mi = 0; mi < m_tile_count; ++mi) {
                        ProcessTile(group_a, group_a_scale, group_quant_scale,
                                    MixedW2W4GetNTile(N, narrow_nbs, ni),
                                    MixedW2W4GetNOnlyTile(group_m, mi, small_m_limit),
                                    mi == 0, cnt_c, cnt_k);
                    }
                }
            } else if (!wide_group) {
                const uint64_t nb = MixedW2W4NTileCount(N, narrow_nbs);
                const uint64_t m_tile_count = MixedW2W4NarrowTileCount(group_m);
                for (uint64_t ni = static_cast<uint64_t>(coreid); ni < nb; ni += kMixedW2W4NarrowNCoreCount) {
                    for (uint64_t mi = 0; mi < m_tile_count; ++mi) {
                        ProcessTile(group_a, group_a_scale, group_quant_scale,
                                    MixedW2W4GetNTile(N, narrow_nbs, ni),
                                    MixedW2W4GetNarrowTile(group_m, mi, small_m_limit),
                                    mi == 0, cnt_c, cnt_k);
                    }
                }
            } else {
                const uint64_t m_lane = static_cast<uint64_t>(coreid) / kMixedW2W4WideNCoreCount;
                const uint64_t n_lane = static_cast<uint64_t>(coreid) % kMixedW2W4WideNCoreCount;
                const uint64_t first_local_m = MixedW2W4SplitNearHalf16(group_m);
                const uint64_t local_begin = m_lane == 0 ? 0 : first_local_m;
                const uint64_t local_m = m_lane == 0 ? first_local_m : group_m - first_local_m;
                const uint64_t nb = MixedW2W4NTileCount(N, wide_nbs);
                const uint64_t m_tile_count = MixedW2W4WideTileCount(local_m, wide_m_limit);
                for (uint64_t ni = n_lane; ni < nb; ni += kMixedW2W4WideNCoreCount) {
                    for (uint64_t mi = 0; mi < m_tile_count; ++mi) {
                        MixedW2W4TileDesc tile = MixedW2W4GetWideTile(local_m, mi, wide_m_limit);
                        tile.offset += local_begin;
                        ProcessTile(group_a, group_a_scale, group_quant_scale,
                                    MixedW2W4GetNTile(N, wide_nbs, ni), tile,
                                    mi == 0, cnt_c, cnt_k);
                    }
                }
            }
            row_begin += group_m;
        }

        // Leave all event slots empty before the next embedded component
        // reuses the same hardware resources in this kernel invocation.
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
    uint64_t small_aic_kbs = 0;
    uint64_t small_mad_k = 0;
    uint64_t middle_aic_kbs = 0;
    uint64_t middle_mad_k = 0;
    int32_t coreid = 0;
    __gm__ void *group_list_gm = nullptr;
    __gm__ void *a_gm = nullptr;
    __gm__ void *a_scale_gm = nullptr;
    __gm__ void *b_gm = nullptr;
    __gm__ void *table_gm = nullptr;
    __gm__ void *quant_scale_gm = nullptr;
    __gm__ void *is_weight_w4_gm = nullptr;
    uint64_t scale_l1_offset = 0;
    __cbuf__ void *l1_base = nullptr;
    __ca__ void *a0[2] {};
    __cb__ void *b0[2] {};
    __cc__ void *c0[2] {};
};
#endif
