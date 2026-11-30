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
#include "down_w4_tiling.h"
#include "../../mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_route.h"

using namespace AscendC;
using namespace MicroAPI;

#ifdef __DAV_C310_VEC__

static_assert(kMixedW2W4W4AivInputBufferCount == 3,
              "W4 Down requires the supplied three-buffer packed input ring");

class ComponentKernel {
private:
    static constexpr uint64_t kDataBlockBytes = 32;

    // Packed E2M1 is laid out as zN [N1,K1,K0=16,N0/2=16], with the
    // lower nibble holding the earlier N0 element.  Signed shifts map each
    // s|ee|m code to E4M3 bits s|00ee|m00, i.e. the exact value W/64.
    // Fixpipe restores x64 before the FP32->BF16 rounding boundary.
    // Each K1 still occupies 512 data bytes plus 32 bytes of UB padding.
    __aicore__ inline void DecodeFp4ToFp8Bits(__ubuf__ void *packed, __ubuf__ void *decoded,
                                             uint16_t n1_blocks, uint16_t k1_blocks)
    {
        constexpr uint16_t kPackedBytesPerK1 = 16 * 16;
        constexpr uint16_t kDecodedStridePerK1 = 17 * 32;
        constexpr uint16_t kPackedBytesPerRepeat = 128;
        constexpr uint16_t kDecodedBytesPerRepeat = 256;
        constexpr uint16_t kRepeatsPerK1 = 2;

        __VEC_SCOPE__
        {
            RegTensor<int8_t> shift_right2, shift_left4, bit_mask;
            RegTensor<int8_t> packed_values, shifted_low, value_low, value_high, selected, result;
            MaskReg mask_all8 = CreateMask<uint8_t, MaskPattern::ALL>();
            // Interpreted by a B8 Select, the B16 predicate selects even bytes.
            MaskReg mask_even8 = CreateMask<uint16_t, MaskPattern::ALL>();

            Duplicate(shift_right2, static_cast<int8_t>(2), mask_all8);
            Duplicate(shift_left4, static_cast<int8_t>(4), mask_all8);
            Duplicate(bit_mask, static_cast<int8_t>(0x9C), mask_all8);

            const uint16_t tile_count = n1_blocks * k1_blocks;
            for (uint16_t tile = 0; tile < tile_count; ++tile)
            {
                for (uint16_t repeat = 0; repeat < kRepeatsPerK1; ++repeat)
                {
                    // DIST_US_B8 duplicates each packed byte into adjacent lanes.
                    DataCopy<uint8_t, MicroAPI::LoadDist::DIST_US_B8>(
                        (RegTensor<uint8_t> &)packed_values,
                        (__ubuf__ uint8_t *)packed + tile * kPackedBytesPerK1 +
                            repeat * kPackedBytesPerRepeat);
                    // Arithmetic right shift is required to retain the FP4 sign.
                    ShiftRight(value_high, packed_values, shift_right2, mask_all8);
                    ShiftLeft(shifted_low, packed_values, shift_left4, mask_all8);
                    ShiftRight(value_low, shifted_low, shift_right2, mask_all8);
                    Select(selected, value_low, value_high, mask_even8);
                    And(result, selected, bit_mask, mask_all8);
                    DataCopy((__ubuf__ uint8_t *)decoded + tile * kDecodedStridePerK1 +
                                 repeat * kDecodedBytesPerRepeat,
                             (RegTensor<uint8_t> &)result, mask_all8);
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
        // A single block has no gap; avoid unsigned pitch-burst_bytes underflow.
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
        const uint64_t wide_elements = wide_nbs * middle_aiv_kbs;
        const uint64_t max_elements = small_elements > wide_elements ? small_elements : wide_elements;
        const uint64_t packed_bytes = max_elements / 2;
        const uint64_t decoded_bytes = max_elements * 17 / 16;
        const uint64_t ub_bytes = kMixedW2W4W4AivInputBufferCount * packed_bytes +
            kMixedW2W4AivOutputBufferCount * decoded_bytes + kMixedW2W4W4AivReservedBytes;
        AscendC::LocalTensor<uint8_t> ub_storage(AscendC::TPosition::VECCALC, 0, ub_bytes);
        __ubuf__ uint8_t *ub_base = (__ubuf__ uint8_t *)ub_storage.GetPhyAddr();

        // W4: packed input uses a 3-slot ring; decoded E4M3 uses ping-pong.
        packed_w[0] = (__ubuf__ void *)ub_base;
        packed_w[1] = (__ubuf__ void *)(ub_base + packed_bytes);
        packed_w[2] = (__ubuf__ void *)(ub_base + 2 * packed_bytes);
        decoded_w[0] = (__ubuf__ void *)(ub_base + 3 * packed_bytes);
        decoded_w[1] = (__ubuf__ void *)(ub_base + 3 * packed_bytes + decoded_bytes);

        // 与 AIC 共用两个 256 KiB L1 槽，B 起点按当前档位的 A 容量计算。
        AscendC::LocalTensor<uint8_t> l1_storage(
            AscendC::TPosition::B1, 0, 2 * kMixedW2W4L1SlotBytes);
        l1_base = (__cbuf__ void *)l1_storage.GetPhyAddr();
    }

    __aicore__ inline void ProcessTile(__gm__ uint8_t *group_b, MixedW2W4NTileDesc n_tile,
                                       uint64_t mode, uint64_t &cnt_k)
    {
        const uint64_t k0 = 16;
        const uint64_t n0 = 32;
        const bool small_tile = mode == MIXED_W2_W4_SMALL;
        const bool wide_tile = mode == MIXED_W2_W4_WIDE;
        const uint64_t tile_n = n_tile.extent;
        const uint64_t n_begin = n_tile.offset;
        const uint64_t aiv_kbs = small_tile ? small_aiv_kbs : middle_aiv_kbs;
        const uint64_t aic_kbs = small_tile ? small_aic_kbs : middle_aic_kbs;
        const uint64_t a1_m_capacity =
            small_tile ? small_m_limit : (wide_tile ? wide_m_limit : kMixedW2W4MaxTileM);
        const uint64_t a1_bytes = a1_m_capacity * aic_kbs;
        const uint64_t n1_blocks = tile_n / n0;
        const uint64_t kb = MixedW2W4KTileCount(K, aic_kbs);

        for (uint64_t ki = 0; ki < kb; ++ki) {
            const MixedW2W4KTileDesc k_tile = MixedW2W4GetKTile(K, aic_kbs, ki);
            const uint64_t actual_aiv_k = k_tile.extent / 2;
            const uint64_t k0_blocks = actual_aiv_k / k0;
            const uint64_t input_id = cnt_k % kMixedW2W4W4AivInputBufferCount;
            const uint64_t output_id = cnt_k % kMixedW2W4AivOutputBufferCount;
            event_t input_event = (input_id == 0) ? EVENT_ID0 :
                                  (input_id == 1) ? EVENT_ID1 : EVENT_ID2;
            event_t output_event = (output_id == 0) ? EVENT_ID0 : EVENT_ID1;

            const uint64_t aiv_k_begin =
                k_tile.offset + static_cast<uint64_t>(subid) * actual_aiv_k;
            const uint64_t k0_block_begin = aiv_k_begin / k0;

            // GM->UB: two AIVs fetch adjacent K halves into their own 3-slot rings.
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(input_event);

            const uint64_t n1_begin = n_begin / n0;
            __gm__ uint8_t *packed_source =
                group_b + (n1_begin * (K / k0) + k0_block_begin) * k0 * (n0 / 2);
            CopyGmToUb(packed_w[input_id], packed_source, n1_blocks, actual_aiv_k * (n0 / 2),
                  actual_aiv_k * (n0 / 2), K * (n0 / 2));

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(input_event);

            // VF等待本轮输入就绪，以及两路decoded输出buffer中的当前一路可用。
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(input_event);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(output_event);

            DecodeFp4ToFp8Bits(packed_w[input_id], decoded_w[output_id],
                              static_cast<uint16_t>(n1_blocks), static_cast<uint16_t>(k0_blocks));

            // VF has consumed packed W; decoded output is handed to MTE3.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(input_event);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(output_event);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(output_event);

            // 等待 AIC 释放对应的 L1B ping-pong buffer。
            AscendC::CrossCoreWaitFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE3>(output_id * 2);

            // 两个 AIV 写入共享 L1B 的相邻 K1 半区，MTE3 同时去除 UB padding。
            for (uint64_t n1 = 0; n1 < n1_blocks; ++n1) {
                __cbuf__ uint8_t *l1_destination = (__cbuf__ uint8_t *)l1_base +
                    output_id * kMixedW2W4L1SlotBytes + a1_bytes +
                    (n1 * (2 * k0_blocks) + static_cast<uint64_t>(subid) * k0_blocks) * k0 * n0;
                __ubuf__ uint8_t *ub_source =
                    (__ubuf__ uint8_t *)decoded_w[output_id] + n1 * k0_blocks * (k0 + 1) * n0;
                CopyUbToL1(l1_destination, ub_source, k0_blocks, k0, 0, 1);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(output_event);
            // 通知 AIC：当前 B 半区已就绪。
            AscendC::CrossCoreSetFlag<kMixedW2W4AicAivSyncMode, PIPE_MTE3>(output_id * 2 + 1);
            ++cnt_k;
        }
    }

public:
    __aicore__ inline void Init(uint64_t g, uint64_t k, uint64_t n, __gm__ void *group_list, __gm__ void *a,
                               __gm__ void *a_scale, __gm__ void *b, __gm__ void *b_scale, __gm__ void *c,
                               __gm__ void *tiling, __gm__ void *is_weight_w4)
    {
        G = g;
        K = k;
        N = n;
        group_list_gm = group_list;
        a_gm = a;
        a_scale_gm = a_scale;
        b_gm = b;
        b_scale_gm = b_scale;
        c_gm = c;
        is_weight_w4_gm = is_weight_w4;
        __gm__ MixedW2W4TilingData *tiling_data = (__gm__ MixedW2W4TilingData *)tiling;
        narrow_nbs = tiling_data->narrow_nbs;
        wide_nbs = tiling_data->wide_nbs;
        small_m_limit = tiling_data->small_m_limit;
        n_only_mode = tiling_data->n_only_mode;
        small_aiv_kbs = tiling_data->small_aiv_kbs;
        small_aic_kbs = tiling_data->small_aic_kbs;
        middle_aiv_kbs = tiling_data->middle_aiv_kbs;
        middle_aic_kbs = tiling_data->middle_aic_kbs;
        wide_m_start = tiling_data->wide_m_start;
        wide_m_limit = tiling_data->wide_m_limit;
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
        // 标准循环buffer：循环前只初始化free事件，不预取数据。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

        __gm__ uint8_t *b_base = (__gm__ uint8_t *)b_gm;
        __gm__ int64_t *group_list = (__gm__ int64_t *)group_list_gm;
        const uint64_t w2_b_group_bytes = N * K / 4;
        const uint64_t w4_b_group_bytes = N * K / 2;
        uint64_t b_offset = 0;
        // 动态核数：AIC 与 AIV 使用同一组 M/N 映射，block_num 为逻辑 Block 数。
        const uint64_t block_num = static_cast<uint64_t>(AscendC::GetBlockNum());
        // 跨 expert 轮转游标：决定本 expert 内本核的第一个任务编号。
        uint64_t task_base_mod = 0;

        // AIC/AIV 同步跳过空组，event 保护跨组复用的共享 L1B。
        for (uint64_t group_id = 0; group_id < G; ++group_id) {
            const bool is_weight_w4 = ::MixedW2W4IsWeightW4((__gm__ uint32_t *)is_weight_w4_gm, group_id);
            __gm__ uint8_t *group_b = b_base + b_offset;
            b_offset += is_weight_w4 ? w4_b_group_bytes : w2_b_group_bytes;
            const int64_t signed_group_m = group_list[group_id];
            if (signed_group_m <= 0) {
                continue;
            }
            const uint64_t group_m = static_cast<uint64_t>(signed_group_m);
            if (!is_weight_w4) {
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
                        ProcessTile(group_b, n_tile,
                                    MixedW2W4GetNOnlyTile(group_m, mi, small_m_limit).mode, cnt_k);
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
                        ProcessTile(group_b, n_tile,
                                    MixedW2W4GetNarrowTile(group_m, mi, small_m_limit).mode, cnt_k);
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
                    const uint64_t m_tile_count = MixedW2W4WideTileCount(local_m, wide_m_limit);
                    for (uint64_t mi = 0; mi < m_tile_count; ++mi) {
                        const MixedW2W4NTileDesc n_tile = MixedW2W4GetNTile(N, wide_nbs, ni);
                        ProcessTile(group_b, n_tile,
                                    MixedW2W4GetWideTile(local_m, mi, wide_m_limit).mode, cnt_k);
                    }
                }
            }
        }

        // 每个循环buffer最终保留一个free事件，kernel退出前统一drain。
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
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
    uint64_t small_aiv_kbs = 0;
    uint64_t small_aic_kbs = 0;
    uint64_t middle_aiv_kbs = 0;
    uint64_t middle_aic_kbs = 0;
    uint64_t wide_m_start = 0;
    uint64_t wide_m_limit = 0;
    int32_t coreid = 0;
    int32_t subid = 0;

    __gm__ void *group_list_gm = nullptr;
    __gm__ void *a_gm = nullptr;
    __gm__ void *a_scale_gm = nullptr;
    __gm__ void *b_gm = nullptr;
    __gm__ void *b_scale_gm = nullptr;
    __gm__ void *c_gm = nullptr;
    __gm__ void *is_weight_w4_gm = nullptr;
    __ubuf__ void *packed_w[kMixedW2W4W4AivInputBufferCount] {};
    __ubuf__ void *decoded_w[kMixedW2W4AivOutputBufferCount] {};
    __cbuf__ void *l1_base = nullptr;
};
#endif
