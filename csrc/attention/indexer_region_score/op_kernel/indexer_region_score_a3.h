// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.
// A3 correctness-first AIV implementation. All tensor data remains on NPU.
#ifndef INDEXER_REGION_SCORE_A3_H
#define INDEXER_REGION_SCORE_A3_H
#include "kernel_operator.h"
#include "indexer_region_score_paged_tiling_data.h"

namespace IndexerRegionScoreA3 {
using namespace AscendC;
using IndexerRegionScorePaged::PagedTilingData;
constexpr uint32_t DIM = 256;
constexpr uint32_t MAX_HEADS = 128;
constexpr uint32_t CHUNK = 512;
constexpr uint32_t SORT_ITEMS = 1024;
constexpr uint32_t SORT_TMP_FLOATS = 4096;

class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR query, GM_ADDR weights, GM_ADDR keys,
        GM_ADDR lengths, GM_ADDR table, GM_ADDR cu, GM_ADDR ids,
        const PagedTilingData &data, TPipe *pipe)
    {
        d_ = data;
        q_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_QUERY *>(query));
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE_QUERY *>(keys));
        qBytes_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(query));
        kBytes_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(keys));
        w32_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weights));
        w16_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weights));
        wb16_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weights));
        lengths_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(lengths));
        table_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(table));
        cu_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cu));
        ids_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ids));
        pipe->InitBuffer(qBuffer_, MAX_HEADS * DIM * sizeof(float));
        pipe->InitBuffer(rawBuffer_, DIM * sizeof(float));
        pipe->InitBuffer(halfBuffer_, DIM * sizeof(half));
        pipe->InitBuffer(indexBuffer_, DIM * sizeof(int32_t));
        pipe->InitBuffer(keyBuffer_, DIM * sizeof(float));
        pipe->InitBuffer(productBuffer_, DIM * sizeof(float));
        pipe->InitBuffer(reduceBuffer_, DIM * sizeof(float));
        pipe->InitBuffer(lutBuffer_, DIM * sizeof(float));
        pipe->InitBuffer(valueBuffer_, SORT_ITEMS * sizeof(float));
        pipe->InitBuffer(idBuffer_, SORT_ITEMS * sizeof(uint32_t));
        pipe->InitBuffer(packedBuffer_, SORT_ITEMS * 2 * sizeof(float));
        pipe->InitBuffer(sortTmpBuffer_, SORT_TMP_FLOATS * sizeof(float));
        pipe->InitBuffer(resultBuffer_, 32);
        pipe->InitBuffer(weightBuffer_, MAX_HEADS * sizeof(float));
        for (uint32_t byte = 0; byte < 256; ++byte) {
            uint32_t exponent = (byte >> 3) & 15;
            uint32_t mantissa = byte & 7;
            union { uint32_t u; float f; } value;
            if (exponent == 0) {
                value.f = static_cast<float>(mantissa) / 512.0F;
                if (byte & 128) value.f = -value.f;
            } else {
                value.u = ((byte & 128) << 24) | ((exponent + 120) << 23) | (mantissa << 20);
                if (exponent == 15 && mantissa == 7) value.u = 0x7fc00000U;
            }
            lutBuffer_.Get<float>().SetValue(byte, value.f);
        }
        Barrier<HardEvent::S_V>();
    }

    template <HardEvent Event>
    __aicore__ inline void Barrier()
    {
        SetFlag<Event>(EVENT_ID0);
        WaitFlag<Event>(EVENT_ID0);
    }

    __aicore__ inline void Decode(const GlobalTensor<DTYPE_QUERY> &typed,
        const GlobalTensor<uint8_t> &bytes, uint64_t offset, LocalTensor<float> dst)
    {
        // Raw FP8 bytes are decoded by an on-device 256-entry FP32 LUT.
        // No FP8 Cast or FP8 arithmetic instruction is issued on A3.
        Barrier<HardEvent::V_MTE2>();
        if constexpr (sizeof(DTYPE_QUERY) == 1) {
            auto raw = rawBuffer_.Get<uint8_t>();
            auto halfValues = halfBuffer_.Get<half>();
            auto indices = indexBuffer_.Get<int32_t>();
            DataCopy(raw, bytes[offset], DIM);
            Barrier<HardEvent::MTE2_V>();
            Cast(halfValues, raw, RoundMode::CAST_NONE, DIM);
            PipeBarrier<PIPE_V>();
            Cast(indices, halfValues, RoundMode::CAST_RINT, DIM);
            PipeBarrier<PIPE_V>();
            ShiftLeft(indices.ReinterpretCast<uint32_t>(), indices.ReinterpretCast<uint32_t>(), 2U, DIM);
            PipeBarrier<PIPE_V>();
            Gather(dst, lutBuffer_.Get<float>(), indices.ReinterpretCast<uint32_t>(), 0, DIM);
        } else {
            auto raw = rawBuffer_.Get<DTYPE_QUERY>();
            DataCopy(raw, typed[offset], DIM);
            Barrier<HardEvent::MTE2_V>();
            Cast(dst, raw, RoundMode::CAST_NONE, DIM);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadWeights(uint64_t offset)
    {
        auto w = weightBuffer_.Get<float>();
        Barrier<HardEvent::V_MTE2>();
        const DataCopyPadExtParams<float> fp{false, 0, 0, 0};
        const DataCopyPadExtParams<half> hp{false, 0, 0, 0};
        const DataCopyPadExtParams<bfloat16_t> bp{false, 0, 0, 0};
        if (d_.weightDtype == 0) {
            DataCopyPad(w, w32_[offset], {1, d_.headsPerGroup * 4, 0, 0, 0}, fp);
            Barrier<HardEvent::MTE2_V>();
        } else if (d_.weightDtype == 1) {
            auto raw = rawBuffer_.Get<bfloat16_t>();
            DataCopyPad(raw, wb16_[offset], {1, d_.headsPerGroup * 2, 0, 0, 0}, bp);
            Barrier<HardEvent::MTE2_V>();
            Cast(w, raw, RoundMode::CAST_NONE, d_.headsPerGroup);
        } else {
            auto raw = rawBuffer_.Get<half>();
            DataCopyPad(raw, w16_[offset], {1, d_.headsPerGroup * 2, 0, 0, 0}, hp);
            Barrier<HardEvent::MTE2_V>();
            Cast(w, raw, RoundMode::CAST_NONE, d_.headsPerGroup);
        }
        Barrier<HardEvent::V_S>();
    }

    __aicore__ inline float Score(uint32_t request, uint32_t region)
    {
        const int32_t page = table_.GetValue(
            static_cast<uint64_t>(request) * d_.blockTableStrideRequest + region / d_.summariesPerPage);
        // Match the A5 paged loader: unmapped physical pages contain zeros.
        if (page < 0 || static_cast<uint32_t>(page) >= d_.numPhysicalPages) return 0.0F;
        uint64_t offset = static_cast<uint64_t>(page) * d_.cacheStridePage + (region % d_.summariesPerPage) * DIM;
        auto key = keyBuffer_.Get<float>();
        auto product = productBuffer_.Get<float>();
        auto reduced = resultBuffer_.Get<float>();
        Decode(k_, kBytes_, offset, key);
        float score = 0.0F;
        for (uint32_t head = 0; head < d_.headsPerGroup; ++head) {
            Mul(product, qBuffer_.Get<float>()[head * DIM], key, DIM);
            PipeBarrier<PIPE_V>();
            ReduceSum(reduced, product, reduceBuffer_.Get<float>(), DIM);
            Barrier<HardEvent::V_S>();
            float dot = reduced.GetValue(0);
            score += (dot > 0.0F ? dot : 0.0F) * weightBuffer_.Get<float>().GetValue(head) * d_.headScale;
        }
        return score;
    }

    __aicore__ inline void SortCandidates(uint32_t count)
    {
        uint32_t aligned = (count + 31) / 32 * 32;
        auto values = valueBuffer_.Get<float>();
        auto ids = idBuffer_.Get<uint32_t>();
        for (uint32_t i = count; i < aligned; ++i) {
            values.SetValue(i, -__builtin_inff());
            ids.SetValue(i, 0xffffffffU);
        }
        Barrier<HardEvent::S_V>();
        auto packed = packedBuffer_.Get<float>();
        auto scratch = sortTmpBuffer_.Get<float>();
        Sort<float, true>(packed, values, ids, scratch, aligned / 32);
        PipeBarrier<PIPE_V>();
        Extract(values, ids, packedBuffer_.Get<float>(), aligned / 32);
        Barrier<HardEvent::V_S>();
    }

    __aicore__ inline void ProcessRow(uint32_t row)
    {
        uint32_t token = row % d_.totalTokens;
        uint32_t group = row / d_.totalTokens;
        uint32_t lo = 0, hi = d_.numRequests;
        while (lo + 1 < hi) {
            uint32_t mid = lo + (hi - lo) / 2;
            if (cu_.GetValue(mid) <= static_cast<int32_t>(token)) lo = mid;
            else hi = mid;
        }
        int64_t position = static_cast<int64_t>(lengths_.GetValue(lo)) -
            (static_cast<int64_t>(cu_.GetValue(lo + 1)) - cu_.GetValue(lo)) + token - cu_.GetValue(lo);
        uint32_t history = position <= 0 ? 0 : static_cast<uint32_t>(position / d_.regionSize);
        history = history < d_.seqK ? history : d_.seqK;
        uint32_t topK = d_.selectionConfig & 0xffff;
        auto ids = idBuffer_.Get<uint32_t>();
        auto values = valueBuffer_.Get<float>();
        if (history > topK) {
            for (uint32_t head = 0; head < d_.headsPerGroup; ++head) {
                uint64_t offset = static_cast<uint64_t>(token) * d_.qStrideToken + group * d_.qStrideGroup + head * DIM;
                Decode(q_, qBytes_, offset, qBuffer_.Get<float>()[head * DIM]);
            }
            LoadWeights(static_cast<uint64_t>(token) * d_.weightStrideToken + group * d_.weightStrideGroup);
            uint32_t carry = 0;
            for (uint32_t first = 0; first < history; first += CHUNK) {
                uint32_t count = history - first < CHUNK ? history - first : CHUNK;
                for (uint32_t j = 0; j < count; ++j) {
                    float score = Score(lo, first + j);
                    values.SetValue(carry + j, score);
                    ids.SetValue(carry + j, first + j);
                }
                SortCandidates(carry + count);
                carry = carry + count < topK ? carry + count : topK;
            }
            for (uint32_t i = 0; i < carry; ++i) values.SetValue(i, -static_cast<float>(ids.GetValue(i)));
            SortCandidates(carry);
        } else {
            for (uint32_t i = 0; i < history; ++i) ids.SetValue(i, i);
        }
        for (uint32_t i = history; i < topK; ++i) ids.SetValue(i, 0xffffffffU);
        Barrier<HardEvent::S_MTE3>();
        DataCopyPad(ids_[static_cast<uint64_t>(row) * topK], ids.ReinterpretCast<int32_t>(),
                    {1, topK * 4, 0, 0, 0});
        Barrier<HardEvent::MTE3_S>();
    }

    __aicore__ inline void Process()
    {
        // A single core owns each 32-byte output transaction, including odd K.
        uint32_t topK = d_.selectionConfig & 0xffff;
        uint32_t rowsPerUnit = 1;
        while ((rowsPerUnit * topK) % 8 != 0) ++rowsPerUnit;
        const uint64_t rows = static_cast<uint64_t>(d_.groups) * d_.totalTokens;
        const uint64_t units = (rows + rowsPerUnit - 1) / rowsPerUnit;
        for (uint64_t unit = GetBlockIdx(); unit < units; unit += GetBlockNum()) {
            for (uint64_t row = unit * rowsPerUnit; row < rows && row < (unit + 1) * rowsPerUnit; ++row) {
                ProcessRow(static_cast<uint32_t>(row));
            }
        }
    }
private:
    PagedTilingData d_{};
    GlobalTensor<DTYPE_QUERY> q_, k_;
    GlobalTensor<uint8_t> qBytes_, kBytes_;
    GlobalTensor<float> w32_;
    GlobalTensor<half> w16_;
    GlobalTensor<bfloat16_t> wb16_;
    GlobalTensor<int32_t> lengths_, table_, cu_, ids_;
    TBuf<TPosition::VECCALC> qBuffer_, rawBuffer_, halfBuffer_, indexBuffer_, keyBuffer_;
    TBuf<TPosition::VECCALC> productBuffer_, reduceBuffer_, lutBuffer_, valueBuffer_, idBuffer_;
    TBuf<TPosition::VECCALC> packedBuffer_, sortTmpBuffer_, resultBuffer_, weightBuffer_;
};
} // namespace IndexerRegionScoreA3

extern "C" __global__ __aicore__ void indexer_region_score(
    GM_ADDR query, GM_ADDR weights, GM_ADDR keys, GM_ADDR lengths, GM_ADDR table,
    GM_ADDR cu, GM_ADDR scores, GM_ADDR ids, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(IndexerRegionScorePaged::PagedTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (TILING_KEY_IS(13)) {
        GET_TILING_DATA_WITH_STRUCT(IndexerRegionScorePaged::PagedTilingData, data, tiling);
        AscendC::TPipe pipe;
        IndexerRegionScoreA3::Kernel kernel;
        kernel.Init(query, weights, keys, lengths, table, cu, ids, data, &pipe);
        kernel.Process();
    }
}
#endif
