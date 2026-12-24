// SPDX-License-Identifier: Apache-2.0
#include "staging_scatter_c8_copy.h"
#include "scatter_io_from_staging_c8_plan_tiling.h"
#include "aiv_urma/remote_du_protocol.h"

namespace {
using namespace AscendC;
constexpr uint32_t kPage = remote_du::kPageTokens, kTopk = remote_du::kTopk;
constexpr uint32_t kWidth = kTopk + 256, kQueries = remote_du::kQueries;
constexpr uint32_t kRecordWords = remote_du::kInstallWords, kMaxRequestRecords = kTopk * kQueries;
constexpr uint64_t kReadyTimeoutCycles = 5000000000ULL;
static_assert(staging_scatter_c8::kTokenBytes == remote_du::kTokenBytes);

// 以prepared的TopK负值出现顺序生成位置，tail区不参与解析。
__simd_vf__ inline void CompactPositions(__ubuf__ int32_t* prepared, __ubuf__ uint32_t* positions)
{
    namespace V = MicroAPI;
    auto all = V::CreateMask<int32_t, V::MaskPattern::ALL>();
    V::RegTensor<int32_t> values, minus, indices;
    V::RegTensor<uint32_t> packed;
    V::Duplicate(minus, int32_t(-1));
    V::ClearSpr<SpecialPurposeReg::AR>();
    V::UnalignRegForStore state;
    for (uint32_t i = 0; i < kTopk; i += 64) {
        V::LoadAlign(values, prepared + i);
        V::MaskReg miss;
        V::Compares<int32_t, CMPMODE::LT>(miss, values, 0, all);
        V::Arange(indices, int32_t(i));
        V::Squeeze<uint32_t, V::GatherMaskMode::STORE_REG>(
            packed, reinterpret_cast<V::RegTensor<uint32_t>&>(indices), miss);
        V::StoreUnAlign<uint32_t, V::PostLiteral::POST_MODE_UPDATE>(positions, packed, state);
        // 异常/缺失route不应把编码的负token作为原生SFA slot交出去。
        V::Select(values, minus, values, miss);
        V::StoreAlign(prepared + i, values, all);
    }
    V::StoreUnAlignPost(positions, state);
}

__simd_vf__ inline void ResolvePositions(__ubuf__ int32_t* prepared, __ubuf__ uint32_t* positions,
    __ubuf__ int32_t* records, __ubuf__ uint32_t* routes, uint32_t count, uint32_t recordCount, uint32_t maxSlot)
{
    namespace V = MicroAPI;
    V::RegTensor<uint32_t> ordinal, indices, ordinalMask;
    V::RegTensor<int32_t> index, slot, minus;
    V::Duplicate(ordinalMask, uint32_t(~remote_du::kInstallBit));
    V::Duplicate(minus, int32_t(-1));
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
    for (uint32_t i = 0; i < count; i += 64) {
        uint32_t n = count - i;
        auto active = V::UpdateMask<int32_t>(n);
        V::LoadAlign(ordinal, routes + i);
        V::And(ordinal, ordinal, ordinalMask, active);
        V::MaskReg valid, inRange;
        auto& ordinalInt = reinterpret_cast<V::RegTensor<int32_t>&>(ordinal);
        V::Compares<int32_t, CMPMODE::LT>(valid, ordinalInt, int32_t(recordCount), active);
        V::Muls(index, ordinalInt, int32_t(kRecordWords), valid);
        V::Adds(index, index, int32_t(1), valid);
        V::Gather(slot, records, reinterpret_cast<V::RegTensor<uint32_t>&>(index), valid);
        V::Compares<int32_t, CMPMODE::GE>(inRange, slot, 0, valid);
        V::And(valid, valid, inRange, active);
        V::Compares<int32_t, CMPMODE::LT>(inRange, slot, int32_t(maxSlot), valid);
        V::And(valid, valid, inRange, active);
        V::Select(slot, slot, minus, valid);
        V::LoadAlign(indices, positions + i);
        V::Scatter(prepared, slot, indices, active);
    }
}

class ScatterPlan {
public:
    __aicore__ inline explicit ScatterPlan(const ScatterIoFromStagingC8PlanTilingData& cfg) : cfg_(cfg) {}

    __aicore__ inline void Run(TPipe& pipe, GM_ADDR packed, GM_ADDR staging, GM_ADDR completion,
        GM_ADDR table, GM_ADDR offsets, GM_ADDR records, GM_ADDR queryOffsets, GM_ADDR routes,
        GM_ADDR prepared, GM_ADDR resolved)
    {
        const uint32_t core = GetBlockIdx();
        if (core >= cfg_.usedCoreNum) return;
        m2s_ = pipe.AllocEventID<HardEvent::MTE2_S>();
        s2m2_ = pipe.AllocEventID<HardEvent::S_MTE2>();
        // completion是已预置普通HBM tensor；不借用生产URMA/GraphEx的注册地址。
        pipe.InitBuffer(signalBuf_, 32);
        GlobalTensor<uint64_t> signal;
        signal.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(completion));
        if (!WaitReady(signal)) return;
        const int32_t total = ReadPlan(pipe, packed, staging, table, offsets, records);
        if (total < 0) return;
        Install(core, uint32_t(total));
        if (cfg_.resolveSlots != 0) {
            ResolveSlots(pipe, core, total, queryOffsets, routes, prepared, resolved);
        }
    }

private:
    __aicore__ inline int32_t ReadPlan(TPipe& pipe, GM_ADDR packed, GM_ADDR staging, GM_ADDR table,
        GM_ADDR offsets, GM_ADDR records)
    {
        pipe.InitBuffer(copyQueue_, 1, staging_scatter_c8::kRawStride);
        pipe.InitBuffer(offsetsBuf_, 160);  // align32((32+1)*sizeof(INT32))
        pipe.InitBuffer(tableBuf_, (cfg_.hbmMaxBlocks * 4 + 31) & ~uint32_t(31));
        const auto maxRecords = cfg_.recordCapacity < kMaxRequestRecords ? cfg_.recordCapacity : kMaxRequestRecords;
        pipe.InitBuffer(recordsBuf_, (maxRecords * kRecordWords * 4 + 31) & ~uint32_t(31));
        packed_.SetGlobalBuffer(packed);
        staging_.SetGlobalBuffer(staging);
        table_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(table));
        records_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(records));
        GlobalTensor<int32_t> wireOffsets;
        wireOffsets.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(offsets));
        offsets_ = offsetsBuf_.Get<int32_t>();
        CopyIn(offsets_, wireOffsets, cfg_.batchSize + 1);
        SetFlag<HardEvent::MTE2_S>(m2s_);
        WaitFlag<HardEvent::MTE2_S>(m2s_);
        const int32_t total = offsets_.GetValue(cfg_.batchSize);
        if (offsets_.GetValue(0) != 0 || total < 0 || uint32_t(total) > cfg_.recordCapacity ||
            uint32_t(total) > cfg_.stagingTokens) return -1;
        return total;
    }

    __aicore__ inline void ResolveSlots(TPipe& pipe, uint32_t core, int32_t total,
        GM_ADDR queryOffsets, GM_ADDR routes, GM_ADDR prepared, GM_ADDR resolved)
    {
        const auto m2v = pipe.AllocEventID<HardEvent::MTE2_V>();
        const auto v2s = pipe.AllocEventID<HardEvent::V_S>();
        const auto v2m3 = pipe.AllocEventID<HardEvent::V_MTE3>();
        const auto m3m2 = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        TBuf<> preparedBuf, positionsBuf, routesBuf, queryBoundsBuf;
        pipe.InitBuffer(preparedBuf, kWidth * 4);
        pipe.InitBuffer(positionsBuf, kTopk * 4);
        pipe.InitBuffer(routesBuf, kTopk * 4);
        pipe.InitBuffer(queryBoundsBuf, 32);
        auto slots = preparedBuf.Get<int32_t>();
        auto positions = positionsBuf.Get<uint32_t>();
        auto localRoutes = routesBuf.Get<uint32_t>();
        auto bounds = queryBoundsBuf.Get<int32_t>();
        auto localRecords = recordsBuf_.Get<int32_t>();
        GlobalTensor<int32_t> prepGm, resultGm, boundsGm;
        GlobalTensor<uint32_t> routesGm;
        prepGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prepared));
        resultGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(resolved));
        boundsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(queryOffsets));
        routesGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(routes));
        for (uint32_t q = core; q < cfg_.batchSize * kQueries; q += cfg_.usedCoreNum) {
            const uint32_t b = q / kQueries, query = q % kQueries;
            int32_t first, last;
            if (!Span(b, total, first, last)) continue;
            SetFlag<HardEvent::S_MTE2>(s2m2_);
            WaitFlag<HardEvent::S_MTE2>(s2m2_);
            CopyIn(bounds, boundsGm[b * (kQueries + 1) + query], 2);
            DataCopy(slots, prepGm[q * kWidth], kWidth);
            SetFlag<HardEvent::MTE2_S>(m2s_);
            WaitFlag<HardEvent::MTE2_S>(m2s_);
            const int32_t routeFirst = bounds.GetValue(0), routeLast = bounds.GetValue(1);
            const bool routeValid = routeFirst >= 0 && routeLast >= routeFirst &&
                uint32_t(routeLast) <= cfg_.routeCapacity && uint32_t(routeLast - routeFirst) <= kTopk;
            const uint32_t count = routeValid ? uint32_t(routeLast - routeFirst) : 0;
            if (count != 0 && last > first) {
                CopyIn(localRoutes, routesGm[routeFirst], count);
                CopyIn(localRecords, records_[first * kRecordWords], (last - first) * kRecordWords);
            }
            SetFlag<HardEvent::MTE2_V>(m2v);
            WaitFlag<HardEvent::MTE2_V>(m2v);
            CompactPositions(reinterpret_cast<__ubuf__ int32_t*>(slots.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(positions.GetPhyAddr()));
            SetFlag<HardEvent::V_S>(v2s);
            WaitFlag<HardEvent::V_S>(v2s);
            if (count != 0 && last > first && GetSpr<SpecialPurposeReg::AR>() / 4 == count) {
                ResolvePositions(reinterpret_cast<__ubuf__ int32_t*>(slots.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint32_t*>(positions.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int32_t*>(localRecords.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint32_t*>(localRoutes.GetPhyAddr()),
                    count, last - first, cfg_.hbmMaxBlocks * kPage);
            }
            SetFlag<HardEvent::V_MTE3>(v2m3);
            WaitFlag<HardEvent::V_MTE3>(v2m3);
            DataCopy(resultGm[q * kWidth], slots, kWidth);
            // 下一行可覆盖slots之前，当前行必须写完；同时也序列化这组VF的records读。
            SetFlag<HardEvent::MTE3_MTE2>(m3m2);
            WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        }
    }

    template<class T> __aicore__ inline void CopyIn(
        LocalTensor<T> dst, GlobalTensor<T> src, uint32_t words)
    {
        DataCopyPad(dst, src, DataCopyExtParams{1, words * uint32_t(sizeof(T)), 0, 0, 0},
            DataCopyPadExtParams<T>{false, 0, 0, 0});
    }
    __aicore__ inline bool WaitReady(GlobalTensor<uint64_t>& completion)
    {
        auto signal = signalBuf_.Get<uint64_t>();
        const uint64_t start = GetSystemCycle();
        do {
            SetFlag<HardEvent::S_MTE2>(s2m2_);
            WaitFlag<HardEvent::S_MTE2>(s2m2_);
            DataCopy(signal, completion, 4);
            SetFlag<HardEvent::MTE2_S>(m2s_);
            WaitFlag<HardEvent::MTE2_S>(m2s_);
            const uint64_t expected = signal.GetValue(0);
            if (expected != 0 && signal.GetValue(1) == expected) return true;
        } while (uint64_t(GetSystemCycle()) - start < kReadyTimeoutCycles);
        return false;
    }
    __aicore__ inline bool Span(uint32_t batch, int32_t total, int32_t& first, int32_t& last)
    {
        first = offsets_.GetValue(batch);
        last = offsets_.GetValue(batch + 1);
        return first >= 0 && last >= first && last <= total &&
            uint32_t(last - first) <= kMaxRequestRecords;
    }
    __aicore__ inline void Install(uint32_t core, uint32_t total)
    {
        // 按回包全局ordinal连续划分；每核只搬其拥有的records，不扫所有records。
        const uint32_t perCore = (total + cfg_.usedCoreNum - 1) / cfg_.usedCoreNum;
        const uint32_t start = core * perCore, end = start + perCore;
        for (uint32_t b = 0; b < cfg_.batchSize && start < total; ++b) {
            int32_t first, last;
            if (!Span(b, total, first, last)) break;
            const uint32_t lo = start > uint32_t(first) ? start : uint32_t(first);
            const uint32_t hi = end < uint32_t(last) ? end : uint32_t(last);
            if (hi > lo) InstallSpan(b, lo, hi - lo);
        }
    }

    __aicore__ inline void InstallSpan(uint32_t b, uint32_t lo, uint32_t count)
    {
        auto table = tableBuf_.Get<int32_t>();
        auto records = recordsBuf_.Get<int32_t>();
        SetFlag<HardEvent::S_MTE2>(s2m2_);
        WaitFlag<HardEvent::S_MTE2>(s2m2_);
        CopyIn(table, table_[b * cfg_.hbmMaxBlocks], cfg_.hbmMaxBlocks);
        CopyIn(records, records_[lo * kRecordWords], count * kRecordWords);
        SetFlag<HardEvent::MTE2_S>(m2s_);
        WaitFlag<HardEvent::MTE2_S>(m2s_);
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t slot = records.GetValue(i * kRecordWords + 1);
            if (slot < 0 || uint32_t(slot) / kPage >= cfg_.hbmMaxBlocks) continue;
            const int32_t block = table.GetValue(uint32_t(slot) / kPage);
            if (block < 0 || uint32_t(block) >= cfg_.physicalBlocks) continue;
            staging_scatter_c8::CopyRow(copyQueue_, packed_, staging_,
                uint64_t(block) * kPage + uint32_t(slot) % kPage, lo + i);
        }
    }

    const ScatterIoFromStagingC8PlanTilingData& cfg_;
    GlobalTensor<uint8_t> packed_, staging_;
    GlobalTensor<int32_t> table_, records_;
    LocalTensor<int32_t> offsets_;
    staging_scatter_c8::CopyQueue copyQueue_;
    TBuf<> signalBuf_, offsetsBuf_, tableBuf_, recordsBuf_;
    TEventID m2s_, s2m2_;
};
}  // namespace

extern "C" __global__ __aicore__ void scatter_io_from_staging_c8_plan(
    GM_ADDR packed, GM_ADDR staging, GM_ADDR completion, GM_ADDR table, GM_ADDR offsets,
    GM_ADDR records, GM_ADDR queryOffsets, GM_ADDR routes, GM_ADDR prepared, GM_ADDR packedOut,
    GM_ADDR resolved, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)packed;
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ScatterIoFromStagingC8PlanTilingData);
    GET_TILING_DATA(data, tiling);
    TPipe pipe;
    ScatterPlan plan(data);
    plan.Run(pipe, packedOut, staging, completion, table, offsets, records, queryOffsets,
        routes, prepared, resolved);
}
