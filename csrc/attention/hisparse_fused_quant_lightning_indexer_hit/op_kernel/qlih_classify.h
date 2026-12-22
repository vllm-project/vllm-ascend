#pragma once
#include "qlih_rows.h"
#include "qlih_sort.h"

namespace qlih {
struct HitSink {
    __gm__ const int *resident;
    __gm__ const int *pool;
    __gm__ int *src;
    __gm__ int *dst;
    __gm__ int *counts;
    __gm__ int *protection;
    int start, words;
    int pages;
    int kvBlock;
    int nullBlock;
    int first;
    bool packed;

    template<bool Packed>
    __aicore__ inline void LaunchClassify(const AscendC::LocalTensor<int32_t> &work,
                                         const AscendC::LocalTensor<int32_t> &ids, uint32_t row)
    {
        asc_vf_call<Classify<Packed>>(dim3(LANES), (__ubuf__ int *)work.GetPhyAddr(),
            (__ubuf__ const int *)ids.GetPhyAddr(), resident, pool, src + row * TOPK, dst + row * TOPK,
            counts + row, kvBlock, nullBlock, first, pages,
            protection + (row - start) * ((words + 8) & ~7), words);
    }

    __aicore__ inline void Publish(const AscendC::LocalTensor<uint8_t> &arena,
                                   const AscendC::LocalTensor<int32_t> &ids, uint32_t row)
    {
        auto out = src + row * TOPK;
        // During publish, only the selected ids and the next QK tile are live.
        // This region fits between the streaming ids and the LD merge output.
        constexpr uint32_t begin = 136 * 1024;
        static_assert(begin + (KEY_START + 4 * TOPK) * sizeof(float) <= 196 * 1024);
        auto work = arena[begin].ReinterpretCast<int32_t>();
        auto target = dst + row * TOPK;
        // The first lookup is a compact resident-page table. Keep it in UB
        // to remove one dependent GM lookup per selected source.
        static_assert(begin + (PAGE_TABLE + PAGE_LIMIT) * sizeof(int32_t) <= 196 * 1024);
        if (pages <= PAGE_LIMIT) {
            AscendC::GlobalTensor<int32_t> blocks;
            blocks.SetGlobalBuffer(const_cast<__gm__ int *>(resident));
            AscendC::DataCopyExtParams copy{1U, static_cast<uint32_t>(pages * sizeof(int32_t)), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
            AscendC::DataCopyPad(work[PAGE_TABLE], blocks, copy, pad);
            SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
        }
        VectorPipeBarrier();
        if (packed) LaunchClassify<true>(work, ids, row);
        else LaunchClassify<false>(work, ids, row);
        SyncLocalPipe<AscendC::HardEvent::V_S>(AscendC::HardEvent::V_S);
        int n = work.GetValue(ROW_TOTAL);
        SyncLocalPipe<AscendC::HardEvent::S_V>(AscendC::HardEvent::S_V);
        if (n) {
            auto keys = work[KEY_START].ReinterpretCast<float>();
            qlih_sort::SortAll(keys, keys[2 * TOPK], qlih_sort::SortLength(n));
            VectorPipeBarrier();
            asc_vf_call<EmitMisses>(dim3(LANES), (__ubuf__ const float *)keys.GetPhyAddr(),
                                    out, target, n);
        }
        VectorPipeBarrier();
    }
};
} // namespace qlih
