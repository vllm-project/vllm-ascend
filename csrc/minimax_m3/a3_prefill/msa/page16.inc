// Key 33 probe only: 8 adjacent rows of a 128-row virtual request, 16 IDs per row.
__aicore__ inline void PageMerge32(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> src,
                                  uint32_t stride, uint32_t repeats, uint32_t mask)
{
    AscendC::MrgSort4Info info;
    info.elementLengths[0] = info.elementLengths[1] = info.elementLengths[2] = info.elementLengths[3] = 32U;
    info.ifExhaustedSuspension = false;
    info.repeatTimes = repeats;
    info.validBit = mask;
    AscendC::MrgSortSrcList<float> list;
    list.src1 = src;
    list.src2 = src[stride];
    list.src3 = src[mask == 3U ? 64U : stride * 2U];
    list.src4 = src[mask == 3U ? 320U : stride * 3U];
    AscendC::MrgSort<float>(dst, list, info);
}

__aicore__ inline void PageTop16(const MsaIndexScoreTilingData* __restrict t,
                                 const AscendC::GlobalTensor<float>& score, AscendC::GlobalTensor<int32_t>& ids,
                                 AscendC::GlobalTensor<float>& values, const AscendC::GlobalTensor<int32_t>& qlen,
                                 const AscendC::GlobalTensor<int32_t>& klen, uint32_t vid, uint32_t aivNum)
{
    // Measured in 32-bit lanes. Length tables start at 16384. The ordinary
    // SelectBySort(<=1024) fallback uses lanes [0,6144), below the shared iota.
    auto src = ubTrunk_;
    auto iota = ubTrunk_[8192].ReinterpretCast<int32_t>();
    auto payload = iota.ReinterpretCast<uint32_t>();
    auto sorted = ubTrunk_[28672];
    auto tmp = ubTrunk_[20480];
    auto top = ubTrunk_[13312];
    auto indices = ubTrunk_[13568].ReinterpretCast<uint32_t>();
    auto keys = ubTrunk_[13824];
    auto pairs = ubTrunk_[14080];
    auto unused = ubTrunk_[14592];
    auto out = ubTrunk_[14848].ReinterpretCast<uint32_t>();
    auto counts = ubTrunk_[15104].ReinterpretCast<int32_t>();
    static_assert(15112U <= MSA_TOPK_LEN_FLOAT_OFF_A2, "PageTop16 overlaps cached lengths");
    for (uint32_t i = 0; i < 4U; ++i) {
        AscendC::CreateVecIndex(iota[i * 1024U], static_cast<int32_t>(0), 1024);
    }
    AscendC::Duplicate(counts, static_cast<int32_t>(16), 8);
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t row = 8U * vid; row < t->totalQ; row += 8U * aivNum) {
        const uint32_t batch = row / 128U;
        const int32_t kv = kUb_.GetValue(batch);
        if (qUb_.GetValue(batch) != static_cast<int32_t>(128U * batch) ||
            qUb_.GetValue(batch + 1U) != static_cast<int32_t>(128U * (batch + 1U)) ||
            kv < 921 * 128 || kv > 1024 * 128 || kv % 128 != 0) {
            for (uint32_t r = 0; r < 8U; ++r) {
                SelectRow(t, score, ids, values, qlen, klen, 0U, row + r, false);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t i = 0; i < 4U; ++i) {
                AscendC::CreateVecIndex(iota[i * 1024U], static_cast<int32_t>(0), 1024);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            continue;
        }
        const uint32_t valid = static_cast<uint32_t>(kv) / 128U;
        // 8 x 1024 contiguous UB scores. GM has a 16-float gap between rows.
        AscendC::DataCopy(src, score[row * 1040U], AscendC::DataCopyParams{8, 128, 2, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t base = 896U; base < 1024U; base += 64U) {
            if (valid < base + 64U) {
                uint64_t mask[2] = {valid <= base ? ~0ULL : (~0ULL << (valid - base)), 0};
                AscendC::Duplicate<float>(src[base], MSA_FILL_VALUE, mask, 8, 1, 128);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        // Four rows per register grouping. Float lanes [20480,36864) use only
        // the disabled row-meta area. Each sort32 op has 128 repeats (<256).
        for (uint32_t r = 0; r < 8U; r += 4U) {
            AscendC::Sort32(tmp, src[r * 1024U], payload, 128);
            AscendC::PipeBarrier<PIPE_V>();
            PageMerge32(sorted, tmp, 64, 32, 15);
            AscendC::PipeBarrier<PIPE_V>();
            // Compact 32 groups of 128 pairs to their first 32 pairs; copy as
            // int32+0 to preserve the bits of both scores and page IDs.
            AscendC::Adds(tmp.ReinterpretCast<int32_t>(), sorted.ReinterpretCast<int32_t>(),
                          static_cast<int32_t>(0), 64U, 32, AscendC::UnaryRepeatParams(1, 1, 8, 32));
            AscendC::PipeBarrier<PIPE_V>();
            PageMerge32(sorted, tmp, 64, 8, 15);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < 4U; ++j) {
                PageMerge32(tmp[j * 128U], sorted[j * 512U], 256, 1, 3);
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < 4U; ++j) {
                AscendC::Extract(top[(r + j) * 32U], indices[(r + j) * 32U], tmp[j * 128U], 1);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        // The only observed disagreement possible from tie ordering is a tie
        // straddling the boundary. Let the installed code handle those rows.
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::Cast(keys, indices.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_RINT, 256);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(keys, keys, -1.0f, 256);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t pad[2] = {0xffff0000ffff0000ULL, 0};
        AscendC::Duplicate<float>(keys, MSA_FILL_VALUE, pad, 4, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sort32(pairs, keys, indices, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Extract(unused, out, pairs, 8);
        uint32_t tied = 0;
        for (uint32_t r = 0; r < 8U; ++r) {
            if (!(top.GetValue(r * 32U + 15U) > top.GetValue(r * 32U + 16U))) {
                tied |= 1U << r;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(ids[row * 16U], out.ReinterpretCast<int32_t>(), AscendC::DataCopyParams{8, 2, 2, 0});
        AscendC::DataCopy(gCount_[row], counts, 8);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (tied != 0U) {
            for (uint32_t r = 0; r < 8U; ++r) {
                if ((tied & (1U << r)) != 0U) {
                    SelectBySort(score, (row + r) * 1040U, valid, 16U, 1040U);
                    WriteOutputs(ids, values, (row + r) * 16U, 16U, valid == 1024U ? 1024U : 0U, false);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}
