// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include "hy4_kv_quant_sparse_flash_attention_tiling_data.h"
#include "qsfa_a5_bsnd_kv_predecode.h"
#include "qsfa_a5_bsnd_kv_cache_policy.h"
#include "qsfa_a5_bsnd_service_cube_prefill.h"

namespace qsfa_a5_bsnd {
// Positive increasing IDs share one 2D DMA when its stride fits the instruction.
// Descending pairs and duplicates preserve their input order through two DMAs.
// A Decode bank holds 32 records so MTE2 can fill the next bank while V unpacks this one.
__aicore__ inline int RawLock(int bank, int half) {
    return 8 + bank + (half != 0 ? 6 : 0);
}

// Four consecutive physical rows can be read in one strided DMA. Check all
// lanes: the tail can be partial, and arbitrary holes/duplicates must keep order.
__aicore__ inline void GatherRawChunk(GlobalTensor<uint32_t> gm, int tile, int sub, int half) {
    constexpr int rows = 32, pitch = RawPitch / sizeof(uint32_t), stride = RawCacheBytes / sizeof(uint32_t);
    auto ids = Local<uint32_t>(Ub::Id, 17 * KTile)[tile * KTile + sub * 64 + half * rows];
    auto raw = Local<uint32_t>(Ub::Raw + ((tile & 1) * 64 + half * rows) * RawPitch, rows * pitch);
    DataCopyExtParams single{1, RecordBytes, 0, 0, 0}, four{4, RecordBytes, RawCacheBytes - RecordBytes, 0, 0};
    DataCopyPadExtParams<uint32_t> pad{false, 0, 0, 0};
    const int lock = RawLock(tile & 1, half);
    Acquire<PIPE_MTE2>(lock);
    for (int r = 0; r < rows; r += 4) {
        const uint32_t a = ids.GetValue(r);
        if (a != ~0U && ids.GetValue(r + 1) == a + 1 && ids.GetValue(r + 2) == a + 2 && ids.GetValue(r + 3) == a + 3) {
            DataCopyPad(raw[r * pitch], gm[static_cast<uint64_t>(a) * stride], four, pad);
        } else {
            for (int i = r; i < r + 4; ++i) {
                const uint32_t id = ids.GetValue(i);
                if (id != ~0U)
                    DataCopyPad(raw[i * pitch], gm[static_cast<uint64_t>(id) * stride], single, pad);
            }
        }
    }
    Release<PIPE_MTE2>(lock);
}

template <int Width, typename Unit>
__aicore__ inline void GatherChunk(GlobalTensor<Unit> gm, int tile, int sub, int half, uint32_t stride) {
    constexpr int rows = 32;
    constexpr int pitch = RawPitch / sizeof(Unit);
    constexpr int slots = (Width + KTile - 1) / KTile * KTile;
    auto ids = Local<uint32_t>(Ub::Id, slots)[tile * KTile + sub * 64 + half * rows];
    auto raw = Local<Unit>(Ub::Raw + ((tile & 1) * 64 + half * rows) * RawPitch, rows * pitch);
    DataCopyExtParams single{1, RecordBytes, 0, 0, 0}, pair{2, RecordBytes, 0, 0, 0};
    // The 16 trailing UB bytes are alignment slack. Decode only consumes bytes [0, 656).
    DataCopyPadExtParams<Unit> pad{false, 0, 0, 0};
    const int lock = RawLock(tile & 1, half);
    Acquire<PIPE_MTE2>(lock);
    for (int r = 0; r < rows; r += 2) {
        uint32_t a = ids.GetValue(r), b = ids.GetValue(r + 1);
        uint64_t offset = static_cast<uint64_t>(a) * stride;
        if (b != ~0U && b > a && static_cast<uint64_t>(b - a) * stride <= INT32_MAX) {
            pair.srcStride = (b - a) * stride - RecordBytes;
            DataCopyPad(raw[r * pitch], gm[offset / sizeof(Unit)], pair, pad);
        } else {
            if (a != ~0U)
                DataCopyPad(raw[r * pitch], gm[offset / sizeof(Unit)], single, pad);
            if (b != ~0U)
                DataCopyPad(raw[(r + 1) * pitch], gm[static_cast<uint64_t>(b) * stride / sizeof(Unit)], single, pad);
        }
    }
    Release<PIPE_MTE2>(lock);
}
template <int Width, bool Dfly, bool RawPaged, typename Unit>
__aicore__ inline void Gather(GlobalTensor<Unit> gm, int tile, int sub, uint32_t stride, GM_ADDR local) {
    if constexpr (RawPaged) {
        GatherRawChunk(gm, tile, sub, 0);
        GatherRawChunk(gm, tile, sub, 1);
        return;
    }
    if (Dfly && tile == 0) {
        gm = Global<Unit>(local);
        stride = RecordBytes;
    }
    GatherChunk<Width>(gm, tile, sub, 0, stride);
    GatherChunk<Width>(gm, tile, sub, 1, stride);
}
template <int Bias = Ub::Bias>
__aicore__ inline void PackToL1(int tile, int sub) {
    const int bank = tile & 1, half = sub * 64;
    auto kv = Local<BF, TPosition::A1>((tile % 3) * KvBytes, KTile * KeyDim);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int packed = Ub::Pack + (i & 1) * 17 * KeyDim * 2;
        constexpr int chunksPerLock = 2;
        const int lock = RawLock(bank, i / chunksPerLock);
        if (i % chunksPerLock == 0) {
            Acquire<PIPE_V>(lock);
        }
        Acquire<PIPE_V>(10 + (i & 1));
        PackRecords(UbPtr<uint8_t>(Ub::Raw + (bank * 64 + i * 16) * RawPitch), UbPtr<BF>(packed),
                    UbPtr<float>(Bias) + (tile * KTile + half + i * 16));
        if (i % chunksPerLock == chunksPerLock - 1) {
            Release<PIPE_V>(lock);
        }
        Release<PIPE_V>(10 + (i & 1));
        Acquire<PIPE_MTE3>(10 + (i & 1));
        if (i == 0) {
            Receive<PIPE_MTE3>(KvSlot + tile % 3);
        }
        DataCopy(kv[(half + i * 16) * 16], Local<BF>(packed, 17 * KeyDim), {36, 16, 1, 112});
        Release<PIPE_MTE3>(10 + (i & 1));
    }
    Send<PIPE_MTE3>(KvSlot + tile % 3);
}
template <int Bias = Ub::Bias, int HeadTile = Heads>
__aicore__ inline void MakeProb(int tile, int sub, float scale, uint16_t liveHeads) {
    const int bank = tile & 1;
    const int prob = Ub::Prob + bank * HalfHeads * KTile * 2;
    Receive<PIPE_V>(ScoreSlot + bank);
    Acquire<PIPE_V>(12 + bank);
    auto *scores = UbPtr<float>(Ub::Score + bank * HalfHeads * KTile * sizeof(float));
    auto *bias = UbPtr<float>(Bias) + tile * KTile;
    auto *probability = UbPtr<BF>(prob);
    auto *oldStats = UbPtr<float>(Ub::Stats) + (1 - bank) * 64;
    auto *newStats = UbPtr<float>(Ub::Stats) + bank * 64;
    if (tile == 0) {
        Softmax<true>(scores, bias, probability, oldStats, newStats, scale, UbPtr<float>(Ub::Sink), liveHeads);
    } else {
        Softmax<false>(scores, bias, probability, oldStats, newStats, scale, UbPtr<float>(Ub::Sink), liveHeads);
    }
    Send<PIPE_V>(ScoreSlot + bank);
    Release<PIPE_V>(12 + bank);
    Acquire<PIPE_MTE3>(12 + bank);
    Receive<PIPE_MTE3>(ProbSlot + bank);
    auto l1 = Local<BF, TPosition::A1>(PL1 + bank * HeadTile * KTile * 2, HeadTile * KTile);
    // Copy each AIV's live heads into its compact half of the aligned NZ tile.
    DataCopyParams copy{KTile / 16, liveHeads, static_cast<uint16_t>(HalfHeads - liveHeads),
                        static_cast<uint16_t>(HeadTile - liveHeads)};
    DataCopy(l1[sub * liveHeads * 16], Local<BF>(prob, HalfHeads * KTile), copy);
    Release<PIPE_MTE3>(12 + bank);
    Send<PIPE_MTE3>(ProbSlot + bank);
}
__aicore__ inline void Consume(int tile, int tiles, int sub, int row, GlobalTensor<BF> gm, int queryHeads,
                               uint16_t liveHeads) {
    const bool last = tile + 1 == tiles;
    Receive<PIPE_V>(ValueSlot);
    auto *pv = UbPtr<float>(Ub::PV);
    auto *acc = UbPtr<float>(Ub::Acc);
    auto *out = UbPtr<BF>(Ub::Out);
    auto *stats = UbPtr<float>(Ub::Stats) + (tile & 1) * 64;
    // Choose the VF before its per-head loop. Interior tiles only rescale and add.
    if (tile == 0) {
        if (last) {
            Finish<true, true>(pv, acc, out, stats, liveHeads);
        } else {
            Finish<true, false>(pv, acc, out, stats, liveHeads);
        }
    } else if (last) {
        Finish<false, true>(pv, acc, out, stats, liveHeads);
    } else {
        Finish<false, false>(pv, acc, out, stats, liveHeads);
    }
    Send<PIPE_V>(ValueSlot);
    if (last) {
        Fence<HardEvent::V_MTE3>(0);
        DataCopy(gm[(static_cast<int64_t>(row) * queryHeads + sub * liveHeads) * ValueDim],
                 Local<BF>(Ub::Out, liveHeads * ValueDim), liveHeads * ValueDim);
    }
}

// Match every ring-buffer credit on both cores, also for the short and empty rows.
__aicore__ inline void Credits(bool start) {
    if ASCEND_IS_AIC {
        for (int slot = 0; slot < 3; ++slot) {
            if (start)
                Send<PIPE_MTE1>(KvSlot + slot);
        }
        for (int slot = 0; slot < 2; ++slot) {
            if (start) {
                Send<PIPE_MTE1>(ProbSlot + slot);
            } else {
                Receive<PIPE_FIX>(ScoreSlot + slot);
            }
        }
        if (!start)
            Receive<PIPE_FIX>(ValueSlot);
    } else {
        for (int slot = 0; slot < 2; ++slot) {
            if (start)
                Send<PIPE_V>(ScoreSlot + slot);
            else
                Receive<PIPE_MTE3>(ProbSlot + slot);
        }
        if (start)
            Send<PIPE_V>(ValueSlot);
        else {
            for (int slot = 0; slot < 3; ++slot)
                Receive<PIPE_MTE3>(KvSlot + slot);
        }
    }
}

template <bool Decode, bool Dfly = false, int HeadTile = Heads,
          int Width = Dfly ? TopK + KTile : TopK, int Groups = 1, bool Paged = false, bool RawPaged = false>
__aicore__ inline void Run(GM_ADDR q, GM_ADDR k, GM_ADDR ids, GM_ADDR lens, GM_ADDR out, GM_ADDR scratch, int batch,
                           int sq, int sk, float scale, GM_ADDR sinks, GM_ADDR local = nullptr,
                           uint32_t stride = RecordBytes, int queryHeads = Heads, GM_ADDR table = nullptr,
                           int pages = 0, int columns = 0, uint32_t pageSize = PageUnit, uint32_t pageMultiplier = 0,
                           int indexWidth = Width) {
    // Extended IDs overlap the original bias region; keep the upstream layout for ordinary rows.
    constexpr int Bias = Dfly || Paged ? Ub::End : Ub::Bias;
    constexpr int Slots = (Width + KTile - 1) / KTile * KTile;
    constexpr int TableUb = RawPaged ? Ub::Raw : Ub::End + 17 * KTile * sizeof(float);
    constexpr bool trim = Decode && Width > 512;
    static_assert(!Paged || RawPaged || TableUb + 64 * sizeof(uint32_t) <= 256 * 1024);
    static_assert(!RawPaged || TableUb + MaxTablePages * sizeof(uint32_t) <= Ub::Pack);
    static_assert(Ub::Id + Slots * sizeof(uint32_t) <= Ub::Raw && Bias + Slots * sizeof(float) <= 256 * 1024);
    int core = GetBlockIdx();
    if ASCEND_IS_AIV {
        core /= 2;
    }
    const int sub = GetSubBlockIdx();
    const uint16_t liveHeads = queryHeads / 2;
    auto output = Global<BF>(out);
    auto counts = Global<int32_t>(scratch);
    const bool cacheKV = !Decode && UseSharedDecodedKv(sq, sk);
    if ASCEND_IS_AIV {
        if (cacheKV)
            Predecode(k, scratch, sk);
        if constexpr (Groups == 1) {
            auto sink = Local<float>(Ub::Sink, HalfHeads);
            auto sinkInput = Global<float>(sinks)[sub * liveHeads];
            if constexpr (HeadTile == Heads) {
                DataCopy(sink, sinkInput, HalfHeads);
            } else {
                DataCopyPad(sink, sinkInput, {1, static_cast<uint32_t>(liveHeads * sizeof(float)), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            Fence<HardEvent::MTE2_V>(0);
        }
    }
    Credits(true);
    for (int row = core; row < batch * sq * Groups; row += GetBlockNum()) {
        // Query IDs vary per token. Lengths, page tables and dense KV are shared by a request.
        const int token = row / Groups;
        const int b = Decode && !Dfly ? token / sq : 0;
        const int used = Decode && !Dfly && !RawPaged ? Global<int32_t>(lens).GetValue(b) : sk;
        // HY4 supplies causal visibility in the explicit sparse indices (mode 0).
        const int visible = used < 0 ? 0 : (used > sk ? sk : used);
        int tiles = visible > 0 ? Slots / KTile : 0;
        if (visible > 0) {
            if ASCEND_IS_AIV {
                if constexpr (Groups > 1) {
                    const int first = (row % Groups) * Heads + sub * liveHeads;
                    DataCopy(Local<float>(Ub::Sink, HalfHeads), Global<float>(sinks)[first], HalfHeads);
                }
                auto idx = Local<int32_t>(Ub::Id, Slots);
                auto src = Global<int32_t>(ids)[static_cast<int64_t>(token) * indexWidth];
                if constexpr (Paged) {
                    // Width determines UB capacity. Only copy the actual unpadded row.
                    DataCopyPad(idx, src, DataCopyExtParams{1, static_cast<uint32_t>(indexWidth * 4), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{});
                    DataCopyPad(Local<int32_t>(TableUb, RawPaged ? MaxTablePages : 64),
                                Global<int32_t>(table)[static_cast<int64_t>(b) * columns],
                                DataCopyExtParams{1, static_cast<uint32_t>(columns * 4), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{});
                } else {
                    DataCopy(idx, src, Width);
                }
                Fence<HardEvent::MTE2_V>(0);
                auto cnt = Local<int32_t>(Ub::Stats + 512, 8);
                if constexpr (Paged) {
                    if (pageSize != PageUnit) {
                        ResolvePagedIds<trim, Width, true>(UbPtr<uint32_t>(Ub::Id), UbPtr<float>(Bias),
                            UbPtr<int32_t>(Ub::Stats + 512), visible, UbPtr<uint32_t>(TableUb), pages,
                            pageSize, pageMultiplier, indexWidth);
                    } else {
                        ResolvePagedIds<trim, Width>(UbPtr<uint32_t>(Ub::Id), UbPtr<float>(Bias),
                            UbPtr<int32_t>(Ub::Stats + 512), visible, UbPtr<uint32_t>(TableUb), pages,
                            PageUnit, 0, indexWidth);
                    }
                    if constexpr (RawPaged) {
                        Fence<HardEvent::V_MTE2>(0);
                    }
                } else {
                    ResolveIds<trim, Width>(UbPtr<uint32_t>(Ub::Id), UbPtr<float>(Bias),
                                           UbPtr<int32_t>(Ub::Stats + 512), visible, sq);
                }
                Fence<HardEvent::V_S>(0);
                if constexpr (trim) {
                    tiles = cnt.GetValue(0);
                    Fence<HardEvent::V_MTE3>(0);
                    DataCopy(counts[static_cast<int64_t>(row) * 16 + sub * 8], cnt, 8);
                    Send<PIPE_MTE3>(CountReady);
                }
            } else if constexpr (trim) {
                Receive<PIPE_S>(CountReady);
                auto slot = counts[static_cast<int64_t>(row) * 16];
                DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(slot);
                tiles = slot.GetValue(0);
            }
        }
        if (tiles == 0) {
            if ASCEND_IS_AIV {
                auto z = Local<uint16_t>(Ub::Out, liveHeads * ValueDim);
                Duplicate(z, static_cast<uint16_t>(0), liveHeads * ValueDim);
                Fence<HardEvent::V_MTE3>(0);
                DataCopy(output[(static_cast<int64_t>(row) * queryHeads + sub * liveHeads) * ValueDim],
                         z.ReinterpretCast<BF>(), liveHeads * ValueDim);
            }
        } else if ASCEND_IS_AIC {
            if (cacheKV) {
                ComputeCachedRow(Global<BF>(q), row, tiles);
            } else {
                LoadQ<HeadTile>(Global<BF>(q), row, queryHeads);
                if (Decode && tiles <= 3) {
                    for (int t = 0; t < tiles; ++t) {
                        MatmulTile<true, HeadTile>(t, queryHeads);
                        MatmulTile<false, HeadTile>(t, queryHeads);
                    }
                } else {
                    for (int t = 0; t < tiles; ++t) {
                        MatmulTile<true, HeadTile>(t, queryHeads);
                        if (t > 0)
                            MatmulTile<false, HeadTile>(t - 1, queryHeads);
                    }
                    MatmulTile<false, HeadTile>(tiles - 1, queryHeads);
                }
            }
        } else {
            if (cacheKV) {
                auto cache = Global<BF>(scratch);
                FetchCachedHalf(cache, 0, sub, 0, sk);
                FetchCachedHalf(cache, 0, sub, 1, sk);
                StageCachedTile(cache, 0, tiles, sub, sk);
                for (int t = 0; t < tiles; ++t) {
                    if (t + 1 < tiles)
                        StageCachedTile(cache, t + 1, tiles, sub, sk);
                    MakeProb<Bias, HeadTile>(t, sub, scale, liveHeads);
                    if (t > 0)
                        Consume(t - 1, tiles, sub, row, output, queryHeads, liveHeads);
                }
                Consume(tiles - 1, tiles, sub, row, output, queryHeads, liveHeads);
            } else {
                auto kv = Global<uint32_t>(k)[static_cast<int64_t>(Paged ? 0 : b) * sk * (RecordBytes / sizeof(uint32_t))];
                GM_ADDR prefix = nullptr;
                if constexpr (Dfly)
                    prefix = local + static_cast<int64_t>(row / sq) * sq * RecordBytes;
                if (!Decode && sk >= 524288) kv.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                if constexpr (Decode && !Dfly) {
                    // Single-token decode waves have little cross-query KV reuse.
                    if (!Paged && sq == 1 && sk >= TopK && batch > 2 * GetBlockNum()) {
                        kv.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                    }
                }
                if (Decode && tiles <= 3) {
                    for (int t = 0; t < tiles; ++t) {
                        Gather<Width, Dfly, RawPaged>(kv, t, sub, stride, prefix);
                        PackToL1<Bias>(t, sub);
                        MakeProb<Bias, HeadTile>(t, sub, scale, liveHeads);
                        Consume(t, tiles, sub, row, output, queryHeads, liveHeads);
                    }
                } else {
                    Gather<Width, Dfly, RawPaged>(kv, 0, sub, stride, prefix);
                    if (tiles > 1)
                        Gather<Width, Dfly, RawPaged>(kv, 1, sub, stride, prefix);
                    PackToL1<Bias>(0, sub);
                    if (tiles > 2) {
                        Gather<Width, Dfly, RawPaged>(kv, 2, sub, stride, prefix);
                    }
                    for (int t = 0; t < tiles; ++t) {
                        if (t + 1 < tiles) {
                            PackToL1<Bias>(t + 1, sub);
                            if (t + 3 < tiles) {
                                Gather<Width, Dfly, RawPaged>(kv, t + 3, sub, stride, prefix);
                            }
                        }
                        MakeProb<Bias, HeadTile>(t, sub, scale, liveHeads);
                        if (t > 0)
                            Consume(t - 1, tiles, sub, row, output, queryHeads, liveHeads);
                    }
                    Consume(tiles - 1, tiles, sub, row, output, queryHeads, liveHeads);
                }
            }
        }
        if constexpr (!Decode) {
            if ASCEND_IS_AIC {
                // Release the resident query before the next row replaces L1 and L0A.
                Fence<HardEvent::MTE1_MTE2>(1);
                Fence<HardEvent::M_MTE1>(1);
            } else {
                // The vector stage last reads the sparse IDs and owns the output until MTE3 drains it.
                Fence<HardEvent::V_MTE2>(1);
                Fence<HardEvent::MTE3_V>(1);
            }
        } else {
            PipeBarrier<PIPE_ALL>();
        }
        if constexpr (Decode) {
            if ASCEND_IS_AIV {
                Send<PIPE_MTE3>(RowDone);
            } else {
                Receive<PIPE_S>(RowDone);
            }
            // Empty rows have no QK handshake. Acknowledge the row before another
            // empty query can publish CountReady and RowDone on the same channels.
            if (tiles == 0) {
                if ASCEND_IS_AIC {
                    Send<PIPE_S>(RowDone);
                } else {
                    Receive<PIPE_S>(RowDone);
                }
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
    Credits(false);
}
} // namespace qsfa_a5_bsnd
