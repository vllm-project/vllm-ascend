// SPDX-License-Identifier: Apache-2.0
// An AIV owns a consecutive range of query rows. Only its private UB sees
// scalar writes. All cross-core/page aliases merge through atomic INT32 MAX.
#include "kernel_utils.h"

using namespace sfa_dcp;

using namespace AscendC;

namespace {
constexpr uint32_t kDirect = 328;
constexpr uint32_t kSlim = 384;
constexpr uint32_t kInput = kMaxTopK;
constexpr uint32_t kMeta = 256;
constexpr uint32_t kExpand = 2048;
// Keep logical entry zero 32-byte aligned even in the packed bitmap.
// Both ends of the valid range have private sentinel entries.
constexpr uint32_t kBias = 256;
constexpr uint32_t kFilterBytes = kInput * 12;
constexpr uint32_t kSummaryOffset = kExpand * 16;
constexpr uint32_t kSummaryPages = kSummaryOffset / (8 * sizeof(float));
constexpr uint32_t kWideUb = kInput * 4 + kMeta * 8 + kMaxCols * 4 +
                             ((kMaxCols * kPage + kBias) / 32 + 8) * 4 + kFilterBytes + 32;
static_assert(kWideUb <= 192 * 1024 && kSummaryOffset + kMaxCols <= kFilterBytes);
static_assert(kMaxCols % 32 == 0 && kSummaryPages % 32 == 0);

enum class Layout { Direct, Slim, Bitmap };

__aicore__ inline bool FilterWidth(uint32_t width)
{
    return width == 1024 || width == 2048 || width == 4096;
}

__aicore__ inline bool UseBitmap(uint32_t rows, uint32_t width, uint32_t requests, uint32_t cols)
{
    if (cols > kSlim) {
        return true;
    }
    // On small tables a scalar store is cheaper than a bitmap RMW. Use
    // filtering only when the average core/request segment can cover the
    // dictionary several times. Row order affects cost, never correctness.
    const uint64_t segments = static_cast<uint64_t>(GetBlockNum()) + requests - 1;
    const uint32_t extent = cols * kPage < kInput ? kInput : cols * kPage;
    return FilterWidth(width) && static_cast<uint64_t>(rows) * width >= segments * 4 * extent;
}

class SfaDcpMark {
public:
    __aicore__ inline void Init(TPipe& pipe, __gm__ void* tokens, __gm__ void* requests,
                               __gm__ void* visible, __gm__ void* table, __gm__ void* scratch,
                               uint32_t width, uint32_t pitch, uint32_t requestCount,
                               uint32_t cols, uint64_t tablePitch, uint32_t pages, bool bitmap)
    {
        tokens_.SetGlobalBuffer((__gm__ int32_t*)tokens);
        requests_.SetGlobalBuffer((__gm__ int32_t*)requests);
        visible_.SetGlobalBuffer((__gm__ int32_t*)visible);
        table_.SetGlobalBuffer((__gm__ int32_t*)table);
        scratch_.SetGlobalBuffer((__gm__ int32_t*)scratch);
        width_ = width;
        pitch_ = pitch;
        requestsCount_ = requestCount;
        cols_ = cols;
        tablePitch_ = tablePitch;
        pages_ = pages;
        limit_ = cols * kPage;
        // Match the reference marker's complete 32..1024-lane output tiles.
        invalid_ = width < 32 || (width <= 1024 ? (width & (width - 1)) != 0 : width % 1024 != 0);
        pipe.InitBuffer(input_, kInput * 4);
        pipe.InitBuffer(meta_, kMeta * 8);
        pipe.InitBuffer(pageIds_, ((cols + 7) & ~7U) * 4);
        // The layout is fixed for the launch. Round only bitmap storage to
        // whole summary blocks. The actual column limit and sentinel stay put.
        // Worst case 188736 B direct, 151584 B slim, 190560 B wide.
        const uint32_t perWord = bitmap ? 32 : (cols <= kDirect ? 1 : 2);
        const uint32_t storageCols = bitmap ? (cols + 31) & ~31U : cols;
        clear_ = (storageCols * kPage + kBias) / perWord + 8;
        pipe.InitBuffer(marks_, clear_ * 4);
        if (bitmap || cols > kDirect) {
            pipe.InitBuffer(expand_, bitmap ? kFilterBytes : kExpand * 16);
        }
        if (bitmap) {
            pipe.InitBuffer(bitLut_, 32);
        }
    }

    template <bool Direct>
    __aicore__ inline void Run(uint32_t rows, bool bitmap)
    {
        const uint32_t start = static_cast<uint64_t>(rows) * GetBlockIdx() / GetBlockNum();
        const uint32_t stop = static_cast<uint64_t>(rows) * (GetBlockIdx() + 1) / GetBlockNum();
        const uint32_t ubPitch = (width_ + 7) & ~7U;
        const uint32_t batch = kInput / ubPitch;
        LocalTensor<int32_t> meta = meta_.Get<int32_t>();
        LocalTensor<int32_t> input = input_.Get<int32_t>();
        auto* raw = reinterpret_cast<const __ubuf__ uint32_t*>(input.GetPhyAddr());
        auto* marks = reinterpret_cast<__ubuf__ uint32_t*>(marks_.Get<int32_t>().GetPhyAddr());
        uint32_t current = requestsCount_;
        const bool canFilter = !Direct && bitmap && FilterWidth(width_);
        if (canFilter) {
            LocalTensor<uint16_t> lut = bitLut_.Get<uint16_t>();
            for (uint32_t i = 0; i < 16; ++i) {
                lut.SetValue(i, static_cast<uint16_t>(1U << i));
            }
        }
        SetAtomicMax<int32_t>();
        for (uint32_t base = start; base < stop;) {
            const uint32_t count = stop - base < kMeta ? stop - base : kMeta;
            SyncPipe<HardEvent::S_MTE2>();
            Load(meta, requests_[base], count);
            Load(meta[kMeta], visible_[base], count);
            // Only the filter reads metadata while the clamp is in flight.
            if (canFilter) {
                SyncPipe<HardEvent::MTE2_S>();
            }
            for (uint32_t j = 0; j < count;) {
                const uint32_t n = count - j < batch ? count - j : batch;
                SyncPipe<HardEvent::S_MTE2>();
                const uint64_t offset = static_cast<uint64_t>(base + j) * pitch_;
                if (pitch_ == width_ && width_ == ubPitch) {
                    DataCopy(input, tokens_[offset], n * width_);
                } else {
                    const DataCopyExtParams copy{static_cast<uint16_t>(n), width_ * 4,
                                                 (pitch_ - width_) * 4, 0, 0};
                    const DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
                    DataCopyPad(input, tokens_[offset], copy, pad);
                }
                SyncPipe<HardEvent::MTE2_V>();
                const uint32_t size = n * ubPitch;
                // Clamp in signed INT32 before biasing, including INT_MIN /
                // INT_MAX. Scalar writes now need no per-lane bounds branch.
                Maxs(input, input, static_cast<int32_t>(-1), size);
                PipeBarrier<PIPE_V>();
                Mins(input, input, static_cast<int32_t>(limit_), size);
                PipeBarrier<PIPE_V>();
                Adds(input, input, static_cast<int32_t>(kBias), size);
                if constexpr (!Direct) {
                    // A request's first batch has no history to filter. On
                    // transitions the ordinary loop flushes before clearing.
                    if (canFilter && current != requestsCount_ && (size == 2048 || size == kInput) &&
                        FullBatch(meta, j, n, current)) {
                        FilterAndInsert(input, marks, size);
                        j += n;
                        continue;
                    }
                }
                SyncPipe<HardEvent::V_S>();
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t req = static_cast<uint32_t>(meta.GetValue(j + i));
                    const int32_t visible = meta.GetValue(kMeta + j + i);
                    if (visible <= 0 || req >= requestsCount_) {
                        invalid_ = true;
                        continue;
                    }
                    if (req != current) {
                        if (current != requestsCount_) {
                            Merge<Direct>(current, marks, bitmap);
                        }
                        current = req;
                        SyncPipe<HardEvent::S_V>();
                        Duplicate(marks_.Get<int32_t>(), static_cast<int32_t>(0), clear_);
                        SyncPipe<HardEvent::V_S>();
                    }
                    const auto* row = raw + i * ubPitch;
                    if constexpr (Direct) {
                        Accumulate<Layout::Direct>(marks, row, visible);
                    } else if (bitmap) {
                        Accumulate<Layout::Bitmap>(marks, row, visible);
                    } else {
                        Accumulate<Layout::Slim>(marks, row, visible);
                    }
                }
                j += n;
            }
            base += count;
        }
        if (current != requestsCount_) {
            Merge<Direct>(current, marks, bitmap);
        }
        if (invalid_) {
            // The caller only promises ONE spare INT32 after the dictionary.
            input.SetValue(0, 1);
            SyncPipe<HardEvent::S_MTE3>();
            Store(scratch_[pages_ * kPage], input, 1);
        }
        SetAtomicNone();
    }

private:
    __aicore__ inline bool FullBatch(LocalTensor<int32_t> meta, uint32_t start, uint32_t n, uint32_t req)
    {
        for (uint32_t i = start; i < start + n; ++i) {
            if (static_cast<uint32_t>(meta.GetValue(i)) != req ||
                meta.GetValue(kMeta + i) < static_cast<int32_t>(width_)) {
                return false;
            }
        }
        return true;
    }

    // Test clamped, biased tokens against a snapshot of the bitmap read as B16.
    // The two gather offsets are byte offsets, including the low sentinel.
    __aicore__ inline void FilterAndInsert(LocalTensor<int32_t> input, __ubuf__ uint32_t* marks, uint32_t size)
    {
        LocalTensor<uint32_t> token = input.ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> wordOff = expand_.Get<uint32_t>();
        LocalTensor<uint32_t> bitOff = wordOff[kInput];
        LocalTensor<uint16_t> words = wordOff[2 * kInput].ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> bits = words[kInput];
        // First two work vectors become FP32 predicates and compacted B32
        // tokens. The third vector holds both B16 gathers, then a bitmask.
        LocalTensor<float> test = wordOff.ReinterpretCast<float>();
        LocalTensor<uint8_t> missing = words.ReinterpretCast<uint8_t>();
        LocalTensor<uint32_t> compact = bitOff;
        SyncPipe<HardEvent::S_V>();
        PipeBarrier<PIPE_V>();
        ShiftRight(wordOff, token, uint32_t(4), size);
        ShiftLeft(bitOff, token, uint32_t(28), size);
        PipeBarrier<PIPE_V>();
        ShiftLeft(wordOff, wordOff, uint32_t(1), size);  // (token >> 4) << 1
        ShiftRight(bitOff, bitOff, uint32_t(27), size);  // (token & 15) << 1
        PipeBarrier<PIPE_V>();
        Gather(words, marks_.Get<uint16_t>(), wordOff, 0, size);
        Gather(bits, bitLut_.Get<uint16_t>(), bitOff, 0, size);
        PipeBarrier<PIPE_V>();
        And(words, words, bits, size);
        PipeBarrier<PIPE_V>();
        // Even bit 15 is nonzero after signed int16 -> FP32 conversion.
        Cast(test, words.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, size);
        PipeBarrier<PIPE_V>();
        CompareScalar(missing, test, 0.0F, CMPMODE::EQ, size);
        PipeBarrier<PIPE_V>();
        const uint64_t count = CompactMask(compact, token, missing.ReinterpretCast<uint32_t>(), size);
        SyncPipe<HardEvent::V_S>();
        // Scalar OR preserves colliding bits and repeated misses within this batch.
        auto* raw = reinterpret_cast<const __ubuf__ uint32_t*>(compact.GetPhyAddr());
        uint32_t n = static_cast<uint32_t>(count);
        if (count > size) {
            raw = reinterpret_cast<const __ubuf__ uint32_t*>(input.GetPhyAddr());
            n = size;
        }
        Insert(marks, raw, n);
    }

    __aicore__ inline void Insert(__ubuf__ uint32_t* __restrict__ marks,
                                  const __ubuf__ uint32_t* __restrict__ row, uint32_t count)
    {
#pragma unroll 16
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t token = row[i];
            marks[token >> 5] |= 1U << (token & 31U);
        }
    }

    template <Layout Storage>
    __aicore__ inline void Accumulate(__ubuf__ uint32_t* __restrict__ marks,
                                     const __ubuf__ uint32_t* __restrict__ row, uint32_t visible)
    {
        uint32_t count = width_;
        if (visible < width_) {
            // The ordinary prefix is bounded by COLUMN only. The partner
            // of an odd final column has an additional logical-token bound.
            count = visible + ((visible & 1U) && row[visible] - kBias < visible ? 1U : 0U);
            invalid_ = invalid_ || count != width_;
        }
        if constexpr (Storage == Layout::Bitmap) {
            Insert(marks, row, count);
            return;
        }
        auto* slim = reinterpret_cast<__ubuf__ uint16_t*>(marks);
#pragma unroll 16
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t token = row[i];
            if constexpr (Storage == Layout::Direct) {
                marks[token] = 1;
            } else {
                slim[token] = 0x3c00U;  // FP16 1.0, converted to INT32 only at flush.
            }
        }
    }

    template <bool Direct>
    __aicore__ inline void Merge(uint32_t request, const __ubuf__ uint32_t* marks, bool bitmap)
    {
        if constexpr (Direct) {
            Flush<Layout::Direct>(request, marks);
        } else if (bitmap) {
            Flush<Layout::Bitmap>(request, marks);
        } else {
            Flush<Layout::Slim>(request, marks);
        }
    }

    // One byte per page, one bit for each nonzero group of 16 tokens.
    // Convert as signed integers first so even an isolated sign bit counts.
    // Reuse filter workspace beyond the four expansion vectors for the result.
    __aicore__ inline void SummarizePages()
    {
        LocalTensor<float> values = expand_.Get<float>();
        LocalTensor<uint8_t> summary = expand_.Get<uint8_t>()[kSummaryOffset];
        const uint32_t padded = (cols_ + 31) & ~31U;
        for (uint32_t base = 0; base < padded; base += kSummaryPages) {
            const uint32_t count = padded - base < kSummaryPages ? padded - base : kSummaryPages;
            Cast(values, marks_.Get<int16_t>()[kBias / 16 + base * 8], RoundMode::CAST_NONE, count * 8);
            PipeBarrier<PIPE_V>();
            CompareScalar(summary[base], values, 0.0F, CMPMODE::NE, count * 8);
            PipeBarrier<PIPE_V>();
        }
        SyncPipe<HardEvent::V_S>();
    }

    // One summary byte per logical page, independent of the DCP group size.
    static constexpr uint32_t kStripe = sizeof(uint64_t);

    __aicore__ inline void WritePage(uint32_t page, LocalTensor<int32_t> src)
    {
        if (page < pages_) {
            DataCopy(scratch_[page * kPage], src, kPage);
        } else {
            invalid_ = true;
        }
    }

    template <uint32_t Count>
    __aicore__ inline bool WriteRun(uint32_t first, uint32_t delta, LocalTensor<int32_t> src)
    {
        // The caller checked the progression. A widened end rejects wrapped
        // or decreasing page IDs. The byte stride also excludes delta == 0.
        constexpr uint32_t pageBytes = kPage * sizeof(int32_t);
        const uint64_t last = first + static_cast<uint64_t>(Count - 1) * delta;
        if (last >= pages_ || delta - 1U > 0xffffffffU / pageBytes) {
            return false;
        }
        const DataCopyExtParams copy{Count, pageBytes, 0, (delta - 1U) * pageBytes, 0};
        DataCopyPad(scratch_[first * kPage], src, copy);
        return true;
    }

    __aicore__ inline void WritePair(uint32_t first, uint32_t second, LocalTensor<int32_t> src)
    {
        if (!WriteRun<2>(first, second - first, src)) {
            WritePage(first, src);
            WritePage(second, src[kPage]);
        }
    }

    __aicore__ inline void WriteFour(LocalTensor<int32_t> ids, LocalTensor<int32_t> src)
    {
        const uint32_t first = static_cast<uint32_t>(ids.GetValue(0));
        const uint32_t second = static_cast<uint32_t>(ids.GetValue(1));
        const uint32_t third = static_cast<uint32_t>(ids.GetValue(2));
        const uint32_t fourth = static_cast<uint32_t>(ids.GetValue(3));
        const uint32_t delta = second - first;
        if (third == first + 2 * delta && fourth == first + 3 * delta && WriteRun<4>(first, delta, src)) {
            return;
        }
        WritePair(first, second, src);
        WritePair(third, fourth, src[2 * kPage]);
    }

    __aicore__ inline void WriteStripe(uint64_t hits, LocalTensor<int32_t> ids, LocalTensor<int32_t> src)
    {
        // All eight bytes must be nonzero. Verify the entire physical
        // progression before using one strided MAX transfer across pages.
        constexpr uint64_t ones = 0x0101010101010101ULL;
        if (((hits - ones) & ~hits & (ones << 7)) == 0) {
            const uint32_t first = static_cast<uint32_t>(ids.GetValue(0));
            const uint32_t delta = static_cast<uint32_t>(ids.GetValue(1)) - first;
            uint32_t mismatch = 0;
#pragma unroll 6
            for (uint32_t j = 2; j < kStripe; ++j) {
                mismatch |= static_cast<uint32_t>(ids.GetValue(j)) ^ (first + j * delta);
            }
            if (mismatch == 0 && WriteRun<kStripe>(first, delta, src)) {
                return;
            }
            // Smaller groups wrap after four or two owners. Only a fully
            // populated stripe can take this path, so every ID is live.
            WriteFour(ids, src);
            WriteFour(ids[4], src[4 * kPage]);
            return;
        }
        for (uint32_t j = 0; hits != 0; ++j, hits >>= 8) {
            if ((hits & 0xffU) != 0) {
                WritePage(static_cast<uint32_t>(ids.GetValue(j)), src[j * kPage]);
            }
        }
    }

    template <Layout Storage>
    __aicore__ inline void Flush(uint32_t request, const __ubuf__ uint32_t* marks)
    {
        constexpr bool direct = Storage == Layout::Direct;
        constexpr bool bitmap = Storage == Layout::Bitmap;
        constexpr uint32_t perWord = direct ? 1 : (bitmap ? 32 : 2);
        constexpr uint32_t words = kPage / perWord;
        const uint32_t cols = cols_;
        LocalTensor<int32_t> ids = pageIds_.Get<int32_t>();
        SyncPipe<HardEvent::S_MTE2>();
        Load(ids, table_[static_cast<uint64_t>(request) * tablePitch_], cols);
        SyncPipe<HardEvent::MTE2_S>();
        marks += kBias / perWord;
        invalid_ = invalid_ || marks[-1] != 0 || marks[cols * words] != 0;
        if constexpr (direct) {
            SyncPipe<HardEvent::S_MTE3>();
        } else {
            SyncPipe<HardEvent::S_V>();
            if constexpr (bitmap) {
                SummarizePages();
                LocalTensor<float> f = expand_.Get<float>();
                Duplicate(f, 1.0F, kExpand);
                Duplicate(f[kExpand], 0.0F, kExpand);
                PipeBarrier<PIPE_V>();
            }
        }
        const uint32_t step = direct ? cols : kExpand / kPage;
        for (uint32_t base = 0; base < cols; base += step) {
            const uint32_t n = cols - base < step ? cols - base : step;
            LocalTensor<int32_t> src = marks_.Get<int32_t>()[kBias / perWord];
            if constexpr (bitmap) {
                static_assert(kExpand == 2 * kStripe * kPage);
                auto* summary = reinterpret_cast<const __ubuf__ uint64_t*>(
                    expand_.Get<uint8_t>()[kSummaryOffset + base].GetPhyAddr());
                // Exclude the high sentinel in the padded tail before any
                // table access. A whole empty tile needs no expansion or DMA.
                const uint64_t lo = n < kStripe ? summary[0] & ((1ULL << (8 * n)) - 1) : summary[0];
                const uint64_t hi = n <= kStripe ? 0 : (n < step ? summary[1] & ((1ULL << (8 * (n - kStripe))) - 1)
                                                                 : summary[1]);
                if ((lo | hi) == 0) {
                    continue;
                }
                LocalTensor<float> f = expand_.Get<float>();
                src = expand_.Get<int32_t>()[3 * kExpand];
                Select(f[2 * kExpand], marks_.Get<uint8_t>()[(kBias + base * kPage) / 8], f, f[kExpand],
                       SELMODE::VSEL_TENSOR_TENSOR_MODE, n * kPage);
                PipeBarrier<PIPE_V>();
                Cast(src, f[2 * kExpand], RoundMode::CAST_RINT, n * kPage);
                SyncPipe<HardEvent::V_MTE3>();
                if (lo != 0) {
                    WriteStripe(lo, ids[base], src);
                }
                if (hi != 0) {
                    WriteStripe(hi, ids[base + kStripe], src[kStripe * kPage]);
                }
                SyncPipe<HardEvent::MTE3_V>();
                continue;
            } else if constexpr (!direct) {
                src = expand_.Get<int32_t>()[3 * kExpand];
                Cast(src, marks_.Get<half>()[kBias + base * kPage], RoundMode::CAST_RINT, n * kPage);
                SyncPipe<HardEvent::V_MTE3>();
            }
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t index = base + i;
                const uint32_t page = static_cast<uint32_t>(ids.GetValue(index));
                if (page < pages_) {
                    DataCopy(scratch_[page * kPage], src[i * kPage], kPage);
                } else if (!invalid_) {
                    // A bad table entry only contributes to the sentinel if
                    // there was a hit in the corresponding logical page.
                    for (uint32_t w = 0; w < words; ++w) {
                        if (marks[index * words + w] != 0) {
                            invalid_ = true;
                            break;
                        }
                    }
                }
            }
            SyncPipe<HardEvent::MTE3_V>();
        }
    }

    GlobalTensor<int32_t> tokens_, requests_, visible_, table_, scratch_;
    TBuf<TPosition::VECCALC> input_, meta_, pageIds_, marks_, expand_, bitLut_;
    uint32_t width_, pitch_, requestsCount_, cols_, pages_, limit_, clear_;
    uint64_t tablePitch_;
    bool invalid_;
};
}  // namespace

extern "C" __global__ __aicore__ void sfa_dcp_mark(__gm__ void* tokens, __gm__ void* requests,
                                                  __gm__ void* visible, __gm__ void* table, __gm__ void* scratch,
                                                  uint32_t rows, uint32_t width, uint32_t pitch,
                                                  uint32_t requestCount, uint32_t cols, uint64_t tablePitch,
                                                  uint32_t pages)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SfaDcpMark op;
    const bool bitmap = UseBitmap(rows, width, requestCount, cols);
    op.Init(pipe, tokens, requests, visible, table, scratch, width, pitch, requestCount, cols, tablePitch, pages, bitmap);
    if (!bitmap && cols <= kDirect) {
        op.Run<true>(rows, false);
    } else {
        op.Run<false>(rows, bitmap);
    }
}

extern "C" void launch_sfa_dcp_mark(void* stream, void* tokens, void* requests, void* visible, void* table,
                                    void* scratch, uint32_t rows, uint32_t width, uint32_t pitch,
                                    uint32_t requestCount, uint32_t cols, uint64_t tablePitch,
                                    uint32_t pages, uint32_t aiv)
{
    const uint32_t blocks = rows < aiv ? rows : aiv;
    sfa_dcp_mark<<<blocks, nullptr, stream>>>(tokens, requests, visible, table, scratch, rows, width, pitch,
                                             requestCount, cols, tablePitch, pages);
}
