// SPDX-License-Identifier: Apache-2.0
// arch22 implementation of the Core HiSparse request-union ABI. Like the A5
// resolver, one request leader owns all state mutations for its query group.
// Use UB hash/tag storage and explicit scalar/MTE ordering, not A5 SIMT APIs.
//
// Migrated from the former standalone csrc/hisparse directory: the kernels are
// now compiled as standard aclnn ops (op_host + op_kernel). The entry points
// live in the op_kernel .cpp files; this header only carries the shared
// Resolver implementation. The adapter accumulates per-request counts
// using INT64 tensor operations to preserve carry between counter words.
#pragma once

#include "kernel_operator.h"
#include <cstdint>

struct HiSparseArch22Descriptor {
    uint64_t pointers[19];
    uint64_t geometry[26];
};

namespace {
using namespace AscendC;
constexpr int32_t kHit = int32_t(0x80000000U);
constexpr int32_t kPublished = 0x20000000;
constexpr int32_t kMiss = 0x40000000;
constexpr int32_t kSlotMask = 0xFFFF;
constexpr int32_t kTile = 256;
constexpr int32_t kMaxResidentColumns = 1024;


template <typename T>
__aicore__ inline T Read(uint64_t address, int64_t index = 0)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    return tensor.GetValue(index);
}

template <HardEvent event>
__aicore__ inline void Sync()
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

template <typename T>
__aicore__ inline void Store(uint64_t address, int64_t offset, LocalTensor<T> data, uint32_t count)
{
    if (!address || !count) return;
    GlobalTensor<T> destination;
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    Sync<HardEvent::S_MTE3>();
    DataCopyPad(destination[offset], data, DataCopyExtParams{1, count * uint32_t(sizeof(T)), 0, 0, 0});
    // Scratch is reused immediately, including for sub-32-byte count writes.
    Sync<HardEvent::MTE3_S>();
}

class Resolver {
public:
    __aicore__ inline Resolver(const HiSparseArch22Descriptor &descriptor, TPipe &pipe) : d(descriptor)
    {
        rows = d.geometry[0];
        topk = d.geometry[1];
        hot = d.geometry[2];
        hashSize = d.geometry[22];
        pipe.InitBuffer(keysBuffer, hashSize * sizeof(int32_t));
        pipe.InitBuffer(valuesBuffer, hashSize * sizeof(int32_t));
        pipe.InitBuffer(tagsBuffer, hot * sizeof(int32_t));
        pipe.InitBuffer(orderBuffer, hot * sizeof(int32_t));
        pipe.InitBuffer(ioBuffer, 2 * kTile * sizeof(int32_t));
        keys = keysBuffer.Get<int32_t>();
        values = valuesBuffer.Get<int32_t>();
        tags = tagsBuffer.Get<int32_t>();
        order = orderBuffer.Get<int32_t>();
        io = ioBuffer.Get<int32_t>();
    }

    __aicore__ inline int32_t Request(int32_t row) const
    {
        return d.pointers[1] ? Read<int32_t>(d.pointers[1], row) : row;
    }

    // Page tables repeat one entry across geometry[10]/[14] consecutive
    // tokens and the block table across geometry[16] slots, so the last
    // valid entry is cached to drop the dependent GM scalar loads that
    // dominate the fallback path. No in-kernel writer mutates these tables,
    // and request/state stay fixed for the whole group, so the cache is
    // stable between resets at construction time.
    __aicore__ inline void Translate(int32_t token, int32_t &host, int32_t &device)
    {
        // Both tables use the same page and offset in packed C8 decode.
        // The general path below also handles independent table geometries.
        if (sharedPages) {
            const uint32_t col = uint32_t(token) >> 7;
            host = -1;
            device = -1;
            if (token < 0 || col >= d.geometry[8]) return;
            const int32_t offset = token & 127;
            const int32_t page = Read<int32_t>(d.pointers[3], int64_t(request) * d.geometry[9] + col);
            const int32_t resident = Read<int32_t>(d.pointers[4], int64_t(state) * d.geometry[13] + col);
            if (page > 0 && int64_t(page) * 128 + offset < d.geometry[3]) host = page * 128 + offset;
            if (resident >= 0 && resident != d.geometry[15]) device = resident * 128 + offset;
            return;
        }
        host = token;
        device = -1;
        if (d.pointers[3]) {
            const uint64_t reqTable = d.pointers[3];
            const uint64_t stateTable = d.pointers[4];
            const int64_t reqStride = d.geometry[9];
            const int64_t stateStride = d.geometry[13];
            const int32_t tokenSpan = d.geometry[10];
            const int32_t residentSpan = d.geometry[14];
            int32_t col = token >= 0 ? token / tokenSpan : -1;
            bool valid = token >= 0 && request >= 0 && request < d.geometry[7] && col < d.geometry[8];
            if (valid) {
                int32_t page;
                if (col == reqCol) {
                    page = reqPage;
                } else {
                    page = Read<int32_t>(reqTable, int64_t(request) * reqStride + col);
                    reqCol = col;
                    reqPage = page;
                }
                host = page > 0 ? page * tokenSpan + token % tokenSpan : -1;
            } else {
                host = -1;
            }
            if (stateTable) {
                col = token >= 0 ? token / residentSpan : -1;
                valid = token >= 0 && state >= 0 && state < d.geometry[11] && col < d.geometry[12];
                if (valid) {
                    int32_t resident;
                    if (col == stCol) {
                        resident = stPage;
                    } else {
                        resident = Read<int32_t>(stateTable, int64_t(state) * stateStride + col);
                        stCol = col;
                        stPage = resident;
                    }
                    device = resident >= 0 && resident != d.geometry[15]
                        ? resident * residentSpan + token % residentSpan : -1;
                }
            }
        }
        if (host < 0 || host >= d.geometry[3]) host = -1;
    }

    __aicore__ inline int32_t Lookup(int32_t host, bool insert = false, int32_t position = 0)
    {
        const int32_t size = hashSize;
        uint32_t mixed = uint32_t(host) * 2654435761U;
        int32_t h = uint64_t(mixed) * uint32_t(size) >> 32;
        const int32_t firstBucket = h;
        int32_t key = keys.GetValue(h);
        while (key != host && key != -1) {
            if (++h == size) h = 0;
            if (h == firstBucket) return -1;
            key = keys.GetValue(h);
        }
        if (key == host) return h;
        if (!insert) return -1;
        keys.SetValue(h, host);
        values.SetValue(h, position);
        ++misses;
        return h;
    }

    __aicore__ inline int32_t Physical(int32_t slot)
    {
        const int32_t blockSpan = d.geometry[16];
        const int32_t col = slot / blockSpan;
        int32_t block;
        if (col == blkCol) {
            block = blkPage;
        } else {
            block = Read<int32_t>(d.pointers[5], int64_t(request) * d.geometry[17] + col);
            blkCol = col;
            blkPage = block;
        }
        return block * blockSpan + slot % blockSpan;
    }

    __aicore__ inline void Scalar(uint64_t address, int64_t index, int32_t value)
    {
        io.SetValue(0, value);
        Store(address, index, io, 1);
    }

    __aicore__ inline int64_t PlanBase(int32_t row) const
    {
        return int64_t(row) * (topk + (d.geometry[25] == 2 ? 8 : 0));
    }

    __aicore__ inline bool PublishResident(bool allowMixed = false)
    {
        // Reuse the union scratch before constructing any hash/LRU state.
        // Restrict geometry so all vector integer/fp32 conversions are exact;
        // the general union path retains the full ABI outside this fast path.
        const int32_t cols = d.geometry[8];
        if (!d.pointers[3] || !d.pointers[4] || request < 0 || request >= d.geometry[7] ||
            state >= d.geometry[11] || cols <= 0 || cols > 2048 || cols != d.geometry[12] ||
            cols > hashSize || hot < 3072 || topk < kTile || topk > 2048 || topk % kTile ||
            d.geometry[10] != 128 || d.geometry[14] != 128 || d.geometry[16] != 128) return false;
        // Only the resident-only check can use tags beyond kMaxResidentColumns.
        // The mixed path stores the cold-page mask at that offset.
        if (cols > kMaxResidentColumns) {
            if (allowMixed) return false;
            const int32_t page = Read<int32_t>(d.pointers[4], int64_t(state) * d.geometry[13]);
            if (page < 0 || page == d.geometry[15]) return false;
        }
        GlobalTensor<int32_t> source, resident, logical;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[3]));
        resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[4]));
        logical.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[0]));
        DataCopyPad(keys, source[int64_t(request) * d.geometry[9]],
                    DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(values, resident[int64_t(state) * d.geometry[13]],
                    DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        bool hasCold = false;
        bool sameMapping = true;
        const bool signedResident = !allowMixed && d.geometry[25] != 0;
        const int64_t absentPage = d.geometry[15];
        auto coldPages = tags[kMaxResidentColumns].ReinterpretCast<float>();
        for (int32_t col = 0; col < cols; ++col) {
            int32_t hostPage = keys.GetValue(col), devicePage = values.GetValue(col);
            // Signed resident plans emit -1 directly, so their host page
            // bases are never gathered. Handle each absent pair independently:
            // a valid page can still follow a gap.
            if (signedResident && hostPage <= 0 && (devicePage < 0 || devicePage == absentPage)) {
                values.SetValue(col, -128);
                tags.SetValue(col, -128);
                continue;
            }
            int64_t host = int64_t(hostPage) * 128;
            if (hostPage <= 0 || host >= int64_t(d.geometry[3])) host = -128;
            else if (host + 127 >= int64_t(d.geometry[3])) return false;
            int64_t device = devicePage >= 0 && devicePage != int64_t(d.geometry[15])
                ? int64_t(devicePage) * 128 : -128;
            const bool cold = host >= 0 && device < 0;
            if (cold && !allowMixed) return false;
            hasCold |= cold;
            if (allowMixed) coldPages.SetValue(col, cold ? 1.0f : 0.0f);
            int64_t mapped = device < 0 ? -128 : int64_t(devicePage) * d.geometry[19];
            if (device > INT32_MAX - 127 || mapped > INT32_MAX - 127) return false;
            if (d.geometry[23] && mapped >= 0) {
                if (mapped >= int64_t(d.geometry[23])) mapped = -128;
                else if (mapped + 127 >= int64_t(d.geometry[23])) return false;
            }
            if (!signedResident) keys.SetValue(col, int32_t(host));
            values.SetValue(col, int32_t(device));
            sameMapping &= mapped == device;
            tags.SetValue(col, int32_t(mapped));
        }
        auto token = order;
        auto safe = order[kTile];
        auto column = order[2 * kTile];
        auto offset = order[3 * kTile];
        auto result = order[4 * kTile];
        auto floats = order[5 * kTile].ReinterpretCast<float>();
        auto lower = order[6 * kTile];
        auto upper = order[7 * kTile];
        auto zeros = order[8 * kTile];
        auto mask = order[9 * kTile].ReinterpretCast<uint8_t>();
        auto tokenMask = order[9 * kTile + kTile / 4].ReinterpretCast<uint8_t>();
        Sync<HardEvent::S_V>();
        Duplicate(lower, int32_t(-1), kTile);
        Duplicate(upper, cols * 128 - 1, kTile);
        Duplicate(zeros, int32_t(0), kTile);
        PipeBarrier<PIPE_V>();
        const bool compact = d.geometry[23] != 0;
        if (hasCold) {
            // Only the request leader enters this path. Prove every live row
            // before publishing anything: a later row may require Hot/LRU
            // mutation and the fallback then owns the entire request output.
            for (int32_t row = first; row < end; ++row) {
                for (int32_t base = 0; base < topk; base += kTile) {
                    DataCopyPad(token, logical[int64_t(row) * d.geometry[4] + base],
                                DataCopyExtParams{1, uint32_t(kTile * 4), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_V>();
                    Max(safe, token, zeros, kTile);
                    PipeBarrier<PIPE_V>();
                    Min(safe, safe, upper, kTile);
                    PipeBarrier<PIPE_V>();
                    ShiftRight(column.ReinterpretCast<uint32_t>(), safe.ReinterpretCast<uint32_t>(), uint32_t(7), kTile);
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(column.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(2), kTile);
                    PipeBarrier<PIPE_V>();
                    Cast(floats, token, RoundMode::CAST_NONE, kTile);
                    PipeBarrier<PIPE_V>();
                    CompareScalar(mask, floats, 0.0f, CMPMODE::GE, kTile);
                    PipeBarrier<PIPE_V>();
                    CompareScalar(tokenMask, floats, float(cols * 128), CMPMODE::LT, kTile);
                    PipeBarrier<PIPE_V>();
                    And(tokenMask.ReinterpretCast<uint16_t>(), tokenMask.ReinterpretCast<uint16_t>(),
                        mask.ReinterpretCast<uint16_t>(), kTile / 16);
                    PipeBarrier<PIPE_V>();
                    Gather(floats, coldPages, column.ReinterpretCast<uint32_t>(), 0, uint32_t(kTile));
                    PipeBarrier<PIPE_V>();
                    CompareScalar(mask, floats, 0.0f, CMPMODE::GT, kTile);
                    PipeBarrier<PIPE_V>();
                    And(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
                        tokenMask.ReinterpretCast<uint16_t>(), kTile / 16);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_S>();
                    auto words = mask.ReinterpretCast<uint32_t>();
                    for (int32_t word = 0; word < kTile / 32; ++word) {
                        if (words.GetValue(word)) return false;
                    }
                    Sync<HardEvent::V_MTE2>();
                }
            }
        }
        for (int32_t row = first; row < end; ++row) {
            int32_t count = 0, compactCount = 0;
            for (int32_t base = 0; base < topk; base += kTile) {
                const int32_t n = topk - base < kTile ? topk - base : kTile;
                DataCopyPad(token, logical[int64_t(row) * d.geometry[4] + base],
                            DataCopyExtParams{1, uint32_t(n * 4), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();
                // Clamp the Gather address before accessing UB. Original
                // int32 tokens are used only for validity, never as offsets.
                Max(safe, token, zeros, n);
                PipeBarrier<PIPE_V>();
                Min(safe, safe, upper, n);
                PipeBarrier<PIPE_V>();
                ShiftRight(column.ReinterpretCast<uint32_t>(), safe.ReinterpretCast<uint32_t>(), uint32_t(7), n);
                PipeBarrier<PIPE_V>();
                ShiftLeft(offset.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(7), n);
                PipeBarrier<PIPE_V>();
                Sub(offset, safe, offset, n);
                PipeBarrier<PIPE_V>();
                ShiftLeft(column.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(2), n);
                PipeBarrier<PIPE_V>();
                // Casting the original token can round large int32 values,
                // but preserves both comparisons against [0, cols*128).
                Cast(floats, token, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                CompareScalar(mask, floats, 0.0f, CMPMODE::GE, n);
                PipeBarrier<PIPE_V>();
                CompareScalar(tokenMask, floats, float(cols * 128), CMPMODE::LT, n);
                PipeBarrier<PIPE_V>();
                And(tokenMask.ReinterpretCast<uint16_t>(), tokenMask.ReinterpretCast<uint16_t>(),
                    mask.ReinterpretCast<uint16_t>(), n / 16);
                PipeBarrier<PIPE_V>();
                const bool shareResult = compact && sameMapping && d.pointers[9];
                for (int32_t kind = 0; kind < (shareResult ? 2 : 3); ++kind) {
                    if (kind == 0 && d.geometry[25]) {
                        // Resident rows have no host transfers in the signed plan.
                        Sync<HardEvent::V_S>();
                        Store(d.pointers[10], PlanBase(row) + base, lower, n);
                        Sync<HardEvent::S_V>();
                        continue;
                    }
                    if (kind == 2 && !d.pointers[9]) continue;
                    auto table = kind == 0 ? keys : (kind == 1 ? values : tags);
                    Gather(result, table, column.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
                    PipeBarrier<PIPE_V>();
                    Add(result, result, offset, n);
                    PipeBarrier<PIPE_V>();
                    Max(result, result, lower, n);
                    PipeBarrier<PIPE_V>();
                    Select(result.ReinterpretCast<float>(), tokenMask, result.ReinterpretCast<float>(),
                           lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                    PipeBarrier<PIPE_V>();
                    int32_t kept = n;
                    bool packed = false;
                    if ((kind == 1 && (!compact || shareResult)) || (kind == 2 && compact)) {
                        // Only the sign is tested in fp32. GatherMask copies
                        // the original integer payload without rounding IDs.
                        Cast(floats, result, RoundMode::CAST_NONE, n);
                        PipeBarrier<PIPE_V>();
                        CompareScalar(mask, floats, 0.0f, CMPMODE::GE, n);
                        PipeBarrier<PIPE_V>();
                        Sync<HardEvent::V_S>();
                        auto words = mask.ReinterpretCast<uint32_t>();
                        for (int32_t word = 0; word < n / 32; ++word) {
                            packed |= words.GetValue(word) != UINT32_MAX;
                        }
                        if (packed) {
                            GatherMaskParams params;
                            params.repeatTimes = 1;
                            params.src0BlockStride = 1;
                            params.src0RepeatStride = 8;
                            params.src1RepeatStride = 8;
                            uint64_t reserved = 0;
                            Sync<HardEvent::S_V>();
                            GatherMask(io.ReinterpretCast<uint32_t>(), result.ReinterpretCast<uint32_t>(),
                                       words, true, uint32_t(n), params, reserved);
                            PipeBarrier<PIPE_V>();
                            Sync<HardEvent::V_S>();
                            kept = int32_t(reserved);
                        }
                    }
                    Sync<HardEvent::V_S>();
                    if (kind == 0) {
                        Store(d.pointers[10], PlanBase(row) + base, result, n);
                    } else if (kind == 1) {
                        if (!compact) count += kept;
                        Store(d.pointers[8], int64_t(row) * topk + base, result, n);
                        if (shareResult) {
                            Store(d.pointers[9], int64_t(row) * d.geometry[18] + compactCount,
                                  packed ? io : result, kept);
                            compactCount += kept;
                        }
                    } else if (compact) {
                        Store(d.pointers[9], int64_t(row) * d.geometry[18] + compactCount,
                              packed ? io : result, kept);
                        compactCount += kept;
                    } else {
                        Store(d.pointers[9], int64_t(row) * d.geometry[18] + base, result, n);
                    }
                    Sync<HardEvent::S_V>();
                }
                if (d.pointers[15]) {
                    Sync<HardEvent::V_S>();
                    Store(d.pointers[15], (int64_t(row) * topk + base) * (d.geometry[24] ? 1 : 4),
                          zeros.ReinterpretCast<uint8_t>(), n * (d.geometry[24] ? 1 : 4));
                }
                Sync<HardEvent::V_MTE2>();
            }
            Sync<HardEvent::V_S>();
            if (compact) {
                for (int32_t base = compactCount; base < topk; base += kTile) {
                    Store(d.pointers[9], int64_t(row) * d.geometry[18] + base, lower,
                          topk - base < kTile ? topk - base : kTile);
                }
                count = compactCount;
            }
            Scalar(d.pointers[11], int64_t(row) * d.geometry[20], count);
            Scalar(d.pointers[14], row, 0);
            if (d.geometry[25] == 2) Store(d.pointers[10], PlanBase(row) + topk, zeros, 8);
            Store(d.pointers[17], int64_t(row) * 8, zeros, 8);
        }
        return true;
    }

    // DataCopyPad needs a 32-byte aligned UB source. Stage only the
    // unaligned prefix (at most 15 slots), then DMA the contiguous suffix.
    __aicore__ inline void StoreSlots(int32_t start, int32_t destination, int32_t length)
    {
        if (length <= 0) return;
        const int64_t offset = int64_t(state) * hot + destination;
        auto slots = order.ReinterpretCast<int16_t>();
        const int32_t gap = (16 - (start & 15)) & 15;
        const int32_t head = gap < length ? gap : length;
        if (head) {
            auto scratch = io.ReinterpretCast<int16_t>();
            for (int32_t i = 0; i < head; ++i) scratch.SetValue(i, slots.GetValue(start + i));
            Store(d.pointers[7], offset, scratch, head);
        }
        if (head < length) Store(d.pointers[7], offset + head, slots[start + head], length - head);
    }

    __aicore__ __attribute__((noinline)) uint32_t SharedTiles(uint64_t address, int64_t stride)
    {
        if (end - first != 4 || hot < 4 * kTile || topk > 32 * kTile || topk % kTile || topk < kTile) return 0;
        const int64_t start = int64_t(first) * stride;
        uint32_t shared = 0;
        GlobalTensor<int32_t> input;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(address));
        // The LRU scratch is idle until the cold union has been constructed.
        // Compare both halves of each token: a nonzero difference in either
        // half must fall back, including when only the last row differs.
        auto bits = order.ReinterpretCast<int16_t>();
        auto words = bits[2 * kTile].ReinterpretCast<uint64_t>();
        for (int32_t i = 0; i < topk; i += kTile) {
            const auto sample = Read<int32_t>(address, start + i);
            if (sample != Read<int32_t>(address, start + stride + i) ||
                sample != Read<int32_t>(address, start + 2 * stride + i) ||
                sample != Read<int32_t>(address, start + 3 * stride + i)) continue;
            for (int32_t j = 0; j < 4; ++j) {
                DataCopyPad(order[j * kTile], input[start + j * stride + i],
                            DataCopyExtParams{1, uint32_t(4 * kTile), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
            Sync<HardEvent::MTE2_V>();
            for (int32_t j = 1; j < 4; ++j) {
                Sub(bits[j * 2 * kTile], bits, bits[j * 2 * kTile], 2 * kTile);
            }
            PipeBarrier<PIPE_V>();
            Or(bits[2 * kTile], bits[2 * kTile], bits[4 * kTile], 2 * kTile);
            PipeBarrier<PIPE_V>();
            Or(bits[2 * kTile], bits[2 * kTile], bits[6 * kTile], 2 * kTile);
            // Reduce each aligned partition before the scalar zero test.
            for (int32_t span = kTile; span >= 64; span >>= 1) {
                PipeBarrier<PIPE_V>();
                Or(bits[2 * kTile], bits[2 * kTile], bits[2 * kTile + span], span);
            }
            Sync<HardEvent::V_S>();
            uint64_t diff = 0;
            for (int32_t j = 0; j < 16; ++j) diff |= words.GetValue(j);
            if (!diff) shared |= 1U << (i / kTile);
            Sync<HardEvent::S_MTE2>();
        }
        // TopK 2048 uses only eight tile bits. With no shared tiles, the
        // high bit distinguishes a verified sliding window from a tile mask.
        if (!shared && topk == 2048) {
            const int32_t shift = QueryShift(address, stride);
            if (shift) return 0x80000000U | uint32_t(shift);
        }
        return shared;
    }

    __aicore__ __attribute__((noinline)) void TileUnion(uint64_t logicalBase, int64_t stride, uint32_t shared)
    {
        if (topk == 2048 && (shared & 0x80000000U)) {
            const int32_t shift = int32_t(shared & 0x7fffffffU);
            if (!ColdUnion(logicalBase, stride, shift)) ShiftUnion(logicalBase, stride, shift);
            return;
        }
        // A fully shared selection is a window with no new suffix.
        if (topk == 2048) {
            const bool identical = shared == (1U << (2048 / kTile)) - 1;
            if (ColdUnion(logicalBase, stride, identical ? 0 : -1, shared)) return;
        }
        // Always scan the complete first row in order. A proven matching tile
        // in another row only repeats references and cannot add a new writer.
        for (int32_t row = first; row < end; ++row) {
            for (int32_t base = 0; base < topk; base += kTile) {
                const bool same = shared & (1U << (base / kTile));
                if (same && row != first) continue;
                const int32_t weight = same ? 4 : 1;
                const int32_t offset = (row - first) * topk + base;
                for (int32_t i = 0; i < kTile; ++i) {
                    int32_t host, device;
                    Translate(Read<int32_t>(logicalBase, int64_t(row) * stride + base + i), host, device);
                    int32_t ref = device >= 0 ? ~device : INT32_MAX;
                    if (device < 0 && host >= 0) {
                        references += weight;
                        ref = Lookup(host, true, offset + i);
                        if (ref < 0) error = -1;
                    }
                    io.SetValue(i, ref);
                }
                for (int32_t target = row; target < row + weight; ++target) {
                    Store(d.pointers[8], int64_t(target) * topk + base, io, kTile);
                }
            }
        }
    }

    __aicore__ __attribute__((noinline)) int32_t QueryShift(uint64_t address, int64_t stride)
    {
        if (topk != 2048 || hot < 4 * topk) return 0;
        const int64_t start = int64_t(first) * stride;
        const int32_t sample = Read<int32_t>(address, start + stride);
        if (sample < 0) return 0;
        int32_t shift = 128;
        while (shift < topk && Read<int32_t>(address, start + shift) != sample) shift += 128;
        if (shift == topk) return 0;
        for (int32_t j = 2; j < 4; ++j) {
            const int64_t pos = start + stride * j;
            if (Read<int32_t>(address, pos) != Read<int32_t>(address, pos - stride + shift)) return 0;
        }
        GlobalTensor<int32_t> input;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(address));
        for (int32_t row = 0; row < 4; ++row) {
            DataCopyPad(order[row * topk], input[start + row * stride],
                        DataCopyExtParams{1, uint32_t(topk * 4), 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        }
        Sync<HardEvent::MTE2_V>();
        // Check every adjacent overlap from last to first, before reusing its input.
        auto bits = order.ReinterpretCast<int16_t>();
        const int32_t n = 2 * (topk - shift);
        for (int32_t row = 3; row > 0; --row) {
            const int32_t pos = 2 * row * topk;
            Sub(bits[pos], bits[pos], bits[pos - n], n);
            PipeBarrier<PIPE_V>();
        }
        auto diff = bits[2 * topk];
        Or(diff, diff, bits[4 * topk], n);
        PipeBarrier<PIPE_V>();
        Or(diff, diff, bits[6 * topk], n);
        // Fold whole 128-element blocks in pairs. Keep the odd middle block.
        for (int32_t blocks = n / 128; blocks > 1; blocks = (blocks + 1) / 2) {
            PipeBarrier<PIPE_V>();
            Or(diff, diff, diff[((blocks + 1) / 2) * 128], (blocks / 2) * 128);
        }
        Sync<HardEvent::V_S>();
        auto words = diff.ReinterpretCast<uint64_t>();
        uint64_t mismatch = 0;
        for (int32_t j = 0; j < 32; ++j) mismatch |= words.GetValue(j);
        if (mismatch) return 0;
        return shift;
    }

    __aicore__ __attribute__((noinline)) void ShiftUnion(uint64_t logicalBase, int64_t stride, int32_t shift)
    {
        const bool packed = sharedPages;
        const int64_t columns = d.geometry[8];
        const int64_t sourceBase = int64_t(request) * d.geometry[9];
        const int64_t residentBase = int64_t(state) * d.geometry[13];
        const uint64_t sourcePage = d.pointers[3];
        const uint64_t residentPage = d.pointers[4];
        const int64_t limit = d.geometry[3];
        const int64_t absent = d.geometry[15];
        // Resolve the first window and each new suffix. Propagate references
        // only while the same tile is still present in subsequent windows.
        for (int32_t row = first; row < end; ++row) {
            for (int32_t base = row == first ? 0 : topk - shift; base < topk; base += 128) {
                int32_t weight = 1;
                while (row + weight < end && base >= weight * shift) ++weight;
                const int32_t offset = (row - first) * topk + base;
                for (int32_t pos = 0; pos < 128; pos += 2) {
                    const int64_t index = int64_t(row) * stride + base + pos;
                    const int32_t t0 = Read<int32_t>(logicalBase, index);
                    const int32_t t1 = Read<int32_t>(logicalBase, index + 1);
                    {
                        int32_t host, device;
                        const int32_t i = pos + 0, token = t0;
                        if (packed) {
                            const uint32_t col = uint32_t(token) >> 7;
                            host = device = -1;
                            if (token >= 0 && col < columns) {
                                const int32_t offset = token & 127;
                                const int32_t page = Read<int32_t>(sourcePage, sourceBase + col);
                                const int32_t resident = Read<int32_t>(residentPage, residentBase + col);
                                if (page > 0 && int64_t(page) * 128 + offset < limit) host = page * 128 + offset;
                                if (resident >= 0 && resident != absent) device = resident * 128 + offset;
                            }
                        } else {
                            Translate(token, host, device);
                        }
                        int32_t ref = device >= 0 ? ~device : INT32_MAX;
                        if (device < 0 && host >= 0) {
                            references += weight;
                            ref = Lookup(host, true, offset + i);
                            if (ref < 0) error = -1;
                        }
                        io.SetValue(i, ref);
                    }
                    {
                        int32_t host, device;
                        const int32_t i = pos + 1, token = t1;
                        if (packed) {
                            const uint32_t col = uint32_t(token) >> 7;
                            host = device = -1;
                            if (token >= 0 && col < columns) {
                                const int32_t offset = token & 127;
                                const int32_t page = Read<int32_t>(sourcePage, sourceBase + col);
                                const int32_t resident = Read<int32_t>(residentPage, residentBase + col);
                                if (page > 0 && int64_t(page) * 128 + offset < limit) host = page * 128 + offset;
                                if (resident >= 0 && resident != absent) device = resident * 128 + offset;
                            }
                        } else {
                            Translate(token, host, device);
                        }
                        int32_t ref = device >= 0 ? ~device : INT32_MAX;
                        if (device < 0 && host >= 0) {
                            references += weight;
                            ref = Lookup(host, true, offset + i);
                            if (ref < 0) error = -1;
                        }
                        io.SetValue(i, ref);
                    }
                }
                for (int32_t target = row; target < row + weight; ++target) {
                    Store(d.pointers[8], int64_t(target) * topk + base - (target - row) * shift, io, 128);
                }
            }
        }
    }

    // Reuse order scratch until LRU load. No assumptions on page ordering.
    __aicore__ __attribute__((noinline)) bool ColdUnion(uint64_t logicalBase, int64_t stride, int32_t shift = -1, uint32_t shared = 0)
    {
        const int32_t capacity = d.geometry[8];
        int32_t cols = capacity;
        if (!sharedPages || cols <= 0 || cols > 2048 || cols > hot ||
            end-first != 4 || topk != 2048) return false;
        const int64_t src = int64_t(request) * d.geometry[9];
        const int64_t dst = int64_t(state) * d.geometry[13];
        // Exclude all-zero suffix blocks only when zero means unmapped in both tables.
        const uint64_t hostRow = d.pointers[3] + src * sizeof(int32_t);
        const uint64_t deviceRow = d.pointers[4] + dst * sizeof(int32_t);
        if (cols >= 256 && d.geometry[15] == 0 && ((hostRow | deviceRow) & 7) == 0 && cols % 16 == 0) {
            // Avoid scanning the suffix when the first page already requires fallback.
            if (Read<int32_t>(deviceRow) > 0) return false;
            while (cols >= 16) {
                uint64_t occupied = 0;
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t pair = cols / 2 - 8 + i;
                    occupied |= Read<uint64_t>(hostRow, pair) | Read<uint64_t>(deviceRow, pair);
                }
                if (occupied) break;
                cols -= 16;
            }
            if (!cols) return false;
        }
        const int32_t limit = cols;
        const int32_t firstHost = Read<int32_t>(d.pointers[3], src);
        bool contiguous = true;
        for (int32_t c = 0; c < limit; ++c) {
            const int32_t h = Read<int32_t>(d.pointers[3], src + c);
            const int32_t dev = Read<int32_t>(d.pointers[4], dst + c);
            // Only trim a suffix with neither a host nor a resident mapping.
            if (dev >= 0 && dev != d.geometry[15]) return false;
            if (h <= 0) {
                if (cols == limit) cols = c;
                continue;
            }
            if (cols != limit || int64_t(h)*128 + 127 >= int64_t(d.geometry[3]) ||
                int64_t(h)*128 + 127 > INT32_MAX) return false;
            // Add the page displacement to the original token to preserve its low seven bits.
            order.SetValue(c, h * 128 - c * 128);
            contiguous &= (h - firstHost == c);
        }
        if (cols == 0) return false;
        if (shift >= 0) {
            if (shift % 128 != 0 || shift >= 2048) return false;
            return contiguous ? ColdRows<true, true>(logicalBase, stride, cols, firstHost, shift)
                              : ColdRows<false, true>(logicalBase, stride, cols, firstHost, shift);
        }
        if (hot < 2048 || (!contiguous && hot < 6144)) return false;
        return contiguous ? ColdRows<true>(logicalBase, stride, cols, firstHost, 0, shared)
                          : ColdRows<false>(logicalBase, stride, cols, firstHost, 0, shared);
    }

    template <bool linear, bool window = false>
    __aicore__ inline bool ColdRows(uint64_t logicalBase, int64_t stride, int32_t cols, int32_t firstHost, int32_t shift = 0, uint32_t shared = 0)
    {
        constexpr int32_t width = window ? 128 : kTile;
        GlobalTensor<int32_t> logicalRows;
        if constexpr (!window) logicalRows.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(logicalBase));
        for (int32_t row = first; row < end; ++row) {
            if constexpr (!window) {
                // Tags are populated only after the union. Reuse the buffer for a row.
                Sync<HardEvent::S_MTE2>();
                DataCopyPad(tags, logicalRows[int64_t(row) * stride],
                            DataCopyExtParams{1, uint32_t(2048 * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
            }
            if constexpr (!linear && !window) {
                // Keep original tokens for validity checks. Clamp only the Gather byte offsets.
                auto page = tags[2048];
                auto delta = tags[4096];
                auto bytes = page.ReinterpretCast<uint32_t>();
                Sync<HardEvent::S_V>();
                ShiftRight(bytes, tags.ReinterpretCast<uint32_t>(), uint32_t(7), 2048);
                Duplicate(delta, cols - 1, 2048);
                PipeBarrier<PIPE_V>();
                Min(page, page, delta, 2048);
                PipeBarrier<PIPE_V>();
                ShiftLeft(bytes, bytes, uint32_t(2), 2048);
                PipeBarrier<PIPE_V>();
                Gather(delta, order, bytes, 0, uint32_t(2048));
                PipeBarrier<PIPE_V>();
                Add(delta, delta, tags, 2048);
                Sync<HardEvent::V_S>();
            }
            for (int32_t base = window && row != first ? 2048 - shift : 0; base < 2048; base += width) {
                int32_t pos = (row-first)*2048 + base;
                int32_t weight = 1;
                if constexpr (window) {
                    while (row + weight < end && base >= weight * shift) ++weight;
                } else if (shared & (1U << (base / kTile))) {
                    // SharedTiles verified this entire tile across all four queries.
                    if (row != first) continue;
                    weight = 4;
                }
                const int64_t offset = int64_t(row)*stride + base;
                int32_t tileRefs = 0;
                for (int32_t i = 0; i < width; i += 4, pos += 4) {
                    const uint32_t t0 = uint32_t(window ? Read<int32_t>(logicalBase, offset + i + 0)
                            : tags.GetValue(base + i + 0));
                    const uint32_t t1 = uint32_t(window ? Read<int32_t>(logicalBase, offset + i + 1)
                            : tags.GetValue(base + i + 1));
                    const uint32_t t2 = uint32_t(window ? Read<int32_t>(logicalBase, offset + i + 2)
                            : tags.GetValue(base + i + 2));
                    const uint32_t t3 = uint32_t(window ? Read<int32_t>(logicalBase, offset + i + 3)
                            : tags.GetValue(base + i + 3));
                    const bool valid0 = (t0 >> 7) < uint32_t(cols);
                    const bool valid1 = (t1 >> 7) < uint32_t(cols);
                    const bool valid2 = (t2 >> 7) < uint32_t(cols);
                    const bool valid3 = (t3 >> 7) < uint32_t(cols);
                    if (!linear && window && !(valid0 && valid1 && valid2 && valid3)) {
                        for (int32_t lane = 0; lane < 4; ++lane) {
                            const uint32_t token = uint32_t(window ? Read<int32_t>(logicalBase, offset + i + lane)
                                    : tags.GetValue(base + i + lane));
                            int32_t ref = INT32_MAX;
                            if ((token >> 7) < uint32_t(cols)) {
                                ref = Lookup(order.GetValue(token >> 7) + int32_t(token), true, pos+lane);
                                if (ref < 0) error = -1;
                                ++tileRefs;
                            }
                            io.SetValue(i + lane, ref);
                        }
                        continue;
                    }
                    const int32_t h0 = linear ? int32_t(uint32_t(firstHost)*128U + t0)
                            : (window ? order.GetValue(t0 >> 7) + int32_t(t0)
                                      : tags.GetValue(4096 + base + i + 0));
                    const int32_t h1 = linear ? int32_t(uint32_t(firstHost)*128U + t1)
                            : (window ? order.GetValue(t1 >> 7) + int32_t(t1)
                                      : tags.GetValue(4096 + base + i + 1));
                    const int32_t h2 = linear ? int32_t(uint32_t(firstHost)*128U + t2)
                            : (window ? order.GetValue(t2 >> 7) + int32_t(t2)
                                      : tags.GetValue(4096 + base + i + 2));
                    const int32_t h3 = linear ? int32_t(uint32_t(firstHost)*128U + t3)
                            : (window ? order.GetValue(t3 >> 7) + int32_t(t3)
                                      : tags.GetValue(4096 + base + i + 3));
                    const int32_t ref0 = (!linear && window) || valid0 ? Lookup(h0, true, pos + 0) : INT32_MAX;
                    const int32_t ref1 = (!linear && window) || valid1 ? Lookup(h1, true, pos + 1) : INT32_MAX;
                    const int32_t ref2 = (!linear && window) || valid2 ? Lookup(h2, true, pos + 2) : INT32_MAX;
                    const int32_t ref3 = (!linear && window) || valid3 ? Lookup(h3, true, pos + 3) : INT32_MAX;
                    if ((ref0 | ref1 | ref2 | ref3) < 0) error = -1;
                    tileRefs += ((linear || !window) ? int32_t(valid0) + int32_t(valid1) + int32_t(valid2) + int32_t(valid3) : 4);
                    io.SetValue(i + 0, ref0);
                    io.SetValue(i + 1, ref1);
                    io.SetValue(i + 2, ref2);
                    io.SetValue(i + 3, ref3);
                }
                references += weight * tileRefs;
                for (int32_t target = row; target < row + weight; ++target) {
                    Store(d.pointers[8], int64_t(target)*2048 + base - (target-row)*shift, io, width);
                }
            }
        }
        Sync<HardEvent::S_MTE2>();
        return true;
    }

    // Keep the union loop out of line for the repeated-query specialization.
    // Only ColdUnion guarantees no negative resident references.
    __aicore__ __attribute__((noinline)) bool GeneralUnion(uint64_t logicalBase, int64_t logicalStride)
    {
        if (ColdUnion(logicalBase, logicalStride)) return true;
        BuildUnion(logicalBase, logicalStride);
        return false;
    }

    __aicore__ inline void BuildUnion(uint64_t logicalBase, int64_t logicalStride)
    {
        const bool packed = sharedPages;
        const int64_t columns = d.geometry[8];
        const int64_t sourceBase = int64_t(request) * d.geometry[9];
        const int64_t residentBase = int64_t(state) * d.geometry[13];
        const uint64_t sourcePage = d.pointers[3];
        const uint64_t residentPage = d.pointers[4];
        const int64_t limit = d.geometry[3];
        const int64_t absent = d.geometry[15];
        int32_t position = 0;
        for (int32_t row = first; row < end; ++row) {
            for (int32_t base = 0; base < topk; base += kTile) {
                const int32_t n = topk - base < kTile ? topk - base : kTile;
                for (int32_t i = 0; i < n; ++i) {
                    int32_t host, device;
                    const int32_t token = Read<int32_t>(logicalBase, int64_t(row) * logicalStride + base + i);
                    if (packed) {
                        const uint32_t col = uint32_t(token) >> 7;
                        host = device = -1;
                        if (token >= 0 && col < columns) {
                            const int32_t offset = token & 127;
                            const int32_t page = Read<int32_t>(sourcePage, sourceBase + col);
                            const int32_t resident = Read<int32_t>(residentPage, residentBase + col);
                            if (page > 0 && int64_t(page) * 128 + offset < limit) host = page * 128 + offset;
                            if (resident >= 0 && resident != absent) device = resident * 128 + offset;
                        }
                    } else {
                        Translate(token, host, device);
                    }
                    int32_t ref = device >= 0 ? ~device : INT32_MAX;
                    if (device < 0 && host >= 0) {
                        ++references;
                        ref = Lookup(host, true, position);
                        if (ref < 0) error = -1;
                    }
                    io.SetValue(i, ref);
                    ++position;
                }
                // The request owner temporarily stages hash indices in its
                // output rows. Publication consumes them through DMA, not DCache.
                Store(d.pointers[8], int64_t(row) * topk + base, io, n);
            }
        }
    }

    template <bool checkRepeated>
    __aicore__ inline void Process()
    {
        first = GetBlockIdx();
        int32_t validRows = rows;
        if (d.pointers[18]) {
            validRows = Read<int32_t>(d.pointers[18]);
            validRows = validRows < 0 ? 0 : (validRows > rows ? rows : validRows);
        }
        request = first < validRows ? Request(first) : -1;
        end = first + 1;
        state = request;
        if (d.pointers[2]) {
            state = request >= 0 && request < d.geometry[5] ? Read<int32_t>(d.pointers[2], request) : -1;
        }
        bool valid = state >= 0 && state < d.geometry[6] && first < validRows;
        // Every row uses the same immutable request-table proof. A successful
        // proof only publishes this row and never mutates Hot/LRU state.
        if (valid && PublishResident()) return;
        // Mixed requests retain a single writer for their union and all rows.
        if (first < validRows && first && d.pointers[1] && Request(first - 1) == request) return;
        while (d.pointers[1] && end < validRows && Request(end) == request) ++end;
        if (!valid) {
            Publish(false);
            return;
        }
        if (PublishResident(true)) return;
        sharedPages = d.pointers[3] && d.pointers[4] && request >= 0 && request < d.geometry[7] &&
                      state < d.geometry[11] && d.geometry[8] == d.geometry[12] &&
                      d.geometry[10] == 128 && d.geometry[14] == 128;
        Sync<HardEvent::S_V>();
        Duplicate(keys, int32_t(-1), hashSize);
        Sync<HardEvent::V_S>();
        // Construct the entire cold union before inspecting or evicting Hot.
        // Descriptor fields are hoisted into locals: the compiler cannot
        // prove the opaque UB tensor ops do not alias the descriptor, so
        // every d.* access would otherwise re-load UB inside the hot loop.
        const uint64_t logicalBase = d.pointers[0];
        const int64_t logicalStride = d.geometry[4];
        const bool reuse = d.geometry[25] && !d.pointers[12];
        const uint32_t shared = checkRepeated && reuse && end - first == 4
            ? SharedTiles(logicalBase, logicalStride) : 0;
        bool coldOnly = false;
        if (shared) {
            TileUnion(logicalBase, logicalStride, shared);
        } else if (checkRepeated) {
            coldOnly = GeneralUnion(logicalBase, logicalStride);
        } else {
            BuildUnion(logicalBase, logicalStride);
        }
        if (!references || error) {
            Publish(true);
            return;
        }
        GlobalTensor<int32_t> globalTags;
        globalTags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[6]));
        DataCopyPad(tags, globalTags[int64_t(state) * hot],
                    DataCopyExtParams{1, uint32_t(hot * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        // LRU is oldest-first and always a permutation of the hot slots (the
        // resolver itself rebuilds it every launch, and Core keeps the same
        // invariant). One pass over the LRU list therefore both marks the
        // smallest hit slot per union entry and builds two stable lists.
        // Each slot fits int16 (hot <= 32768), so both lists fit in order.
        auto slots = order.ReinterpretCast<int16_t>();
        int32_t hits = 0, evictable = 0;
        const uint64_t lruBase = d.pointers[7];
        int32_t p = 0;
        const uint64_t rowAddress = lruBase + uint64_t(state) * hot * sizeof(int16_t);
        if (!(rowAddress & 3) && (end - first == 1 || (checkRepeated && reuse && end - first == 4))) {
            for (; p + 3 < hot; p += 4) {
                const uint32_t a = Read<uint32_t>(rowAddress, p / 2);
                const uint32_t b = Read<uint32_t>(rowAddress, p / 2 + 1);
                const int32_t s0 = a & 65535;
                const int32_t s1 = a >> 16;
                const int32_t s2 = b & 65535;
                const int32_t s3 = b >> 16;
                if (uint32_t(s0) >= uint32_t(hot) || uint32_t(s1) >= uint32_t(hot) || uint32_t(s2) >= uint32_t(hot) || uint32_t(s3) >= uint32_t(hot)) { error = -1; break; }
                const int32_t h0 = tags.GetValue(s0);
                const int32_t h1 = tags.GetValue(s1);
                const int32_t h2 = tags.GetValue(s2);
                const int32_t h3 = tags.GetValue(s3);
                ClassifySlot(s0, h0, slots, hits, evictable);
                ClassifySlot(s1, h1, slots, hits, evictable);
                ClassifySlot(s2, h2, slots, hits, evictable);
                ClassifySlot(s3, h3, slots, hits, evictable);
            }
        }
        for (; !error && !(rowAddress & 3) && p + 1 < hot; p += 2) {
            const uint32_t pair = Read<uint32_t>(rowAddress, p / 2);
            const int32_t s0 = pair & 65535;
            const int32_t s1 = pair >> 16;
            if (uint32_t(s0) >= uint32_t(hot) || uint32_t(s1) >= uint32_t(hot)) { error = -1; break; }
            const int32_t h0 = tags.GetValue(s0);
            const int32_t h1 = tags.GetValue(s1);
            ClassifySlot(s0, h0, slots, hits, evictable);
            ClassifySlot(s1, h1, slots, hits, evictable);
        }
        for (; !error && p < hot; ++p) {
            int32_t slot = Read<int16_t>(lruBase, int64_t(state) * hot + p);
            if (slot < 0 || slot >= hot) { error = -1; break; }
            int32_t host = tags.GetValue(slot);
            ClassifySlot(slot, host, slots, hits, evictable);
        }
        if (hits + misses > d.geometry[21] || hits + misses > hot) error = hits + misses;
        if (error) { Publish(true); return; }

        // A signed-only plan needs no compact swap list. Assign slots during
        // publication to avoid translating every MTP row a second time.
        // Tiling key 1 is restricted to signed plans without swap outputs.
        const bool inlineAssign = checkRepeated || reuse;
        bool tagsStored = false;
        if (inlineAssign) {
            // Single-query signed plans also stage hash indices in BuildUnion.
            // Only use vector publication for complete, sparse-miss bitmap rows.
            const bool sparseSingle = reuse && end - first == 1 && d.geometry[25] == 2 &&
                topk == 2048 && references == topk && misses > 0 && misses <= topk / 2 &&
                hot - hits >= 10 * kTile && hot % 128 == 0 && hot / 128 <= kTile &&
                d.geometry[16] == 128 && d.geometry[19] == 128 && !d.pointers[15];
            if (sparseSingle || (checkRepeated && misses > 0 && end - first > 1)) {
                tagsStored = PublishMixed(hits);
            } else if (checkRepeated && !misses && coldOnly && hot >= 7 * kTile && d.geometry[25] && d.geometry[16] == 128 &&
                       int64_t(references) != int64_t(end - first) * topk) {
                PublishPartialHits();
            } else {
                Publish(true, true);
            }
        } else if (misses) {
            int32_t rank = 0, buffered = 0;
            const int64_t swapBase = int64_t(first) * topk;
            int32_t position = 0;
            for (int32_t row = first; row < end; ++row) {
                // The upper tile holds staged hash indices. The lower tile
                // buffers equal-length host and device lists across DMA reads.
                GlobalTensor<int32_t> refs;
                refs.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[8]));
                for (int32_t base = 0; base < topk && rank < misses; base += kTile) {
                    const int32_t n = topk - base < kTile ? topk - base : kTile;
                    Sync<HardEvent::S_MTE2>();
                    DataCopyPad(io[kTile], refs[int64_t(row) * topk + base],
                                DataCopyExtParams{1, uint32_t(n * 4), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_S>();
                    for (int32_t i = 0; i < n; ++i, ++position) {
                        int32_t h = io.GetValue(kTile + i);
                        if (h < 0 || h == INT32_MAX || values.GetValue(h) != position) continue;
                        int32_t host = keys.GetValue(h);
                        int32_t slot = slots.GetValue(rank);
                        values.SetValue(h, kMiss | slot);
                        tags.SetValue(slot, host);
                        io.SetValue(buffered, host);
                        io.SetValue(kTile / 2 + buffered, Physical(slot));
                        ++rank;
                        if (++buffered == kTile / 2 || rank == misses) {
                            Store(d.pointers[12], swapBase + rank - buffered, io, buffered);
                            Store(d.pointers[13], swapBase + rank - buffered, io[kTile / 2], buffered);
                            buffered = 0;
                        }
                    }
                }
            }
        }
        // Hits still change LRU order, but cannot change the tag table.
        if (misses && !tagsStored) Store(d.pointers[6], int64_t(state) * hot, tags, hot);
        // Oldest evictable slots were assigned first. Rotate those behind
        // the survivors, retaining the original order within each segment.
        const int32_t remaining = evictable - misses;
        StoreSlots(misses, 0, remaining);
        StoreSlots(0, remaining, misses);
        StoreSlots(hot, evictable, hits);
        if (!inlineAssign) Publish<true>(true, true);
    }

    __aicore__ inline void ClassifySlot(int32_t slot, int32_t host, LocalTensor<int16_t> slots,
                                         int32_t &hits, int32_t &evictable)
    {
        bool hit = false;
        if (host >= 0) {
            int32_t h = Lookup(host);
            if (h >= 0) {
                hit = true;
                int32_t value = kHit | slot;
                // A duplicate tag can lower the chosen slot but only the
                // first hit cancels the miss counted on insertion.
                const int32_t previous = values.GetValue(h);
                if (previous >= 0) --misses;
                if (previous > value) values.SetValue(h, value);
            }
        }
        slots.SetValue(hit ? hot + hits++ : evictable++, int16_t(slot));
    }

    __aicore__ __attribute__((noinline)) bool PublishMixed(int32_t hits)
    {
        if (int64_t(references) != int64_t(end - first) * topk) {
            return Publish<false, true, false, true>(true, true, hits == 0, hot - hits);
        }
        return Publish<false, true>(true, true, hits == 0, hot - hits);
    }

    __aicore__ __attribute__((noinline)) bool PreparePages(int32_t scratch, int32_t pages,
        uint64_t blockTable, int64_t blockBase, int64_t attentionCapacity)
    {
        for (int32_t j = 0; j < pages; ++j) {
            const int32_t page = Read<int32_t>(blockTable, blockBase + j);
            if (page < 0 || int64_t(page) * 128 + 127 >= attentionCapacity) return false;
            order.SetValue(scratch + j, page * 128);
        }
        return true;
    }

    __aicore__ inline void PublishDense(LocalTensor<uint32_t> slots, int32_t i, int32_t h, int32_t host, int32_t &assigned)
    {
        int32_t entry = values.GetValue(h);
        if (entry & kPublished) {
            io.SetValue(kTile + i, -2 - host);
        } else {
            const int32_t slot = order.ReinterpretCast<int16_t>().GetValue(assigned++);
            tags.SetValue(slot, host);
            entry = kMiss | kPublished | slot;
            values.SetValue(h, entry);
            io.SetValue(kTile + i, host);
        }
        slots.SetValue(i, uint32_t(entry));
    }

    __aicore__ __attribute__((noinline)) uint32_t PublishPending(int32_t scratch, int32_t assigned, bool noHits)
    {
        auto slots = order[scratch + 2 * kTile].ReinterpretCast<uint32_t>();
        if (misses == references && !d.pointers[15]) {
            auto victims = order.ReinterpretCast<int16_t>();
            for (int32_t i = 0; i < kTile; i += 4) {
                const int32_t h0 = io.GetValue(i + 0);
                const int32_t h1 = io.GetValue(i + 1);
                const int32_t h2 = io.GetValue(i + 2);
                const int32_t h3 = io.GetValue(i + 3);
                const int32_t slot0 = victims.GetValue(assigned + i + 0);
                const int32_t slot1 = victims.GetValue(assigned + i + 1);
                const int32_t slot2 = victims.GetValue(assigned + i + 2);
                const int32_t slot3 = victims.GetValue(assigned + i + 3);
                const int32_t host0 = keys.GetValue(h0);
                const int32_t host1 = keys.GetValue(h1);
                const int32_t host2 = keys.GetValue(h2);
                const int32_t host3 = keys.GetValue(h3);
                tags.SetValue(slot0, host0);
                tags.SetValue(slot1, host1);
                tags.SetValue(slot2, host2);
                tags.SetValue(slot3, host3);
                io.SetValue(kTile + i + 0, host0);
                io.SetValue(kTile + i + 1, host1);
                io.SetValue(kTile + i + 2, host2);
                io.SetValue(kTile + i + 3, host3);
                slots.SetValue(i + 0, uint32_t(slot0));
                slots.SetValue(i + 1, uint32_t(slot1));
                slots.SetValue(i + 2, uint32_t(slot2));
                slots.SetValue(i + 3, uint32_t(slot3));
            }
            assigned += kTile;
            return (uint32_t(assigned) << 8) | 255;
        }
        if (noHits) {
            for (int32_t base = 0; base < kTile; base += 4) {
                const int32_t h0 = io.GetValue(base + 0);
                const int32_t h1 = io.GetValue(base + 1);
                const int32_t h2 = io.GetValue(base + 2);
                const int32_t h3 = io.GetValue(base + 3);
                const int32_t host0 = keys.GetValue(h0);
                const int32_t host1 = keys.GetValue(h1);
                const int32_t host2 = keys.GetValue(h2);
                const int32_t host3 = keys.GetValue(h3);
                PublishDense(slots, base + 0, h0, host0, assigned);
                PublishDense(slots, base + 1, h1, host1, assigned);
                PublishDense(slots, base + 2, h2, host2, assigned);
                PublishDense(slots, base + 3, h3, host3, assigned);
            }
            return (uint32_t(assigned) << 8) | 255;
        }
        auto bases = order[scratch + 4 * kTile];
        uint32_t mask = 0;
        for (int32_t j = 0; j < kTile / 32; ++j) {
            uint32_t pending = uint32_t(bases.GetValue(j));
            if (pending) mask |= 1U << j;
            while (pending) {
                const int32_t i = j * 32 + __builtin_ctz(pending);
                pending &= pending - 1;
                const int32_t h = io.GetValue(i);
                const int32_t host = keys.GetValue(h);
                int32_t entry = values.GetValue(h);
                if (entry & kPublished) {
                    io.SetValue(kTile + i, -2 - host);
                } else {
                    const int32_t slot = order.ReinterpretCast<int16_t>().GetValue(assigned++);
                    tags.SetValue(slot, host);
                    entry = kMiss | kPublished | slot;
                    values.SetValue(h, entry);
                    io.SetValue(kTile + i, host);
                }
                slots.SetValue(i, uint32_t(entry));
            }
        }
        return (uint32_t(assigned) << 8) | mask;
    }

    __aicore__ __attribute__((noinline)) uint32_t MapMixedTile(int32_t scratch, int32_t assigned, bool noHits)
    {
        auto lut = order[scratch];
        auto indices = lut[kTile].ReinterpretCast<uint32_t>();
        auto slots = lut[2 * kTile].ReinterpretCast<uint32_t>();
        auto offset = lut[3 * kTile];
        auto bases = lut[4 * kTile];
        if (!noHits) {
            Sync<HardEvent::S_V>();
            ShiftLeft(indices, io.ReinterpretCast<uint32_t>(), uint32_t(2), kTile);
            PipeBarrier<PIPE_V>();
            Gather(slots, values.ReinterpretCast<uint32_t>(), indices, 0, uint32_t(kTile));
            PipeBarrier<PIPE_V>();
            ShiftRight(indices, slots, uint32_t(31), kTile);
            PipeBarrier<PIPE_V>();
            ShiftLeft(indices, indices, uint32_t(30), kTile);
            PipeBarrier<PIPE_V>();
            CompareScalar(bases.ReinterpretCast<uint8_t>(), indices.ReinterpretCast<float>(), 0.0f, CMPMODE::EQ, kTile);
            Duplicate(io[kTile], int32_t(-1), kTile);
            Sync<HardEvent::V_S>();
        }
        const uint32_t result = PublishPending(scratch, assigned, noHits);
        Sync<HardEvent::S_V>();
        ShiftLeft(slots, slots, uint32_t(16), kTile);
        PipeBarrier<PIPE_V>();
        // Discard entry flags and split the low 16 slot bits into page and offset.
        ShiftRight(indices, slots, uint32_t(23), kTile);
        ShiftLeft(offset.ReinterpretCast<uint32_t>(), slots, uint32_t(9), kTile);
        PipeBarrier<PIPE_V>();
        ShiftRight(offset.ReinterpretCast<uint32_t>(), offset.ReinterpretCast<uint32_t>(), uint32_t(25), kTile);
        ShiftLeft(indices, indices, uint32_t(2), kTile);
        PipeBarrier<PIPE_V>();
        Gather(bases, lut, indices, 0, uint32_t(kTile));
        PipeBarrier<PIPE_V>();
        Add(io, bases, offset, kTile);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_S>();
        return result;
    }

    // Use the unused tail beyond the live int16 LRU segments. Both
    // outputs must keep exactly the same lanes, including repeated misses.
    __aicore__ __attribute__((noinline)) int32_t PackMixedTile(int32_t capacity)
    {
        auto packed = order[hot - 3 * kTile];
        auto floats = packed.ReinterpretCast<float>();
        auto mask = order[hot - kTile].ReinterpretCast<uint8_t>();
        auto upper = mask[32];
        Sync<HardEvent::S_V>();
        Cast(floats, io, RoundMode::CAST_NONE, kTile);
        PipeBarrier<PIPE_V>();
        CompareScalar(mask, floats, 0.0f, CMPMODE::GE, kTile);
        PipeBarrier<PIPE_V>();
        CompareScalar(upper, floats, float(capacity), CMPMODE::LT, kTile);
        PipeBarrier<PIPE_V>();
        And(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
            upper.ReinterpretCast<uint16_t>(), kTile / 16);
        PipeBarrier<PIPE_V>();
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;
        uint64_t kept = 0;
        for (int32_t i = 0; i < 2; ++i) {
            GatherMask(packed[i * kTile].ReinterpretCast<uint32_t>(), io[i * kTile].ReinterpretCast<uint32_t>(),
                       mask.ReinterpretCast<uint32_t>(), true, uint32_t(kTile), params, kept);
            PipeBarrier<PIPE_V>();
        }
        auto bits = packed.ReinterpretCast<uint16_t>();
        Or(io.ReinterpretCast<uint16_t>(), bits, bits, 4 * kTile);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_S>();
        return int32_t(kept);
    }

    __aicore__ __attribute__((noinline)) void PublishPartialHits()
    {
        Publish<false, false, true>(true, true);
    }

    template <bool recoverHost = false, bool allowSwitch = false, bool holes = false, bool mixedRefs = false>
    __aicore__ inline bool Publish(bool valid, bool inlineAssign = false, bool noHits = false, int32_t spare = 0)
    {
        // Recompute translations; never read another program's output or
        // scalar-cache data that has just been updated by MTE3. Descriptor
        // fields are hoisted into locals: the compiler cannot prove the
        // opaque UB tensor ops do not alias the descriptor, so every d.*
        // access would otherwise re-load UB inside the hot loop.
        const bool compact = d.geometry[23] != 0;
        const uint64_t logicalBase = d.pointers[0];
        const int64_t logicalStride = d.geometry[4];
        const uint64_t deviceOut = d.pointers[8];
        int32_t assigned = 0;
        const bool overlap = d.geometry[25] != 0;
        const bool bitmap = d.geometry[25] == 2;
        const uint64_t hostOut = d.pointers[10];
        const uint64_t attentionOut = d.pointers[9];
        const int64_t attentionStride = d.geometry[18];
        const int32_t blockSpan = d.geometry[16];
        const int64_t attentionGap = d.geometry[19];
        const int64_t attentionCapacity = d.geometry[23];
        const uint64_t blockTable = d.pointers[5];
        const int64_t blockBase = int64_t(request) * d.geometry[17];
        const uint64_t maskOut = d.pointers[15];
        const bool byteMask = d.geometry[24] != 0;
        // With no swaps, the upper half of io holds an all-negative plan
        // across tiles. Compaction only copies those same sentinel values.
        const bool allHit = inlineAssign && overlap && !misses && blockSpan == 128;
        const int32_t pages = hot / 128;
        // Separate plans have assigned all slots and flushed changed tags before publication.
        // Signed plans with misses still need first-reference assignment in the scalar loop.
        const bool assignedSlots = !misses || (recoverHost && !overlap);
        bool vectorHit = inlineAssign && assignedSlots && blockSpan == 128 && compact &&
                         attentionGap == 128 && hot >= 5 * kTile &&
                         hot % 128 == 0 && pages <= kTile && pages <= d.geometry[17] &&
                         topk % kTile == 0 && (holes || int64_t(references) == int64_t(end - first) * topk);
        bool tagsStored = false;
        const bool canSwitch = allowSwitch && !recoverHost && inlineAssign && overlap && misses > 0 &&
            compact && blockSpan == 128 && attentionGap == 128 && hot >= 5 * kTile &&
            hot % 128 == 0 && pages <= kTile && pages <= d.geometry[17] &&
            topk % kTile == 0 && int64_t(references) == int64_t(end - first) * topk;
        bool probe = canSwitch && bitmap && topk <= 2048 && spare >= 10 * kTile && misses <= 8192;
        const int32_t scratch = probe ? hot - 5 * kTile : 0;
        if constexpr (allowSwitch) {
            if (probe) probe = PreparePages(scratch, pages, blockTable, blockBase, attentionCapacity);
        }
        if (vectorHit) {
            // No pending tag updates. Reuse the tag buffer for physical bases and tile scratch.
            for (int32_t j = 0; j < pages; ++j) {
                const int32_t page = Read<int32_t>(blockTable, blockBase + j);
                if (page < 0 || int64_t(page) * 128 + 127 >= attentionCapacity) {
                    vectorHit = false;
                    break;
                }
                tags.SetValue(j, page * 128);
            }
        }
        if (allHit) {
            Sync<HardEvent::S_V>();
            Duplicate(io[kTile], int32_t(-1), kTile);
            Sync<HardEvent::V_S>();
        }
        for (int32_t row = first; row < end; ++row) {
            int32_t count = 0, compactCount = 0;
            uint64_t groups = 0;
            for (int32_t base = 0; base < topk; base += kTile) {
                // Once all unique misses have been published, remaining references
                // can only hit or repeat. Save tags before using their UB for vector mapping.
                if (canSwitch && !tagsStored && assigned == misses) {
                    Store(d.pointers[6], int64_t(state) * hot, tags, hot);
                    tagsStored = true;
                    vectorHit = true;
                    for (int32_t j = 0; j < pages; ++j) {
                        const int32_t page = Read<int32_t>(blockTable, blockBase + j);
                        if (page < 0 || int64_t(page) * 128 + 127 >= attentionCapacity) {
                            vectorHit = false;
                            break;
                        }
                        tags.SetValue(j, page * 128);
                    }
                }
                int32_t extent = topk - base < kTile ? topk - base : kTile;
                const int32_t start = compactCount;
                bool hasMiss = false;
                uint64_t tileGroups = 0;
                // Vector tiles materialize signed plans without scalar tileGroups.
                const bool vectorGroups = vectorHit && tagsStored && bitmap && !noHits && misses <= 1024 && hot >= 6 * kTile;
                const bool sparseGroups = !vectorHit && bitmap && !recoverHost && inlineAssign && overlap &&
                    misses > 0 && misses <= 32 && compact && blockSpan == 128 &&
                    int64_t(references) == int64_t(end - first) * topk;
                if (inlineAssign) {
                    GlobalTensor<int32_t> refs;
                    refs.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(deviceOut));
                    Sync<HardEvent::S_MTE2>();
                    DataCopyPad(io, refs[int64_t(row) * topk + base],
                                DataCopyExtParams{1, uint32_t(extent * 4), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_S>();
                }
                int32_t packedCount = 0;
                uint32_t maxRow = 0;
                bool clean = false;
                if constexpr (allowSwitch) {
                    if (probe && !tagsStored) {
                        const uint32_t result = MapMixedTile(scratch, assigned, noHits);
                        assigned = result >> 8;
                        groups |= uint64_t(result & 255) << (start / 32);
                        clean = true;
                    }
                }
                if (clean) {
                    maxRow = 0;
                } else if (vectorHit) {
                    auto indices = tags[kTile].ReinterpretCast<uint32_t>();
                    auto slots = tags[2 * kTile].ReinterpretCast<uint32_t>();
                    auto offset = tags[3 * kTile];
                    auto bases = tags[4 * kTile];
                    Sync<HardEvent::S_V>();
                    if (holes) {
                        auto flag = tags[5 * kTile];
                        auto keep = tags[6 * kTile];
                        // Cold rows contain only bounded hash indices and INT32_MAX.
                        ShiftRight(flag.ReinterpretCast<uint32_t>(), io.ReinterpretCast<uint32_t>(), uint32_t(30), kTile);
                        Duplicate(bases, int32_t(1), kTile);
                        PipeBarrier<PIPE_V>();
                        // Invalid lanes gather from index zero and must also use page zero.
                        Sub(keep, flag, bases, kTile);
                        PipeBarrier<PIPE_V>();
                        And(io.ReinterpretCast<uint16_t>(), io.ReinterpretCast<uint16_t>(),
                            keep.ReinterpretCast<uint16_t>(), 2 * kTile);
                        PipeBarrier<PIPE_V>();
                    }
                    ShiftLeft(indices, io.ReinterpretCast<uint32_t>(), uint32_t(2), kTile);
                    PipeBarrier<PIPE_V>();
                    if (!overlap || tagsStored) {
                        Gather(io[kTile], keys, indices, 0, uint32_t(kTile));
                    }
                    if (tagsStored) {
                        // All remaining misses are duplicates. Encode them before masking hits.
                        // bases is scratch until the physical page gather below.
                        Duplicate(bases, int32_t(-2), kTile);
                        PipeBarrier<PIPE_V>();
                        Sub(io[kTile], bases, io[kTile], kTile);
                        PipeBarrier<PIPE_V>();
                        hasMiss = true;
                    }
                    Gather(slots, values.ReinterpretCast<uint32_t>(), indices, 0, uint32_t(kTile));
                    PipeBarrier<PIPE_V>();
                    if (tagsStored && !noHits) {
                        // The high bit marks a hit. OR with -1 for hits and 0 for repeats.
                        ShiftRight(indices, slots, uint32_t(31), kTile);
                        Duplicate(offset, int32_t(0), kTile);
                        PipeBarrier<PIPE_V>();
                        Sub(bases, offset, indices.ReinterpretCast<int32_t>(), kTile);
                        PipeBarrier<PIPE_V>();
                        if (vectorGroups) {
                            // Convert hit bits to 2.0f and misses to zero for packed comparison.
                            ShiftLeft(indices, indices, uint32_t(30), kTile);
                            PipeBarrier<PIPE_V>();
                            CompareScalar(tags[5 * kTile].ReinterpretCast<uint8_t>(),
                                          indices.ReinterpretCast<float>(), 0.0f, CMPMODE::EQ, kTile);
                            PipeBarrier<PIPE_V>();
                        }
                        auto planBits = io[kTile].ReinterpretCast<uint16_t>();
                        Or(planBits, planBits, bases.ReinterpretCast<uint16_t>(), 2 * kTile);
                        PipeBarrier<PIPE_V>();
                    }
                    if (holes) {
                        auto flag = tags[5 * kTile];
                        auto keep = tags[6 * kTile];
                        And(slots.ReinterpretCast<uint16_t>(), slots.ReinterpretCast<uint16_t>(),
                            keep.ReinterpretCast<uint16_t>(), 2 * kTile);
                        Duplicate(bases, int32_t(0), kTile);
                        PipeBarrier<PIPE_V>();
                        // Invert the mask to restore -1 after the page gather.
                        Sub(keep, bases, flag, kTile);
                        PipeBarrier<PIPE_V>();
                    }
                    ShiftLeft(slots, slots, uint32_t(16), kTile);
                    PipeBarrier<PIPE_V>();
                    // Discard entry flags and split the low 16 slot bits into page and offset.
                    ShiftRight(indices, slots, uint32_t(23), kTile);
                    ShiftLeft(offset.ReinterpretCast<uint32_t>(), slots, uint32_t(9), kTile);
                    PipeBarrier<PIPE_V>();
                    ShiftRight(offset.ReinterpretCast<uint32_t>(), offset.ReinterpretCast<uint32_t>(), uint32_t(25), kTile);
                    ShiftLeft(indices, indices, uint32_t(2), kTile);
                    PipeBarrier<PIPE_V>();
                    Gather(bases, tags, indices, 0, uint32_t(kTile));
                    PipeBarrier<PIPE_V>();
                    Add(io, bases, offset, kTile);
                    PipeBarrier<PIPE_V>();
                    if (holes) {
                        auto keep = tags[6 * kTile];
                        Or(io.ReinterpretCast<uint16_t>(), io.ReinterpretCast<uint16_t>(),
                           keep.ReinterpretCast<uint16_t>(), 2 * kTile);
                        PipeBarrier<PIPE_V>();
                        // Convert 0/1 flags to exact 0.0/2.0 values for the packed validity mask.
                        auto flags = tags[5 * kTile].ReinterpretCast<uint32_t>();
                        ShiftLeft(flags, flags, uint32_t(30), kTile);
                        PipeBarrier<PIPE_V>();
                        CompareScalar(bases.ReinterpretCast<uint8_t>(), flags.ReinterpretCast<float>(),
                                      0.0f, CMPMODE::EQ, kTile);
                        PipeBarrier<PIPE_V>();
                        GatherMaskParams params;
                        params.repeatTimes = 1;
                        params.src0BlockStride = 1;
                        params.src0RepeatStride = 8;
                        params.src1RepeatStride = 8;
                        uint64_t reserved = 0;
                        GatherMask(indices, io.ReinterpretCast<uint32_t>(), bases.ReinterpretCast<uint32_t>(),
                                   true, uint32_t(kTile), params, reserved);
                        PipeBarrier<PIPE_V>();
                        packedCount = int32_t(reserved);
                    }
                    Sync<HardEvent::V_S>();
                } else if (allHit) {
                    for (int32_t i = 0; i < extent; ++i) {
                        const int32_t ref = io.GetValue(i);
                        int32_t device = ref < 0 ? ~ref : -1;
                        if (ref >= 0 && ref != INT32_MAX) {
                            const int32_t slot = values.GetValue(ref) & kSlotMask;
                            const int32_t page = Read<int32_t>(blockTable, blockBase + (slot >> 7));
                            device = page * 128 + (slot & 127);
                        }
                        io.SetValue(i, device);
                        if (uint32_t(device) > maxRow) maxRow = uint32_t(device);
                        count += device >= 0;
                    }
                } else if (!recoverHost && inlineAssign && overlap && misses && compact &&
                           blockSpan == 128 && (mixedRefs || int64_t(references) == int64_t(end - first) * topk)) {
                    // Preserve first-appearance order across tiles and rows.
                    for (int32_t i = 0; i < extent; ++i) {
                        const int32_t h = io.GetValue(i);
                        if constexpr (mixedRefs) {
                            if (h < 0 || h == INT32_MAX) {
                                const int32_t device = h < 0 ? ~h : -1;
                                io.SetValue(i, device);
                                io.SetValue(kTile + i, -1);
                                if (uint32_t(device) > maxRow) maxRow = uint32_t(device);
                                continue;
                            }
                        }
                        int32_t entry = values.GetValue(h);
                        int32_t plan = -1;
                        if (entry >= 0) {
                            const int32_t host = keys.GetValue(h);
                            hasMiss = true;
                            if (sparseGroups) tileGroups |= uint64_t(1) << ((start + i) / 32);
                            if (entry & kPublished) {
                                plan = -2 - host;
                            } else {
                                const int32_t slot = order.ReinterpretCast<int16_t>().GetValue(assigned++);
                                tags.SetValue(slot, host);
                                entry = kMiss | kPublished | slot;
                                values.SetValue(h, entry);
                                plan = host;
                            }
                        }
                        const int32_t slot = entry & kSlotMask;
                        const int32_t page = Read<int32_t>(blockTable, blockBase + (slot >> 7));
                        const int32_t device = page * 128 + (slot & 127);
                        io.SetValue(i, device);
                        io.SetValue(kTile + i, plan);
                        if (uint32_t(device) > maxRow) maxRow = uint32_t(device);
                    }
                } else {
                    for (int32_t i = 0; i < extent; ++i) {
                        int32_t host = -1, device = -1;
                        int32_t ref = -1;
                        if (inlineAssign) {
                            ref = io.GetValue(i);
                            if (ref < 0) {
                                device = ~ref;
                                if (recoverHost && !overlap) {
                                    Translate(Read<int32_t>(logicalBase, int64_t(row) * logicalStride + base + i), host, device);
                                }
                            } else if (recoverHost && ref != INT32_MAX) {
                                host = keys.GetValue(ref);
                            }
                        } else if (valid) {
                            Translate(Read<int32_t>(logicalBase, int64_t(row) * logicalStride + base + i), host, device);
                        }
                        io.SetValue(kTile + i, overlap ? -1 : host);
                        if (valid && !error && device < 0 && (inlineAssign ? ref != INT32_MAX : host >= 0)) {
                            int32_t h = inlineAssign ? ref : Lookup(host);
                            if (h >= 0) {
                                int32_t entry = values.GetValue(h);
                                // Signed hits need only the slot. Load the host key lazily for misses.
                                if (!recoverHost && inlineAssign && entry >= 0) host = keys.GetValue(h);
                                if (inlineAssign && entry >= 0 && !(entry & kMiss)) {
                                    // First reference in request order. Hits carry kHit.
                                    const int32_t slot = order.ReinterpretCast<int16_t>().GetValue(assigned++);
                                    tags.SetValue(slot, host);
                                    entry = kMiss | slot;
                                }
                                const int32_t slotIndex = entry & kSlotMask;
                                if (blockSpan == 128) {
                                    const int32_t page = Read<int32_t>(blockTable, blockBase + (slotIndex >> 7));
                                    device = page * 128 + (slotIndex & 127);
                                } else {
                                    device = Physical(slotIndex);
                                }
                                if (overlap && entry >= 0 && (entry & kMiss)) {
                                    hasMiss = true;
                                    io.SetValue(kTile + i, (entry & kPublished) ? -2 - host : host);
                                    values.SetValue(h, entry | kPublished);
                                }
                            }
                        }
                        if (error) device = -1;
                        io.SetValue(i, device);
                        // Casting -1 to unsigned also flags holes that need compaction.
                        if (uint32_t(device) > maxRow) maxRow = uint32_t(device);
                        count += device >= 0;
                    }
                }
                Store(deviceOut, int64_t(row) * topk + base, io, extent);
                if (!overlap) Store(hostOut, PlanBase(row) + base, io[kTile], extent);
                if (holes && vectorHit) {
                    // Preserve the uncompressed device output and the all-negative refill plan.
                    Store(attentionOut, int64_t(row) * attentionStride + compactCount, tags[kTile], packedCount);
                    Store(hostOut, PlanBase(row) + compactCount, io[kTile], packedCount);
                    compactCount += packedCount;
                } else if (compact && attentionGap == blockSpan && maxRow < attentionCapacity) {
                    // Contiguous pages and a full tile need neither remapping nor compaction.
                    Store(attentionOut, int64_t(row) * attentionStride + compactCount, io, extent);
                    if (overlap) Store(hostOut, PlanBase(row) + compactCount, io[kTile], extent);
                    compactCount += extent;
                } else if (attentionOut) {
                    int32_t kept = 0;
                    if (allowSwitch && overlap && compact && attentionGap == blockSpan &&
                        extent == kTile && !canSwitch && spare >= 6 * kTile && hot % 8 == 0 &&
                        attentionCapacity <= (1 << 24)) {
                        kept = PackMixedTile(int32_t(attentionCapacity));
                    } else if ((allowSwitch || holes) && compact && attentionGap == blockSpan) {
                        for (int32_t i = 0; i < extent; ++i) {
                            const int32_t device = io.GetValue(i);
                            if (device < 0 || device >= attentionCapacity) continue;
                            if (allowSwitch && overlap) io.SetValue(kTile + kept, io.GetValue(kTile + i));
                            io.SetValue(kept++, device);
                        }
                    } else {
                        for (int32_t i = 0; i < extent; ++i) {
                            int32_t device = io.GetValue(i);
                            int64_t mapped = device < 0 ? -1 :
                                int64_t(device / blockSpan) * attentionGap + device % blockSpan;
                            if (!compact) io.SetValue(i, mapped);
                            else if (mapped >= 0 && mapped < attentionCapacity) {
                                if (overlap) io.SetValue(kTile + kept, io.GetValue(kTile + i));
                                io.SetValue(kept++, mapped);
                            }
                        }
                    }
                    if (compact) {
                        // Compact the signed plan in lockstep with attention indices.
                        if (overlap) Store(hostOut, PlanBase(row) + compactCount, io[kTile], kept);
                        Store(attentionOut, int64_t(row) * attentionStride + compactCount, io, kept);
                        compactCount += kept;
                    } else {
                        Store(attentionOut, int64_t(row) * attentionStride + base, io, extent);
                    }
                }
                // A clipped tile can change both membership and group boundaries.
                if (vectorGroups) {
                    for (int32_t j = 0; j < kTile / 32; ++j) {
                        if (tags.GetValue(5 * kTile + j)) groups |= uint64_t(1) << (start / 32 + j);
                    }
                } else if (sparseGroups && compactCount == start + extent) {
                    groups |= tileGroups;
                } else if (bitmap && hasMiss) {
                    // After the first Host reference in a 32-position group,
                    // the rest of the group cannot change its bit.
                    for (int32_t pos = start; pos < compactCount;) {
                        if (io.GetValue(kTile + pos - start) == -1) {
                            ++pos;
                        } else {
                            groups |= uint64_t(1) << (pos / 32);
                            pos = (pos / 32 + 1) * 32;
                        }
                    }
                }
                // The Core compact plan is the primary interface. Optional
                // masks identify only the first occurrence of each miss.
                if (maskOut) {
                    for (int32_t i = 0; i < extent; ++i) {
                        int32_t host = io.GetValue(kTile + i);
                        int32_t h = valid && !error && host >= 0 ? Lookup(host) : -1;
                        bool miss = h >= 0 && (values.GetValue(h) & kMiss) && values.GetValue(h) >= 0;
                        // Repeated references must not submit duplicate copies.
                        if (miss) {
                            for (int32_t earlier = first; earlier <= row && miss; ++earlier) {
                                int32_t limit = earlier == row ? base + i : topk;
                                for (int32_t col = 0; col < limit; ++col) {
                                    int32_t oldHost, oldDevice;
                                    Translate(Read<int32_t>(logicalBase, int64_t(earlier) * logicalStride + col), oldHost, oldDevice);
                                    if (oldDevice < 0 && oldHost == host) { miss = false; break; }
                                }
                            }
                        }
                        if (byteMask) io.ReinterpretCast<uint8_t>().SetValue(i, uint8_t(miss));
                        else io.SetValue(i, int32_t(miss));
                    }
                    if (byteMask) Store(maskOut, int64_t(row) * topk + base, io.ReinterpretCast<uint8_t>(), extent);
                    else Store(maskOut, int64_t(row) * topk + base, io, extent);
                }
            }
            if (compact) {
                Sync<HardEvent::S_V>();
                Duplicate(io, int32_t(-1), kTile);
                Sync<HardEvent::V_S>();
                for (int32_t base = compactCount; base < topk; base += kTile) {
                    int32_t extent = topk - base < kTile ? topk - base : kTile;
                    Store(attentionOut, int64_t(row) * attentionStride + base, io, extent);
                    if (overlap) Store(hostOut, PlanBase(row) + base, io, extent);
                }
                count = compactCount;
            }
            Scalar(d.pointers[11], int64_t(row) * d.geometry[20], count);
            if (bitmap) {
                io.SetValue(0, int32_t(groups));
                io.SetValue(1, int32_t(groups >> 32));
                for (int32_t i = 2; i < 8; ++i) io.SetValue(i, 0);
                Store(hostOut, PlanBase(row) + topk, io, 8);
            }
            int32_t swaps = misses - (row - first) * topk;
            swaps = swaps < 0 ? 0 : (swaps > topk ? topk : swaps);
            Scalar(d.pointers[14], row, error ? 0 : swaps);
            for (int32_t i = 0; i < 8; ++i) io.SetValue(i, 0);
            if (row == first) {
                io.SetValue(0, error);
                io.SetValue(1, error ? 0 : references - misses);
                io.SetValue(2, error ? 0 : misses);
            }
            Store(d.pointers[17], int64_t(row) * 8, io, 8);
        }
        return tagsStored;
    }

private:
    const HiSparseArch22Descriptor &d;
    int32_t rows, topk, hot, hashSize;
    int32_t first = 0, end = 0, request = -1, state = -1;
    bool sharedPages = false;
    int32_t references = 0, misses = 0, error = 0;
    // Last valid page/block-table entries cached by Translate/Physical.
    int32_t reqCol = -1, reqPage = 0, stCol = -1, stPage = 0, blkCol = -1, blkPage = 0;
    TBuf<TPosition::VECCALC> keysBuffer, valuesBuffer, tagsBuffer, orderBuffer, ioBuffer;
    LocalTensor<int32_t> keys, values, tags, order, io;
};

}  // namespace
