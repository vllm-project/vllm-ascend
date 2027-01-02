// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#ifndef ASCEND_PLATFORM_310P
#include "kernel_operator.h"

using namespace AscendC;

// Each block owns one physical slot. Only active slots have a source row.
extern "C" __global__ __aicore__ void pack_sampling_mask(
    GM_ADDR logits, GM_ADDR starts, GM_ADDR live, GM_ADDR ids, GM_ADDR bitmap, GM_ADDR counts,
    int rows, int vocab, int slots, int capacity)
{
    constexpr int tile = 4096;
    constexpr int maxPrefix = 2048;
    const int row = GetBlockIdx();
    const int request = row / slots;
    const int slot = row % slots;
    const int64_t source = int64_t(reinterpret_cast<__gm__ int32_t*>(starts)[request]) + slot;
    const bool active = slot < reinterpret_cast<__gm__ int32_t*>(live)[request] && source >= 0 && source < rows;
    const int pitch = (vocab + 7) / 8;
    GlobalTensor<uint32_t> src, tokens, sizes;
    GlobalTensor<uint8_t> dst;
    if (active) {
        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(logits) + source * vocab, vocab);
    }
    dst.SetGlobalBuffer(bitmap + int64_t(row) * pitch, pitch);
    sizes.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(counts) + row, 1);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 4 * tile * 4 + tile / 8 + (maxPrefix + 8) * 4);
    auto raw = buf.Get<uint32_t>();
    auto tmp = raw[tile], index = tmp[tile], selected = index[tile];
    auto mask = selected[tile], prefix = mask[tile / 32], total = prefix[maxPrefix];
    int count = 0;
    if (active) {
        CreateVecIndex(index.ReinterpretCast<int32_t>(), int32_t(0), tile);
    } else {
        Duplicate(mask, 0u, tile / 32);
    }
    PipeBarrier<PIPE_ALL>();
    for (int base = 0; base < vocab; base += tile) {
        const int valid = vocab - base < tile ? vocab - base : tile;
        const int n = (valid + 63) / 64 * 64;
        if (active) {
            // Pad both the last compare and the partial DMA block with -inf.
            if (n != valid) {
                Duplicate(raw[n - 64], 0xff800000u, 64);
                PipeBarrier<PIPE_ALL>();
            }
            DataCopyPad(raw, src[base], DataCopyExtParams(1, valid * 4, 0, 0, 0),
                        DataCopyPadExtParams<uint32_t>(true, 0, (8 - valid % 8) % 8, 0xff800000u));
            PipeBarrier<PIPE_ALL>();
            // Test the FP32 exponent before any floating-point operation.
            ShiftLeft(tmp, raw, 1u, n);
            PipeBarrier<PIPE_V>();
            ShiftRight(raw, tmp, 24u, n);
            PipeBarrier<PIPE_V>();
            Cast(tmp.ReinterpretCast<float>(), raw.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            CompareScalar(mask.ReinterpretCast<uint8_t>(), tmp.ReinterpretCast<float>(), 255.f, CMPMODE::LT, n);
            PipeBarrier<PIPE_V>();
            uint64_t hits = 0;
            GatherMask(selected, index, mask, true, n, {1, 1, 8, 1}, hits);
            PipeBarrier<PIPE_ALL>();
            for (int i = 0; i < int(hits) && count + i < capacity; ++i) {
                prefix.SetValue(count + i, base + selected.GetValue(i));
            }
            count += int(hits);
        }
        // Continue writing the exact bitmap even after the prefix fills.
        DataCopyPad(dst[base / 8], mask.ReinterpretCast<uint8_t>(),
                    DataCopyExtParams(1, (valid + 7) / 8, 0, 0, 0));
        PipeBarrier<PIPE_ALL>();
    }
    total.SetValue(0, uint32_t(count));
    PipeBarrier<PIPE_ALL>();
    if (capacity && count > 0) {
        tokens.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids) + int64_t(row) * capacity, capacity);
        const uint32_t bytes = 4 * (count < capacity ? count : capacity);
        DataCopyPad(tokens, prefix, DataCopyExtParams(1, bytes, 0, 0, 0));
    }
    DataCopyPad(sizes, total, DataCopyExtParams(1, 4, 0, 0, 0));
}

namespace vllm_ascend {
void sampling_mask_impl(void* stream, uint8_t* logits, uint8_t* starts, uint8_t* live, uint8_t* ids,
                        uint8_t* bitmap, uint8_t* counts, int rows, int vocab, int blocks, int slots, int capacity)
{
    pack_sampling_mask<<<blocks, nullptr, stream>>>(logits, starts, live, ids, bitmap, counts,
                                                   rows, vocab, slots, capacity);
}
}  // namespace vllm_ascend
#endif
