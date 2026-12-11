// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#include "kernel_operator.h"
#include "mla_prolog_norm_serial_const.h"
#include "mla_prolog_norm_serial_tiling_key.h"

using namespace AscendC;
using namespace mla_prolog_norm_serial_const;

namespace {
template <bool QUANT, bool KV_INT8, bool DEQUANT>
class KernelMlaPrologNormSerial {
    static constexpr uint32_t INPUT_ELEM_BYTES = DEQUANT ? sizeof(int32_t) : sizeof(bfloat16_t);
    static constexpr uint32_t QUERY_SECTION_BYTES = QUANT ? QUERY_QUANT_OUT_BYTES : QUERY_BF16_OUT_BYTES;

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gammaQ, GM_ADDR gammaKv, GM_ADDR sin, GM_ADDR cos, GM_ADDR index,
                                GM_ADDR clip, GM_ADDR smooth, GM_ADDR kvCache, GM_ADDR krCache,
                                GM_ADDR dequantScaleW, GM_ADDR dequantScaleX,
                                GM_ADDR normalized, GM_ADDR quantized, GM_ADDR quantScale,
                                GM_ADDR kvOut, GM_ADDR krOut,
                                const MlaPrologNormSerialTilingData& tiling, TPipe* pipeIn)
    {
        (void)kvCache;
        (void)krCache;
        (void)dequantScaleW;
        (void)dequantScaleX;
        (void)normalized;
        (void)quantized;
        (void)quantScale;
        (void)smooth;
        (void)clip;
        (void)sin;
        (void)cos;
        (void)index;

        t = tiling;
        pipe = pipeIn;
        hasCache = (t.hasCache != 0);
        paged = (t.pagedFlag != 0);
        applyKrRope = (!QUANT && !KV_INT8 && hasCache && t.ropeFlag != 0);
        computeKrToOut = applyKrRope || (DEQUANT && hasCache && !KV_INT8);
        copyKrPassthrough = (hasCache && !KV_INT8 && !computeKrToOut);
        loadFullInput = DEQUANT || (hasCache && KV_INT8) || applyKrRope;
        inputRowStride = loadFullInput ? INPUT_WIDTH : NORM_WIDTH;

        cacheOffsetBytes = QUERY_SECTION_BYTES;
        cacheSectionBytes = hasCache ? (KV_INT8 ? CACHE_MERGED_OUT_BYTES : CACHE_BF16_OUT_BYTES) : 0u;
        krOutOffsetBytes = cacheOffsetBytes + cacheSectionBytes;
        krOutSectionBytes = computeKrToOut ? (TILE_ROWS * ROPE_BYTES) : 0u;
        outQueueBytes = QUERY_SECTION_BYTES + cacheSectionBytes + krOutSectionBytes;

        if constexpr (DEQUANT) {
            xGmI32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(x));
            scaleWGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dequantScaleW));
            scaleXGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dequantScaleX));
        } else {
            xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
        }
        gammaQGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gammaQ));
        if (hasCache) {
            gammaKvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gammaKv));
            if constexpr (KV_INT8) {
                kvByte.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(kvOut));
            } else {
                kvBf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvOut));
                krBf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(krOut));
            }
        }
        if (t.clipFlag != 0) {
            clipGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(clip));
        }
        if constexpr (QUANT) {
            if (t.smoothFlag != 0) {
                smoothGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(smooth));
            }
            quantizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(quantized));
            quantScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(quantScale));
        } else {
            normalizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));
        }
        if (paged) {
            indexGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(index));
        }
        if (applyKrRope) {
            sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sin));
            cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos));
        }

        pipe->InitBuffer(inputQueue, DOUBLE_BUFFER_NUM, TILE_ROWS * inputRowStride * INPUT_ELEM_BYTES);
        if constexpr (DEQUANT) {
            pipe->InitBuffer(scaleXQueue, DOUBLE_BUFFER_NUM, UB_BLOCK_BYTES);
            pipe->InitBuffer(scaleWBuf, INPUT_WIDTH * sizeof(float));
        }
        if (copyKrPassthrough) {
            pipe->InitBuffer(krCopyQueue, DOUBLE_BUFFER_NUM, TILE_ROWS * ROPE_BYTES);
        }
        if (applyKrRope) {
            pipe->InitBuffer(ropeInQueue, DOUBLE_BUFFER_NUM, ROPE_INPUT_TENSOR_COUNT * TILE_ROWS * ROPE_BYTES);
        }
        if (paged) {
            pipe->InitBuffer(indexQueue, DOUBLE_BUFFER_NUM, UB_BLOCK_BYTES);
        }
        pipe->InitBuffer(outQueue, DOUBLE_BUFFER_NUM, outQueueBytes);

        pipe->InitBuffer(qF32Buf, TILE_ROWS * Q_WIDTH * sizeof(float));
        if (hasCache) {
            pipe->InitBuffer(kvF32Buf, TILE_ROWS * KV_WIDTH * sizeof(float));
            pipe->InitBuffer(gammaKvF32Buf, KV_WIDTH * sizeof(float));
        }
        pipe->InitBuffer(workBuf, TILE_ROWS * Q_WIDTH * sizeof(float));
        if constexpr (QUANT || KV_INT8) {
            // Reuse qF32Buf / kvF32Buf for halfQ / halfKv after FP32 -> INT32 conversion into workBuf.
            halfQ = qF32Buf.Get<half>();
            if constexpr (KV_INT8) {
                if (hasCache) {
                    halfKv = kvF32Buf.Get<half>();
                }
            }
        }
        pipe->InitBuffer(gammaQF32Buf, Q_WIDTH * sizeof(float));
        pipe->InitBuffer(smallBuf, SMALL_BUF_BYTES);

        qF32 = qF32Buf.Get<float>();
        workQ = workBuf.Get<float>();
        workKv = workBuf.Get<float>();
        i32Q = workBuf.Get<int32_t>();
        i32Kv = workBuf.Get<int32_t>();
        gammaQF32 = gammaQF32Buf.Get<float>();
        if (hasCache) {
            kvF32 = kvF32Buf.Get<float>();
            gammaKvF32 = gammaKvF32Buf.Get<float>();
        }
        if constexpr (DEQUANT) {
            scaleWF32 = scaleWBuf.Get<float>();
            scaleWQ = scaleWF32;
            scaleWKv = scaleWF32[Q_WIDTH];
            scaleWKr = scaleWF32[NORM_WIDTH];
        }

        auto sb = smallBuf.Get<uint8_t>();
        redQ = sb[SB_RED_Q].ReinterpretCast<float>();
        redKv = sb[SB_RED_KV].ReinterpretCast<float>();
        rstdBuf = sb[SB_RSTD].ReinterpretCast<float>();
        qSum = rstdBuf;
        kvSum = rstdBuf[FP32_PER_BLOCK];
        brcbRstd = sb[SB_BRCB_RSTD].ReinterpretCast<float>();
        qMax = sb[SB_Q_MAX].ReinterpretCast<float>();
        qSafeMax = sb[SB_Q_SAFE_MAX].ReinterpretCast<float>();
        qInv = sb[SB_Q_INV].ReinterpretCast<float>();
        brcbQInv = sb[SB_BRCB_Q_INV].ReinterpretCast<float>();
        kvMax = sb[SB_KV_MAX].ReinterpretCast<float>();
        kvClipMax = sb[SB_KV_CLIP_MAX].ReinterpretCast<float>();
        kvNegClipMax = sb[SB_KV_NEG_CLIP_MAX].ReinterpretCast<float>();
        kvScale = sb[SB_KV_SCALE].ReinterpretCast<float>();
        kvSafeScale = sb[SB_KV_SAFE_SCALE].ReinterpretCast<float>();
        kvInvScale = sb[SB_KV_INV_SCALE].ReinterpretCast<float>();
        brcbKvInv = sb[SB_BRCB_KV_INV].ReinterpretCast<float>();
        brcbKvPosClip = sb[SB_BRCB_KV_POS_CLIP].ReinterpretCast<float>();
        brcbKvNegClip = sb[SB_BRCB_KV_NEG_CLIP].ReinterpretCast<float>();
        onesBuf = sb[SB_ONES].ReinterpretCast<float>();
        const127Buf = sb[SB_CONST127].ReinterpretCast<float>();
        cmpMask = sb[SB_CMP_MASK];
        kvScaleGatherOffset = sb[SB_GATHER_OFF].ReinterpretCast<uint32_t>();
        brcbScaleX = sb[SB_BRCB_SCALE_X].ReinterpretCast<float>();
        clipAlpha = 1.0f;
        doClip = false;
    }

    __aicore__ inline void Process()
    {
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        const uint32_t align = t.coreRowAlign;
        const uint32_t totalGroups = (t.rows + align - 1u) / align;
        const uint32_t baseGroups = totalGroups / blockNum;
        const uint32_t remGroups = totalGroups % blockNum;
        const uint32_t coreGroups = baseGroups + (blockIdx < remGroups ? 1u : 0u);
        if (coreGroups == 0) {
            return;
        }
        const uint32_t startGroup = blockIdx * baseGroups + (blockIdx < remGroups ? blockIdx : remGroups);
        const uint32_t startRow = startGroup * align;
        if (startRow >= t.rows) {
            return;
        }
        const uint32_t rawEnd = startRow + coreGroups * align;
        const uint32_t endRow = rawEnd < t.rows ? rawEnd : t.rows;
        const uint32_t coreRows = endRow - startRow;

        if constexpr (KV_INT8) {
            if (t.clipFlag != 0) {
                DataCopyPad(rstdBuf, clipGm, {1, sizeof(float), 0, 0, 0}, {false, 0, 0, 0});
                const auto clipReady = static_cast<event_t>(pipe->FetchEventID<HardEvent::MTE2_S>());
                SetFlag<HardEvent::MTE2_S>(clipReady);
                WaitFlag<HardEvent::MTE2_S>(clipReady);
                pipe->ReleaseEventID<HardEvent::MTE2_S>(clipReady);
                clipAlpha = rstdBuf.GetValue(0);
                const auto clipDone = static_cast<event_t>(pipe->FetchEventID<HardEvent::S_V>());
                SetFlag<HardEvent::S_V>(clipDone);
                WaitFlag<HardEvent::S_V>(clipDone);
                pipe->ReleaseEventID<HardEvent::S_V>(clipDone);
                doClip = (clipAlpha != 1.0f);
            }
        }

        InitConstants();
        LoadGamma();
        if constexpr (QUANT || KV_INT8) {
            SetDeqScale(static_cast<half>(1.0));
        }

        const uint32_t fullEnd = startRow + (coreRows / TILE_ROWS) * TILE_ROWS;
        const uint32_t tailRows = endRow - fullEnd;
        for (uint32_t row = startRow; row < fullEnd; row += TILE_ROWS) {
            int64_t slots[TILE_ROWS];
            CopyIn<TILE_ROWS>(row, TILE_ROWS);
            Compute<TILE_ROWS>(TILE_ROWS, slots);
            CopyOut<TILE_ROWS>(row, TILE_ROWS, slots);
        }
        if (tailRows == 1) {
            int64_t slots[TILE_ROWS];
            CopyIn<1>(fullEnd, 1);
            Compute<1>(1, slots);
            CopyOut<1>(fullEnd, 1, slots);
        } else if (tailRows > 1) {
            int64_t slots[TILE_ROWS];
            CopyIn<0>(fullEnd, tailRows);
            Compute<0>(tailRows, slots);
            CopyOut<0>(fullEnd, tailRows, slots);
        }
    }

private:
    __aicore__ inline void InitConstants()
    {
        SetVectorMask<float>(0x0ULL, FULL_VECTOR_MASK);
        Duplicate<float, false>(onesBuf, 1.0f, FP32_PER_REPEAT, 1, 1, BLOCKS_PER_REPEAT);
        Duplicate<float, false>(rstdBuf, 1.0f, FP32_PER_REPEAT, 1, 1, BLOCKS_PER_REPEAT);
        if constexpr (QUANT) {
            Duplicate<float, false>(const127Buf, INT8_QUANT_MAX, FP32_PER_REPEAT, 1, 1, BLOCKS_PER_REPEAT);
            Duplicate<float, false>(qMax, 1.0f, FP32_PER_REPEAT, 1, 1, BLOCKS_PER_REPEAT);
        }
        if constexpr (KV_INT8) {
            Duplicate<float, false>(kvMax, 1.0f, FP32_PER_REPEAT, 1, 1, BLOCKS_PER_REPEAT);
            for (uint32_t i = 0; i < FP32_PER_REPEAT; ++i) {
                kvScaleGatherOffset.SetValue(i, 0u);
            }
            for (uint32_t r = 0; r < TILE_ROWS; ++r) {
                for (uint32_t g = 0; g < MERGED_CACHE_SCALE_SLOTS; ++g) {
                    kvScaleGatherOffset.SetValue(
                        r * FP32_PER_BLOCK + g, (r * MERGED_CACHE_SCALE_SLOTS + g) * sizeof(float));
                }
            }
            const auto offsetsReady = static_cast<event_t>(pipe->FetchEventID<HardEvent::S_V>());
            SetFlag<HardEvent::S_V>(offsetsReady);
            WaitFlag<HardEvent::S_V>(offsetsReady);
            pipe->ReleaseEventID<HardEvent::S_V>(offsetsReady);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadGamma()
    {
        auto gammaQBf16 = qF32Buf.Get<bfloat16_t>();
        auto smoothLocal = workBuf.Get<float>();

        DataCopy(gammaQBf16, gammaQGm, Q_WIDTH);
        if (hasCache) {
            auto gammaKvBf16 = kvF32Buf.Get<bfloat16_t>();
            DataCopy(gammaKvBf16, gammaKvGm, KV_WIDTH);
        }
        if constexpr (QUANT) {
            if (t.smoothFlag != 0) {
                DataCopy(smoothLocal, smoothGm, Q_WIDTH);
            }
        }
        if constexpr (DEQUANT) {
            DataCopy(scaleWF32, scaleWGm, INPUT_WIDTH);
        }
        const auto gammaReady = static_cast<event_t>(pipe->FetchEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(gammaReady);
        WaitFlag<HardEvent::MTE2_V>(gammaReady);
        pipe->ReleaseEventID<HardEvent::MTE2_V>(gammaReady);

        SetVectorMask<float>(0x0ULL, FULL_VECTOR_MASK);
        Cast<float, bfloat16_t, false>(gammaQF32, gammaQBf16, RoundMode::CAST_NONE,
                                       FP32_PER_REPEAT, Q_REPEATS, CastBf16ToF32());
        if (hasCache) {
            auto gammaKvBf16 = kvF32Buf.Get<bfloat16_t>();
            Cast<float, bfloat16_t, false>(gammaKvF32, gammaKvBf16, RoundMode::CAST_NONE,
                                           FP32_PER_REPEAT, KV_REPEATS, CastBf16ToF32());
        }
        PipeBarrier<PIPE_V>();

        ScaleGamma(gammaQF32, gammaQBf16, t.qcQrScale, Q_REPEATS);
        if (hasCache) {
            auto gammaKvBf16 = kvF32Buf.Get<bfloat16_t>();
            ScaleGamma(gammaKvF32, gammaKvBf16, t.kcScale, KV_REPEATS);
        }
        if constexpr (QUANT) {
            if (t.smoothFlag != 0) {
                Mul<float, false>(gammaQF32, gammaQF32, smoothLocal, FP32_PER_REPEAT, Q_REPEATS, BinaryContig());
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void ScaleGamma(const LocalTensor<float>& gamma, const LocalTensor<bfloat16_t>& rounded,
                                      float scale, uint8_t repeats)
    {
        if (scale == 1.0f) {
            return;
        }
        Muls<float, false>(gamma, gamma, scale, FP32_PER_REPEAT, repeats, UnaryContig());
        PipeBarrier<PIPE_V>();
        Cast<bfloat16_t, float, false>(rounded, gamma, RoundMode::CAST_RINT,
                                       FP32_PER_REPEAT, repeats, CastF32ToBf16());
        PipeBarrier<PIPE_V>();
        Cast<float, bfloat16_t, false>(gamma, rounded, RoundMode::CAST_NONE,
                                       FP32_PER_REPEAT, repeats, CastBf16ToF32());
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t STATIC_ROWS>
    __aicore__ inline void CopyIn(uint32_t row, uint32_t nRows)
    {
        const uint32_t curRows = (STATIC_ROWS > 0) ? STATIC_ROWS : nRows;

        if constexpr (DEQUANT) {
            auto inputStorage = inputQueue.AllocTensor<int32_t>();
            DataCopy(inputStorage, xGmI32[static_cast<uint64_t>(row) * INPUT_WIDTH], curRows * INPUT_WIDTH);
            inputQueue.EnQue(inputStorage);

            auto sx = scaleXQueue.AllocTensor<float>();
            DataCopyPad(sx, scaleXGm[row],
                        {1, static_cast<uint32_t>(curRows * sizeof(float)), 0, 0, 0},
                        {false, 0, 0, 0});
            scaleXQueue.EnQue(sx);
        } else {
            auto inputStorage = inputQueue.AllocTensor<bfloat16_t>();
            if (loadFullInput) {
                DataCopy(inputStorage, xGm[static_cast<uint64_t>(row) * INPUT_WIDTH], curRows * INPUT_WIDTH);
            } else {
                DataCopyParams params;
                params.blockCount = static_cast<uint16_t>(curRows);
                params.blockLen = static_cast<uint16_t>((NORM_WIDTH * sizeof(bfloat16_t)) / UB_BLOCK_BYTES);
                params.srcStride = static_cast<uint16_t>(ROPE_BYTES / UB_BLOCK_BYTES);
                params.dstStride = 0;
                DataCopy(inputStorage, xGm[static_cast<uint64_t>(row) * INPUT_WIDTH], params);
            }
            inputQueue.EnQue(inputStorage);
        }

        if (copyKrPassthrough) {
            auto krCopy = krCopyQueue.AllocTensor<bfloat16_t>();
            DataCopyParams krParams;
            krParams.blockCount = static_cast<uint16_t>(curRows);
            krParams.blockLen = static_cast<uint16_t>(ROPE_BYTES / UB_BLOCK_BYTES);
            krParams.srcStride = static_cast<uint16_t>((NORM_WIDTH * sizeof(bfloat16_t)) / UB_BLOCK_BYTES);
            krParams.dstStride = 0;
            DataCopy(krCopy, xGm[static_cast<uint64_t>(row) * INPUT_WIDTH + NORM_WIDTH], krParams);
            krCopyQueue.EnQue(krCopy);
        }
        if (applyKrRope) {
            auto ropeIn = ropeInQueue.AllocTensor<bfloat16_t>();
            DataCopy(ropeIn, sinGm[static_cast<uint64_t>(row) * ROPE_WIDTH], curRows * ROPE_WIDTH);
            DataCopy(ropeIn[TILE_ROWS * ROPE_WIDTH], cosGm[static_cast<uint64_t>(row) * ROPE_WIDTH],
                     curRows * ROPE_WIDTH);
            ropeInQueue.EnQue(ropeIn);
        }
        if (paged) {
            auto index = indexQueue.AllocTensor<int64_t>();
            DataCopyPad(index, indexGm[row],
                        {1, static_cast<uint32_t>(curRows * sizeof(int64_t)), 0, 0, 0},
                        {false, 0, 0, 0});
            indexQueue.EnQue(index);
        }
    }

    template <uint32_t STATIC_ROWS>
    __aicore__ inline void ComputeKrDequant(const LocalTensor<int32_t>& inputStorageI32,
                                            const LocalTensor<float>& krF32,
                                            const LocalTensor<bfloat16_t>& krBf16Dst,
                                            uint32_t nRows)
    {
        const uint32_t curRows = (STATIC_ROWS > 0) ? STATIC_ROWS : nRows;
        SetVectorMask<float>(0x0ULL, FULL_VECTOR_MASK);
        for (uint32_t r = 0; r < curRows; ++r) {
            Cast<float, int32_t, false>(krF32[r * ROPE_WIDTH], inputStorageI32[r * INPUT_WIDTH + NORM_WIDTH],
                                        RoundMode::CAST_RINT, FP32_PER_REPEAT, 1, UnaryContig());
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < curRows; ++r) {
            Mul<float, false>(krF32[r * ROPE_WIDTH], krF32[r * ROPE_WIDTH], scaleWKr,
                              FP32_PER_REPEAT, 1, BinaryContig());
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < curRows; ++r) {
            Mul<float, false>(krF32[r * ROPE_WIDTH], krF32[r * ROPE_WIDTH], brcbScaleX[r * FP32_PER_BLOCK],
                              FP32_PER_REPEAT, 1, BinaryBcastRow());
        }
        PipeBarrier<PIPE_V>();
        Cast<bfloat16_t, float, false>(krBf16Dst, krF32, RoundMode::CAST_RINT,
                                       FP32_PER_REPEAT, static_cast<uint8_t>(curRows), CastF32ToBf16());
        PipeBarrier<PIPE_V>();
    }

    template <uint32_t STATIC_ROWS>
    __aicore__ inline void ComputeKrRope(const LocalTensor<bfloat16_t>& inputStorage,
                                         const LocalTensor<bfloat16_t>& krOut, uint32_t nRows)
    {
        const uint32_t curRows = (STATIC_ROWS > 0) ? STATIC_ROWS : nRows;
        auto ropeIn = ropeInQueue.DeQue<bfloat16_t>();

        auto ropeWork = workBuf.Get<float>();
        auto krF32 = ropeWork;
        auto sinF32 = ropeWork[TILE_ROWS * ROPE_WIDTH];
        auto cosF32 = ropeWork[2 * TILE_ROWS * ROPE_WIDTH];
        auto evenF32 = ropeWork[3 * TILE_ROWS * ROPE_WIDTH];
        auto oddF32 = evenF32[TILE_ROWS * ROPE_HALF_WIDTH];
        auto tmpF32 = oddF32[TILE_ROWS * ROPE_HALF_WIDTH];
        const uint8_t nRowsU8 = static_cast<uint8_t>(curRows);

        SetVectorMask<float>(0x0ULL, FULL_VECTOR_MASK);
        for (uint32_t r = 0; r < curRows; ++r) {
            Cast<float, bfloat16_t, false>(krF32[r * ROPE_WIDTH], inputStorage[r * INPUT_WIDTH + NORM_WIDTH],
                                           RoundMode::CAST_NONE, FP32_PER_REPEAT, 1, CastBf16ToF32());
        }
        Cast<float, bfloat16_t, false>(sinF32, ropeIn, RoundMode::CAST_NONE, FP32_PER_REPEAT, nRowsU8, CastBf16ToF32());
        Cast<float, bfloat16_t, false>(cosF32, ropeIn[TILE_ROWS * ROPE_WIDTH],
                                       RoundMode::CAST_NONE, FP32_PER_REPEAT, nRowsU8, CastBf16ToF32());
        PipeBarrier<PIPE_V>();

        uint64_t rsvdCnt = 0;
        GatherMask(evenF32, krF32, static_cast<uint8_t>(GATHER_EVEN_ELEMENTS), true, FP32_PER_REPEAT,
                   GatherMaskParams(1, static_cast<uint16_t>(curRows), BLOCKS_PER_REPEAT, 0), rsvdCnt);
        GatherMask(oddF32, krF32, static_cast<uint8_t>(GATHER_ODD_ELEMENTS), true, FP32_PER_REPEAT,
                   GatherMaskParams(1, static_cast<uint16_t>(curRows), BLOCKS_PER_REPEAT, 0), rsvdCnt);
        PipeBarrier<PIPE_V>();

        Mul<float, true>(krF32, evenF32, cosF32, ROPE_HALF_WIDTH, nRowsU8, BinaryRopeToFull());
        Mul<float, false>(tmpF32, oddF32, sinF32, ROPE_HALF_WIDTH, nRowsU8, BinaryRopeToHalf());
        PipeBarrier<PIPE_V>();
        Sub<float, false>(krF32, krF32, tmpF32, ROPE_HALF_WIDTH, nRowsU8, BinaryRopeCombine());
        PipeBarrier<PIPE_V>();

        Mul<float, false>(krF32[ROPE_HALF_WIDTH], oddF32, cosF32[ROPE_HALF_WIDTH],
                          ROPE_HALF_WIDTH, nRowsU8, BinaryRopeToFull());
        Mul<float, false>(tmpF32, evenF32, sinF32[ROPE_HALF_WIDTH],
                          ROPE_HALF_WIDTH, nRowsU8, BinaryRopeToHalf());
        PipeBarrier<PIPE_V>();
        Add<float, false>(krF32[ROPE_HALF_WIDTH], krF32[ROPE_HALF_WIDTH], tmpF32,
                          ROPE_HALF_WIDTH, nRowsU8, BinaryRopeCombine());
        PipeBarrier<PIPE_V>();

        Cast<bfloat16_t, float, true>(krOut, krF32, RoundMode::CAST_RINT, FP32_PER_REPEAT, nRowsU8, CastF32ToBf16());
        PipeBarrier<PIPE_V>();
        ropeInQueue.FreeTensor(ropeIn);
    }

    template <uint32_t STATIC_ROWS>
    __aicore__ inline void Compute(uint32_t nRows, int64_t slots[TILE_ROWS])
    {
        const uint32_t curRows = (STATIC_ROWS > 0) ? STATIC_ROWS : nRows;

        LocalTensor<bfloat16_t> inputStorageBf16;
        LocalTensor<int32_t> inputStorageI32;
        if constexpr (DEQUANT) {
            inputStorageI32 = inputQueue.DeQue<int32_t>();
            auto sx = scaleXQueue.DeQue<float>();
            Brcb(brcbScaleX, sx, 1, BrcbContig());
            PipeBarrier<PIPE_V>();
            scaleXQueue.FreeTensor(sx);
        } else {
            inputStorageBf16 = inputQueue.DeQue<bfloat16_t>();
        }

        const uint8_t qReps = static_cast<uint8_t>(curRows * Q_REPEATS);
        const uint8_t kvReps = static_cast<uint8_t>(curRows * KV_REPEATS);
        const uint8_t kvGroupReps = static_cast<uint8_t>(curRows * MERGED_CACHE_SCALE_SLOTS);
        (void)kvGroupReps;

        // === Phase 1: Cast input -> f32 (+ fused dequant if DEQUANT) + Square + Step-1 WholeReduceSum ===
        SetVectorMask<float>(0x0ULL, FULL_VECTOR_MASK);
        if constexpr (DEQUANT) {
            for (uint32_t r = 0; r < curRows; ++r) {
                Cast<float, int32_t, false>(qF32[r * Q_WIDTH], inputStorageI32[r * inputRowStride],
                                            RoundMode::CAST_RINT, FP32_PER_REPEAT, Q_REPEATS, UnaryContig());
                if (hasCache) {
                    Cast<float, int32_t, false>(kvF32[r * KV_WIDTH], inputStorageI32[r * inputRowStride + Q_WIDTH],
                                                RoundMode::CAST_RINT, FP32_PER_REPEAT, KV_REPEATS, UnaryContig());
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < curRows; ++r) {
                Mul<float, false>(qF32[r * Q_WIDTH], qF32[r * Q_WIDTH], scaleWQ,
                                  FP32_PER_REPEAT, Q_REPEATS, BinaryContig());
                if (hasCache) {
                    Mul<float, false>(kvF32[r * KV_WIDTH], kvF32[r * KV_WIDTH], scaleWKv,
                                      FP32_PER_REPEAT, KV_REPEATS, BinaryContig());
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < curRows; ++r) {
                Mul<float, false>(qF32[r * Q_WIDTH], qF32[r * Q_WIDTH], brcbScaleX[r * FP32_PER_BLOCK],
                                  FP32_PER_REPEAT, Q_REPEATS, BinaryBcastRow());
                if (hasCache) {
                    Mul<float, false>(kvF32[r * KV_WIDTH], kvF32[r * KV_WIDTH], brcbScaleX[r * FP32_PER_BLOCK],
                                      FP32_PER_REPEAT, KV_REPEATS, BinaryBcastRow());
                }
            }
        } else {
            for (uint32_t r = 0; r < curRows; ++r) {
                Cast<float, bfloat16_t, false>(qF32[r * Q_WIDTH], inputStorageBf16[r * inputRowStride],
                                               RoundMode::CAST_NONE, FP32_PER_REPEAT, Q_REPEATS, CastBf16ToF32());
                if (hasCache) {
                    Cast<float, bfloat16_t, false>(kvF32[r * KV_WIDTH],
                                                   inputStorageBf16[r * inputRowStride + Q_WIDTH],
                                                   RoundMode::CAST_NONE, FP32_PER_REPEAT, KV_REPEATS, CastBf16ToF32());
                }
            }
        }
        PipeBarrier<PIPE_V>();

        Mul<float, false>(workQ, qF32, qF32, FP32_PER_REPEAT, qReps, BinaryContig());
        PipeBarrier<PIPE_V>();
        WholeReduceSum<float, false>(redQ, workQ, FP32_PER_REPEAT, qReps, 1, 1, BLOCKS_PER_REPEAT);
        PipeBarrier<PIPE_V>();

        if (hasCache) {
            Mul<float, false>(workKv, kvF32, kvF32, FP32_PER_REPEAT, kvReps, BinaryContig());
            PipeBarrier<PIPE_V>();
            WholeReduceSum<float, false>(redKv, workKv, FP32_PER_REPEAT, kvReps, 1, 1, BLOCKS_PER_REPEAT);
            PipeBarrier<PIPE_V>();
        }

        // === Phase 2: Step-2 WholeReduceSum + Vector rstd ===
        WholeReduceSum<float, true>(qSum, redQ, Q_REPEATS, static_cast<int32_t>(curRows),
                                    1, 1, Q_REDUCTION_REPEAT_STRIDE);
        if (hasCache) {
            WholeReduceSum<float, true>(kvSum, redKv, KV_REPEATS, static_cast<int32_t>(curRows),
                                        1, 1, KV_REDUCTION_REPEAT_STRIDE);
        }
        PipeBarrier<PIPE_V>();

        Muls<float, true>(qSum, qSum, 1.0f / Q_WIDTH, FP32_PER_BLOCK, 1, UnaryRstd2Blk());
        if (hasCache) {
            Muls<float, false>(kvSum, kvSum, 1.0f / KV_WIDTH, FP32_PER_BLOCK, 1, UnaryRstd2Blk());
        }
        PipeBarrier<PIPE_V>();
        Adds<float, false>(qSum, qSum, t.epsQ, FP32_PER_BLOCK, 1, UnaryRstd2Blk());
        if (hasCache) {
            Adds<float, false>(kvSum, kvSum, t.epsKv, FP32_PER_BLOCK, 1, UnaryRstd2Blk());
        }
        PipeBarrier<PIPE_V>();
        const uint8_t rstdBlks = hasCache ? 2 : 1;
        Sqrt<float, false>(rstdBuf, rstdBuf, FP32_PER_BLOCK, rstdBlks, UnaryRstd2Blk());
        PipeBarrier<PIPE_V>();
        Div<float, false>(rstdBuf, onesBuf, rstdBuf, FP32_PER_BLOCK, rstdBlks, BinaryRstd2Blk());
        PipeBarrier<PIPE_V>();
        Brcb(brcbRstd, rstdBuf, rstdBlks, BrcbContig());
        PipeBarrier<PIPE_V>();

        // === Phase 3: Apply rstd + gamma ===
        SetVectorMask<float>(0x0ULL, FULL_VECTOR_MASK);
        for (uint32_t r = 0; r < curRows; ++r) {
            Mul<float, false>(qF32[r * Q_WIDTH], qF32[r * Q_WIDTH], brcbRstd[r * FP32_PER_BLOCK],
                              FP32_PER_REPEAT, Q_REPEATS, BinaryBcastRow());
            if (hasCache) {
                Mul<float, false>(kvF32[r * KV_WIDTH], kvF32[r * KV_WIDTH],
                                  brcbRstd[FP32_PER_REPEAT + r * FP32_PER_BLOCK],
                                  FP32_PER_REPEAT, KV_REPEATS, BinaryBcastRow());
            }
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t r = 0; r < curRows; ++r) {
            Mul<float, false>(qF32[r * Q_WIDTH], qF32[r * Q_WIDTH], gammaQF32,
                              FP32_PER_REPEAT, Q_REPEATS, BinaryContig());
            if (hasCache) {
                Mul<float, false>(kvF32[r * KV_WIDTH], kvF32[r * KV_WIDTH], gammaKvF32,
                                  FP32_PER_REPEAT, KV_REPEATS, BinaryContig());
            }
        }
        PipeBarrier<PIPE_V>();

        auto outStorage = outQueue.AllocTensor<int8_t>();

        // === Phase 4: Q & KV Quantization / Output Cast ===
        if constexpr (QUANT) {
            Abs<float, false>(workQ, qF32, FP32_PER_REPEAT, qReps, UnaryContig());
            PipeBarrier<PIPE_V>();
            WholeReduceMax<float, false>(redQ, workQ, FP32_PER_REPEAT, qReps, 1, 1,
                                         BLOCKS_PER_REPEAT, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
        } else {
            Cast<bfloat16_t, float, false>(outStorage.ReinterpretCast<bfloat16_t>(), qF32,
                                           RoundMode::CAST_RINT, FP32_PER_REPEAT, qReps, CastF32ToBf16());
        }

        if (hasCache) {
            if constexpr (KV_INT8) {
                Abs<float, false>(workKv, kvF32, FP32_PER_REPEAT, kvReps, UnaryContig());
                PipeBarrier<PIPE_V>();
                Max<float, false>(workKv, workKv, workKv[MERGED_KV_HALF_GROUP],
                                  MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvPairMax());
                PipeBarrier<PIPE_V>();
                WholeReduceMax<float, false>(kvMax, workKv, MERGED_KV_HALF_GROUP, kvGroupReps,
                                             1, 1, MERGED_KV_GROUP_STRIDE, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();

                if (doClip) {
                    Muls<float, false>(kvClipMax, kvMax, clipAlpha, FP32_PER_REPEAT, 1, UnaryContig());
                    PipeBarrier<PIPE_V>();
                    Muls<float, false>(kvNegClipMax, kvClipMax, -1.0f, FP32_PER_REPEAT, 1, UnaryContig());
                    Muls<float, false>(kvScale, kvClipMax, 1.0f / INT8_QUANT_MAX, FP32_PER_REPEAT, 1, UnaryContig());
                    Brcb(brcbKvPosClip, kvClipMax, 2, BrcbContig());
                    PipeBarrier<PIPE_V>();
                    Brcb(brcbKvNegClip, kvNegClipMax, 2, BrcbContig());
                } else {
                    Muls<float, false>(kvScale, kvMax, 1.0f / INT8_QUANT_MAX, FP32_PER_REPEAT, 1, UnaryContig());
                    PipeBarrier<PIPE_V>();
                }
                // Guard against zero / underflowed kvScale (including clipAlpha == 0).
                CompareScalar<float, uint8_t, false>(cmpMask, kvScale, 0.0f, CMPMODE::NE,
                                                     FP32_PER_REPEAT, 1, UnaryContig());
                PipeBarrier<PIPE_V>();
                Select<float, uint8_t, false>(kvSafeScale, cmpMask, kvScale, 1.0f,
                                              SELMODE::VSEL_TENSOR_SCALAR_MODE, FP32_PER_REPEAT, 1, BinaryContig());
                PipeBarrier<PIPE_V>();
                Div<float, false>(kvInvScale, onesBuf, kvSafeScale, FP32_PER_REPEAT, 1, BinaryContig());
                PipeBarrier<PIPE_V>();
                Brcb(brcbKvInv, kvInvScale, 2, BrcbContig());
                PipeBarrier<PIPE_V>();

                if (doClip) {
                    Min<float, false>(kvF32, kvF32, brcbKvPosClip,
                                      MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                    Min<float, false>(kvF32[MERGED_KV_HALF_GROUP], kvF32[MERGED_KV_HALF_GROUP], brcbKvPosClip,
                                      MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                    PipeBarrier<PIPE_V>();
                    Max<float, false>(kvF32, kvF32, brcbKvNegClip,
                                      MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                    Max<float, false>(kvF32[MERGED_KV_HALF_GROUP], kvF32[MERGED_KV_HALF_GROUP], brcbKvNegClip,
                                      MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                    PipeBarrier<PIPE_V>();
                }
                Mul<float, false>(kvF32, kvF32, brcbKvInv,
                                  MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                Mul<float, false>(kvF32[MERGED_KV_HALF_GROUP], kvF32[MERGED_KV_HALF_GROUP], brcbKvInv,
                                  MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                PipeBarrier<PIPE_V>();

                Cast<int32_t, float, false>(i32Kv, kvF32, RoundMode::CAST_RINT,
                                            FP32_PER_REPEAT, kvReps, UnaryContig());
                PipeBarrier<PIPE_V>();
                Cast<half, int32_t, false>(halfKv, i32Kv, RoundMode::CAST_ROUND,
                                           FP32_PER_REPEAT, kvReps, CastI32ToF16());
                PipeBarrier<PIPE_V>();
            } else {
                Cast<bfloat16_t, float, false>(outStorage[cacheOffsetBytes].ReinterpretCast<bfloat16_t>(), kvF32,
                                               RoundMode::CAST_RINT, FP32_PER_REPEAT, kvReps, CastF32ToBf16());
                if (applyKrRope) {
                    PipeBarrier<PIPE_V>();
                    ComputeKrRope<STATIC_ROWS>(inputStorageBf16,
                                               outStorage[krOutOffsetBytes].ReinterpretCast<bfloat16_t>(), curRows);
                } else if constexpr (DEQUANT) {
                    PipeBarrier<PIPE_V>();
                    ComputeKrDequant<STATIC_ROWS>(inputStorageI32, workBuf.Get<float>(),
                                                  outStorage[krOutOffsetBytes].ReinterpretCast<bfloat16_t>(),
                                                  curRows);
                }
            }
        }

        if constexpr (QUANT) {
            WholeReduceMax<float, true>(qMax, redQ, Q_REPEATS, static_cast<int32_t>(curRows),
                                        1, 1, Q_REDUCTION_REPEAT_STRIDE, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            SetVectorMask<float>(0x0ULL, FULL_VECTOR_MASK);
            CompareScalar<float, uint8_t, false>(cmpMask, qMax, 0.0f, CMPMODE::NE,
                                                 FP32_PER_REPEAT, 1, UnaryContig());
            Muls<float, false>(outStorage[QUERY_QUANT_SCALE_OFFSET_BYTES].ReinterpretCast<float>(),
                               qMax, 1.0f / INT8_QUANT_MAX, FP32_PER_REPEAT, 1, UnaryContig());
            PipeBarrier<PIPE_V>();
            Select<float, uint8_t, false>(qSafeMax, cmpMask, qMax, INT8_QUANT_MAX,
                                          SELMODE::VSEL_TENSOR_SCALAR_MODE, FP32_PER_REPEAT, 1, BinaryContig());
            PipeBarrier<PIPE_V>();
            Div<float, false>(qInv, const127Buf, qSafeMax, FP32_PER_REPEAT, 1, BinaryContig());
            PipeBarrier<PIPE_V>();
            Brcb(brcbQInv, qInv, 1, BrcbContig());
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < curRows; ++r) {
                Mul<float, false>(qF32[r * Q_WIDTH], qF32[r * Q_WIDTH], brcbQInv[r * FP32_PER_BLOCK],
                                  FP32_PER_REPEAT, Q_REPEATS, BinaryBcastRow());
            }
            PipeBarrier<PIPE_V>();
            Cast<int32_t, float, false>(i32Q, qF32, RoundMode::CAST_RINT,
                                        FP32_PER_REPEAT, qReps, UnaryContig());
            PipeBarrier<PIPE_V>();
            Cast<half, int32_t, false>(halfQ, i32Q, RoundMode::CAST_ROUND,
                                       FP32_PER_REPEAT, qReps, CastI32ToF16());
            PipeBarrier<PIPE_V>();
        }

        // === Phase 5: Final FP16->INT8 casts and merged cache fields ===
        if constexpr (QUANT && KV_INT8) {
            Cast<int8_t, half, true>(outStorage, halfQ, RoundMode::CAST_TRUNC,
                                     FP16_PER_REPEAT, static_cast<uint8_t>(curRows * Q_F16_REPEATS), CastF16ToI8());
            if (hasCache) {
                auto cacheStorage = outStorage[cacheOffsetBytes];
                Cast<int8_t, half, false>(cacheStorage, halfKv, RoundMode::CAST_TRUNC,
                                          FP16_PER_REPEAT, static_cast<uint8_t>(curRows * KV_F16_REPEATS),
                                          CastF16ToI8());
                PipeBarrier<PIPE_V>();
                auto krBf16 = cacheStorage[MERGED_KR_UB_OFFSET_BYTES].ReinterpretCast<bfloat16_t>();
                if constexpr (DEQUANT) {
                    auto krF32 = workBuf.Get<float>()[WB_KR_F32_ELEM_OFFSET];
                    ComputeKrDequant<STATIC_ROWS>(inputStorageI32, krF32, krBf16, curRows);
                } else {
                    DataCopy(krBf16, inputStorageBf16[NORM_WIDTH],
                             {static_cast<uint16_t>(curRows), ROPE_BYTES / UB_BLOCK_BYTES,
                              NORM_WIDTH * sizeof(bfloat16_t) / UB_BLOCK_BYTES, 0});
                }
                auto scales = cacheStorage[MERGED_SCALE_UB_OFFSET_BYTES].ReinterpretCast<float>();
                Gather(scales, kvScale, kvScaleGatherOffset, 0u, static_cast<uint64_t>(32), 1, 8);
            }
        } else if constexpr (QUANT) {
            Cast<int8_t, half, true>(outStorage, halfQ, RoundMode::CAST_TRUNC,
                                     FP16_PER_REPEAT, static_cast<uint8_t>(curRows * Q_F16_REPEATS), CastF16ToI8());
        }
        PipeBarrier<PIPE_V>();

        outQueue.EnQue(outStorage);

        if (paged) {
            auto index = indexQueue.DeQue<int64_t>();
            const auto idxReady = static_cast<event_t>(pipe->FetchEventID<HardEvent::V_S>());
            SetFlag<HardEvent::V_S>(idxReady);
            WaitFlag<HardEvent::V_S>(idxReady);
            pipe->ReleaseEventID<HardEvent::V_S>(idxReady);
            for (uint32_t r = 0; r < curRows; ++r) {
                slots[r] = index.GetValue(r);
            }
            const auto idxDone = static_cast<event_t>(pipe->FetchEventID<HardEvent::S_V>());
            SetFlag<HardEvent::S_V>(idxDone);
            WaitFlag<HardEvent::S_V>(idxDone);
            pipe->ReleaseEventID<HardEvent::S_V>(idxDone);
            indexQueue.FreeTensor(index);
        }
        if constexpr (DEQUANT) {
            inputQueue.FreeTensor(inputStorageI32);
        } else {
            inputQueue.FreeTensor(inputStorageBf16);
        }
    }

    template <uint32_t STATIC_ROWS>
    __aicore__ inline void CopyOut(uint32_t row, uint32_t nRows, const int64_t slots[TILE_ROWS])
    {
        const uint32_t curRows = (STATIC_ROWS > 0) ? STATIC_ROWS : nRows;

        auto outStorage = outQueue.DeQue<int8_t>();
        LocalTensor<bfloat16_t> krCopyOut;
        if (copyKrPassthrough) {
            krCopyOut = krCopyQueue.DeQue<bfloat16_t>();
        }

        if constexpr (QUANT) {
            DataCopy(quantizedGm[static_cast<uint64_t>(row) * Q_WIDTH], outStorage, curRows * Q_WIDTH);
            DataCopyPad(quantScaleGm[row],
                        outStorage[QUERY_QUANT_SCALE_OFFSET_BYTES].ReinterpretCast<float>(),
                        {1, static_cast<uint32_t>(curRows * sizeof(float)), 0, 0, 0});
        } else {
            DataCopy(normalizedGm[static_cast<uint64_t>(row) * Q_WIDTH],
                     outStorage.ReinterpretCast<bfloat16_t>(), curRows * Q_WIDTH);
        }

        if (hasCache) {
            if constexpr (KV_INT8) {
                auto cacheStorage = outStorage[cacheOffsetBytes];
                for (uint32_t r = 0; r < curRows; ++r) {
                    const int64_t slot = paged ? slots[r] : static_cast<int64_t>(row) + r;
                    if (slot >= 0 && slot < static_cast<int64_t>(t.slots)) {
                        auto cacheDst = kvByte[static_cast<uint64_t>(slot) * MERGED_WIDTH];
                        DataCopyPad(cacheDst, cacheStorage[r * KV_WIDTH], {1, KV_WIDTH, 0, 0, 0});
                        DataCopyPad(cacheDst[MERGED_KR_OFFSET_BYTES],
                                    cacheStorage[MERGED_KR_UB_OFFSET_BYTES + r * ROPE_BYTES],
                                    {1, ROPE_BYTES, 0, 0, 0});
                        DataCopyPad(cacheDst[MERGED_SCALE_OFFSET_BYTES],
                                    cacheStorage[MERGED_SCALE_UB_OFFSET_BYTES + r * UB_BLOCK_BYTES],
                                    {1, MERGED_SCALE_BYTES, 0, 0, 0});
                    }
                }
            } else {
                auto cacheBf16 = outStorage[cacheOffsetBytes].ReinterpretCast<bfloat16_t>();
                LocalTensor<bfloat16_t> krSrc =
                    computeKrToOut ? outStorage[krOutOffsetBytes].ReinterpretCast<bfloat16_t>() : krCopyOut;
                for (uint32_t r = 0; r < curRows; ++r) {
                    const int64_t slot = paged ? slots[r] : static_cast<int64_t>(row) + r;
                    if (slot >= 0 && slot < static_cast<int64_t>(t.slots)) {
                        DataCopy(kvBf[static_cast<uint64_t>(slot) * KV_WIDTH], cacheBf16[r * KV_WIDTH], KV_WIDTH);
                        DataCopy(krBf[static_cast<uint64_t>(slot) * ROPE_WIDTH], krSrc[r * ROPE_WIDTH], ROPE_WIDTH);
                    }
                }
            }
        }

        outQueue.FreeTensor(outStorage);
        if (copyKrPassthrough) {
            krCopyQueue.FreeTensor(krCopyOut);
        }
    }

    MlaPrologNormSerialTilingData t;
    TPipe* pipe{nullptr};
    bool hasCache{false};
    bool paged{false};
    bool applyKrRope{false};
    bool computeKrToOut{false};
    bool copyKrPassthrough{false};
    bool loadFullInput{false};
    uint32_t inputRowStride{0};
    uint32_t cacheOffsetBytes{0};
    uint32_t cacheSectionBytes{0};
    uint32_t krOutOffsetBytes{0};
    uint32_t krOutSectionBytes{0};
    uint32_t outQueueBytes{0};

    TQue<TPosition::VECIN, DOUBLE_BUFFER_NUM> inputQueue;
    TQue<TPosition::VECIN, DOUBLE_BUFFER_NUM> scaleXQueue;
    TQue<TPosition::VECIN, DOUBLE_BUFFER_NUM> indexQueue;
    TQue<TPosition::VECIN, DOUBLE_BUFFER_NUM> ropeInQueue;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, DOUBLE_BUFFER_NUM> krCopyQueue;
    TQue<TPosition::VECOUT, DOUBLE_BUFFER_NUM> outQueue;
    TBuf<TPosition::VECCALC> qF32Buf, kvF32Buf, workBuf, gammaQF32Buf, gammaKvF32Buf, scaleWBuf, smallBuf;

    LocalTensor<float> qF32, kvF32, workQ, workKv, gammaQF32, gammaKvF32;
    LocalTensor<float> scaleWF32, scaleWQ, scaleWKv, scaleWKr;
    LocalTensor<int32_t> i32Q, i32Kv;
    LocalTensor<half> halfQ, halfKv;
    LocalTensor<float> redQ, redKv, rstdBuf, qSum, kvSum, brcbRstd;
    LocalTensor<float> qMax, qSafeMax, qInv, brcbQInv;
    LocalTensor<float> kvMax, kvClipMax, kvNegClipMax, kvScale, kvSafeScale, kvInvScale;
    LocalTensor<float> brcbKvInv, brcbKvPosClip, brcbKvNegClip, onesBuf, const127Buf, brcbScaleX;
    LocalTensor<uint8_t> cmpMask;
    LocalTensor<uint32_t> kvScaleGatherOffset;
    float clipAlpha{1.0f};
    bool doClip{false};

    GlobalTensor<bfloat16_t> xGm, gammaQGm, gammaKvGm, sinGm, cosGm, normalizedGm, kvBf, krBf;
    GlobalTensor<int32_t> xGmI32;
    GlobalTensor<int64_t> indexGm;
    GlobalTensor<int8_t> quantizedGm, kvByte;
    GlobalTensor<float> clipGm, smoothGm, quantScaleGm, scaleWGm, scaleXGm;
};

template <bool QUANT, bool KV_INT8, bool DEQUANT>
__aicore__ inline void RunFusedNorm(
    GM_ADDR x, GM_ADDR gamma_q, GM_ADDR gamma_kv, GM_ADDR sin, GM_ADDR cos, GM_ADDR index, GM_ADDR clip_alpha,
    GM_ADDR smooth_scales, GM_ADDR kv_cache, GM_ADDR kr_cache, GM_ADDR dequant_scale_w, GM_ADDR dequant_scale_x,
    GM_ADDR normalized, GM_ADDR quantized, GM_ADDR quant_scale, GM_ADDR kv_cache_out, GM_ADDR kr_cache_out,
    const MlaPrologNormSerialTilingData& tilingData, TPipe* pipe)
{
    KernelMlaPrologNormSerial<QUANT, KV_INT8, DEQUANT> op;
    op.Init(x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            dequant_scale_w, dequant_scale_x, normalized, quantized, quant_scale,
            kv_cache_out, kr_cache_out, tilingData, pipe);
    op.Process();
}
} // namespace

extern "C" __global__ __aicore__ void mla_prolog_norm_serial(
    GM_ADDR x, GM_ADDR gamma_q, GM_ADDR gamma_kv, GM_ADDR sin, GM_ADDR cos, GM_ADDR index, GM_ADDR clip_alpha,
    GM_ADDR smooth_scales, GM_ADDR kv_cache, GM_ADDR kr_cache, GM_ADDR dequant_scale_w, GM_ADDR dequant_scale_x,
    GM_ADDR normalized, GM_ADDR quantized, GM_ADDR quant_scale,
    GM_ADDR kv_cache_out, GM_ADDR kr_cache_out, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(MLA_NORM_SERIAL_TK_BF16)) {
        RunFusedNorm<false, false, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            dequant_scale_w, dequant_scale_x, normalized, quantized, quant_scale, kv_cache_out, kr_cache_out,
            tilingData, &pipe);
    } else if (TILING_KEY_IS(MLA_NORM_SERIAL_TK_QUANT_KV_BF16)) {
        RunFusedNorm<true, false, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            dequant_scale_w, dequant_scale_x, normalized, quantized, quant_scale, kv_cache_out, kr_cache_out,
            tilingData, &pipe);
    } else if (TILING_KEY_IS(MLA_NORM_SERIAL_TK_QUANT_KV_INT8)) {
        RunFusedNorm<true, true, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            dequant_scale_w, dequant_scale_x, normalized, quantized, quant_scale, kv_cache_out, kr_cache_out,
            tilingData, &pipe);
    } else if (TILING_KEY_IS(MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_BF16)) {
        RunFusedNorm<true, false, true>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            dequant_scale_w, dequant_scale_x, normalized, quantized, quant_scale, kv_cache_out, kr_cache_out,
            tilingData, &pipe);
    } else if (TILING_KEY_IS(MLA_NORM_SERIAL_TK_QUANT_DEQUANT_KV_INT8)) {
        RunFusedNorm<true, true, true>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            dequant_scale_w, dequant_scale_x, normalized, quantized, quant_scale, kv_cache_out, kr_cache_out,
            tilingData, &pipe);
    }
}
