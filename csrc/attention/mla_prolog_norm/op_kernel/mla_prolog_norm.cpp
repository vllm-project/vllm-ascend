// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "mla_prolog_norm_bf16.h"
#include "mla_prolog_norm_const.h"
#include "mla_prolog_norm_tiling_key.h"
#include "norm_fused_tiling.h"

using namespace AscendC;
using namespace mla_prolog_norm_const;

namespace {
template <bool QUANT, bool KV_INT8, bool ROPE, bool HAS_CACHE, bool PAGED, bool HAS_CLIP>
class KernelMlaPrologNorm {
    static constexpr bool COPY_KR_DIRECT = HAS_CACHE && !KV_INT8;
    static constexpr bool COPY_KR_MERGED = HAS_CACHE && KV_INT8;
    static constexpr bool APPLY_KR_ROPE = !QUANT && ROPE && COPY_KR_DIRECT;
    static constexpr bool LOAD_FULL_INPUT = COPY_KR_MERGED || APPLY_KR_ROPE;
    static constexpr uint32_t INPUT_ROW_STRIDE = LOAD_FULL_INPUT ? INPUT_WIDTH : NORM_WIDTH;

    // Single merged VECOUT queue layout (all section offsets 32B-aligned):
    //   [0 .. QUERY_SECTION_BYTES)                        : Q output (+ quantScale if QUANT)
    //   [CACHE_OFFSET_BYTES .. +CACHE_SECTION_BYTES)      : KV cache (or merged KV+KR+scale if KV_INT8)
    //   [KR_OUT_OFFSET_BYTES .. +KR_OUT_SECTION_BYTES)    : KR RoPE output (if APPLY_KR_ROPE)
    static constexpr uint32_t QUERY_SECTION_BYTES = QUANT ? QUERY_QUANT_OUT_BYTES : QUERY_BF16_OUT_BYTES;
    static constexpr uint32_t CACHE_OFFSET_BYTES = QUERY_SECTION_BYTES;
    static constexpr uint32_t CACHE_SECTION_BYTES =
        HAS_CACHE ? (KV_INT8 ? CACHE_MERGED_OUT_BYTES : CACHE_BF16_OUT_BYTES) : 0u;
    static constexpr uint32_t KR_OUT_OFFSET_BYTES = CACHE_OFFSET_BYTES + CACHE_SECTION_BYTES;
    static constexpr uint32_t KR_OUT_SECTION_BYTES = APPLY_KR_ROPE ? (TILE_ROWS * ROPE_BYTES) : 0u;
    static constexpr uint32_t OUT_QUEUE_BYTES = QUERY_SECTION_BYTES + CACHE_SECTION_BYTES + KR_OUT_SECTION_BYTES;

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gammaQ, GM_ADDR gammaKv, GM_ADDR sin, GM_ADDR cos, GM_ADDR index,
                                GM_ADDR clip, GM_ADDR smooth, GM_ADDR kvCache, GM_ADDR krCache, GM_ADDR normalized,
                                GM_ADDR quantized, GM_ADDR quantScale, GM_ADDR kvOut, GM_ADDR krOut,
                                const MlaPrologSerialNormFusedTilingData& tiling)
    {
        (void)gammaKv;
        (void)sin;
        (void)cos;
        (void)index;
        (void)clip;
        (void)smooth;
        (void)kvCache;
        (void)krCache;
        (void)normalized;
        (void)quantized;
        (void)quantScale;
        (void)kvOut;
        (void)krOut;

        t = tiling;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
        gammaQGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gammaQ));
        if constexpr (HAS_CACHE) {
            gammaKvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gammaKv));
        }
        if constexpr (HAS_CLIP) {
            clipGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(clip));
        }
        if constexpr (QUANT) {
            if (t.smoothFlag) {
                smoothGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(smooth));
            }
            quantizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(quantized));
            quantScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(quantScale));
        } else {
            normalizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));
        }
        if constexpr (HAS_CACHE) {
            if constexpr (KV_INT8) {
                kvByte.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(kvOut));
            } else {
                kvBf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvOut));
                krBf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(krOut));
            }
        }
        if constexpr (PAGED) {
            indexGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(index));
        }
        if constexpr (APPLY_KR_ROPE) {
            sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sin));
            cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos));
        }

        pipe.InitBuffer(inputQueue, DOUBLE_BUFFER_NUM, TILE_ROWS * INPUT_ROW_STRIDE * sizeof(bfloat16_t));
        if constexpr (COPY_KR_DIRECT && !APPLY_KR_ROPE) {
            pipe.InitBuffer(krCopyQueue, DOUBLE_BUFFER_NUM, TILE_ROWS * ROPE_BYTES);
        }
        if constexpr (APPLY_KR_ROPE) {
            pipe.InitBuffer(ropeInQueue, DOUBLE_BUFFER_NUM, 2 * TILE_ROWS * ROPE_BYTES);
        }
        if constexpr (PAGED) {
            pipe.InitBuffer(indexQueue, DOUBLE_BUFFER_NUM, UB_BLOCK_BYTES);
        }
        pipe.InitBuffer(outQueue, DOUBLE_BUFFER_NUM, OUT_QUEUE_BYTES);

        pipe.InitBuffer(qF32Buf, TILE_ROWS * Q_WIDTH * sizeof(float));
        if constexpr (HAS_CACHE) {
            pipe.InitBuffer(kvF32Buf, TILE_ROWS * KV_WIDTH * sizeof(float));
            pipe.InitBuffer(gammaKvF32Buf, KV_WIDTH * sizeof(float));
        }
        pipe.InitBuffer(workBuf, TILE_ROWS * Q_WIDTH * sizeof(float));
        if constexpr (QUANT || KV_INT8) {
            constexpr uint32_t halfElems = KV_INT8 ? (TILE_ROWS * (Q_WIDTH + KV_WIDTH)) : (TILE_ROWS * Q_WIDTH);
            pipe.InitBuffer(halfBuf, halfElems * sizeof(half));
            halfQ = halfBuf.Get<half>();
            if constexpr (KV_INT8) {
                halfKv = halfQ[TILE_ROWS * Q_WIDTH];
            }
        }
        pipe.InitBuffer(gammaQF32Buf, Q_WIDTH * sizeof(float));
        pipe.InitBuffer(smallBuf, SMALL_BUF_BYTES);

        qF32 = qF32Buf.Get<float>();
        workQ = workBuf.Get<float>();
        workKv = workBuf.Get<float>();
        i32Q = workBuf.Get<int32_t>();
        i32Kv = workBuf.Get<int32_t>();
        gammaQF32 = gammaQF32Buf.Get<float>();
        if constexpr (HAS_CACHE) {
            kvF32 = kvF32Buf.Get<float>();
            gammaKvF32 = gammaKvF32Buf.Get<float>();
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
        alignedScales = sb[SB_ALIGNED_SCALES].ReinterpretCast<float>();
        onesBuf = sb[SB_ONES].ReinterpretCast<float>();
        const127Buf = sb[SB_CONST127].ReinterpretCast<float>();
        cmpMask = sb[SB_CMP_MASK];
        kvScaleGatherOffset = sb[SB_GATHER_OFF].ReinterpretCast<uint32_t>();
        clipAlpha = 1.0f;
        doClip = false;
    }

    __aicore__ inline void Process()
    {
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t blockNum = GetBlockNum();
        const uint32_t baseRows = t.rows / blockNum;
        const uint32_t remRows = t.rows % blockNum;
        const uint32_t coreRows = baseRows + (blockIdx < remRows ? 1u : 0u);
        if (coreRows == 0) {
            return;
        }
        const uint32_t startRow = blockIdx * baseRows + (blockIdx < remRows ? blockIdx : remRows);
        const uint32_t endRow = startRow + coreRows;

        if constexpr (HAS_CLIP) {
            DataCopyPad(rstdBuf, clipGm, {1, sizeof(float), 0, 0, 0}, {false, 0, 0, 0});
            const auto clipReady = static_cast<event_t>(pipe.FetchEventID<HardEvent::MTE2_S>());
            SetFlag<HardEvent::MTE2_S>(clipReady);
            WaitFlag<HardEvent::MTE2_S>(clipReady);
            pipe.ReleaseEventID<HardEvent::MTE2_S>(clipReady);
            clipAlpha = rstdBuf.GetValue(0);
            doClip = (clipAlpha != 1.0f);
        }

        InitConstants();
        LoadGamma();
        if constexpr (QUANT || KV_INT8) {
            SetDeqScale(static_cast<half>(1.0));
        }

        const uint32_t fullEnd = startRow + (coreRows / TILE_ROWS) * TILE_ROWS;
        const uint32_t tailRows = endRow - fullEnd;
        if (fullEnd > startRow) {
            CopyIn<TILE_ROWS>(startRow, TILE_ROWS);
            for (uint32_t row = startRow; row < fullEnd; row += TILE_ROWS) {
                const uint32_t nextRow = row + TILE_ROWS;
                if (nextRow < fullEnd) {
                    CopyIn<TILE_ROWS>(nextRow, TILE_ROWS);
                } else if (tailRows > 0) {
                    CopyIn<0>(fullEnd, tailRows);
                }
                int64_t slots[TILE_ROWS];
                Compute<TILE_ROWS>(row, TILE_ROWS, slots);
                CopyOut<TILE_ROWS>(row, TILE_ROWS, slots);
            }
            if (tailRows > 0) {
                int64_t slots[TILE_ROWS];
                Compute<0>(fullEnd, tailRows, slots);
                CopyOut<0>(fullEnd, tailRows, slots);
            }
        } else {
            CopyIn<0>(startRow, tailRows);
            int64_t slots[TILE_ROWS];
            Compute<0>(startRow, tailRows, slots);
            CopyOut<0>(startRow, tailRows, slots);
        }
    }

private:
    __aicore__ inline void InitConstants()
    {
        SetVectorMask<float>(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        Duplicate<float, false>(onesBuf, 1.0f, FP32_PER_REPEAT, 1, 1, 8);
        Duplicate<float, false>(rstdBuf, 1.0f, FP32_PER_REPEAT, 1, 1, 8);
        if constexpr (QUANT) {
            Duplicate<float, false>(const127Buf, INT8_QUANT_MAX, FP32_PER_REPEAT, 1, 1, 8);
            Duplicate<float, false>(qMax, 1.0f, FP32_PER_REPEAT, 1, 1, 8);
        }
        if constexpr (KV_INT8) {
            Duplicate<float, false>(kvMax, 1.0f, FP32_PER_REPEAT, 1, 1, 8);
            for (uint32_t i = 0; i < FP32_PER_REPEAT; ++i) {
                kvScaleGatherOffset.SetValue(i, 0u);
            }
            for (uint32_t r = 0; r < TILE_ROWS; ++r) {
                for (uint32_t g = 0; g < MERGED_CACHE_SCALE_SLOTS; ++g) {
                    kvScaleGatherOffset.SetValue(r * FP32_PER_BLOCK + g, (r * MERGED_CACHE_SCALE_SLOTS + g) * 4u);
                }
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void LoadGamma()
    {
        auto gammaQBf16 = qF32Buf.Get<bfloat16_t>();
        auto smoothLocal = workBuf.Get<float>();

        DataCopy(gammaQBf16, gammaQGm, Q_WIDTH);
        if constexpr (HAS_CACHE) {
            auto gammaKvBf16 = kvF32Buf.Get<bfloat16_t>();
            DataCopy(gammaKvBf16, gammaKvGm, KV_WIDTH);
        }
        if constexpr (QUANT) {
            if (t.smoothFlag) {
                DataCopy(smoothLocal, smoothGm, Q_WIDTH);
            }
        }
        const auto gammaReady = static_cast<event_t>(pipe.FetchEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(gammaReady);
        WaitFlag<HardEvent::MTE2_V>(gammaReady);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(gammaReady);

        SetVectorMask<float>(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        Cast<float, bfloat16_t, false>(gammaQF32, gammaQBf16, RoundMode::CAST_NONE,
                                       FP32_PER_REPEAT, Q_REPEATS, CastBf16ToF32());
        ScaleGamma(gammaQF32, gammaQBf16, t.qcQrScale, Q_REPEATS);
        if constexpr (HAS_CACHE) {
            auto gammaKvBf16 = kvF32Buf.Get<bfloat16_t>();
            Cast<float, bfloat16_t, false>(gammaKvF32, gammaKvBf16, RoundMode::CAST_NONE,
                                           FP32_PER_REPEAT, KV_REPEATS, CastBf16ToF32());
            ScaleGamma(gammaKvF32, gammaKvBf16, t.kcScale, KV_REPEATS);
        }
        if constexpr (QUANT) {
            if (t.smoothFlag) {
                Mul<float, false>(gammaQF32, gammaQF32, smoothLocal, FP32_PER_REPEAT, Q_REPEATS, BinaryContig());
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ScaleGamma(const LocalTensor<float>& gamma, const LocalTensor<bfloat16_t>& rounded,
                                      float scale, uint8_t repeats)
    {
        if (scale == 1.0f) {
            return;
        }
        Muls<float, false>(gamma, gamma, scale, FP32_PER_REPEAT, repeats, UnaryContig());
        Cast<bfloat16_t, float, false>(rounded, gamma, RoundMode::CAST_RINT,
                                       FP32_PER_REPEAT, repeats, CastF32ToBf16());
        Cast<float, bfloat16_t, false>(gamma, rounded, RoundMode::CAST_NONE,
                                       FP32_PER_REPEAT, repeats, CastBf16ToF32());
    }

    template <uint32_t STATIC_ROWS>
    __aicore__ inline void CopyIn(uint32_t row, uint32_t nRows)
    {
        (void)nRows;
        const uint32_t curRows = (STATIC_ROWS > 0) ? STATIC_ROWS : nRows;

        auto inputStorage = inputQueue.AllocTensor<bfloat16_t>();
        if constexpr (LOAD_FULL_INPUT) {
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

        if constexpr (COPY_KR_DIRECT && !APPLY_KR_ROPE) {
            auto krCopy = krCopyQueue.AllocTensor<bfloat16_t>();
            DataCopyParams krParams;
            krParams.blockCount = static_cast<uint16_t>(curRows);
            krParams.blockLen = static_cast<uint16_t>(ROPE_BYTES / UB_BLOCK_BYTES);
            krParams.srcStride = static_cast<uint16_t>((NORM_WIDTH * sizeof(bfloat16_t)) / UB_BLOCK_BYTES);
            krParams.dstStride = 0;
            DataCopy(krCopy, xGm[static_cast<uint64_t>(row) * INPUT_WIDTH + NORM_WIDTH], krParams);
            krCopyQueue.EnQue(krCopy);
        }
        if constexpr (APPLY_KR_ROPE) {
            auto ropeIn = ropeInQueue.AllocTensor<bfloat16_t>();
            DataCopy(ropeIn, sinGm[static_cast<uint64_t>(row) * ROPE_WIDTH], curRows * ROPE_WIDTH);
            DataCopy(ropeIn[TILE_ROWS * ROPE_WIDTH], cosGm[static_cast<uint64_t>(row) * ROPE_WIDTH],
                     curRows * ROPE_WIDTH);
            ropeInQueue.EnQue(ropeIn);
        }
        if constexpr (PAGED) {
            auto index = indexQueue.AllocTensor<int64_t>();
            DataCopyPad(index, indexGm[row],
                        {1, static_cast<uint32_t>(curRows * sizeof(int64_t)), 0, 0, 0},
                        {false, 0, 0, 0});
            indexQueue.EnQue(index);
        }
    }

    template <uint32_t STATIC_ROWS>
    __aicore__ inline void ComputeKrRope(const LocalTensor<bfloat16_t>& inputStorage,
                                         const LocalTensor<bfloat16_t>& krOut, uint32_t nRows)
    {
        (void)nRows;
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

        for (uint32_t r = 0; r < curRows; ++r) {
            Cast<float, bfloat16_t, false>(krF32[r * ROPE_WIDTH], inputStorage[r * INPUT_WIDTH + NORM_WIDTH],
                                           RoundMode::CAST_NONE, FP32_PER_REPEAT, 1, CastBf16ToF32());
        }
        Cast<float, bfloat16_t, false>(sinF32, ropeIn, RoundMode::CAST_NONE, FP32_PER_REPEAT, nRowsU8, CastBf16ToF32());
        Cast<float, bfloat16_t, false>(cosF32, ropeIn[TILE_ROWS * ROPE_WIDTH],
                                       RoundMode::CAST_NONE, FP32_PER_REPEAT, nRowsU8, CastBf16ToF32());

        uint64_t rsvdCnt = 0;
        GatherMask(evenF32, krF32, static_cast<uint8_t>(1), true, FP32_PER_REPEAT,
                   GatherMaskParams(1, static_cast<uint16_t>(curRows), BLOCKS_PER_REPEAT, 0), rsvdCnt);
        GatherMask(oddF32, krF32, static_cast<uint8_t>(2), true, FP32_PER_REPEAT,
                   GatherMaskParams(1, static_cast<uint16_t>(curRows), BLOCKS_PER_REPEAT, 0), rsvdCnt);

        Mul<float, true>(krF32, evenF32, cosF32, ROPE_HALF_WIDTH, nRowsU8, BinaryRopeToFull());
        Mul<float, false>(tmpF32, oddF32, sinF32, ROPE_HALF_WIDTH, nRowsU8, BinaryRopeToHalf());
        Sub<float, false>(krF32, krF32, tmpF32, ROPE_HALF_WIDTH, nRowsU8, BinaryRopeCombine());

        Mul<float, false>(krF32[ROPE_HALF_WIDTH], oddF32, cosF32[ROPE_HALF_WIDTH],
                          ROPE_HALF_WIDTH, nRowsU8, BinaryRopeToFull());
        Mul<float, false>(tmpF32, evenF32, sinF32[ROPE_HALF_WIDTH],
                          ROPE_HALF_WIDTH, nRowsU8, BinaryRopeToHalf());
        Add<float, false>(krF32[ROPE_HALF_WIDTH], krF32[ROPE_HALF_WIDTH], tmpF32,
                          ROPE_HALF_WIDTH, nRowsU8, BinaryRopeCombine());

        Cast<bfloat16_t, float, true>(krOut, krF32, RoundMode::CAST_RINT, FP32_PER_REPEAT, nRowsU8, CastF32ToBf16());
        ropeInQueue.FreeTensor(ropeIn);
    }

    template <uint32_t STATIC_ROWS>
    __aicore__ inline void Compute(uint32_t row, uint32_t nRows, int64_t slots[TILE_ROWS])
    {
        (void)row;
        (void)nRows;
        (void)slots;
        const uint32_t curRows = (STATIC_ROWS > 0) ? STATIC_ROWS : nRows;

        auto inputStorage = inputQueue.DeQue<bfloat16_t>();
        const uint8_t qReps = static_cast<uint8_t>(curRows * Q_REPEATS);
        const uint8_t kvReps = static_cast<uint8_t>(curRows * KV_REPEATS);
        const uint8_t kvGroupReps = static_cast<uint8_t>(curRows * MERGED_CACHE_SCALE_SLOTS);
        (void)kvReps;
        (void)kvGroupReps;

        // === Phase 1: Cast bf16->f32 + Square + Step-1 WholeReduceSum (mask = 64) ===
        SetVectorMask<float>(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        for (uint32_t r = 0; r < curRows; ++r) {
            Cast<float, bfloat16_t, false>(qF32[r * Q_WIDTH], inputStorage[r * INPUT_ROW_STRIDE],
                                           RoundMode::CAST_NONE, FP32_PER_REPEAT, Q_REPEATS, CastBf16ToF32());
            if constexpr (HAS_CACHE) {
                Cast<float, bfloat16_t, false>(kvF32[r * KV_WIDTH], inputStorage[r * INPUT_ROW_STRIDE + Q_WIDTH],
                                               RoundMode::CAST_NONE, FP32_PER_REPEAT, KV_REPEATS, CastBf16ToF32());
            }
        }

        Mul<float, false>(workQ, qF32, qF32, FP32_PER_REPEAT, qReps, BinaryContig());
        WholeReduceSum<float, false>(redQ, workQ, FP32_PER_REPEAT, qReps, 1, 1, BLOCKS_PER_REPEAT);

        if constexpr (HAS_CACHE) {
            Mul<float, false>(workKv, kvF32, kvF32, FP32_PER_REPEAT, kvReps, BinaryContig());
            WholeReduceSum<float, false>(redKv, workKv, FP32_PER_REPEAT, kvReps, 1, 1, BLOCKS_PER_REPEAT);
        }

        // === Phase 2: Step-2 WholeReduceSum (mask=24 for Q, mask=8 for KV) + Vector rstd (mask=8) ===
        WholeReduceSum<float, true>(qSum, redQ, Q_REPEATS, static_cast<int32_t>(curRows), 1, 1, 3);
        if constexpr (HAS_CACHE) {
            WholeReduceSum<float, true>(kvSum, redKv, KV_REPEATS, static_cast<int32_t>(curRows), 1, 1, 1);
        }

        Muls<float, !HAS_CACHE>(qSum, qSum, 1.0f / Q_WIDTH, FP32_PER_BLOCK, 1, UnaryRstd2Blk());
        if constexpr (HAS_CACHE) {
            Muls<float, false>(kvSum, kvSum, 1.0f / KV_WIDTH, FP32_PER_BLOCK, 1, UnaryRstd2Blk());
        }
        Adds<float, false>(qSum, qSum, t.epsQ, FP32_PER_BLOCK, 1, UnaryRstd2Blk());
        if constexpr (HAS_CACHE) {
            Adds<float, false>(kvSum, kvSum, t.epsKv, FP32_PER_BLOCK, 1, UnaryRstd2Blk());
        }
        constexpr uint8_t rstdBlks = HAS_CACHE ? 2 : 1;
        Sqrt<float, false>(rstdBuf, rstdBuf, FP32_PER_BLOCK, rstdBlks, UnaryRstd2Blk());
        Div<float, false>(rstdBuf, onesBuf, rstdBuf, FP32_PER_BLOCK, rstdBlks, BinaryRstd2Blk());
        Brcb(brcbRstd, rstdBuf, rstdBlks, BrcbContig());

        // === Phase 3: Apply rstd + gamma (mask = 64) ===
        SetVectorMask<float>(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        for (uint32_t r = 0; r < curRows; ++r) {
            Mul<float, false>(qF32[r * Q_WIDTH], qF32[r * Q_WIDTH], brcbRstd[r * FP32_PER_BLOCK],
                              FP32_PER_REPEAT, Q_REPEATS, BinaryBcastRow());
            if constexpr (HAS_CACHE) {
                Mul<float, false>(kvF32[r * KV_WIDTH], kvF32[r * KV_WIDTH],
                                  brcbRstd[FP32_PER_REPEAT + r * FP32_PER_BLOCK],
                                  FP32_PER_REPEAT, KV_REPEATS, BinaryBcastRow());
            }
        }
        for (uint32_t r = 0; r < curRows; ++r) {
            Mul<float, false>(qF32[r * Q_WIDTH], qF32[r * Q_WIDTH], gammaQF32,
                              FP32_PER_REPEAT, Q_REPEATS, BinaryContig());
            if constexpr (HAS_CACHE) {
                Mul<float, false>(kvF32[r * KV_WIDTH], kvF32[r * KV_WIDTH], gammaKvF32,
                                  FP32_PER_REPEAT, KV_REPEATS, BinaryContig());
            }
        }

        auto outStorage = outQueue.AllocTensor<int8_t>();

        // === Phase 4: Q & KV Quantization / Output Cast ===
        if constexpr (QUANT) {
            Abs<float, false>(workQ, qF32, FP32_PER_REPEAT, qReps, UnaryContig());
            WholeReduceMax<float, false>(redQ, workQ, FP32_PER_REPEAT, qReps, 1, 1,
                                         BLOCKS_PER_REPEAT, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            Cast<bfloat16_t, float, false>(outStorage.ReinterpretCast<bfloat16_t>(), qF32,
                                           RoundMode::CAST_RINT, FP32_PER_REPEAT, qReps, CastF32ToBf16());
        }

        if constexpr (HAS_CACHE) {
            if constexpr (KV_INT8) {
                Abs<float, false>(workKv, kvF32, FP32_PER_REPEAT, kvReps, UnaryContig());
                Max<float, false>(workKv, workKv, workKv[MERGED_KV_HALF_GROUP],
                                  MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvPairMax());
                WholeReduceMax<float, false>(kvMax, workKv, MERGED_KV_HALF_GROUP, kvGroupReps,
                                             1, 1, MERGED_KV_GROUP_STRIDE, ReduceOrder::ORDER_ONLY_VALUE);

                CompareScalar<float, uint8_t, false>(cmpMask, kvMax, 0.0f, CMPMODE::NE,
                                                     FP32_PER_REPEAT, 1, UnaryContig());
                if constexpr (HAS_CLIP) {
                    if (doClip) {
                        Muls<float, false>(kvClipMax, kvMax, clipAlpha, FP32_PER_REPEAT, 1, UnaryContig());
                        Muls<float, false>(kvNegClipMax, kvClipMax, -1.0f, FP32_PER_REPEAT, 1, UnaryContig());
                        Muls<float, false>(kvScale, kvClipMax, 1.0f / INT8_QUANT_MAX, FP32_PER_REPEAT, 1, UnaryContig());
                        Brcb(brcbKvPosClip, kvClipMax, 2, BrcbContig());
                        Brcb(brcbKvNegClip, kvNegClipMax, 2, BrcbContig());
                    } else {
                        Muls<float, false>(kvScale, kvMax, 1.0f / INT8_QUANT_MAX, FP32_PER_REPEAT, 1, UnaryContig());
                    }
                } else {
                    Muls<float, false>(kvScale, kvMax, 1.0f / INT8_QUANT_MAX, FP32_PER_REPEAT, 1, UnaryContig());
                }
                Select<float, uint8_t, false>(kvSafeScale, cmpMask, kvScale, 1.0f,
                                              SELMODE::VSEL_TENSOR_SCALAR_MODE, FP32_PER_REPEAT, 1, BinaryContig());
                Div<float, false>(kvInvScale, onesBuf, kvSafeScale, FP32_PER_REPEAT, 1, BinaryContig());
                Brcb(brcbKvInv, kvInvScale, 2, BrcbContig());

                if constexpr (HAS_CLIP) {
                    if (doClip) {
                        Min<float, false>(kvF32, kvF32, brcbKvPosClip,
                                          MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                        Min<float, false>(kvF32[MERGED_KV_HALF_GROUP], kvF32[MERGED_KV_HALF_GROUP], brcbKvPosClip,
                                          MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                        Max<float, false>(kvF32, kvF32, brcbKvNegClip,
                                          MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                        Max<float, false>(kvF32[MERGED_KV_HALF_GROUP], kvF32[MERGED_KV_HALF_GROUP], brcbKvNegClip,
                                          MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                    }
                }
                Mul<float, false>(kvF32, kvF32, brcbKvInv,
                                  MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());
                Mul<float, false>(kvF32[MERGED_KV_HALF_GROUP], kvF32[MERGED_KV_HALF_GROUP], brcbKvInv,
                                  MERGED_KV_HALF_GROUP, kvGroupReps, BinaryKvBcastGroup());

                Cast<int32_t, float, false>(i32Kv, kvF32, RoundMode::CAST_RINT,
                                            FP32_PER_REPEAT, kvReps, UnaryContig());
                Cast<half, int32_t, false>(halfKv, i32Kv, RoundMode::CAST_ROUND,
                                           FP32_PER_REPEAT, kvReps, CastI32ToF16());
            } else {
                Cast<bfloat16_t, float, false>(outStorage[CACHE_OFFSET_BYTES].ReinterpretCast<bfloat16_t>(), kvF32,
                                               RoundMode::CAST_RINT, FP32_PER_REPEAT, kvReps, CastF32ToBf16());
                if constexpr (APPLY_KR_ROPE) {
                    ComputeKrRope<STATIC_ROWS>(inputStorage,
                                               outStorage[KR_OUT_OFFSET_BYTES].ReinterpretCast<bfloat16_t>(), curRows);
                }
            }
        }

        if constexpr (QUANT) {
            WholeReduceMax<float, true>(qMax, redQ, Q_REPEATS, static_cast<int32_t>(curRows),
                                        1, 1, 3, ReduceOrder::ORDER_ONLY_VALUE);
            SetVectorMask<float>(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
            CompareScalar<float, uint8_t, false>(cmpMask, qMax, 0.0f, CMPMODE::NE,
                                                 FP32_PER_REPEAT, 1, UnaryContig());
            Muls<float, false>(outStorage[QUERY_QUANT_SCALE_OFFSET_BYTES].ReinterpretCast<float>(),
                               qMax, 1.0f / INT8_QUANT_MAX, FP32_PER_REPEAT, 1, UnaryContig());
            Select<float, uint8_t, false>(qSafeMax, cmpMask, qMax, INT8_QUANT_MAX,
                                          SELMODE::VSEL_TENSOR_SCALAR_MODE, FP32_PER_REPEAT, 1, BinaryContig());
            Div<float, false>(qInv, const127Buf, qSafeMax, FP32_PER_REPEAT, 1, BinaryContig());
            Brcb(brcbQInv, qInv, 1, BrcbContig());
            for (uint32_t r = 0; r < curRows; ++r) {
                Mul<float, false>(qF32[r * Q_WIDTH], qF32[r * Q_WIDTH], brcbQInv[r * FP32_PER_BLOCK],
                                  FP32_PER_REPEAT, Q_REPEATS, BinaryBcastRow());
            }
            Cast<int32_t, float, false>(i32Q, qF32, RoundMode::CAST_RINT,
                                        FP32_PER_REPEAT, qReps, UnaryContig());
            Cast<half, int32_t, false>(halfQ, i32Q, RoundMode::CAST_ROUND,
                                       FP32_PER_REPEAT, qReps, CastI32ToF16());
        }

        // === Phase 5: Final FP16->INT8 casts (mask = 128) + Pack merged KV cache ===
        if constexpr (QUANT && KV_INT8) {
            Cast<int8_t, half, true>(outStorage, halfQ, RoundMode::CAST_TRUNC,
                                     FP16_PER_REPEAT, static_cast<uint8_t>(curRows * Q_F16_REPEATS), CastF16ToI8());
            auto kvInt8Tmp = workBuf.Get<int8_t>();
            Cast<int8_t, half, false>(kvInt8Tmp, halfKv, RoundMode::CAST_TRUNC,
                                      FP16_PER_REPEAT, static_cast<uint8_t>(curRows * KV_F16_REPEATS), CastF16ToI8());
            PackMergedCache<STATIC_ROWS>(outStorage[CACHE_OFFSET_BYTES], kvInt8Tmp, inputStorage, curRows);
        } else if constexpr (QUANT) {
            Cast<int8_t, half, true>(outStorage, halfQ, RoundMode::CAST_TRUNC,
                                     FP16_PER_REPEAT, static_cast<uint8_t>(curRows * Q_F16_REPEATS), CastF16ToI8());
        }

        outQueue.EnQue(outStorage);

        if constexpr (PAGED) {
            auto index = indexQueue.DeQue<int64_t>();
            for (uint32_t r = 0; r < curRows; ++r) {
                slots[r] = index.GetValue(r);
            }
            indexQueue.FreeTensor(index);
        }
        inputQueue.FreeTensor(inputStorage);
    }

    template <uint32_t STATIC_ROWS>
    __aicore__ inline void PackMergedCache(const LocalTensor<int8_t>& cacheStorage,
                                           const LocalTensor<int8_t>& kvInt8Tmp,
                                           const LocalTensor<bfloat16_t>& inputStorage,
                                           uint32_t nRows)
    {
        (void)nRows;
        const uint32_t curRows = (STATIC_ROWS > 0) ? STATIC_ROWS : nRows;
        Gather(alignedScales, kvScale, kvScaleGatherOffset, 0u, static_cast<uint64_t>(32), 1, 8);

        DataCopyParams kvParams;
        kvParams.blockCount = static_cast<uint16_t>(curRows);
        kvParams.blockLen = static_cast<uint16_t>(KV_WIDTH / UB_BLOCK_BYTES);
        kvParams.srcStride = 0;
        kvParams.dstStride = static_cast<uint16_t>((MERGED_ROW_STRIDE_BYTES - KV_WIDTH) / UB_BLOCK_BYTES);
        DataCopy(cacheStorage, kvInt8Tmp, kvParams);

        DataCopyParams krParams;
        krParams.blockCount = static_cast<uint16_t>(curRows);
        krParams.blockLen = static_cast<uint16_t>(ROPE_BYTES / UB_BLOCK_BYTES);
        krParams.srcStride = static_cast<uint16_t>((NORM_WIDTH * sizeof(bfloat16_t)) / UB_BLOCK_BYTES);
        krParams.dstStride = static_cast<uint16_t>((MERGED_ROW_STRIDE_BYTES - ROPE_BYTES) / UB_BLOCK_BYTES);
        DataCopy(cacheStorage[MERGED_KR_OFFSET_BYTES].ReinterpretCast<bfloat16_t>(),
                 inputStorage[NORM_WIDTH], krParams);

        DataCopyParams scParams;
        scParams.blockCount = static_cast<uint16_t>(curRows);
        scParams.blockLen = 1;
        scParams.srcStride = 0;
        scParams.dstStride = static_cast<uint16_t>((MERGED_ROW_STRIDE_BYTES - UB_BLOCK_BYTES) / UB_BLOCK_BYTES);
        DataCopy(cacheStorage[MERGED_SCALE_OFFSET_BYTES].ReinterpretCast<float>(), alignedScales, scParams);
    }

    template <uint32_t STATIC_ROWS>
    __aicore__ inline void CopyOut(uint32_t row, uint32_t nRows, const int64_t slots[TILE_ROWS])
    {
        (void)nRows;
        (void)slots;
        const uint32_t curRows = (STATIC_ROWS > 0) ? STATIC_ROWS : nRows;

        auto outStorage = outQueue.DeQue<int8_t>();
        LocalTensor<bfloat16_t> krCopyOut;
        if constexpr (COPY_KR_DIRECT && !APPLY_KR_ROPE) {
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

        if constexpr (HAS_CACHE) {
            if constexpr (KV_INT8) {
                auto cacheStorage = outStorage[CACHE_OFFSET_BYTES];
                for (uint32_t r = 0; r < curRows; ++r) {
                    if constexpr (PAGED) {
                        const int64_t slot = slots[r];
                        if (slot >= 0 && slot < t.slots) {
                            DataCopyPad(kvByte[slot * MERGED_WIDTH], cacheStorage[r * MERGED_ROW_STRIDE_BYTES],
                                        {1, MERGED_WIDTH, 0, 0, 0});
                        }
                    } else {
                        const uint32_t slot = row + r;
                        if (slot < t.slots) {
                            DataCopyPad(kvByte[static_cast<uint64_t>(slot) * MERGED_WIDTH],
                                        cacheStorage[r * MERGED_ROW_STRIDE_BYTES],
                                        {1, MERGED_WIDTH, 0, 0, 0});
                        }
                    }
                }
            } else {
                auto cacheBf16 = outStorage[CACHE_OFFSET_BYTES].ReinterpretCast<bfloat16_t>();
                LocalTensor<bfloat16_t> krSrc;
                if constexpr (APPLY_KR_ROPE) {
                    krSrc = outStorage[KR_OUT_OFFSET_BYTES].ReinterpretCast<bfloat16_t>();
                } else {
                    krSrc = krCopyOut;
                }
                for (uint32_t r = 0; r < curRows; ++r) {
                    if constexpr (PAGED) {
                        const int64_t slot = slots[r];
                        if (slot >= 0 && slot < t.slots) {
                            DataCopy(kvBf[slot * KV_WIDTH], cacheBf16[r * KV_WIDTH], KV_WIDTH);
                            DataCopy(krBf[slot * ROPE_WIDTH], krSrc[r * ROPE_WIDTH], ROPE_WIDTH);
                        }
                    } else {
                        const uint32_t slot = row + r;
                        if (slot < t.slots) {
                            DataCopy(kvBf[static_cast<uint64_t>(slot) * KV_WIDTH], cacheBf16[r * KV_WIDTH], KV_WIDTH);
                            DataCopy(krBf[static_cast<uint64_t>(slot) * ROPE_WIDTH], krSrc[r * ROPE_WIDTH], ROPE_WIDTH);
                        }
                    }
                }
            }
        }

        outQueue.FreeTensor(outStorage);
        if constexpr (COPY_KR_DIRECT && !APPLY_KR_ROPE) {
            krCopyQueue.FreeTensor(krCopyOut);
        }
    }

    MlaPrologSerialNormFusedTilingData t;
    TPipe pipe;
    TQue<TPosition::VECIN, DOUBLE_BUFFER_NUM> inputQueue;
    TQue<TPosition::VECIN, DOUBLE_BUFFER_NUM> indexQueue;
    TQue<TPosition::VECIN, DOUBLE_BUFFER_NUM> ropeInQueue;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, DOUBLE_BUFFER_NUM> krCopyQueue;
    TQue<TPosition::VECOUT, DOUBLE_BUFFER_NUM> outQueue;
    TBuf<TPosition::VECCALC> qF32Buf, kvF32Buf, workBuf, halfBuf, gammaQF32Buf, gammaKvF32Buf, smallBuf;

    LocalTensor<float> qF32, kvF32, workQ, workKv, gammaQF32, gammaKvF32;
    LocalTensor<int32_t> i32Q, i32Kv;
    LocalTensor<half> halfQ, halfKv;
    LocalTensor<float> redQ, redKv, rstdBuf, qSum, kvSum, brcbRstd;
    LocalTensor<float> qMax, qSafeMax, qInv, brcbQInv;
    LocalTensor<float> kvMax, kvClipMax, kvNegClipMax, kvScale, kvSafeScale, kvInvScale;
    LocalTensor<float> brcbKvInv, brcbKvPosClip, brcbKvNegClip, alignedScales, onesBuf, const127Buf;
    LocalTensor<uint8_t> cmpMask;
    LocalTensor<uint32_t> kvScaleGatherOffset;

    GlobalTensor<bfloat16_t> xGm, gammaQGm, gammaKvGm, sinGm, cosGm, normalizedGm, kvBf, krBf;
    GlobalTensor<int8_t> quantizedGm, kvByte;
    GlobalTensor<float> clipGm, smoothGm, quantScaleGm;
    GlobalTensor<int64_t> indexGm;

    float clipAlpha;
    bool doClip;
};

template <bool QUANT, bool KV_INT8, bool ROPE, bool HAS_CACHE, bool PAGED, bool HAS_CLIP>
__aicore__ inline void RunFusedNorm(
    GM_ADDR x, GM_ADDR gamma_q, GM_ADDR gamma_kv, GM_ADDR sin, GM_ADDR cos, GM_ADDR index, GM_ADDR clip_alpha,
    GM_ADDR smooth_scales, GM_ADDR kv_cache, GM_ADDR kr_cache, GM_ADDR normalized, GM_ADDR quantized,
    GM_ADDR quant_scale, GM_ADDR kv_cache_out, GM_ADDR kr_cache_out,
    const MlaPrologSerialNormFusedTilingData& tilingData)
{
    KernelMlaPrologNorm<QUANT, KV_INT8, ROPE, HAS_CACHE, PAGED, HAS_CLIP> op;
    op.Init(x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache, normalized,
            quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    op.Process();
}
} // namespace

extern "C" __global__ __aicore__ void mla_prolog_norm(
    GM_ADDR x, GM_ADDR gamma_q, GM_ADDR gamma_kv, GM_ADDR sin, GM_ADDR cos, GM_ADDR index, GM_ADDR clip_alpha,
    GM_ADDR smooth_scales, GM_ADDR kv_cache, GM_ADDR kr_cache, GM_ADDR normalized, GM_ADDR quantized, GM_ADDR quant_scale,
    GM_ADDR kv_cache_out, GM_ADDR kr_cache_out, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MlaPrologSerialNormFusedTilingData);
    REGISTER_TILING_FOR_TILINGKEY("(TILING_KEY_VAR == 1)", MlaPrologNormBf16TilingData);
    if (TILING_KEY_IS(MLA_NORM_TK_BF16_SMALL)) {
        GET_TILING_DATA_WITH_STRUCT(MlaPrologNormBf16TilingData, bf16Tiling, tiling);
        TPipe pipe;
        mla_prolog_bf16::KernelMlaPrologNormBf16 op;
        op.Init(x, gamma_q, gamma_kv, sin, cos, index, kv_cache, kr_cache, normalized, &bf16Tiling, &pipe);
        op.Process();
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(MlaPrologSerialNormFusedTilingData, tilingData, tiling);
    if (TILING_KEY_IS(MLA_NORM_TK_QUANT_KV_INT8_PAGED_CLIP)) {
        RunFusedNorm<true, true, false, true, true, true>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_QUANT_KV_INT8_PAGED_NOCLIP)) {
        RunFusedNorm<true, true, false, true, true, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_QUANT_KV_INT8_CONTIG_CLIP)) {
        RunFusedNorm<true, true, false, true, false, true>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_QUANT_KV_INT8_CONTIG_NOCLIP)) {
        RunFusedNorm<true, true, false, true, false, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_QUANT_KV_BF16_PAGED)) {
        RunFusedNorm<true, false, false, true, true, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_QUANT_KV_BF16_CONTIG)) {
        RunFusedNorm<true, false, false, true, false, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_BF16_NOROPE_PAGED)) {
        RunFusedNorm<false, false, false, true, true, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_BF16_NOROPE_CONTIG)) {
        RunFusedNorm<false, false, false, true, false, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_BF16_ROPE_PAGED)) {
        RunFusedNorm<false, false, true, true, true, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_BF16_ROPE_CONTIG)) {
        RunFusedNorm<false, false, true, true, false, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_QUANT_NOCACHE)) {
        RunFusedNorm<true, false, false, false, false, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    } else if (TILING_KEY_IS(MLA_NORM_TK_BF16_NOCACHE)) {
        RunFusedNorm<false, false, false, false, false, false>(
            x, gamma_q, gamma_kv, sin, cos, index, clip_alpha, smooth_scales, kv_cache, kr_cache,
            normalized, quantized, quant_scale, kv_cache_out, kr_cache_out, tilingData);
    }
}
