// SPDX-License-Identifier: Apache-2.0
/*!
 * \file matmul_swiglu.h
 * \brief Fused Matmul(gate_up) + SwiGLU epilogue (Ascend 950 / dav-3510, CV).
 *
 * Y = silu(X @ gateW^T) * (X @ upW^T).  X:[M,K], W:[N,K] (gate;up tile-interleaved,
 * N = 2*N_OUT).  fp32 CO1 accum, fp32 SwiGLU in UB, single fp32->bf16 Cast at Y exit.
 * SCENARIO 2 form: L0C -> xUB direct via dualDstCtl=0b01 (M-split across the 2 AIV).
 * Down projection is a SEPARATE aclnn MatMul by the caller (NOT fused here).
 *
 * Weight input supports both ND [N,K] (runtime ND2NZ) and K-outer FRACTAL_NZ
 * [K/16, N/16, 16, 16] (contiguous 8KB fractal bursts directly into K-outer L1 B1,
 * avoiding the runtime ND2NZ conversion that made decode bandwidth-bound).
 *
 * M tile height adapts to the valid rows of each mBlock (minimum kMinAlignedM=32,
 * aligned to 16) so small-M / decode avoids wasted 256-row MMA compute. For
 * dualDstCtl=0b01 (SPLIT_M) Fixpipe, srcStride MUST track mSize (CeilAlign(mSize,16));
 * keeping the fixed kBaseN=256 L0C pitch when mSize<256 deadlocks the AIC<->AIV
 * cross-core handshake. Valid rows are selected at WriteY so arbitrary M works.
 * The ND weight path uses runtime ND2NZ; the K-outer FRACTAL_NZ path copies
 * contiguous 16-fractal bands (srcStride=dstStride=0) directly into K-outer L1 B1.
 */

#ifndef MATMUL_SWIGLU_KERNEL_H_
#define MATMUL_SWIGLU_KERNEL_H_

#include "kernel_operator.h"
#include "utils/std/cmath.h"

#include "matmul_swiglu_tiling.h"

namespace kernels {
using namespace AscendC;

// Compile-time tile geometry (fixed for this port). Runtime dims (M/K/N/singleCore*)
// come from the tiling struct; see MatmulSwigluTilingData.
constexpr uint32_t kBaseM = 256;
constexpr uint32_t kBaseN = 256;
constexpr uint32_t kBaseK = 64;
constexpr uint32_t kStepKa = 2;
constexpr uint32_t kStepKb = 2;
constexpr uint32_t kCubeBlock = 16;
constexpr uint32_t kHalf = kBaseN / 2;  // 128: gate/up split inside one baseN tile
// Minimum M tile height (2 M-fractals = 32). Smaller ma (<32) regresses badly on
// dav-3510, so clamp to 32; paired with fp.srcStride = ma this avoids the deadlock.
constexpr uint32_t kMinAlignedM = 2 * kCubeBlock;

// L0C -> UB Fixpipe: ROW_MAJOR, isFixPixelMerge=true (UB-direct path).
constexpr FixpipeConfig kCfgRowMajorUb = {CO2Layout::ROW_MAJOR, true};

template <typename T>
class KernelMmadSwiglu {
public:
    using inT = T;
    using outT = T;

    __aicore__ inline KernelMmadSwiglu() {}

    __aicore__ inline void Init(GM_ADDR xMatrix, GM_ADDR wMatrix, GM_ADDR yMatrix,
                                const MatmulSwigluTilingData* tiling)
    {
        M_ = tiling->M;
        K_ = tiling->K;
        N_ = tiling->N;
        N_OUT_ = N_ / 2;
        singleCoreM_ = tiling->singleCoreM;
        singleCoreK_ = tiling->singleCoreK;
        singleCoreN_ = tiling->singleCoreN;
        weightNz_ = (tiling->weightNz != 0u);

        xGMOri_.SetGlobalBuffer((__gm__ inT*)xMatrix);
        wGMOri_.SetGlobalBuffer((__gm__ inT*)wMatrix);
        yGMOri_.SetGlobalBuffer((__gm__ outT*)yMatrix);

        // AIV-side UB (single-buffered per AIV, manual offsets).
        xUB_ = LocalTensor<float>(TPosition::VECCALC, 0, kBaseM / 2 * kBaseN);
        swiUB_ = LocalTensor<float>(TPosition::VECCALC, kSwiUBAddr, kBaseM / 2 * kHalf);
        tmpUB_ = LocalTensor<float>(TPosition::VECCALC, kTmpUBAddr, kHalf);
        outUB_ = LocalTensor<outT>(TPosition::VECCALC, kOutUBAddr, kBaseM / 2 * kHalf);
    }

    __aicore__ inline void Process()
    {
        InitComputeParams();

        uint32_t a1PingpongSize = kBaseM * kBaseK * kStepKa;
        uint32_t b1PingpongSize = kBaseK * kBaseN * kStepKb;
        uint32_t a2PingpongSize = kBaseM * kBaseK;
        uint32_t b2PingpongSize = kBaseK * kBaseN;
        uint32_t a1TotalBytes = 2 * a1PingpongSize * sizeof(inT);
        uint32_t a2Bytes = a2PingpongSize * sizeof(inT);
        uint32_t b2Bytes = b2PingpongSize * sizeof(inT);

        // A-resident: full A NZ tile [ma0, K] lives at A1[0, aResElems), loaded
        // once (interleaved with B in K-loop on the first nBlock) and reused by
        // all subsequent nBlocks. B1 ping-pong starts right after it.
        uint32_t aResElems = kMinAlignedM * K_;
        uint32_t b1BaseBytes = aResident_ ? (aResElems * sizeof(inT)) : a1TotalBytes;
        LocalTensor<inT> a1Resident(TPosition::A1, 0, aResElems);
        LocalTensor<inT> a1LocalPing(TPosition::A1, 0, a1PingpongSize);
        LocalTensor<inT> a1LocalPong(TPosition::A1, a1PingpongSize * sizeof(inT), a1PingpongSize);
        LocalTensor<inT> a2LocalPing(TPosition::A2, 0, a2PingpongSize);
        LocalTensor<inT> a2LocalPong(TPosition::A2, a2Bytes, a2PingpongSize);

        LocalTensor<inT> b1LocalPing(TPosition::B1, b1BaseBytes, b1PingpongSize);
        LocalTensor<inT> b1LocalPong(TPosition::B1, b1BaseBytes + b1PingpongSize * sizeof(inT), b1PingpongSize);
        LocalTensor<inT> b2LocalPing(TPosition::B2, 0, b2PingpongSize);
        LocalTensor<inT> b2LocalPong(TPosition::B2, b2Bytes, b2PingpongSize);
        LocalTensor<float> cLocal(TPosition::CO1, 0, kBaseM * kBaseN);

        if ASCEND_IS_AIC {
            InitAicSyncFlags();
        }

        for (uint32_t nBlockIdx = 0; nBlockIdx < nLoopCount_; nBlockIdx++) {
            for (uint32_t mBlockIdx = 0; mBlockIdx < mLoopCount_; mBlockIdx++) {
                if ASCEND_IS_AIC {
                    ProcessLoopAic(a1LocalPing, a1LocalPong, a1Resident, a2LocalPing, a2LocalPong,
                        b1LocalPing, b1LocalPong, b2LocalPing, b2LocalPong, cLocal, mBlockIdx, nBlockIdx);
                }
                if ASCEND_IS_AIV {
                    SwigluFromUB(mBlockIdx, nBlockIdx);
                }
            }
        }

        if ASCEND_IS_AIC {
            WaitAicSyncFlags();
        }
    }

private:
    __aicore__ inline void InitAicSyncFlags()
    {
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
    }

    __aicore__ inline void WaitAicSyncFlags()
    {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
    }

    __aicore__ inline void ProcessLoopAic(
        LocalTensor<inT>& a1LocalPing, LocalTensor<inT>& a1LocalPong, LocalTensor<inT>& a1Resident,
        LocalTensor<inT>& a2LocalPing, LocalTensor<inT>& a2LocalPong,
        LocalTensor<inT>& b1LocalPing, LocalTensor<inT>& b1LocalPong,
        LocalTensor<inT>& b2LocalPing, LocalTensor<inT>& b2LocalPong,
        LocalTensor<float>& cLocal, uint32_t mBlockIdx, uint32_t nBlockIdx)
    {
        uint32_t a1NextKChunkIdx = 0;
        uint32_t b1NextKChunkIdx = 0;
        uint8_t a1CopyInIdx = 0;
        uint8_t b1CopyInIdx = 0;

        bool loadAHere = (!aResident_) || (nBlockIdx == 0);
        if (loadAHere) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            if (aResident_) {
                uint32_t ma = AlignedM(mBlockIdx);
                DataCopyInA(a1Resident[a1NextKChunkIdx * kBaseK * ma], a1NextKChunkIdx, mBlockIdx, ma, CurM(mBlockIdx));
            } else {
                DataCopyInA(a1LocalPing, a1NextKChunkIdx, mBlockIdx);
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            a1NextKChunkIdx += kStepKa;
            a1CopyInIdx ^= 1;
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        DataCopyInB(b1LocalPing, b1NextKChunkIdx, nBlockIdx);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        b1NextKChunkIdx += kStepKb;
        b1CopyInIdx ^= 1;

        for (uint32_t kBlockIdx = 0; kBlockIdx < kLoopCount_; kBlockIdx++) {
            uint32_t a1ReadIdx = (kBlockIdx / kStepKa) % 2;
            uint32_t b1ReadIdx = (kBlockIdx / kStepKb) % 2;
            uint32_t kOffsetInChunkA = kBlockIdx % kStepKa;
            uint32_t kOffsetInChunkB = kBlockIdx % kStepKb;

            LocalTensor<inT> a1ReadBuf = (a1ReadIdx == 0) ? a1LocalPing : a1LocalPong;
            LocalTensor<inT> b1ReadBuf = (b1ReadIdx == 0) ? b1LocalPing : b1LocalPong;

            LocalTensor<inT> a2Local = (mte1DBFlag_ == 0) ? a2LocalPing : a2LocalPong;
            LocalTensor<inT> b2Local = (mte1DBFlag_ == 0) ? b2LocalPing : b2LocalPong;

            WaitFlag<HardEvent::M_MTE1>(mte1DBFlag_);

            if (loadAHere && (kOffsetInChunkA == 0)) {
                WaitFlag<HardEvent::MTE2_MTE1>((a1ReadIdx == 0) ? EVENT_ID0 : EVENT_ID1);
            }
            if (kOffsetInChunkB == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>((b1ReadIdx == 0) ? EVENT_ID2 : EVENT_ID3);
            }

            if (aResident_) {
                uint32_t ma = AlignedM(mBlockIdx);
                DataLoadARes(a1Resident, a2Local, ma, kBlockIdx * kBaseK * ma);
            } else {
                DataLoadA(a1ReadBuf, a2Local, mBlockIdx, kOffsetInChunkA);
            }
            DataLoadB(b1ReadBuf, b2Local, nBlockIdx, kOffsetInChunkB);

            if (loadAHere && ((kOffsetInChunkA + 1) == kStepKa)) {
                SetFlag<HardEvent::MTE1_MTE2>((a1ReadIdx == 0) ? EVENT_ID0 : EVENT_ID1);
            }
            if ((kOffsetInChunkB + 1) == kStepKb) {
                SetFlag<HardEvent::MTE1_MTE2>((b1ReadIdx == 0) ? EVENT_ID2 : EVENT_ID3);
            }

            Compute(cLocal, a2Local, b2Local, kBlockIdx, mBlockIdx, nBlockIdx);

            if (((kBlockIdx == 0) || ((kOffsetInChunkB + 1) == kStepKb)) && b1NextKChunkIdx < kLoopCount_) {
                LocalTensor<inT> b1WriteBuf = (b1CopyInIdx == 0) ? b1LocalPing : b1LocalPong;
                WaitFlag<HardEvent::MTE1_MTE2>((b1CopyInIdx == 0) ? EVENT_ID2 : EVENT_ID3);
                DataCopyInB(b1WriteBuf, b1NextKChunkIdx, nBlockIdx);
                SetFlag<HardEvent::MTE2_MTE1>((b1CopyInIdx == 0) ? EVENT_ID2 : EVENT_ID3);
                b1NextKChunkIdx += kStepKb;
                b1CopyInIdx ^= 1;
            }
            if (loadAHere && (((kBlockIdx == 0) || ((kOffsetInChunkA + 1) == kStepKa)) &&
                              a1NextKChunkIdx < kLoopCount_)) {
                LocalTensor<inT> a1WriteBuf = (a1CopyInIdx == 0) ? a1LocalPing : a1LocalPong;
                WaitFlag<HardEvent::MTE1_MTE2>((a1CopyInIdx == 0) ? EVENT_ID0 : EVENT_ID1);
                if (aResident_) {
                    uint32_t ma = AlignedM(mBlockIdx);
                    DataCopyInA(a1Resident[a1NextKChunkIdx * kBaseK * ma], a1NextKChunkIdx, mBlockIdx,
                                ma, CurM(mBlockIdx));
                } else {
                    DataCopyInA(a1WriteBuf, a1NextKChunkIdx, mBlockIdx);
                }
                SetFlag<HardEvent::MTE2_MTE1>((a1CopyInIdx == 0) ? EVENT_ID0 : EVENT_ID1);
                a1NextKChunkIdx += kStepKa;
                a1CopyInIdx ^= 1;
            }
        }

        CopyOutAic(cLocal, mBlockIdx, nBlockIdx);
    }

    // SwiGLU on one tile already resident in xUB_ ([each, baseN], fp32):
    //   gate cols [0, bw2), up cols [bw2, baseN);  out[c] = silu(gate[c]) * up[c].
    // Rows are independent; a single PIPE_V barrier before the cross-core release
    // suffices (no per-row barrier needed).
    __aicore__ inline void SwigluCompute(uint32_t rows, uint32_t curN)
    {
        uint32_t bw2 = curN / 2;
        for (uint32_t r = 0; r < rows; ++r) {
            LocalTensor<float> g = xUB_[r * kBaseN];
            LocalTensor<float> u = xUB_[r * kBaseN + bw2];
            LocalTensor<float> d = swiUB_[r * bw2];
            Neg(tmpUB_, g, bw2);
            Exp(tmpUB_, tmpUB_, bw2);
            Adds(tmpUB_, tmpUB_, (float)1.0, bw2);
            Div(d, g, tmpUB_, bw2);  // silu(gate)
            Mul(d, d, u, bw2);       // silu(gate) * up
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void InitComputeParams()
    {
        uint32_t mIter = Std::ceil_division(M_, singleCoreM_);
        uint32_t logicCoreId;
        if ASCEND_IS_AIC {
            logicCoreId = GetBlockIdx();
        } else {
            logicCoreId = GetBlockIdx() / 2;  // KERNEL_TYPE_MIX_AIC_1_2
        }
        uint32_t mIterIdx = logicCoreId % mIter;
        uint32_t nIterIdx = logicCoreId / mIter;
        nIterIdx_ = nIterIdx;

        uint64_t gmOffsetA = (uint64_t)mIterIdx * singleCoreM_ * K_;
        // ND: weight[N,K] row-major, core N-slice starts at element nIterIdx*singleCoreN*K.
        // NZ: canonical FRACTAL_NZ is row-fractal-major; core first row-fractal is
        // (nIterIdx*singleCoreN/16) and each row-fractal spans (K/16)*256 elements.
        uint64_t gmOffsetB;
        if (weightNz_) {
            uint64_t fr0 = (uint64_t)nIterIdx * singleCoreN_ / kCubeBlock;
            gmOffsetB = fr0 * (K_ / kCubeBlock) * (kCubeBlock * kCubeBlock);
        } else {
            gmOffsetB = (uint64_t)nIterIdx * K_ * singleCoreN_;
        }
        uint64_t gmOffsetY = (uint64_t)mIterIdx * singleCoreM_ * N_OUT_ +
                             (uint64_t)nIterIdx * (singleCoreN_ / 2);
        xGM_ = xGMOri_[gmOffsetA];
        wGM_ = wGMOri_[gmOffsetB];
        yGM_ = yGMOri_[gmOffsetY];

        actualSingleCoreM_ = M_ - mIterIdx * singleCoreM_;
        actualSingleCoreM_ =
            actualSingleCoreM_ < singleCoreM_ ? actualSingleCoreM_ : singleCoreM_;
        actualSingleCoreN_ = N_ - nIterIdx * singleCoreN_;
        actualSingleCoreN_ =
            actualSingleCoreN_ < singleCoreN_ ? actualSingleCoreN_ : singleCoreN_;

        kLoopCount_ = Std::ceil_division(singleCoreK_, kBaseK);
        mLoopCount_ = Std::ceil_division(actualSingleCoreM_, kBaseM);
        nLoopCount_ = Std::ceil_division(actualSingleCoreN_, kBaseN);

        baseMCount_ = actualSingleCoreM_ / kBaseM;
        tailM_ = actualSingleCoreM_ % kBaseM;
        tailMAlign_ = Std::ceil_division(tailM_, kCubeBlock) * kCubeBlock;

        baseNCount_ = actualSingleCoreN_ / kBaseN;
        tailN_ = actualSingleCoreN_ % kBaseN;
        tailNAlign_ = Std::ceil_division(tailN_, kCubeBlock) * kCubeBlock;

        // Small-M A-resident fast path: A NZ tile (ma0*K) + B1 ping-pong (128KB)
        // fits in L1. Load A once (interleaved with B on first nBlock) and reuse
        // across all nBlocks, removing per-nBlock A ND2NZ re-reads that dominate
        // MTE2 at M<=32. mA layout is K-outer NZ (dstNzC0Stride=ma).
        uint64_t aNzBytes = static_cast<uint64_t>(kMinAlignedM) * K_ * sizeof(inT);
        aResident_ = (mLoopCount_ == 1) && (actualSingleCoreM_ <= kMinAlignedM) && (aNzBytes <= 256u * 1024u);
    }

    // Row count (unaligned, valid rows) and aligned tile height of the mBlock.
    // Adaptive M tile (min 32, aligned to 16) keeps small-M / decode bandwidth-bound
    // instead of wasting 256-row MMA. Fixpipe srcStride tracks ma (see CopyOutAic).
    __aicore__ inline uint32_t CurM(uint32_t mBlockIdx) const
    {
        return (mBlockIdx != baseMCount_) ? kBaseM : tailM_;
    }
    __aicore__ inline uint32_t AlignedM(uint32_t mBlockIdx) const
    {
        uint32_t curM = CurM(mBlockIdx);
        if (curM == kBaseM) {
            return kBaseM;
        }
        uint32_t ma = Std::ceil_division(curM, kCubeBlock) * kCubeBlock;
        return (ma < kMinAlignedM) ? kMinAlignedM : ma;
    }

    __aicore__ inline void DataCopyInA(LocalTensor<inT> a1Local, uint32_t kChunkIdx, uint32_t mBlockIdx)
    {
        DataCopyInA(a1Local, kChunkIdx, mBlockIdx, AlignedM(mBlockIdx), CurM(mBlockIdx));
    }

    __aicore__ inline void DataCopyInA(LocalTensor<inT> a1Local, uint32_t kChunkIdx, uint32_t mBlockIdx,
                                       uint32_t ma, uint32_t curM)
    {
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = curM;
        nd2nzParams.dValue = kBaseK * kStepKa;
        nd2nzParams.srcNdMatrixStride = 0;
        nd2nzParams.srcDValue = K_;
        nd2nzParams.dstNzC0Stride = ma;
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 0;
        DataCopy(a1Local, xGM_[kChunkIdx * kBaseK + mBlockIdx * K_ * kBaseM], nd2nzParams);
    }

    __aicore__ inline void DataCopyInB(LocalTensor<inT> b1Local, uint32_t kChunkIdx, uint32_t nBlockIdx)
    {
        uint32_t curN = (nBlockIdx != baseNCount_) ? kBaseN : tailN_;
        if (weightNz_) {
            // K-outer FRACTAL_NZ [K/16, N/16, 16, 16] weight contract: K-fractal
            // outer, N-fractal inner, row-major inside each 16x16 fractal. This
            // matches the B1 K-outer layout that DataLoadB expects, so for each
            // of the rd=8 K-fractals one contiguous 8KB band (rn=16 N-fractals)
            // is copied straight into B1 with srcStride=dstStride=0. 8 MTE2
            // commands / 64KB tile, zero ND2NZ conversion and zero large-stride
            // gather (unlike canonical [N/16, K/16, 16, 16] NZ).
            constexpr uint32_t fSz = kCubeBlock * kCubeBlock;  // 256 elems / fractal
            constexpr uint32_t blk = (fSz * sizeof(inT)) / 32; // 16 (512B in 32B units)
            uint32_t rn = kBaseN / kCubeBlock;                 // 16 N-fractals per tile
            uint32_t rd = (kBaseK * kStepKb) / kCubeBlock;     // 8 K-fractals per tile
            uint32_t gnf = N_ / kCubeBlock;                    // global N-fractals
            uint32_t rowBand0 = nIterIdx_ * (singleCoreN_ / kCubeBlock) + nBlockIdx * rn;
            uint32_t fc0 = kChunkIdx * (kBaseK / kCubeBlock);
            // K-outer NZ weight contract: [K/16, N/16, 16, 16] (K-fractal outer,
            // N-fractal inner, row-major inside each 16x16 fractal). For one K-fractal
            // layer, the rn=16 N-fractals of this tile are CONTIGUOUS in GM (8KB), so
            // srcStride=0 and dstStride=0: 8 contiguous 8KB DataCopy bursts fill B1
            // directly, zero ND2NZ conversion and zero large-stride gather.
            DataCopyParams d;
            d.blockCount = rn;
            d.blockLen = blk;
            d.srcStride = 0;
            d.dstStride = 0;
            for (uint32_t fk = 0; fk < rd; ++fk) {
                uint64_t src = ((uint64_t)(fc0 + fk) * gnf + rowBand0) * fSz;
                DataCopy(b1Local[fk * rn * fSz], wGMOri_[src], d);
            }
            return;
        }
        Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = curN;
        nd2nzParams.dValue = kBaseK * kStepKb;
        nd2nzParams.srcNdMatrixStride = 0;
        nd2nzParams.srcDValue = K_;
        nd2nzParams.dstNzC0Stride = kBaseN;
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 0;
        DataCopy(b1Local, wGM_[kChunkIdx * kBaseK + nBlockIdx * kBaseN * K_], nd2nzParams);
    }

    __aicore__ inline void DataLoadA(
        LocalTensor<inT> a1Local, LocalTensor<inT> a2Local, uint32_t mBlockIdx, uint32_t kOffsetInChunkA)
    {
        uint32_t ma = AlignedM(mBlockIdx);
        uint32_t srcAddr = kOffsetInChunkA * kBaseK * ma;
        uint32_t maFrac = Std::ceil_division(ma, kCubeBlock);
        LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = 0;
        loadDataParams.kStartPosition = 0;
        loadDataParams.mStep = maFrac;
        loadDataParams.kStep = Std::ceil_division(kBaseK, kCubeBlock);
        loadDataParams.srcStride = maFrac;  // L1 A1 C0 pitch = ma/16
        loadDataParams.dstStride = maFrac;  // L0A dense pitch = ma/16
        loadDataParams.sid = 0;
        loadDataParams.ifTranspose = false;
        LoadData(a2Local, a1Local[srcAddr], loadDataParams);
    }

    __aicore__ inline void DataLoadARes(
        LocalTensor<inT> a1Local, LocalTensor<inT> a2Local, uint32_t ma, uint32_t srcAddr)
    {
        uint32_t maFrac = Std::ceil_division(ma, kCubeBlock);
        LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = 0;
        loadDataParams.kStartPosition = 0;
        loadDataParams.mStep = maFrac;
        loadDataParams.kStep = Std::ceil_division(kBaseK, kCubeBlock);
        loadDataParams.srcStride = maFrac;
        loadDataParams.dstStride = maFrac;
        loadDataParams.sid = 0;
        loadDataParams.ifTranspose = false;
        LoadData(a2Local, a1Local[srcAddr], loadDataParams);
    }

    __aicore__ inline void DataLoadB(
        LocalTensor<inT> b1Local, LocalTensor<inT> b2Local, uint32_t nBlockIdx, uint32_t kOffsetInChunkB)
    {
        uint32_t srcAddr = kOffsetInChunkB * kBaseK * kBaseN;
        uint32_t curNAlign = (nBlockIdx != baseNCount_) ? kBaseN : tailNAlign_;
        LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = 0;
        loadDataParams.kStartPosition = 0;
        loadDataParams.mStep = Std::ceil_division(curNAlign, kCubeBlock);
        loadDataParams.kStep = Std::ceil_division(kBaseK * sizeof(inT), 32);
        loadDataParams.srcStride = Std::ceil_division(kBaseN, kCubeBlock);
        loadDataParams.dstStride = Std::ceil_division(curNAlign, kCubeBlock);
        loadDataParams.ifTranspose = false;
        LoadData(b2Local, b1Local[srcAddr], loadDataParams);
    }

    __aicore__ inline void Compute(
        LocalTensor<float> cLocal, LocalTensor<inT> a2Local, LocalTensor<inT> b2Local,
        uint32_t kBlockIdx, uint32_t mBlockIdx, uint32_t nBlockIdx)
    {
        SetFlag<HardEvent::MTE1_M>(mte1DBFlag_);
        WaitFlag<HardEvent::MTE1_M>(mte1DBFlag_);
        uint32_t curN = (nBlockIdx != baseNCount_) ? kBaseN : tailN_;
        MmadParams mmadParams;
        mmadParams.m = AlignedM(mBlockIdx);
        mmadParams.n = curN;
        mmadParams.k = kBaseK;
        mmadParams.cmatrixInitVal = (kBlockIdx == 0);
        mmadParams.unitFlag = (kBlockIdx != kLoopCount_ - 1) ? 2 : 3;
        Mmad(cLocal, a2Local, b2Local, mmadParams);
        SetFlag<HardEvent::M_MTE1>(mte1DBFlag_);
        mte1DBFlag_ ^= 1;
    }

    // UB direct: L0C -> xUB, split by M across the 2 AIV (dualDstCtl=0b01).
    // xUB is single-buffered per AIV: wait until both AIVs consumed the previous
    // tile (0x9) before re-fixpiping (skip the very first tile).
    __aicore__ inline void CopyOutAic(LocalTensor<float> cLocal, uint32_t mBlockIdx, uint32_t nBlockIdx)
    {
        uint32_t curN = (nBlockIdx != baseNCount_) ? kBaseN : tailN_;
        uint32_t ma = AlignedM(mBlockIdx);

        if (fixIter_ > 0) {
            CrossCoreWaitFlag<0x2>(0x9);
        }
        // SPLIT_M: hardware splits mSize rows evenly across the 2 AIVs, writing
        // mSize/2 rows to each AIV's own xUB at offset 0 (AIV0 <- L0C rows
        // [0,ma/2), AIV1 <- rows [ma/2,ma)).  srcStride = L0C physical N pitch.
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp;
        fp.mSize = ma;
        fp.nSize = curN;
        // srcStride = CeilAlign(mSize,16) (the L0C M-row pitch), NOT fixed kBaseN:
        // a stale 256 pitch with mSize<256 deadlocks the cross-core handshake.
        fp.srcStride = ma;
        fp.dstStride = curN;
        fp.dualDstCtl = 1;
        fp.unitFlag = 3;
        Fixpipe<float, float, kCfgRowMajorUb>(xUB_, cLocal, fp);
        fixIter_++;

        CrossCoreSetFlag<0x2, PIPE_FIX>(0x8);
    }

    __aicore__ inline void WriteY(uint32_t rows, uint32_t bw2, uint32_t yOffset)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = rows;
        copyParams.blockLen = bw2 * sizeof(outT);
        copyParams.srcStride = 0;
        copyParams.dstStride = (N_OUT_ - bw2) * sizeof(outT);
        Cast<outT, float>(outUB_, swiUB_, RoundMode::CAST_RINT, rows * bw2);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad<outT>(yGM_[yOffset], outUB_, copyParams);
    }

    __aicore__ inline void SwigluFromUB(uint32_t mBlockIdx, uint32_t nBlockIdx)
    {
        CrossCoreWaitFlag<0x2>(0x8);

        uint32_t curM = CurM(mBlockIdx);
        uint32_t curN = (nBlockIdx != baseNCount_) ? kBaseN : tailN_;
        uint32_t bw2 = curN / 2;
        uint32_t localSubIdx = GetSubBlockIdx() % 2;
        uint32_t ma = AlignedM(mBlockIdx);
        uint32_t each = ma / 2;
        uint32_t start = localSubIdx * each;
        uint32_t rowsHere = 0;
        if (curM > start) {
            rowsHere = (curM - start) < each ? (curM - start) : each;
        }

        if (rowsHere > 0) {
            SwigluCompute(rowsHere, curN);
        }

        // xUB_ fully consumed -> release for next AIC Fixpipe. Both AIVs post 0x9,
        // merged into a single cross-core event; AIC waits it exactly once.
        PipeBarrier<PIPE_V>();
        CrossCoreSetFlag<0x2, PIPE_V>(0x9);

        if (rowsHere == 0) {
            return;
        }
        uint32_t yOffset = mBlockIdx * kBaseM * N_OUT_ + nBlockIdx * (kBaseN / 2) +
                           start * N_OUT_;
        WriteY(rowsHere, bw2, yOffset);
    }

private:
    static constexpr uint32_t kSwiUBAddr = kBaseM / 2 * kBaseN * sizeof(float);
    static constexpr uint32_t kTmpUBAddr = kBaseM / 2 * (kBaseN + kHalf) * sizeof(float);
    static constexpr uint32_t kOutUBAddr = kTmpUBAddr + kHalf * sizeof(float);

    // runtime dims (from tiling)
    uint32_t M_ = 0;
    uint32_t K_ = 0;
    uint32_t N_ = 0;
    uint32_t N_OUT_ = 0;
    uint32_t singleCoreM_ = 0;
    uint32_t singleCoreK_ = 0;
    uint32_t singleCoreN_ = 0;
    bool weightNz_ = false;
    bool aResident_ = false;
    uint32_t nIterIdx_ = 0;

    // sliced global tensors for this core
    GlobalTensor<inT> xGM_;
    GlobalTensor<inT> wGM_;
    GlobalTensor<outT> yGM_;
    GlobalTensor<inT> xGMOri_;
    GlobalTensor<inT> wGMOri_;
    GlobalTensor<outT> yGMOri_;

    // AIV UB workspaces
    LocalTensor<float> xUB_;
    LocalTensor<float> swiUB_;
    LocalTensor<float> tmpUB_;
    LocalTensor<outT> outUB_;

    uint32_t actualSingleCoreM_ = 0;
    uint32_t actualSingleCoreN_ = 0;
    uint32_t mLoopCount_ = 0;
    uint32_t nLoopCount_ = 0;
    uint32_t kLoopCount_ = 0;
    uint32_t baseMCount_ = 0;
    uint32_t baseNCount_ = 0;
    uint32_t tailM_ = 0;
    uint32_t tailN_ = 0;
    uint32_t tailMAlign_ = 0;
    uint32_t tailNAlign_ = 0;
    uint8_t mte1DBFlag_ = 0;
    uint32_t fixIter_ = 0;
};

}  // namespace kernels

#endif  // MATMUL_SWIGLU_KERNEL_H_
