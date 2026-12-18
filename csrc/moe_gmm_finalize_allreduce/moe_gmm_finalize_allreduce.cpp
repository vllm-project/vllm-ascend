#include "kernel_operator.h"
#include "moe_gmm_finalize_config.h"

// Raw workspace layout for the three compute windows and ping-pong slots.
namespace MoeWindow {
using MoeGmmFinalize::kHidden;
using MoeGmmFinalize::kOwners;
using MoeGmmFinalize::kPayloadElems;
using MoeGmmFinalize::kTopK;
constexpr uint32_t kWindows = 3U;
constexpr uint32_t kMaxComputeWidth = 128U;
constexpr uint32_t kRawFlagBase = 1024U;
constexpr uint32_t kFlagStride = 16U;
constexpr uint32_t kSharedRawBase = 1152U;
__aicore__ inline constexpr uint32_t ComputeWidth(uint32_t window) {
    return window == 1U ? 128U : 64U;
}
__aicore__ inline constexpr uint32_t Column(uint32_t window, uint32_t owner) {
    return (window == 0U ? 0U : window == 1U ? 1536U : 4608U) +
        owner * ComputeWidth(window);
}
__aicore__ inline constexpr uint32_t RawOffset(uint32_t window) {
    return (window & 1U) * kPayloadElems;
}
__aicore__ inline constexpr uint32_t SharedRawOffset(uint32_t window) {
    return (window & 1U) * kPayloadElems + kSharedRawBase;
}
__aicore__ inline constexpr uint32_t RawFlagOffset(uint32_t index) {
    return kRawFlagBase + index * kFlagStride;
}
static_assert(kPayloadElems % 16U == 0U && kSharedRawBase % 16U == 0U,
              "raw slots and shared rows must be cache-line aligned");
static_assert(kTopK * kMaxComputeWidth <= kRawFlagBase,
              "raw payload must not overlap epoch flags");
static_assert(kSharedRawBase >= RawFlagOffset(7U) + kFlagStride,
              "shared row must not overlap consumed flags");
static_assert(kSharedRawBase + kMaxComputeWidth <= kPayloadElems,
              "shared row must fit each raw slot");
static_assert(Column(2U, kOwners - 1U) + ComputeWidth(2U) == kHidden,
              "three windows cover N6144 exactly");
}  // namespace MoeWindow

// Scalar epoch synchronization between the paired AIC and even AIV.
namespace MoeWindow {
__aicore__ inline void CleanCacheLine(__gm__ int32_t *address) {
    AscendC::GlobalTensor<uint8_t> global;
    global.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(address));
    // Preserve the cache operation around repeated scalar flag accesses.
    __asm__ __volatile__("");
    AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(global);
    __asm__ __volatile__("");
}
__aicore__ inline int32_t Read(__gm__ int32_t *address) {
    CleanCacheLine(address);
    return *reinterpret_cast<__gm__ volatile int32_t *>(address);
}
__aicore__ inline void Publish(__gm__ int32_t *address, int32_t epoch) {
    *reinterpret_cast<__gm__ volatile int32_t *>(address) = epoch;
    CleanCacheLine(address);
}
__aicore__ inline void Wait(__gm__ int32_t *address, int32_t epoch) {
    while (Read(address) != epoch) {}
}
}  // namespace MoeWindow

// Symmetric arena layout for the two receive banks and butterfly rounds.
namespace UbButterfly {
using MoeGmmFinalize::kHidden;
using MoeGmmFinalize::kOwners;
constexpr uint32_t kRounds = 4U;
constexpr uint32_t kElems = kHidden / kOwners;
constexpr uint32_t kBf16Bytes = 2U;
constexpr uint32_t kFlagBytes = 64U;
constexpr uint32_t kReceiveBanks = 2U;
constexpr uint32_t kInboxBankBytes = kOwners * kRounds * kElems * kBf16Bytes;
constexpr uint32_t kReadyBankBytes = kOwners * kRounds * kFlagBytes;
constexpr uint32_t kReceiveBankBytes = kInboxBankBytes + kReadyBankBytes;
constexpr uint32_t kEnd = kReceiveBanks * kReceiveBankBytes;

// All byte offsets are relative to the symmetric arena start. Each
// inbox and ready flag has one writer: the corresponding XOR round peer.
// Both payload AND ready alternate banks. Ready still carries the full epoch.
__aicore__ inline constexpr uint32_t Bank(int32_t epoch) {
    return static_cast<uint32_t>(epoch) & 1U;
}
__aicore__ inline constexpr uint32_t InboxOffset(uint32_t bank, uint32_t owner, uint32_t round) {
    return bank * kReceiveBankBytes + (owner * kRounds + round) * kElems * kBf16Bytes;
}
__aicore__ inline constexpr uint32_t ReadyOffset(uint32_t bank, uint32_t owner, uint32_t round) {
    return bank * kReceiveBankBytes + kInboxBankBytes + (owner * kRounds + round) * kFlagBytes;
}
__aicore__ inline constexpr uint32_t PackedOffset(uint32_t window) {
    return window == 0U ? 0U : window == 1U ? 64U : 192U;
}
__aicore__ inline constexpr uint32_t Mask(uint32_t round) {
    return 8U >> round;
}
__aicore__ inline constexpr uint32_t Peer(uint32_t rank, uint32_t round) {
    return rank ^ Mask(round);
}

static_assert(kEnd == 110592U, "UB butterfly double-buffer layout");
static_assert(ReadyOffset(1U, kOwners - 1U, kRounds - 1U) + kFlagBytes == kEnd,
              "last ready line ends at the arena boundary");
static_assert(InboxOffset(0U, kOwners - 1U, kRounds - 1U) +
                  kElems * kBf16Bytes == kInboxBankBytes,
              "inboxes must not overlap ready lines");
static_assert(kReceiveBankBytes % kFlagBytes == 0U && kInboxBankBytes % kFlagBytes == 0U,
              "UB butterfly flags must occupy separate cache lines");
static_assert(PackedOffset(2U) + MoeWindow::ComputeWidth(2U) == kElems,
              "three windows form one N256 packet");
} // namespace UbButterfly

// BF16 butterfly exchange and final owner output stores.
namespace UbButterfly {
// One stream per arena; all ranks use identical, consecutive positive epochs
// and the same round peers. Before the first launch, all ranks must finish
// initializing the arena. Never clear receive banks during subsequent calls.
// Payload and ready use epoch&1. To send E+2 to a peer, we must have completed
// E+1, including receiving that peer's E+1 packet in the same round. The peer
// could send E+1 only after finishing E, so its old bank is no longer in use.
// Thus no open/credit handshake is needed. All ranks must drain before
// reinitializing the instance. The even AIV owns finalize and exchange.
struct Context {
    __gm__ const uint64_t *windows = nullptr;
    __gm__ uint8_t *arena = nullptr;
    __gm__ bfloat16_t *output = nullptr;
    uint32_t rank = 0U, owner = 0U;
    int32_t epoch = 0;
    __aicore__ inline uint32_t Bank() const { return UbButterfly::Bank(epoch); }
    __aicore__ inline __gm__ int32_t *ReadyFlag(uint32_t round) const {
        return reinterpret_cast<__gm__ int32_t *>(arena + ReadyOffset(Bank(), owner, round));
    }
    __aicore__ inline void Exchange(AscendC::TPipe &pipe,
        AscendC::LocalTensor<bfloat16_t> packed) const {
        AscendC::TBuf<AscendC::TPosition::VECCALC> recvBuffer, fpBuffer, signalBuffer;
        pipe.InitBuffer(recvBuffer, kElems * sizeof(bfloat16_t));
        pipe.InitBuffer(fpBuffer, 2U * kElems * sizeof(float));
        pipe.InitBuffer(signalBuffer, 32U);
        auto received = recvBuffer.Get<bfloat16_t>();
        auto left = fpBuffer.Get<float>();
        auto right = left[kElems];
        auto signal = signalBuffer.Get<int32_t>();
        for (uint32_t i = 0U; i < 8U; ++i) signal.SetValue(i, i == 0U ? epoch : 0);
        const auto vectorReady = pipe.AllocEventID<AscendC::HardEvent::V_MTE3>();
        const auto signalReady = pipe.AllocEventID<AscendC::HardEvent::S_MTE3>();
        const auto sent = pipe.AllocEventID<AscendC::HardEvent::MTE3_S>();
        const auto loaded = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
        const auto recvFree = pipe.AllocEventID<AscendC::HardEvent::V_MTE2>();
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(signalReady);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(signalReady);
        for (uint32_t round = 0U; round < kRounds; ++round) {
            const uint32_t peer = Peer(rank, round);
            AscendC::GlobalTensor<bfloat16_t> remote, inbox;
            auto *local = reinterpret_cast<__gm__ bfloat16_t *>(arena + InboxOffset(Bank(), owner, round));
            remote.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                windows[peer] + InboxOffset(Bank(), owner, round)), kElems);
            inbox.SetGlobalBuffer(local, kElems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vectorReady);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vectorReady);
            AscendC::DataCopy(remote, packed, kElems);
            // Source UB stays immutable until MTE3 completes. Ready must not
            // become visible before the payload, including across invocations.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(sent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(sent);
            AscendC::GlobalTensor<int32_t> notification;
            notification.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                windows[peer] + ReadyOffset(Bank(), owner, round)), 8U);
            AscendC::DataCopy(notification, signal, 8U);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(sent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(sent);
            MoeWindow::Wait(ReadyFlag(round), epoch);
            // Round 0 first fills received: there is no previous vector reader.
            // Retain the reuse fence in all subsequent rounds before the next receive.
            if (round != 0U) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(recvFree);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(recvFree);
            }
            AscendC::DataCopy(received, inbox, kElems);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(loaded);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(loaded);
            // Canonical lower-rank subgroup first; every node rounds to BF16.
            // Never retain a private FP32 residual while sending BF16 to peers.
            if ((rank & Mask(round)) == 0U) {
                AscendC::Cast(left, packed, AscendC::RoundMode::CAST_NONE, kElems);
                AscendC::Cast(right, received, AscendC::RoundMode::CAST_NONE, kElems);
            } else {
                AscendC::Cast(left, received, AscendC::RoundMode::CAST_NONE, kElems);
                AscendC::Cast(right, packed, AscendC::RoundMode::CAST_NONE, kElems);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(left, left, right, kElems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(packed, left, AscendC::RoundMode::CAST_RINT, kElems);
            AscendC::PipeBarrier<PIPE_V>();
        }
        {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(vectorReady);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(vectorReady);
            AscendC::GlobalTensor<bfloat16_t> out;
            out.SetGlobalBuffer(output, kHidden);
            for (uint32_t w = 0U; w < MoeWindow::kWindows; ++w)
                AscendC::DataCopy(out[MoeWindow::Column(w, owner)], packed[PackedOffset(w)],
                    MoeWindow::ComputeWidth(w));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(sent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(sent);
        }
        // No queued engine may retain a released UB.
        AscendC::PipeBarrier<PIPE_ALL>();
        pipe.ReleaseEventID<AscendC::HardEvent::V_MTE3>(vectorReady);
        pipe.ReleaseEventID<AscendC::HardEvent::S_MTE3>(signalReady);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(sent);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(loaded);
        pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(recvFree);
    }
};
} // namespace UbButterfly

// Fused routed/shared matmul and finalize on one AIC/even-AIV pair.
using namespace MoeGmmFinalize;
static_assert(kRingWordsPerGroup * sizeof(int64_t) ==
                  2U * kPayloadElems * sizeof(int32_t),
              "two raw slots must end at the next owner boundary");
static_assert(kArenaBytes == UbButterfly::kEnd, "receive banks must end at the arena boundary");

// One AIC produces three windows for one owner. Its even AIV finalizes the
// eight routed rows, combines the shared contribution, and reduces in UB.
class KernelMoeGmmFinalize {
public:
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR weight, GM_ADDR weightScale, GM_ADDR tokenScale,
        GM_ADDR topkWeights, GM_ADDR rowIndex,
        GM_ADDR workspace, GM_ADDR sharedOutput, GM_ADDR topkIds,
        float scale,
        GM_ADDR sharedX, GM_ADDR sharedWeight, GM_ADDR sharedScale, GM_ADDR sharedTokenScale,
        const UbButterfly::Context &communication) {
        logicalGroup = AscendC::GetBlockIdx();
        if ASCEND_IS_AIV { logicalGroup /= 2U; }
        workspaceAddr = workspace;
        xAddr = x;
        w2Addr = weight;
        topkIdsAddr = topkIds;
        routedScale = scale;
        sharedDown = sharedX != nullptr;
        sharedXAddr = sharedX;
        sharedWeightAddr = sharedWeight;
        exchange = communication;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x), kTopK * kKTp);
        w2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(weight), kExpertNum * kKTp * kHidden);
        w2ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weightScale), kExpertNum * kHidden);
        perTokenScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tokenScale), kTopK);
        expandedRowIdxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(rowIndex), kTopK);
        topkWeightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(topkWeights), kTopK);
        if (!sharedDown)
            sharedOutputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sharedOutput), kHidden);
        auto *workspaceWords = reinterpret_cast<__gm__ int64_t *>(workspace);
        inputStageGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(
            workspaceWords + kInputStageOffset), kZeroBytes);
        mmGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
            workspaceWords + kMmOffset + logicalGroup * kRingWordsPerGroup), 2U * kPayloadElems);
        if (sharedDown) {
            sharedScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(sharedScale), kHidden);
            sharedTokenScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(sharedTokenScale), 1U);
        }
    }

    __aicore__ inline void Process(int32_t epoch, bool cube) {
        // Routing-v2 provides eight unique IDs and its original-to-sorted map.
        AscendC::GlobalTensor<int32_t> ids;
        ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(topkIdsAddr), kTopK);
        for (uint32_t route = 0U; route < kTopK; ++route) {
            const uint32_t sorted = static_cast<uint32_t>(expandedRowIdxGm.GetValue(route));
            sortedRows[route] = sorted;
            activeBlockLedger[sorted] = static_cast<uint32_t>(ids.GetValue(route));
        }
        auto *raw = reinterpret_cast<__gm__ int32_t *>(
            reinterpret_cast<__gm__ int64_t *>(workspaceAddr) + kMmOffset +
            logicalGroup * kRingWordsPerGroup);
        if (cube) ProcessAic(epoch, raw);
        else ProcessAiv(epoch, raw);
    }

private:
    // AIC matmul: the K128 product uses four K32 MMADs.
    __aicore__ inline void InitAicLocal() {
        pipe.InitBuffer(aL1Buf, kA1Bytes);
        pipe.InitBuffer(bL1Buf, kB1Bytes);
        pipe.InitBuffer(aL0Buf, kL0ABytes);
        pipe.InitBuffer(bL0Buf, kL0BBytes);
        pipe.InitBuffer(cL0Buf, kL0CBytes);
        aL1 = aL1Buf.Get<int8_t>();
        bL1 = bL1Buf.Get<int8_t>();
        aL0 = aL0Buf.Get<int8_t>();
        bL0 = bL0Buf.Get<int8_t>();
        cL0 = cL0Buf.Get<int32_t>();
        // Local A1 has no defined contents at kernel entry.  The flag is
        // owner-local and never crosses an AIC or a kernel launch.
        a1Defined = false;
    }

    __aicore__ inline void PrimeAicEvents() {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kA1Event);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kB1EventBase);
        for (uint32_t slot = 0U; slot < kL0Slots; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(
                kAEventBase + slot);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(
                kBEventBase + slot);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(kFixEventBase);
    }

    __aicore__ inline void DrainAicEvents() {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kA1Event);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kB1EventBase);
        for (uint32_t slot = 0U; slot < kL0Slots; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(
                kAEventBase + slot);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(
                kBEventBase + slot);
        }
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(kFixEventBase);
    }

    __aicore__ inline void FillNd2Nz(
        AscendC::Nd2NzParams &params,
        uint32_t validM) const {
        params.ndNum = 1U;
        params.nValue = validM;
        params.dValue = kKTp;
        params.srcDValue = kKTp;
        params.dstNzC0Stride = kBaseM;
        params.dstNzNStride = 1U;
        params.srcNdMatrixStride = 0U;
        params.dstNzMatrixStride = 0U;
    }

    __aicore__ inline void LoadCompactA(uint32_t begin) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kA1Event);
        // Fixed-M16 MMAD may read a dirty suffix, but the first physical read
        // must be defined. Thereafter single-row Fixpipe/AIV never observes it.
        if (!a1Defined) {
            AscendC::Nd2NzParams zeroParams;
            FillNd2Nz(zeroParams, kBaseM);
            AscendC::DataCopy(aL1, inputStageGm, zeroParams);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        AscendC::Nd2NzParams compactParams;
        FillNd2Nz(compactParams, 1U);
        AscendC::DataCopy(
            aL1,
            xGm[static_cast<uint64_t>(begin) * kKTp],
            compactParams);
        a1Defined = true;
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(kA1Event);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(kA1Event);
    }

    __aicore__ inline void LoadA0(
        uint32_t kOffset,
        uint32_t dstOffset) {
        AscendC::LoadData3DParamsV2<int8_t> params;
        params.l1H = 1U;
        params.l1W = 16U;
        params.channelSize = kBaseK;
        params.mStartPt = 0;
        params.kStartPt = 0;
        params.mExtension = kBaseM;
        params.kExtension = kBaseK;
        AscendC::LoadData<int8_t>(
            aL0[dstOffset], aL1[kBaseM * kOffset], params);
    }

    template <uint32_t Width>
    __aicore__ inline void LoadWeight(
        uint32_t expert,
        uint32_t globalChunk) {
        static_assert(Width == 64U || Width == 128U,
                      "The compute windows use N64 or N128");
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kB1EventBase);
        const uint64_t offset = static_cast<uint64_t>(expert) * kKTp * kHidden +
            static_cast<uint64_t>(globalChunk) * kBaseN * kKTp;
        AscendC::DataCopy(bL1, w2Gm[offset], kKTp * Width);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(kB1EventBase);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(kB1EventBase);
    }

    template <uint32_t Width>
    __aicore__ inline void LoadWeightL0(
        uint32_t kOffset,
        uint32_t dstOffset) {
        AscendC::LoadData2dTransposeParams params;
        params.startIndex = 0U;
        params.repeatTimes = static_cast<uint16_t>(Width / kBaseN);
        params.srcStride = static_cast<uint16_t>(kKTp / kBaseK);
        params.dstGap = 1U;
        params.dstFracGap = 0U;
        AscendC::LoadDataWithTranspose(
            bL0[dstOffset],
            bL1[kOffset * kBaseN],
            params);
    }

    template <uint32_t Width>
    __aicore__ inline void StoreRaw(
        uint32_t slot,
        uint32_t segmentStart) {
        AscendC::FixpipeParamsV220 params(
            static_cast<uint16_t>(Width),
            static_cast<uint16_t>(1U),
            static_cast<uint16_t>(kBaseM),
            static_cast<uint32_t>(kFixpipeStride),
            false);
        params.quantPre = QuantMode_t::NoQuant;
        const uint32_t dst = slot * kPayloadElems + segmentStart;
        AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(
            mmGm[dst], cL0, params);
    }

    template <uint32_t Width>
    __aicore__ inline void ComputeSegment(
        uint32_t expert,
        uint32_t globalChunk,
        uint32_t slot,
        uint32_t segmentStart) {
        constexpr uint32_t cEvent = kFixEventBase;
        // Wait for the previous Fixpipe before reusing L0C.
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cEvent);
        LoadWeight<Width>(expert, globalChunk);
        for (uint32_t kBlock = 0U; kBlock < kKTp / kBaseK; ++kBlock) {
            const uint32_t l0Slot = kBlock & 1U;
            const uint32_t aEvent = kAEventBase + l0Slot;
            const uint32_t bEvent = kBEventBase + l0Slot;
            const uint32_t aOffset = l0Slot * kL0AElems;
            const uint32_t bOffset = l0Slot * kL0BElems;
            const uint32_t kOffset = kBlock * kBaseK;
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(aEvent);
            LoadA0(kOffset, aOffset);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(aEvent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(aEvent);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bEvent);
            LoadWeightL0<Width>(kOffset, bOffset);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(bEvent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(bEvent);
            AscendC::MmadParams params;
            params.m = kBaseM;
            params.n = Width;
            params.k = kBaseK;
            params.unitFlag = 0;
            params.cmatrixInitVal = (kBlock == 0U);
            params.cmatrixSource = false;
            AscendC::Mmad<int32_t, int8_t, int8_t>(
                cL0, aL0[aOffset], bL0[bOffset], params);
            AscendC::PipeBarrier<PIPE_M>();
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bEvent);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(aEvent);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kB1EventBase);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cEvent);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cEvent);
        StoreRaw<Width>(slot, segmentStart);
        // The next segment consumes this token before reusing L0C.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cEvent);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kA1Event);
    }

    template <uint32_t Width>
    __aicore__ inline void ComputeShared(uint32_t chunk, uint32_t slot) {
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(sharedXAddr), kKTp);
        w2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(sharedWeightAddr), kKTp * kHidden);
        LoadCompactA(0U);
        ComputeSegment<Width>(0U, chunk, slot, MoeWindow::kSharedRawBase);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(xAddr), kTopK * kKTp);
        w2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(w2Addr), kExpertNum * kKTp * kHidden);
    }

    __aicore__ inline void ProcessAic(int32_t epoch, __gm__ int32_t *raw) {
        InitAicLocal();
        PrimeAicEvents();
        for (uint32_t window = 0U; window < MoeWindow::kWindows; ++window) {
            // Window 2 reuses window 0's raw bank only after MTE2 copied it.
            if (window >= 2U)
                MoeWindow::Wait(raw + MoeWindow::RawFlagOffset(5U + window - 2U), epoch);
            const uint32_t chunk = MoeWindow::Column(window, logicalGroup) / kBaseN;
            for (uint32_t sorted = 0U; sorted < kTopK; ++sorted) {
                const uint32_t expert = activeBlockLedger[sorted];
                LoadCompactA(sorted);
                if (window == 1U)
                    ComputeSegment<128U>(expert, chunk, window & 1U, sorted * 128U);
                else
                    ComputeSegment<64U>(expert, chunk, window & 1U, sorted * 64U);
            }
            if (sharedDown) {
                if (window == 1U) ComputeShared<128U>(chunk, window & 1U);
                else ComputeShared<64U>(chunk, window & 1U);
            }
            // FIX must finish before the scalar ready epoch becomes visible.
            AscendC::PipeBarrier<PIPE_ALL>();
            MoeWindow::Publish(raw + MoeWindow::RawFlagOffset(window), epoch);
        }
        // Finish both consumers before another invocation can reuse either bank.
        for (uint32_t window = 1U; window < MoeWindow::kWindows; ++window) {
            MoeWindow::Wait(raw + MoeWindow::RawFlagOffset(5U + window), epoch);
        }
        DrainAicEvents();
    }

    // AIV finalize: the BF16 round points and original
    // route order match the routed finalize, scale, shared-add, and TP reduction.
    __aicore__ inline void ProcessAiv(int32_t epoch, __gm__ int32_t *raw) {
        constexpr uint32_t widthMax = MoeWindow::kMaxComputeWidth;
        AscendC::TBuf<AscendC::TPosition::VECCALC> rawBuffer, scalesBuffer;
        AscendC::TBuf<AscendC::TPosition::VECCALC> fpBuffer, scaleBuffer;
        AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuffer, roundedBuffer, packedBuffer;
        const uint32_t rows = kTopK + (sharedDown ? 1U : 0U);
        pipe.InitBuffer(rawBuffer, rows * widthMax * sizeof(int32_t));
        pipe.InitBuffer(scalesBuffer, rows * widthMax * sizeof(bfloat16_t));
        pipe.InitBuffer(fpBuffer, widthMax * sizeof(float));
        pipe.InitBuffer(scaleBuffer, widthMax * sizeof(float));
        pipe.InitBuffer(sumBuffer, widthMax * sizeof(float));
        pipe.InitBuffer(roundedBuffer, widthMax * sizeof(bfloat16_t));
        pipe.InitBuffer(packedBuffer, UbButterfly::kElems * sizeof(bfloat16_t));
        auto mm = rawBuffer.Get<int32_t>();
        auto scales = scalesBuffer.Get<bfloat16_t>();
        auto fp = fpBuffer.Get<float>();
        auto sf = scaleBuffer.Get<float>();
        auto sum = sumBuffer.Get<float>();
        auto rounded = roundedBuffer.Get<bfloat16_t>();
        auto packed = packedBuffer.Get<bfloat16_t>();
        const auto readDone = pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
        const auto scratchFree = pipe.AllocEventID<AscendC::HardEvent::V_MTE2>();
        for (uint32_t window = 0U; window < MoeWindow::kWindows; ++window) {
            const uint32_t width = MoeWindow::ComputeWidth(window);
            const uint32_t column = MoeWindow::Column(window, logicalGroup);
            MoeWindow::Wait(raw + MoeWindow::RawFlagOffset(window), epoch);
            // Retained UB output does not drain V through a GM writeback. Protect
            // raw/scales from MTE2 overwrite until the previous vector reads finish.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(scratchFree);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(scratchFree);
            AscendC::DataCopy(mm, mmGm[MoeWindow::RawOffset(window)], kTopK * width);
            for (uint32_t sorted = 0U; sorted < kTopK; ++sorted)
                AscendC::DataCopy(scales[sorted * width],
                    w2ScaleGm[activeBlockLedger[sorted] * kHidden + column], width);
            if (sharedDown) {
                AscendC::DataCopy(mm[kTopK * width], mmGm[MoeWindow::SharedRawOffset(window)], width);
                AscendC::DataCopy(scales[kTopK * width], sharedScaleGm[column], width);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(readDone);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(readDone);
            // All raw rows are private in UB before the producer may reuse GM.
            MoeWindow::Publish(raw + MoeWindow::RawFlagOffset(5U + window), epoch);
            for (uint32_t route = 0U; route < kTopK; ++route) {
                const uint32_t sorted = sortedRows[route];
                AscendC::Cast(fp, mm[sorted * width], AscendC::RoundMode::CAST_NONE, width);
                AscendC::Cast(sf, scales[sorted * width], AscendC::RoundMode::CAST_NONE, width);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(fp, fp, sf, width);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(fp, fp, perTokenScaleGm.GetValue(sorted), width);
                AscendC::PipeBarrier<PIPE_V>();
                // Round dequantization to BF16 before applying each route weight.
                AscendC::Cast(rounded, fp, AscendC::RoundMode::CAST_RINT, width);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(fp, rounded, AscendC::RoundMode::CAST_NONE, width);
                AscendC::PipeBarrier<PIPE_V>();
                if (route == 0U) {
                    AscendC::Muls(sum, fp, topkWeightsGm.GetValue(route), width);
                } else {
                    AscendC::Muls(fp, fp, topkWeightsGm.GetValue(route), width);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(sum, sum, fp, width);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Cast(rounded, sum, AscendC::RoundMode::CAST_RINT, width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(fp, rounded, AscendC::RoundMode::CAST_NONE, width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(fp, fp, routedScale, width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(rounded, fp, AscendC::RoundMode::CAST_RINT, width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(sum, rounded, AscendC::RoundMode::CAST_NONE, width);
            if (sharedDown) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(fp, mm[kTopK * width], AscendC::RoundMode::CAST_NONE, width);
                AscendC::Cast(sf, scales[kTopK * width], AscendC::RoundMode::CAST_NONE, width);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(fp, fp, sf, width);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(fp, fp, sharedTokenScaleGm.GetValue(0U), width);
                AscendC::PipeBarrier<PIPE_V>();
                // Match shared quant_matmul's BF16 output before the shared add.
                AscendC::Cast(rounded, fp, AscendC::RoundMode::CAST_RINT, width);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(sf, rounded, AscendC::RoundMode::CAST_NONE, width);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(scratchFree);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(scratchFree);
                AscendC::DataCopy(scales, sharedOutputGm[column], width);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(readDone);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(readDone);
                AscendC::Cast(sf, scales, AscendC::RoundMode::CAST_NONE, width);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(fp, sum, sf, width);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(packed[UbButterfly::PackedOffset(window)], fp,
                AscendC::RoundMode::CAST_RINT, width);
            AscendC::PipeBarrier<PIPE_V>();
        }
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readDone);
        pipe.ReleaseEventID<AscendC::HardEvent::V_MTE2>(scratchFree);
        exchange.Exchange(pipe, packed);
    }

    AscendC::GlobalTensor<int32_t> expandedRowIdxGm;
    AscendC::GlobalTensor<int8_t> xGm, w2Gm, inputStageGm;
    AscendC::GlobalTensor<int32_t> mmGm;
    AscendC::GlobalTensor<bfloat16_t> w2ScaleGm, sharedOutputGm, sharedScaleGm;
    AscendC::GlobalTensor<float> perTokenScaleGm, topkWeightsGm, sharedTokenScaleGm;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> aL1Buf;
    AscendC::TBuf<AscendC::TPosition::B1> bL1Buf;
    AscendC::TBuf<AscendC::TPosition::A2> aL0Buf;
    AscendC::TBuf<AscendC::TPosition::B2> bL0Buf;
    AscendC::TBuf<AscendC::TPosition::CO1> cL0Buf;
    AscendC::LocalTensor<int8_t> aL1, bL1, aL0, bL0;
    AscendC::LocalTensor<int32_t> cL0;
    GM_ADDR workspaceAddr = nullptr;
    GM_ADDR xAddr = nullptr;
    GM_ADDR w2Addr = nullptr;
    GM_ADDR topkIdsAddr = nullptr;
    GM_ADDR sharedXAddr = nullptr;
    GM_ADDR sharedWeightAddr = nullptr;
    UbButterfly::Context exchange;
    uint32_t logicalGroup = 0U;
    uint32_t activeBlockLedger[kTopK], sortedRows[kTopK];
    bool a1Defined = false, sharedDown = false;
    float routedScale = 1.0f;
};

// Mixed AIC/AIV entry point and launch configuration.
extern "C" __global__ __aicore__ void moe_gmm_finalize_allreduce(
    GM_ADDR x, GM_ADDR w2, GM_ADDR w2_scale, GM_ADDR per_token_scale,
    GM_ADDR topk_weights, GM_ADDR expanded_row_idx,
    GM_ADDR workspace, GM_ADDR comm_windows, GM_ADDR shared_output,
    GM_ADDR output, GM_ADDR config, GM_ADDR topk_ids,
    GM_ADDR shared_x, GM_ADDR shared_w2, GM_ADDR shared_w2_scale, GM_ADDR shared_token_scale) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        if (AscendC::GetBlockIdx() >= kOwners) return;
    }
    if ASCEND_IS_AIV {
        // Each even AIV finalizes and communicates for its paired AIC.
        if (AscendC::GetBlockIdx() >= kBlockDim || AscendC::GetSubBlockIdx() != 0U) return;
    }
    auto *cfg = reinterpret_cast<__gm__ const int64_t *>(config);
    const int32_t epoch = static_cast<int32_t>(cfg[0]);
    UbButterfly::Context exchange;
    exchange.windows = reinterpret_cast<__gm__ const uint64_t *>(comm_windows);
    exchange.output = reinterpret_cast<__gm__ bfloat16_t *>(output);
    exchange.rank = static_cast<uint32_t>(cfg[2]);
    exchange.arena = reinterpret_cast<__gm__ uint8_t *>(exchange.windows[exchange.rank]);
    exchange.owner = AscendC::GetBlockIdx();
    if ASCEND_IS_AIV { exchange.owner /= 2U; }
    exchange.epoch = epoch;
    union { uint32_t bits; float value; } routedScale;
    routedScale.bits = static_cast<uint32_t>(cfg[1]);
    KernelMoeGmmFinalize kernel;
    kernel.Init(x, w2, w2_scale, per_token_scale, topk_weights,
        expanded_row_idx, workspace, shared_output, topk_ids, routedScale.value,
        shared_x, shared_w2, shared_w2_scale, shared_token_scale, exchange);
    if ASCEND_IS_AIC { kernel.Process(epoch, true); }
    if ASCEND_IS_AIV { kernel.Process(epoch, false); }
}
