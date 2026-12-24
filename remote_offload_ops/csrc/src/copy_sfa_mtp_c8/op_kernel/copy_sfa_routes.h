// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"
#include "sfa_markstamp.h"
#include "copy_sfa_index_config.h"
#include "copy_sfa_reply.h"
#include "aiv_urma/remote_du_protocol.h"

namespace copy_sfa {
constexpr uint64_t kCompletionTimeoutCycles = 5000000000ULL;
// 每个完成标记独占一行。确认代次之前只刷新该行，不读取回包。
__aicore__ inline void RefreshCompletion(uint64_t address) {
    dcci(reinterpret_cast<__gm__ void*>(address), SINGLE_CACHE_LINE);
}
} // namespace copy_sfa

#if COPY_SFA_MIRROR_SIMD
#include "copy_sfa_mirror_simd.h"
#else
#include "copy_sfa_mirror_aic.h"
#endif

namespace copy_sfa {
using namespace AscendC;
constexpr uint32_t kTopk=2048, kRawStride=672;
constexpr uint32_t kInstallBit=0x80000000U;
constexpr uint32_t kWords=kProfileWords; // 每 query/subblock 256B，不与其它核共享 cache line。

// 框架tail为有效前缀＋-1 padding；最多9次查找，不扫描256项。旧fixture独立兼容。
__aicore__ inline uint32_t TailCount(__gm__ const int32_t* prepared,uint32_t row,uint32_t width) {
    if (width==2308) return 257+row%4;
    const auto* tail=prepared+uint64_t(row)*width+2048;
    uint32_t lo=0,hi=256;
    while (lo<hi) { const uint32_t mid=(lo+hi)/2; if (tail[mid]>=0) lo=mid+1; else hi=mid; }
    return lo;
}

// AR 是 Squeeze 实际写出的字节数。两个 VF 分开读取 AR，不能把 union miss 当 query miss。
template<bool Miss>
__simd_vf__ void Compact(__ubuf__ uint32_t* dst, __ubuf__ int32_t* src) {
    namespace V=MicroAPI;
    auto all=V::CreateMask<int32_t,V::MaskPattern::ALL>();
    V::RegTensor<int32_t> zero, value;
    V::Duplicate(zero,0);
    V::ClearSpr<SpecialPurposeReg::AR>();
    V::UnalignRegForStore out;
    for (uint32_t i=0;i<32;++i) {
        V::LoadAlign(value,src+i*64);
        V::MaskReg selected;
        if constexpr (Miss) V::Compare<int32_t,CMPMODE::LT>(selected,value,zero,all);
        else V::Compare<int32_t,CMPMODE::GE>(selected,value,zero,all);
        V::RegTensor<uint32_t> packed, bits, ones;
        // ~negative == token；-1 对应 token 0，不是无效项。
        if constexpr (Miss) {
            V::Duplicate(ones,0xffffffffU);
            V::Xor(bits,reinterpret_cast<V::RegTensor<uint32_t>&>(value),ones,all);
            V::Squeeze<uint32_t,V::GatherMaskMode::STORE_REG>(packed,bits,selected);
        } else {
            V::Squeeze<uint32_t,V::GatherMaskMode::STORE_REG>(packed,
                reinterpret_cast<V::RegTensor<uint32_t>&>(value),selected);
        }
        V::StoreUnAlign<uint32_t,V::PostLiteral::POST_MODE_UPDATE>(dst,packed,out);
    }
    V::StoreUnAlignPost(dst,out);
}

template<bool ResidentInput=false>
class Routes {
public:
    __aicore__ inline void Bind(uint64_t context, uint64_t profile, GM_ADDR prepared,
        GM_ADDR table, GM_ADDR rows, GM_ADDR generations, GM_ADDR ticket, GM_ADDR packed,
        GM_ADDR mirror, GM_ADDR workspace, GM_ADDR status, uint32_t tableCols, GM_ADDR ticketOut,
        bool updateMirror, uint32_t mirrorStride) {
        ctx_=reinterpret_cast<__gm__ const ReplyView*>(context);
        profile_=profile; cols_=tableCols;
        prepared_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prepared));
        blocks_=reinterpret_cast<__gm__ const int32_t*>(table);
        generations_=reinterpret_cast<__gm__ const uint64_t*>(generations);
        ticket_=reinterpret_cast<__gm__ uint64_t*>(ticket);
        ticketOut_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ticketOut));
        kv_.SetGlobalBuffer(packed);
        work_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(workspace));
        status_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(status));
#if COPY_SFA_MIRROR_SIMD
        rows_=reinterpret_cast<__gm__ const int32_t*>(rows);
        mirrorBase_=reinterpret_cast<__gm__ int32_t*>(mirror);
        updateMirror_=updateMirror; mirrorStride_=mirrorStride;
#endif
    }
    __aicore__ inline void Init(TPipe* pipe) {
        pipe->InitBuffer(routeBuf_,32768);
        pipe->InitBuffer(recordBuf_,2048);
        pipe->InitBuffer(controlBuf_,2048);
        input_=routeBuf_.Get<int32_t>(); hits_=input_[2048]; misses_=input_[4096];
        ordinals_=input_[6144].ReinterpretCast<uint32_t>();
        records_=recordBuf_.Get<int32_t>(); control_=controlBuf_.Get<uint64_t>();
        // 安装完成事件跟随物理 raw buffer，跨 chunk/query 保留至复用或最终 drain。
        m2s_=pipe->AllocEventID<HardEvent::MTE2_S>();
#if COPY_SFA_PREFETCH_PLAN
        planM2s_=pipe->AllocEventID<HardEvent::MTE2_S>();
#endif
        m2v_=pipe->AllocEventID<HardEvent::MTE2_V>();
        v2s_=pipe->AllocEventID<HardEvent::V_S>();
        s2m2_=pipe->AllocEventID<HardEvent::S_MTE2>();
        s2m3_=pipe->AllocEventID<HardEvent::S_MTE3>();
        m3s_=pipe->AllocEventID<HardEvent::MTE3_S>();
        if constexpr (!ResidentInput) {
            m2m3_=pipe->AllocEventID<HardEvent::MTE2_MTE3>();
            for (unsigned i=0;i<2;++i) m3m2_[i]=pipe->AllocEventID<HardEvent::MTE3_MTE2>();
        }
#if COPY_SFA_MIRROR_SIMD
        if (updateMirror_) mirrorIndex_.Init(pipe);
#endif
    }
    __aicore__ inline void SetIndexMailbox(uint32_t base) { indexMailbox_=base; }
    __aicore__ inline void SetLayout(uint32_t heads,uint32_t width) { headTiles_=heads/32; width_=width; }
    __aicore__ inline void SetHeadTile(uint32_t tile) { headTile_=tile; }
    __aicore__ inline void SetIndexWindow(uint32_t first,uint32_t end) {
        indexLastQuery_=(first==0 && end>0) ? end-1:UINT32_MAX;
    }
    __aicore__ inline uint64_t Clock() const { return profile_ ? GetSystemCycle() : 0; }
    __aicore__ inline void Begin(uint32_t batch,uint32_t query) {
        b_=batch; q_=query; ready_=false; planLoaded_=false;
        begin_=end_=0; cacheBegin_=UINT32_MAX; installed_=0;
        for (unsigned i=0;i<kWords;++i) stats_[i]=0;
        stats_[8]=Clock();
        gen_=generations_[b_/16];
        layer_=((gen_-1)%ctx_->period)/((ctx_->batch+15)/16);
        replySlot_=(gen_-1)%kRawUbCommandSlots;
        reply_=ctx_->replies+replySlot_*remote_du::kReplyStride;
        completion_=ctx_->completions+replySlot_*kRawUbCompletionStride;
        error_=ticket_[(b_/16)*2+1];
        if (ticket_[(b_/16)*2]!=gen_) error_=0x3401;
        LoadPrepared(q_);
        Fence<HardEvent::MTE2_V>(m2v_);
        Compact<false>(reinterpret_cast<__ubuf__ uint32_t*>(hits_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(input_.GetPhyAddr()));
        Fence<HardEvent::V_S>(v2s_);
        hitCount_=GetSpr<SpecialPurposeReg::AR>()/4;
        Compact<true>(reinterpret_cast<__ubuf__ uint32_t*>(misses_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(input_.GetPhyAddr()));
        Fence<HardEvent::V_S>(v2s_);
        missCount_=GetSpr<SpecialPurposeReg::AR>()/4;
        tailCount_=TailCount(reinterpret_cast<__gm__ const int32_t*>(prepared_.GetPhyAddr()),b_*4+q_,width_);
        if (width_==2304) {
            // compact结束后第一段input UB已无读者，复用它保存框架环形tail slots。
            Fence<HardEvent::S_MTE2>(s2m2_);
            DataCopy(input_,prepared_[(b_*4+q_)*width_+2048],256);
            Fence<HardEvent::MTE2_S>(m2s_);
        }
        stats_[2]=Clock()-stats_[8];
#if COPY_SFA_MIRROR_SIMD
        const bool update=updateMirror_ && headTile_==0;
        mirrorIndex_.Begin(update,q_,ctx_->sourceCapacity,ctx_->slots,
            update ? mirrorBase_+uint64_t(rows_[b_])*mirrorStride_:mirrorBase_,stats_,profile_!=0);
#endif
        SFA_STAMP(PIPE_S, RouteReady, b_, q_);
    }
    __aicore__ inline void ProgressMirror(bool probe=true) {
#if COPY_SFA_MIRROR_SIMD
        if (!mirrorIndex_.Enabled()) return;
        if (!mirrorIndex_.Initialized()) {
            if (error_) return;
            if (!ready_) {
                if (!probe) return; // 每S2 tile最多一次预探测，不把DCCI放大为每raw chunk一次。
                if (!TryObserveReady()) return;
                Wait(); // 已确认generation：只解析header，不进入阻塞poll。
                if (error_) return;
            }
            mirrorIndex_.Bind(recordGm_,begin_,end_);
            if (mirrorIndex_.Active()) SFA_STAMP(PIPE_MTE2, IndexRecords, b_, q_);
            return; // 先发records/window MTE2，下次KVGather再应用。
        }
        if (mirrorIndex_.Active()) {
            SFA_STAMP(PIPE_V, IndexCompute, b_, q_);
            mirrorIndex_.Progress();
            SFA_STAMP(PIPE_V, IndexPlanReady, b_, q_);
        }
#endif
    }
#if COPY_SFA_PREFETCH_PLAN
    // 仅在hit/tail阶段限次探测。true表示本chunk探测过，mirror不再重复DCCI。
    __aicore__ inline bool TryPrefetchPlan(uint32_t tile) {
        if (!missCount_ || planLoaded_ || planPending_ || error_) return false;
        const uint32_t firstMissTile=MissStart()/128;
        if (tile>=firstMissTile || (tile!=1 && tile+1!=firstMissTile)) return false;
        if (!ready_) {
            if (!TryObserveReady()) return true;
            Wait(); // 已观察到generation，只绑定/校验reply，不阻塞重试。
        }
        if (!error_) IssuePlan();
        return true;
    }
#endif
    __aicore__ inline uint32_t Count() const { return 2048+tailCount_; }
    __aicore__ inline uint32_t MissStart() const { return hitCount_+tailCount_; }
    __aicore__ inline uint32_t TailSlot(uint32_t i) const {
        return width_==2304 ? uint32_t(input_.GetValue(i)) : ctx_->slots+i;
    }
    __aicore__ inline void Wait() {
        if (ready_ || error_) return;
        const uint32_t slot=replySlot_;
        if (observedGeneration_[slot]!=gen_) {
            SFA_STAMP(PIPE_S, WaitBegin, b_, q_);
            const uint64_t start=GetSystemCycle(), measured=Clock();
            for (;;) {
                RefreshCompletion(completion_);
                if (*reinterpret_cast<__gm__ volatile uint64_t*>(completion_)==gen_) break;
                if (uint64_t(GetSystemCycle())-start>=kCompletionTimeoutCycles) {
                    error_=0x3402; break;
                }
            }
            observedGeneration_[slot]=gen_; observedError_[slot]=error_;
            stats_[4]+=Clock()-measured;
            SFA_STAMP(PIPE_S, WaitEnd, b_, q_);
        }
        error_=observedError_[slot];
        if (error_) return;
        // 同组其它 query/request 复用已确认的 generation，只重新定位请求范围。
        // reply 在 completion 之前不读、不预取；发布者最后写入完成标记。
        const auto* h=reinterpret_cast<__gm__ const volatile remote_du::Response*>(reply_);
        if (h->generation!=gen_ || h->status) { error_=h->status ? h->status : 0x3403; return; }
        if (h->version!=remote_du::kVersion) { error_=0x3408; return; }
        const auto* offsets=reinterpret_cast<__gm__ const volatile uint32_t*>(reply_+remote_du::kOffsetsOffset);
        begin_=offsets[b_%16]; end_=offsets[b_%16+1];
        if (end_<begin_ || end_>h->missCount || h->missCount>remote_du::kMaxMisses) {
            error_=0x3404; return;
        }
        recordGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(reply_+remote_du::kRecordsOffset));
        payload_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(reply_+remote_du::kPayloadOffset));
        ready_=true;
    }
    __aicore__ inline void LoadPlan() {
        if (planLoaded_) return;
#if COPY_SFA_PREFETCH_PLAN
        if (!planPending_ && !error_) {
            Wait();
            if (!error_) IssuePlan();
        }
        // 错误路径也消费已发事件，再允许下一query复用ordinals_。
        if (planPending_) {
            const uint64_t start=Clock();
            WaitFlag<HardEvent::MTE2_S>(planM2s_);
            planPending_=false;
            stats_[3]+=Clock()-start;
        }
        if (error_) return;
#else
        Wait(); if (error_) return;
        IssuePlan(); if (error_) return;
#endif
        planLoaded_=true;
        SFA_STAMP(PIPE_S, PlanReady, b_, q_);
    }
    __aicore__ inline void IssuePlan() {
        const uint64_t start=Clock();
        const auto* h=reinterpret_cast<__gm__ const volatile remote_du::Response*>(reply_);
        const auto* offsets=reinterpret_cast<__gm__ const volatile uint32_t*>(reply_+remote_du::kPlanOffsetsOffset);
        const uint32_t first=offsets[(b_%16)*5+q_],last=offsets[(b_%16)*5+q_+1];
        const uint64_t expectedRoutes=(remote_du::kRecordsOffset+uint64_t(h->missCount)*sizeof(remote_du::Install)+63)&~uint64_t(63);
        const uint64_t expectedBytes=(expectedRoutes+uint64_t(h->routeCount)*4+63)&~uint64_t(63);
        if (last<first || last-first!=missCount_ || last>h->routeCount || h->routeCount>remote_du::kMaxRoutes ||
            h->routesOffset!=expectedRoutes || h->metadataBytes!=expectedBytes ||
            h->metadataBytes>remote_du::kPayloadOffset) {
            error_=0x3406;
        } else if (missCount_) {
            GlobalTensor<uint32_t> routes;
            routes.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(reply_+h->routesOffset));
            Fence<HardEvent::S_MTE2>(s2m2_);
            DataCopyExtParams copy{1,missCount_*4,0,0,0}; DataCopyPadExtParams<uint32_t> pad{false,0,0,0};
            DataCopyPad(ordinals_,routes[first],copy,pad);
#if COPY_SFA_PREFETCH_PLAN
            SetFlag<HardEvent::MTE2_S>(planM2s_);
            planPending_=true;
#else
            Fence<HardEvent::MTE2_S>(m2s_);
#endif
        }
        stats_[3]+=Clock()-start;
    }
    template<class K>
    __aicore__ inline void AcquireRaw(LocalTensor<K> raw) {
        if constexpr (!ResidentInput) {
            const uint64_t address=reinterpret_cast<uint64_t>(raw.GetPhyAddr());
            if (!rawKnown_) { firstRawAddress_=address; rawKnown_=true; }
            rawIndex_=(address==firstRawAddress_) ? 0 : 1;
            if (installPending_[rawIndex_]) {
                WaitFlag<HardEvent::MTE3_MTE2>(m3m2_[rawIndex_]);
                installPending_[rawIndex_]=false;
            }
        }
    }
    template<class K>
    __aicore__ inline void Load(LocalTensor<K> raw,uint32_t first,uint32_t count) {
        hasInstall_=false;
        // 整个 chunk 都是 hit：不进入逐行路由、安装及诊断分支。
        // AcquireRaw 仍由调用方执行，不能跳过上次安装的 buffer 复用等待。
        if (!error_ && count && first+count<=hitCount_) {
            if (profile_ && !stats_[9]) stats_[9]=Clock();
            LoadHits(raw,first,count);
            return;
        }
#if SFA_MARKSTAMP
        if (first<=hitCount_ && first+count>hitCount_) SFA_STAMP(PIPE_S, TailBegin, b_, q_);
        if (first+count>MissStart() && !planLoaded_) SFA_STAMP(PIPE_S, FirstMiss, b_, q_);
#endif
        if (first+count>MissStart()) LoadPlan();
        uint32_t loaded=0;
        if (!error_ && count && first>=MissStart()) {
            if (profile_ && !stats_[10]) stats_[10]=Clock();
            loaded=LoadMisses(raw,first-MissStart(),count);
            if (!error_) return;
            // 快路径只提交了 [0,loaded)，剩余行沿用错误补零，不能提前退出 Cube 握手。
        }
        for (uint32_t i=loaded;i<count;++i) {
            if constexpr (!ResidentInput) installDst_[i]=UINT64_MAX;
            const uint32_t pos=first+i;
            if (error_) {
                // 错误仍给 Cube 提供完整 tile，不能早退打破核间握手。
                Duplicate(raw.template ReinterpretCast<uint32_t>()[i*(kRawStride/4)],uint32_t(0),kRawStride/4);
                continue;
            }
            uint64_t address;
            if (pos<hitCount_) address=Address(hits_.GetValue(pos));
            else if (pos<MissStart()) address=Address(TailSlot(pos-hitCount_));
            else {
                const uint32_t routed=ordinals_.GetValue(pos-MissStart());
                if constexpr (ResidentInput) {
                    // Pool/mock生成destination-slot routes；不再核内匹配records。
                    if (routed>=ctx_->slots) {
                        error_=0x3405;
                        Duplicate(raw.template ReinterpretCast<uint32_t>()[i*(kRawStride/4)],uint32_t(0),kRawStride/4);
                        continue;
                    }
                    address=Address(routed);
                } else {
                    const uint32_t local=routed&~kInstallBit;
                    if (local>=end_-begin_) {
                        error_=0x3406;
                        Duplicate(raw.template ReinterpretCast<uint32_t>()[i*(kRawStride/4)],uint32_t(0),kRawStride/4);
                        continue;
                    }
                    const uint32_t ordinal=begin_+local;
                    address=reply_+remote_du::kPayloadOffset+uint64_t(ordinal)*656;
                    // 暂存 CPU 已确定的安装路由；源 MTE2 不依赖目的 slot/页表。
                    if (!headTile_ && (routed&kInstallBit)) { installDst_[i]=routed; hasInstall_=true; }
                }
                if (!stats_[10]) stats_[10]=Clock();
            }
            if (pos<MissStart() && !stats_[9]) stats_[9]=Clock();
            GlobalTensor<uint8_t> source; source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address));
            // 原生 gather 的双行 strided copy；保持虚拟行顺序，不跨 hit/tail/miss 边界。
            // 逆序、重复地址或过大 stride 退回单行，不交换 raw 行与安装目的的对应关系。
            const uint32_t localEnd=(pos<hitCount_) ? hitCount_ : MissStart();
            if (i+1<count && pos+1<localEnd) {
                const uint64_t next=Address(pos<hitCount_ ? hits_.GetValue(pos+1) :
                    TailSlot(pos+1-hitCount_));
                if (next>=address+656 && next-address-656<INT32_MAX) {
                    DataCopyExtParams copy{2,656,static_cast<uint32_t>(next-address-656),0,0};
                    DataCopyPadExtParams<uint8_t> pad{true,0,16,0};
                    DataCopyPad(raw.template ReinterpretCast<uint8_t>()[i*kRawStride],source,copy,pad);
                    ++i;
                    if constexpr (!ResidentInput) installDst_[i]=UINT64_MAX;
                    continue;
                }
            }
            DataCopyExtParams copy{1,656,0,0,0}; DataCopyPadExtParams<uint8_t> pad{false,0,0,0};
            DataCopyPad(raw.template ReinterpretCast<uint8_t>()[i*kRawStride],source,copy,pad);
        }
        if (error_) pipe_barrier(PIPE_ALL);
    }
    __aicore__ inline bool NeedsInstall() const {
        if constexpr (ResidentInput) return false;
        return hasInstall_ && !error_;
    }
    template<class K>
    __aicore__ inline void Install(LocalTensor<K> raw,uint32_t count) {
        if constexpr (!ResidentInput) {
            if (!hasInstall_ || error_) return;
#if SFA_MARKSTAMP
            const bool firstInstall=(installed_==0);
            if (firstInstall) SFA_STAMP(PIPE_S, FirstInstallBegin, b_, q_);
#endif
            const uint64_t start=Clock();
            // 调用方已提交解量化和 L1 copy，之后才解析安装目的，避免阻塞源加载。
            PrepareInstall(count);
            if (error_) { stats_[5]+=Clock()-start; return; }
            Fence<HardEvent::MTE2_MTE3>(m2m3_);
            for (uint32_t i=0;i<count && !error_;++i) if (installDst_[i]!=UINT64_MAX) {
                GlobalTensor<uint8_t> dst; dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(installDst_[i]));
                DataCopyExtParams copy{1,656,0,0,0};
                DataCopyPad(dst,raw.template ReinterpretCast<uint8_t>()[i*kRawStride],copy);
                ++installed_;
            }
            SetFlag<HardEvent::MTE3_MTE2>(m3m2_[rawIndex_]);
            installPending_[rawIndex_]=true;
            stats_[5]+=Clock()-start;
#if SFA_MARKSTAMP
            if (firstInstall) SFA_STAMP(PIPE_MTE3, FirstInstallIssued, b_, q_);
#endif
        }
    }
    // FreeTensor 只释放队列所有权；原队列约束 V→MTE2，AcquireRaw 约束安装→复用。
    __aicore__ inline void DrainRaw() {
        if constexpr (!ResidentInput) {
            for (unsigned i=0;i<2;++i) if (installPending_[i]) {
                WaitFlag<HardEvent::MTE3_MTE2>(m3m2_[i]);
                installPending_[i]=false;
            }
        }
    }
    __aicore__ inline void EndV0() { stats_[11]=Clock(); }
    __aicore__ inline void FinishQuery() {
        SFA_STAMP(PIPE_S, EpilogBegin, b_, q_);
        LoadPlan();
#if COPY_SFA_MIRROR_SIMD
        ProgressMirror();
        mirrorIndex_.Finish(error_);
#else
        if (q_==indexLastQuery_) {
            ReadMirrorResult(indexMailbox_,error_,stats_,profile_!=0);
            stats_[24]=indexLastQuery_+1; // v4保留字：收尾query+1；两AIV均标记，sub0记录AIC计数。
        }
#endif
        SFA_STAMP(PIPE_S, IndexDone, b_, q_);
        const uint64_t start=Clock();
        Fence<HardEvent::MTE3_S>(m3s_);
        stats_[7]+=Clock()-start;
        stats_[0]=gen_; stats_[1]=error_; stats_[12]=installed_;
        stats_[13]=end_-begin_; stats_[14]=layer_; stats_[15]=b_;
        for (uint32_t i=0;i<kWords;++i) control_.SetValue(i,stats_[i]);
        Fence<HardEvent::S_MTE3>(s2m3_);
        const uint64_t offset=((b_*headTiles_+headTile_)*8+q_*2+GetSubBlockIdx())*kWords;
        DataCopy(work_[offset],control_,kWords);
        if (profile_ && headTile_==0) {
            GlobalTensor<uint64_t> profile; profile.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(profile_));
            DataCopy(profile[(uint64_t(layer_)*ctx_->batch*8+b_*8+q_*2+GetSubBlockIdx())*kWords],control_,kWords);
        }
        Fence<HardEvent::MTE3_S>(m3s_);
        SFA_STAMP(PIPE_S, EpilogEnd, b_, q_);
    }
    __aicore__ inline void FinishAll(uint32_t activeBatch) {
        SFA_STAMP(PIPE_S, FinalDrainBegin, 31, 3);
        DrainRaw();
        pipe_barrier(PIPE_ALL);
        SyncAll(); // 包括无任务 AIV；Cube 的全部消费已由原 QK/PV 通道完成。
        SFA_STAMP(PIPE_S, AllSynced, 31, 3);
        for (uint32_t b=GetBlockIdx();b<activeBatch;b+=GetBlockNum()*2) {
            uint64_t error=0, installs=0,count=0;
            for (uint32_t h=0;h<headTiles_;++h) {
                DataCopy(control_,work_[(b*headTiles_+h)*8*kWords],8*kWords);
                Fence<HardEvent::MTE2_S>(m2s_);
                count=control_.GetValue(13);
                for (uint32_t i=0;i<8;++i) {
                    error|=control_.GetValue(i*kWords+1);
                    installs+=control_.GetValue(i*kWords+12);
                }
            }
            const uint64_t gen=generations_[b/16];
            if (!error && installs!=(ResidentInput ? 0 : count)) error=0x3407;
            control_.SetValue(0,gen); control_.SetValue(1,error);
            control_.SetValue(2,count); control_.SetValue(3,((gen-1)%ctx_->period)/((ctx_->batch+15)/16));
            Fence<HardEvent::S_MTE3>(s2m3_);
            DataCopy(status_[b*4],control_,4);
            Fence<HardEvent::MTE3_S>(m3s_);
            if (b%16==0) {
                control_.SetValue(0,ticket_[(b/16)*2]); control_.SetValue(1,ticket_[(b/16)*2+1]);
                Fence<HardEvent::S_MTE3>(s2m3_);
                DataCopyExtParams copy{1,16,0,0,0};
                DataCopyPad(ticketOut_[(b/16)*2],control_,copy);
                Fence<HardEvent::MTE3_S>(m3s_);
            }
        }
        // ticket 原样转发；业务错误由 status 交给 APPLIED，不能提前确认安装/消费完成。
        SFA_STAMP(PIPE_S, FinalDone, 31, 3);
    }
private:
    __aicore__ inline bool TryObserveReady() {
        if (!gen_) return false;
        const uint32_t slot=replySlot_;
        if (observedGeneration_[slot]==gen_) return true;
        RefreshCompletion(completion_);
        if (*reinterpret_cast<__gm__ const volatile uint64_t*>(completion_)!=gen_) return false;
        observedGeneration_[slot]=gen_;
        observedError_[slot]=0;
        return true;
    }
    __aicore__ inline void PrepareInstall(uint32_t count) {
        const auto* table=blocks_+b_*cols_;
        const uint64_t kvBase=reinterpret_cast<uint64_t>(kv_.GetPhyAddr());
        const uint32_t sourceCapacity=ctx_->sourceCapacity,slots=ctx_->slots;
        for (uint32_t i=0;i<count && !error_;++i) if (installDst_[i]!=UINT64_MAX)
            installDst_[i]=MissDestination(static_cast<uint32_t>(installDst_[i]),
                table,kvBase,sourceCapacity,slots);
    }
    __aicore__ inline uint64_t MissDestination(uint32_t routed,
        __gm__ const int32_t* table,uint64_t kvBase,uint32_t sourceCapacity,uint32_t slots) {
        if (!(routed&kInstallBit)) return UINT64_MAX;
        const auto rec=Record(begin_+(routed&~kInstallBit));
        if (rec.token<0 || uint32_t(rec.token)>=sourceCapacity || rec.slot<0 || uint32_t(rec.slot)>=slots) {
            error_=0x3405; return UINT64_MAX;
        }
        return kvBase+(uint64_t(table[rec.slot/128])*128+rec.slot%128)*656;
    }
    template<class K>
    __aicore__ inline uint32_t LoadMisses(LocalTensor<K> raw,uint32_t first,uint32_t count) {
        if constexpr (ResidentInput) {
            LoadSlots(raw,ordinals_,first,count);
            return count;
        } else {
            // Wait 已检查全组 miss 上限，因此合法 ordinal 之间的 srcStride 不会溢出。
            static_assert(uint64_t(remote_du::kMaxMisses)*656<INT32_MAX);
            const uint32_t limit=end_-begin_;
            auto dst=raw.template ReinterpretCast<uint8_t>();
            auto source=payload_[uint64_t(begin_)*656];
            const DataCopyExtParams single{1,656,0,0,0};
            const DataCopyPadExtParams<uint8_t> singlePad{false,0,0,0},pairPad{true,0,16,0};
            uint32_t installBits=0;
            for (uint32_t i=0;i<count;i+=2) {
                const bool two=i+1<count;
                const uint32_t r0=ordinals_.GetValue(first+i),r1=two ? ordinals_.GetValue(first+i+1) : r0;
                const uint32_t o0=r0&~kInstallBit,o1=r1&~kInstallBit;
                if (o0>=limit || o1>=limit) { error_=0x3406; return i; }
                // 复用原 Scalar 数组暂存 route，Install 才转为地址；不新增 UB 或重复读取 route。
                installDst_[i]=(r0&kInstallBit) ? uint64_t(r0) : UINT64_MAX;
                if (two) installDst_[i+1]=(r1&kInstallBit) ? uint64_t(r1) : UINT64_MAX;
                installBits|=r0|r1;
                if (two && o1>o0) {
                    DataCopyExtParams pair{2,656,(o1-o0-1)*656,0,0};
                    DataCopyPad(dst[i*kRawStride],source[uint64_t(o0)*656],pair,pairPad);
                } else {
                    // 重复/逆序 ordinal 和奇数尾行保持原行次序，不交换安装归属。
                    DataCopyPad(dst[i*kRawStride],source[uint64_t(o0)*656],single,singlePad);
                    if (two) DataCopyPad(dst[(i+1)*kRawStride],source[uint64_t(o1)*656],single,singlePad);
                }
            }
            hasInstall_=headTile_==0 && (installBits&kInstallBit)!=0;
            return count;
        }
    }
    template<class K>
    __aicore__ inline void LoadHits(LocalTensor<K> raw,uint32_t first,uint32_t count) {
        LoadSlots(raw,hits_,first,count);
    }
    template<class K,class Slot>
    __aicore__ inline void LoadSlots(LocalTensor<K> raw,LocalTensor<Slot> slots,uint32_t first,uint32_t count) {
        const auto* table=blocks_+b_*cols_;
        auto dst=raw.template ReinterpretCast<uint8_t>();
        const DataCopyExtParams single{1,656,0,0,0};
        const DataCopyPadExtParams<uint8_t> singlePad{false,0,0,0},pairPad{true,0,16,0};
        uint32_t i=0,slot=slots.GetValue(first);
        uint64_t offset=(uint64_t(table[slot/128])*128+slot%128)*656;
        while (i+1<count) {
            slot=slots.GetValue(first+i+1);
            const uint64_t next=(uint64_t(table[slot/128])*128+slot%128)*656;
            if (next>=offset+656 && next-offset-656<INT32_MAX) {
                DataCopyExtParams pair{2,656,static_cast<uint32_t>(next-offset-656),0,0};
                DataCopyPad(dst[i*kRawStride],kv_[offset],pair,pairPad);
                i+=2;
                if (i==count) return;
                slot=slots.GetValue(first+i);
                offset=(uint64_t(table[slot/128])*128+slot%128)*656;
            } else {
                // 保持通用路径的贪心配对顺序；下一行不重复读取 slot/block table。
                DataCopyPad(dst[i*kRawStride],kv_[offset],single,singlePad);
                ++i; offset=next;
            }
        }
        DataCopyPad(dst[i*kRawStride],kv_[offset],single,singlePad);
    }
    template<HardEvent Event> __aicore__ inline void Fence(TEventID id) { SetFlag<Event>(id); WaitFlag<Event>(id); }
    __aicore__ inline void LoadPrepared(uint32_t q) {
        Fence<HardEvent::S_MTE2>(s2m2_);
        DataCopyExtParams copy{1,kTopk*4,0,0,0}; DataCopyPadExtParams<int32_t> pad{false,0,0,0};
        DataCopyPad(input_,prepared_[(b_*4+q)*width_],copy,pad);
        Fence<HardEvent::MTE2_S>(m2s_);
    }
    __aicore__ inline remote_du::Install Record(uint32_t i) {
        if (i<cacheBegin_ || i>=cacheEnd_) {
            Fence<HardEvent::S_MTE2>(s2m2_);
            cacheBegin_=i; cacheEnd_=(i+128<end_) ? i+128 : end_;
            DataCopyExtParams copy{1,(cacheEnd_-i)*uint32_t(sizeof(remote_du::Install)),0,0,0}; DataCopyPadExtParams<int32_t> pad{false,0,0,0};
            DataCopyPad(records_,recordGm_[i*remote_du::kInstallWords],copy,pad);
            Fence<HardEvent::MTE2_S>(m2s_);
        }
        const uint32_t offset=(i-cacheBegin_)*remote_du::kInstallWords;
        return {records_.GetValue(offset),records_.GetValue(offset+1),records_.GetValue(offset+2)};
    }
    __aicore__ inline uint64_t Address(uint32_t slot) const {
        return reinterpret_cast<uint64_t>(kv_.GetPhyAddr())+
            (uint64_t(blocks_[b_*cols_+slot/128])*128+slot%128)*656;
    }
    __gm__ const ReplyView* ctx_=nullptr;
    __gm__ const int32_t* blocks_=nullptr;
    __gm__ const uint64_t* generations_=nullptr;
    __gm__ uint64_t* ticket_=nullptr;
    GlobalTensor<int32_t> prepared_,recordGm_;
    GlobalTensor<uint8_t> kv_,payload_;
    GlobalTensor<uint64_t> work_,status_,ticketOut_;
    TBuf<> routeBuf_,recordBuf_,controlBuf_;
#if COPY_SFA_MIRROR_SIMD
    MirrorSimdWindows<ResidentInput> mirrorIndex_;
    __gm__ const int32_t* rows_=nullptr;
    __gm__ int32_t* mirrorBase_=nullptr;
    uint32_t mirrorStride_=0;
    bool updateMirror_=false;
#endif
    uint32_t indexMailbox_=0,indexLastQuery_=UINT32_MAX;
    LocalTensor<int32_t> input_,hits_,misses_,records_;
    LocalTensor<uint32_t> ordinals_;
    LocalTensor<uint64_t> control_;
    TEventID m2s_,m2v_,v2s_,s2m2_,s2m3_,m3s_,m2m3_,m3m2_[2];
#if COPY_SFA_PREFETCH_PLAN
    TEventID planM2s_;
    bool planPending_=false;
#endif
    uint64_t firstRawAddress_=0;
    uint32_t rawIndex_=0;
    bool rawKnown_=false,installPending_[2]{};
    uint64_t observedGeneration_[kRawUbCommandSlots]{},observedError_[kRawUbCommandSlots]{};
    uint32_t cols_=0,b_=0,q_=0,layer_=0,replySlot_=0,hitCount_=0,missCount_=0;
    uint32_t headTile_=0,headTiles_=1,width_=2304,tailCount_=0;
    uint32_t begin_=0,end_=0,cacheBegin_=UINT32_MAX,cacheEnd_=0,installed_=0;
    uint64_t profile_=0,gen_=0,reply_=0,completion_=0,error_=0,stats_[kWords]{},installDst_[16]{};
    bool ready_=false,planLoaded_=false,hasInstall_=false;
};
}
