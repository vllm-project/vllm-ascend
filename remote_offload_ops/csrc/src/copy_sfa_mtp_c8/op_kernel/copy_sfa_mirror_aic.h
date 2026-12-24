// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"
#include "sfa_markstamp.h"
namespace copy_sfa {
using namespace AscendC;
constexpr uint32_t kMirrorDone=12,kMirrorAck=13,kMirrorMailboxBytes=64;

// 唯一写者仍是处理Q0的AIC，推进可跨它拥有的后续query；无owners、排序或索引MTE。
class AicMirror {
public:
    __aicore__ inline void Bind(uint64_t context,uint64_t profile,GM_ADDR rows,
        GM_ADDR generations,GM_ADDR ticket,GM_ADDR mirror,uint32_t mailbox,uint32_t mirrorStride) {
        ctx_=reinterpret_cast<__gm__ const ReplyView*>(context);
        rows_=reinterpret_cast<__gm__ const int32_t*>(rows);
        generations_=reinterpret_cast<__gm__ const uint64_t*>(generations);
        ticket_=reinterpret_cast<__gm__ const uint64_t*>(ticket);
        mirrorBase_=reinterpret_cast<__gm__ int32_t*>(mirror);
        profile_=profile!=0; mailbox_=mailbox; mirrorStride_=mirrorStride;
    }
    __aicore__ inline void Begin(uint32_t batch) {
        DrainAck();
        batch_=batch; query_=0; ready_=false; cursor_=end_=0;
        for (uint32_t i=0;i<8;++i) result_[i]=0;
        generation_=generations_[batch/16];
        capacity_=ctx_->sourceCapacity; slots_=ctx_->slots;
        mirror_=mirrorBase_+uint64_t(rows_[batch])*mirrorStride_;
        const uint32_t slot=(generation_-1)%kRawUbCommandSlots;
        reply_=ctx_->replies+slot*remote_du::kReplyStride;
        completion_=ctx_->completions+slot*kRawUbCompletionStride;
        result_[0]=ticket_[(batch/16)*2+1];
        if (ticket_[(batch/16)*2]!=generation_) result_[0]=0x3401;
    }
    // 只能放在当前QK/PV下发之后。未ready时一次探测就返回。
    __aicore__ inline void Advance(uint32_t remainingTiles,uint32_t query) {
        query_=query;
        if (Done()) return;
        const uint64_t start=Clock();
        const bool available=TryReady();
        Add(1,start);
        if (available && cursor_<end_) {
            Stamp(27);
            const uint64_t update=Clock();
            // 含当前tile，按剩余推进机会均摊；最后一次常规推进处理所有余量。
            const uint32_t chunk=(end_-cursor_+remainingTiles-1)/remainingTiles;
            const uint32_t stop=cursor_+chunk;
            if (profile_) ++result_[5];
            for (;cursor_<stop;++cursor_) {
                const int32_t token=records_[cursor_].token,slot=records_[cursor_].slot;
                const int32_t victim=records_[cursor_].victim_token;
                if (token<0 || uint32_t(token)>=capacity_ || slot<0 || uint32_t(slot)>=slots_ ||
                    victim < -1 || (victim>=0 && uint32_t(victim)>=capacity_)) {
                    result_[0]=0x3405; break;
                }
                if (victim==token) { // 原位hit重传仍计入处理记录，但没有mirror写入。
                    if (profile_) ++result_[6];
                    continue;
                }
                if (victim>=0) mirror_[victim]=-1;
                mirror_[token]=slot;
                if (profile_) { ++result_[6]; result_[7]+=1+(victim>=0); }
            }
            Add(2,update); Stamp(31);
        }
        Add(4,start);
    }
    __aicore__ inline void FinishQuery() {
        const uint64_t start=GetSystemCycle(),tail=Clock();
        while (!Done()) {
            Advance(1,query_); // 本owner最后一个query的常规tile之后才ready，才进入尾部补齐。
            if (!ready_ && GetSystemCycle()-start>=kCompletionTimeoutCycles) result_[0]=0x3402;
        }
        Add(3,tail);
        auto* message=reinterpret_cast<__ssbuf__ uint32_t*>(mailbox_);
        for (uint32_t i=0;i<8;++i) {
            message[i*2]=uint32_t(result_[i]); message[i*2+1]=uint32_t(result_[i]>>32);
        }
        // done只发布结果；mirror GM可见性仍依赖独立kernel退出。
        CrossCoreSetFlag<4,PIPE_S>(kMirrorDone);
        CrossCoreSetFlag<4,PIPE_S>(kMirrorDone+16);
        ackPending_=true;
    }
    __aicore__ inline void DrainAck() {
        if (!ackPending_) return;
        CrossCoreWaitFlag<4,PIPE_S>(kMirrorAck);
        CrossCoreWaitFlag<4,PIPE_S>(kMirrorAck+16);
        ackPending_=false;
    }
private:
    __aicore__ inline uint64_t Clock() const { return profile_ ? GetSystemCycle():0; }
    __aicore__ inline void Add(uint32_t i,uint64_t start) { if (profile_) result_[i]+=Clock()-start; }
    __aicore__ inline bool Done() const { return result_[0] || (ready_ && cursor_==end_); }
    __aicore__ inline void Stamp(uint16_t phase) const {
#if SFA_MARKSTAMP
        if (batch_<32) MarkStamp<PIPE_S>(uint16_t(batch_*128+query_*32+phase));
#endif
    }
    __aicore__ inline bool TryReady() {
        if (ready_ || result_[0]) return ready_ && !result_[0];
        RefreshCompletion(completion_);
        if (*reinterpret_cast<__gm__ const volatile uint64_t*>(completion_)!=generation_) return false;
        const auto* h=reinterpret_cast<__gm__ const volatile remote_du::Response*>(reply_);
        if (h->generation!=generation_ || h->status) { result_[0]=h->status ? h->status:0x3403; return false; }
        if (h->version!=remote_du::kVersion) { result_[0]=0x3408; return false; }
        const auto* offsets=reinterpret_cast<__gm__ const volatile uint32_t*>(reply_+remote_du::kOffsetsOffset);
        cursor_=offsets[batch_%16]; end_=offsets[batch_%16+1];
        if (end_<cursor_ || end_>h->missCount || h->missCount>remote_du::kMaxMisses) {
            result_[0]=0x3404; return false;
        }
        records_=reinterpret_cast<__gm__ const volatile remote_du::Install*>(reply_+remote_du::kRecordsOffset);
        ready_=true; Stamp(28); return true;
    }
    __gm__ const ReplyView* ctx_=nullptr;
    __gm__ const int32_t* rows_=nullptr;
    __gm__ const uint64_t *generations_=nullptr,*ticket_=nullptr;
    __gm__ int32_t *mirrorBase_=nullptr,*mirror_=nullptr;
    __gm__ const volatile remote_du::Install* records_=nullptr;
    uint64_t generation_=0,reply_=0,completion_=0,result_[8]{};
    uint32_t mailbox_=0,batch_=0,query_=0,capacity_=0,slots_=0,cursor_=0,end_=0,mirrorStride_=0;
    bool profile_=false,ready_=false,ackPending_=false;
};

// 两AIV都消费done/ACK，只有subblock0记录AIC工作，避免重复统计。
__aicore__ inline void ReadMirrorResult(uint32_t mailbox,uint64_t& error,uint64_t* stats,bool profile) {
    const uint64_t start=profile ? GetSystemCycle():0;
    CrossCoreWaitFlag<4,PIPE_S>(kMirrorDone);
    const auto* message=reinterpret_cast<__ssbuf__ const uint32_t*>(mailbox);
    const uint64_t remoteError=uint64_t(message[0])|(uint64_t(message[1])<<32);
    if (!error) error=remoteError;
    if (profile) {
        stats[23]=GetSystemCycle()-start;
        if (GetSubBlockIdx()==0) {
            for (uint32_t i=1;i<8;++i)
                stats[15+i]=uint64_t(message[i*2])|(uint64_t(message[i*2+1])<<32);
            stats[6]=stats[19]; // AIC active，不是AIV wait；profile v4明确区分。
        }
    }
    CrossCoreSetFlag<4,PIPE_S>(kMirrorAck);
}
} // namespace copy_sfa
