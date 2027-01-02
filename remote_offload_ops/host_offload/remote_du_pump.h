// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "remote_du_session.h"
#include <functional>
namespace remote_du {
// 每组一个最终completion；payload可分段提交，metadata及最终完成只提交一次。
// 单 SQ/CQ owner 推进；末条 CQE 后进入 POST_REPLY（快照/commit/预取），完成后才回收context。
// 末条 CQE 前不提交索引、不复用任何回包源区。
template<class Engine>
class BasicPump {
public:
    using Submit=std::function<void(uint32_t,uint32_t,uint32_t)>;
    using Completed=std::function<bool(uint32_t)>;
    using SubmitPayload=std::function<void(uint32_t,uint32_t,uint32_t)>; // id, byte offset, bytes
    BasicPump(Engine& session,uint8_t* replies,Submit submit,Completed completed,SubmitPayload payload={})
        : session_(session),replies_(replies),submit_(submit),completed_(completed),payload_(payload) {
        if(session_.replySegments()>1 && !payload_) throw std::invalid_argument("segmented reply needs payload submit");
    }
    template<class R,class D> bool Start(uint32_t id,const R& r,const D* d,const int32_t* topk) {
        if (!session_.Start(id,r,d,topk,replies_+id*kReplyStride)) return false;
        stages_[id]=1; segmentsSent_[id]=0; return true;
    }
    // 仅SelectionSession实例化：内部后继传输复用同一Pump/CQE生命周期，不伪造设备命令。
    bool StartNext(uint32_t id) {
        if (!session_.StartNext(id,replies_+id*kReplyStride)) return false;
        stages_[id]=1; segmentsSent_[id]=0; return true;
    }
    void Tick(uint32_t id) {
        auto& stage=stages_[id];
        if (stage==1) {
            if (!session_.PollPrepare(id)) return;
            if (!session_.response(id).missCount) { PublishReply(id); return; }
            if(session_.payloadChunkTokens(id) && !payload_)
                throw std::invalid_argument("pipelined DU reply needs payload submit");
            session_.StartGather(id); stage=2;
        }
        if (stage==2) {
            const auto chunk=session_.payloadChunkTokens(id);
            if (chunk) {
                const uint32_t count=session_.response(id).missCount;
                const uint32_t segments=(count+chunk-1)/chunk;
                while(segmentsSent_[id]<segments) {
                    const uint32_t begin=segmentsSent_[id]*chunk;
                    const uint32_t size=std::min(chunk,count-begin);
                    if(!session_.PayloadReady(id,begin,size)) return;
                    payload_(id,begin*kTokenBytes,size*kTokenBytes);
                    ++segmentsSent_[id];
                }
            }
            if (!session_.PollGather(id)) return;
            PublishReply(id); return;
        }
        if (stage==3) {
            if (!completed_(id)) return;
            session_.StartCommit(id); stage=4; // POST_REPLY；复用已有阶段握手，不增加额外dispatch。
        }
        if (stage==4 && session_.PollCommit(id)) {
            session_.Finish(id); stage=0;
        }
    }
private:
    void PublishReply(uint32_t id) {
        const auto& r=session_.response(id);
        std::memcpy(replies_+id*kReplyStride,&r,sizeof(r));
        submit_(id,session_.payloadChunkTokens(id) ? 0 : r.missCount*kTokenBytes,r.metadataBytes);
        stages_[id]=3;
    }
    Engine& session_; uint8_t* replies_;
    Submit submit_; Completed completed_; std::array<uint32_t,2> stages_{};
    SubmitPayload payload_; std::array<uint32_t,2> segmentsSent_{};
};
using Pump=BasicPump<Session>;
} // namespace remote_du
