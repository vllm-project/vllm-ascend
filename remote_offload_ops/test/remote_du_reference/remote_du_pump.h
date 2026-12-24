// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "remote_du_session.h"
#include <functional>
namespace remote_du {
// 写回的每个区间互不覆盖。单个 SQ/CQ owner 调用 Tick；网络等待不阻塞另一组 CPU。
class Pump {
public:
    using Write=std::function<void(uint32_t,uint64_t,uint32_t,bool)>;
    using Completed=std::function<bool(uint32_t)>;
    using Report=std::function<void(uint32_t,double,double,uint32_t)>;
    Pump(Session& session,uint8_t* replies,uint64_t pipelineBytes,Write write,Completed completed,Report report)
        : session_(session),replies_(replies),chunkTokens_(pipelineBytes ? uint32_t(pipelineBytes/kTokenBytes) : kMaxMisses),
          write_(write),completed_(completed),report_(report)
    { if (!chunkTokens_) throw std::invalid_argument("pipeline chunk is smaller than one token"); }
    bool Start(uint32_t id,const Request& r,const Descriptor* d,const int32_t* topk) {
        if (!session_.Start(id,r,d,topk,replies_+id*kReplyStride)) return false;
        states_[id]={}; states_[id].stage=1; states_[id].start=Session::Clock::now(); return true;
    }
    void Tick(uint32_t id) {
        auto& s=states_[id]; if (!s.stage) return;
        if (s.stage==1) {
            if (!session_.PollPrepare(id)) return;
            s.total=session_.response(id).status ? 0 : session_.response(id).missCount;
            s.stage=2;
            if (s.total) StartChunk(id);
        }
        if (s.stage==2) {
            if (s.gathering && session_.PollGather(id)) { s.gathering=false; s.ready=true; }
            if (s.pending && completed_(id)) s.pending=false;
            if (s.ready && !s.pending) {
                write_(id,kPayloadOffset+uint64_t(s.begin)*kTokenBytes,(s.end-s.begin)*kTokenBytes,false);
                s.pending=true; s.ready=false; ++s.chunks; s.begin=s.end;
                if (s.begin<s.total) StartChunk(id);
            }
            if (s.begin!=s.total || s.pending || s.gathering) return;
            // header 中的 gatherNs 此时完整。payload 和 records 都完成后才发布 completion。
            const auto& r=session_.response(id);
            std::memcpy(replies_+id*kReplyStride,&r,sizeof(r));
            write_(id,0,r.status ? sizeof(Response) : uint32_t(kRecordsOffset+uint64_t(r.missCount)*sizeof(Install)),false);
            s.stage=3; return;
        }
        if (s.stage==3) {
            if (!completed_(id)) return;
            write_(id,0,8,true); s.stage=4; return;
        }
        if (s.stage==4) {
            if (!completed_(id)) return;
            s.replyUs=Session::Ns(s.start)/1000.0;
            if (session_.response(id).status) throw std::runtime_error("remote DU request failed");
            session_.StartCommit(id); s.stage=5;
        }
        if (s.stage==5 && session_.PollCommit(id)) {
            const double serviceUs=Session::Ns(s.start)/1000.0;
            report_(id,s.replyUs,serviceUs,s.chunks);
            session_.Finish(id); s.stage=0;
        }
    }
private:
    struct State {
        uint32_t stage=0,begin=0,end=0,total=0,chunks=0;
        bool gathering=false,ready=false,pending=false;
        double replyUs=0; Session::Clock::time_point start{};
    };
    void StartChunk(uint32_t id) {
        auto& s=states_[id]; s.end=std::min(s.total,s.begin+chunkTokens_);
        session_.StartGather(id,s.begin,s.end); s.gathering=true;
    }
    Session& session_; uint8_t* replies_; uint32_t chunkTokens_;
    Write write_; Completed completed_; Report report_; std::array<State,2> states_;
};
} // namespace remote_du
