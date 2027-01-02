// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "remote_store_binding.h"
#include "remote_du_session.h"
#include <algorithm>
#include <cerrno>
#include <sys/socket.h>
namespace remote_du {
// Poll owner 同时推进数据面与控制面。收取控制帧不阻塞 CQ，REFRESH/解绑只在
// 收齐 frame 且所有 row 与 Host 提供的真实 APPLIED 对齐后进行。
template<class Engine>
class BasicSessionControl {
public:
    BasicSessionControl(int fd,const std::string& endpoint,Engine& s,std::shared_ptr<remote_store::Store> local={})
        :fd_(fd),endpoint_(endpoint),session_(s),
        frame_(sizeof(SessionControlHeader)+std::max<uint64_t>(sizeof(StepBegin),
            uint64_t(s.config().requests)*(sizeof(BindSpec)+uint64_t(s.config().layers)*sizeof(uint64_t)))),
        applied_(uint64_t(s.config().layers)*s.config().requests),local_(std::move(local)) {}
    // 返回 true 表示 DRAIN 成功，不得继续接受 command。
    bool Tick() {
        if(fd_<0) return false;
        if(received_<needed_) {
            const auto n=recv(fd_,frame_.data()+received_,needed_-received_,MSG_DONTWAIT);
            if(n<0 && (errno==EAGAIN || errno==EWOULDBLOCK || errno==EINTR)) return false;
            if(n==0) { fd_=-1; return false; } // 意外退出不伪造 APPLIED；引用保留到服务 teardown。
            if(n<0) throw std::runtime_error("DU control recv failed");
            received_+=n; if(received_<needed_) return false;
            if(needed_==sizeof(SessionControlHeader)) {
                std::memcpy(&header_,frame_.data(),sizeof(header_));
                if(header_.magic!=kSessionControlMagic || header_.rows!=session_.config().requests ||
                    header_.layers!=session_.config().layers ||
                    header_.store!=(session_.source() ? session_.source()->store : 0) || header_.status ||
                    (header_.op!=uint32_t(ControlOp::Refresh) && header_.op!=uint32_t(ControlOp::Drain) &&
                     header_.op!=uint32_t(ControlOp::StepBegin)) ||
                    header_.bytes!=(header_.op==uint32_t(ControlOp::StepBegin) ? sizeof(StepBegin) :
                        header_.rows*sizeof(BindSpec)+uint64_t(header_.layers)*header_.rows*8))
                    throw std::invalid_argument("invalid DU control frame");
                needed_=sizeof(header_)+header_.bytes; return false;
            }
        }
        if(header_.op==uint32_t(ControlOp::StepBegin)) {
            StepBegin step{}; std::memcpy(&step,frame_.data()+sizeof(header_),sizeof(step));
            session_.BeginStep(step);
            received_=0; needed_=sizeof(header_);
            return false; // 单向通知：不读APPLIED、不等待CQE、不发ACK。
        }
        const auto rows=session_.config().requests;
        std::memcpy(applied_.data(),frame_.data()+sizeof(header_)+rows*sizeof(BindSpec),applied_.size()*8);
        if(!session_.Quiescent(applied_)) return false;
        const bool drain=header_.op==uint32_t(ControlOp::Drain);
        try {
            if(drain) session_.ReleaseSource(applied_);
            else {
                std::vector<BindSpec> specs(rows); std::memcpy(specs.data(),frame_.data()+sizeof(header_),rows*sizeof(BindSpec));
                std::vector<uint64_t> handles,versions;
                for(const auto& spec:specs) { handles.push_back(spec.requestHandle); versions.push_back(spec.kvVersion); }
                auto next=remote_store::BindPages(endpoint_,header_.store,header_.layers,session_.config().sourceCapacity,
                    handles,versions,session_.source(),local_);
                for(uint32_t row=0;row<rows;++row) if(next->boundTokens[row]!=specs[row].boundTokens)
                    throw std::invalid_argument("REFRESH D_bound mismatch");
                session_.RefreshSource(next,applied_);
            }
            header_.status=0;
        } catch(const std::exception& e) {
            std::fprintf(stderr,"DU_CONTROL_ERROR %s\n",e.what()); header_.status=1;
        }
        return Reply(drain);
    }
private:
    bool Reply(bool drain) {
        header_.bytes=0;
#ifdef MSG_NOSIGNAL
        const auto n=send(fd_,&header_,sizeof(header_),MSG_NOSIGNAL);
#else
        const auto n=send(fd_,&header_,sizeof(header_),0);
#endif
        if(n!=ssize_t(sizeof(header_))) throw std::runtime_error("DU control ACK failed");
        received_=0; needed_=sizeof(header_);
        return drain && header_.status==0;
    }
    int fd_; std::string endpoint_; Engine& session_;
    std::vector<uint8_t> frame_;
    std::vector<uint64_t> applied_;
    size_t received_=0,needed_=sizeof(SessionControlHeader);
    SessionControlHeader header_{};
    std::shared_ptr<remote_store::Store> local_;
};
using SessionControl=BasicSessionControl<Session>;
}
