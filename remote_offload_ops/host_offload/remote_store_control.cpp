// SPDX-License-Identifier: Apache-2.0
#include "remote_store_control.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <sstream>
#include <netdb.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>

namespace remote_store {
namespace {
struct Socket { int fd; ~Socket() { if(fd>=0) ::close(fd); } };
void Timeout(int fd,uint32_t ms) {
    timeval t{long(ms/1000),int(ms%1000)*1000};
    setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&t,sizeof(t));
    setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&t,sizeof(t));
#ifdef SO_NOSIGPIPE
    int yes=1; setsockopt(fd,SOL_SOCKET,SO_NOSIGPIPE,&yes,sizeof(yes));
#endif
}
void Io(int fd,void* data,size_t size,bool write) {
    auto* p=static_cast<uint8_t*>(data);
    while(size) {
#ifdef MSG_NOSIGNAL
        constexpr int flags=MSG_NOSIGNAL;
#else
        constexpr int flags=0;
#endif
        const auto n=write ? send(fd,p,size,flags) : recv(fd,p,size,0);
        if(n<0 && errno==EINTR) continue;
        if(n<=0) throw std::runtime_error("Store socket closed or timed out");
        p+=n; size-=size_t(n);
    }
}
Writer Header(Op op,uint32_t status,uint64_t store,uint64_t bytes) {
    Writer w; w.U32(kControlMagic); w.U32(kControlVersion); w.U32(uint32_t(op)); w.U32(status);
    w.U64(store); w.U64(bytes); return w;
}
struct Message { Op op; uint32_t status; uint64_t store; std::vector<uint8_t> body; };
Message Receive(int fd) {
    std::vector<uint8_t> header(32); Io(fd,header.data(),header.size(),false); Reader r(header);
    if(r.U32()!=kControlMagic || r.U32()!=kControlVersion) throw std::invalid_argument("Store wire mismatch");
    Message m; m.op=Op(r.U32()); m.status=r.U32(); m.store=r.U64(); const auto size=r.U64();
    if(size>kMaxControlBytes) throw std::invalid_argument("Store message too large");
    m.body.resize(size);
    if(size) Io(fd,m.body.data(),size,false);
    return m;
}
void Send(int fd,Op op,uint32_t status,uint64_t store,const Writer& body,
    const uint8_t* payload=nullptr,size_t payloadBytes=0) {
    auto header=Header(op,status,store,body.bytes.size()+payloadBytes);
    // scatter/gather 发送不拼接 payload，也不将 header/元数据拆成多次小包发送。
    iovec parts[3]={{header.bytes.data(),header.bytes.size()}};
    size_t count=1;
    if(!body.bytes.empty()) parts[count++]={const_cast<uint8_t*>(body.bytes.data()),body.bytes.size()};
    if(payloadBytes) parts[count++]={const_cast<uint8_t*>(payload),payloadBytes};
    size_t first=0;
    while(first<count) {
        msghdr message{}; message.msg_iov=parts+first; message.msg_iovlen=count-first;
#ifdef MSG_NOSIGNAL
        constexpr int flags=MSG_NOSIGNAL;
#else
        constexpr int flags=0;
#endif
        auto n=sendmsg(fd,&message,flags);
        if(n<0 && errno==EINTR) continue;
        if(n<=0) throw std::runtime_error("Store socket closed or timed out");
        size_t sent=size_t(n);
        while(first<count && sent>=parts[first].iov_len) { sent-=parts[first].iov_len; ++first; }
        if(first<count) {
            parts[first].iov_base=static_cast<uint8_t*>(parts[first].iov_base)+sent;
            parts[first].iov_len-=sent;
        }
    }
}
void EncodeDone(Writer& w,const Done& d) { w.U64(d.handle); w.U64(d.version); w.U32(d.pages); }
Done DecodeDone(Reader& r) { Done d; d.handle=r.U64(); d.version=r.U64(); d.pages=r.U32(); return d; }
const char* OpName(Op op) {
    switch(op) {
    case Op::Open:return "OPEN"; case Op::Create:return "CREATE"; case Op::Put:return "PUT";
    case Op::Wait:return "PUT_DONE"; case Op::Snapshot:return "SNAPSHOT";
    case Op::Lease:return "LEASE"; case Op::Close:return "CLOSE";
    case Op::DebugRead:return "DEBUG_READ";
    case Op::ReservePut:return "RESERVE_PUT"; case Op::CompletePut:return "COMPLETE_PUT";
    case Op::Backing:return "BACKING";
    case Op::CurrentDone:return "CURRENT_DONE";
    default:return "UNKNOWN";
    }
}
std::string BatchSummary(const std::vector<Handle>& h,const std::vector<uint32_t>& pages) {
    std::ostringstream out;
    // 每个 handle 一条摘要，保留页面范围和实际条数；不逐页打印 KV 内容。
    for(size_t i=0;i<h.size();++i) {
        if(std::find(h.begin(),h.begin()+i,h[i])!=h.begin()+i) continue;
        uint32_t low=pages[i],high=pages[i]; size_t count=0;
        for(size_t j=i;j<h.size();++j) if(h[j]==h[i]) {
            low=std::min(low,pages[j]);high=std::max(high,pages[j]);++count;
        }
        out<<" handle="<<h[i]<<" page_min="<<low<<" page_max="<<high<<" count="<<count;
    }
    return out.str();
}
void EncodeBatch(Writer& w,const std::vector<Handle>& handles,const std::vector<uint32_t>& pages) {
    if(handles.size()!=pages.size() || handles.size()>kMaxPutPages) throw std::invalid_argument("invalid Store batch");
    w.U32(uint32_t(handles.size())); for(size_t i=0;i<handles.size();++i) { w.U64(handles[i]); w.U32(pages[i]); }
}
void DecodeBatch(Reader& r,std::vector<Handle>& h,std::vector<uint32_t>& p) {
    const auto n=r.U32(); if(n>kMaxPutPages) throw std::invalid_argument("Store batch too large");
    h.resize(n); p.resize(n); for(uint32_t i=0;i<n;++i) { h[i]=r.U64(); p[i]=r.U32(); }
}
} // namespace
Client::Client(std::string endpoint,uint64_t expected,std::shared_ptr<Store> local)
    :endpoint_(std::move(endpoint)),local_(std::move(local)) {
    if(local_) { id_=local_->id(); layout_=local_->layout(); features_=kStoreFeatures; }
    else {
        Writer w; auto bytes=Call(Op::Open,w); Reader r(bytes); id_=r.U64();
        layout_.layers=r.U32(); layout_.requests=r.U32(); layout_.capacity=r.U32(); features_=r.U64(); r.End();
    }
    if(expected && expected!=id_) throw std::invalid_argument("Store instance changed");
}
std::vector<uint8_t> Client::Call(Op op,const Writer& body,uint32_t timeout,
    const uint8_t* payload,size_t payloadBytes) {
    const auto colon=endpoint_.rfind(':');
    if(colon==std::string::npos) throw std::invalid_argument("Store endpoint must be host:port");
    addrinfo hints{},*addresses=nullptr; hints.ai_family=AF_INET; hints.ai_socktype=SOCK_STREAM;
    if(getaddrinfo(endpoint_.substr(0,colon).c_str(),endpoint_.substr(colon+1).c_str(),&hints,&addresses))
        throw std::runtime_error("cannot resolve Store endpoint");
    Socket socket{::socket(addresses->ai_family,SOCK_STREAM,0)};
    Timeout(socket.fd,timeout+1000);
    const int connected=::connect(socket.fd,addresses->ai_addr,addresses->ai_addrlen); freeaddrinfo(addresses);
    if(connected<0) throw std::runtime_error("cannot connect to Store endpoint: "+endpoint_);
    Send(socket.fd,op,0,id_,body,payload,payloadBytes);
    auto response=Receive(socket.fd);
    if(response.op!=op || (id_ && response.store!=id_)) throw std::runtime_error("Store response identity mismatch");
    if(response.status) throw std::runtime_error(std::string(response.body.begin(),response.body.end()));
    return std::move(response.body);
}
Handle Client::Create(uint64_t ns,uint64_t key,uint32_t capacity) {
    if(local_) return local_->Create(ns,key,capacity);
    Writer w; w.U64(ns); w.U64(key); w.U32(capacity); auto bytes=Call(Op::Create,w); Reader r(bytes);
    auto handle=r.U64(); r.End(); return handle;
}
DebugPages Client::DebugRead(Handle h,uint32_t layer,uint32_t first,uint32_t count,uint64_t version) {
    if(local_) return local_->DebugRead(h,layer,first,count,version);
    if(!(features_&kDebugReadPages)) throw std::runtime_error("Store does not support DEBUG_READ; rebuild Store");
    if(layer>=layout_.layers || !count || count>kMaxDebugPages)
        throw std::invalid_argument("DEBUG_READ expects a valid layer and 1..16 pages");
    Writer w; w.U64(h); w.U64(version); w.U32(layer); w.U32(first); w.U32(count);
    auto bytes=Call(Op::DebugRead,w); Reader r(bytes); DebugPages out; out.done=DecodeDone(r);
    out.layer=r.U32(); out.first=r.U32(); out.count=r.U32(); const auto closed=r.U32(); out.closed=closed;
    if(out.done.handle!=h || (version && out.done.version!=version) || !out.done.version ||
        out.layer!=layer || out.first!=first || out.count!=count || closed>1 ||
        first>out.done.pages || count>out.done.pages-first)
        throw std::runtime_error("invalid DEBUG_READ response");
    auto* raw=r.Raw(uint64_t(count)*kPageBytes); out.bytes.assign(raw,raw+uint64_t(count)*kPageBytes); r.End();
    return out;
}
void Client::Put(uint32_t l,const std::vector<Handle>& h,const std::vector<uint32_t>& p,const uint8_t* data,size_t size) {
    if(size!=h.size()*kPageBytes) throw std::invalid_argument("PUT byte count mismatch");
    if(h.empty()) return;
    if(local_) { local_->Put(l,h,p,data,size); return; }
    // 同步 RPC 完成前调用者保持 data 有效；不复制到 Writer 或第二份 request。
    Writer w; w.bytes.reserve(16+h.size()*12); w.U32(l); EncodeBatch(w,h,p); Call(Op::Put,w,30000,data,size);
}
PutReservation Client::ReservePut(uint64_t writer,const std::vector<PutTarget>& targets) {
    if(!(features_&kDirectPut) || targets.empty() || targets.size()>kMaxDirectPutPages)
        throw std::invalid_argument("Store lacks direct PUT or reservation size invalid");
    if(local_) return local_->ReservePut(writer,targets);
    Writer w; w.U64(writer); w.U32(uint32_t(targets.size()));
    for(const auto& t:targets) { w.U64(t.handle); w.U32(t.layer); w.U32(t.page); }
    const auto bytes=Call(Op::ReservePut,w); Reader r(bytes); PutReservation result;
    result.id=r.U64(); const auto n=r.U32();
    if(n!=targets.size()) throw std::runtime_error("PUT reservation count mismatch");
    result.refs.resize(n);
    for(auto& ref:result.refs) { ref.region=r.U32(); ref.offset=r.U64(); }
    r.End(); return result;
}
void Client::CompletePut(uint64_t reservation,bool success) {
    if(local_) { local_->CompletePut(reservation,success); return; }
    Writer w; w.U64(reservation); w.U32(success); const auto bytes=Call(Op::CompletePut,w); Reader(bytes).End();
}
std::vector<Done> Client::CompletePutAndGetDone(uint64_t reservation,bool success,const std::vector<Handle>& handles) {
    if(local_) return local_->CompletePutAndGetDone(reservation,success,handles);
    if(reservation) CompletePut(reservation,success);
    return CurrentDone(handles);
}
std::pair<std::string,uint64_t> Client::Backing() {
    if(local_) return {local_->backing(),local_->backingBytes()};
    if(!(features_&kDirectPut)) throw std::runtime_error("Store lacks direct PUT; rebuild Store");
    Writer w; const auto bytes=Call(Op::Backing,w); Reader r(bytes);
    auto path=r.Text(); const auto size=r.U64(); r.End(); return {path,size};
}
std::vector<Done> Client::CurrentDone(const std::vector<Handle>& handles) {
    if(handles.size()>32) throw std::invalid_argument("CURRENT_DONE expects at most 32 rows");
    if(local_) return local_->CurrentDone(handles);
    Writer w; w.U32(handles.size()); for(auto h:handles) w.U64(h);
    const auto bytes=Call(Op::CurrentDone,w); Reader r(bytes);
    if(r.U32()!=handles.size()) throw std::runtime_error("CURRENT_DONE count mismatch");
    std::vector<Done> result; result.reserve(handles.size());
    for(size_t i=0;i<handles.size();++i) {
        auto d=DecodeDone(r);
        if(d.handle!=handles[i]) {
            throw std::runtime_error("CURRENT_DONE handle mismatch");
        }
        result.push_back(d);
    }
    r.End(); return result;
}
std::vector<Done> Client::Wait(const std::vector<Handle>& h,const std::vector<uint32_t>& p,uint32_t ms) {
    if(h.empty() && p.empty()) return {};
    if(!ms || ms>30000) throw std::invalid_argument("PUT_DONE timeout must be 1..30000 ms");
    if(local_) return local_->Wait(h,p,ms);
    Writer w; w.U32(ms); EncodeBatch(w,h,p); auto bytes=Call(Op::Wait,w,ms); Reader r(bytes);
    const auto n=r.U32(); if(n!=h.size()) throw std::runtime_error("PUT_DONE count mismatch");
    std::vector<Done> result; result.reserve(n);
    for(uint32_t i=0;i<n;++i) { auto d=DecodeDone(r); if(d.handle!=h[i] || d.pages<p[i]) throw std::runtime_error("PUT_DONE mismatch"); result.push_back(d); }
    r.End(); return result;
}
Snapshot Client::Get(Handle h,uint64_t v) {
    if(local_) return local_->Get(h,v);
    Writer w; w.U64(h); w.U64(v); auto bytes=Call(Op::Snapshot,w); Reader r(bytes);
    Snapshot s; s.store=id_; s.done=DecodeDone(r); s.layout.layers=r.U32(); s.layout.requests=r.U32(); s.layout.capacity=r.U32();
    s.backing=r.Text(); s.backingBytes=r.U64(); const auto n=r.U32();
    if(s.done.handle!=h || s.done.version!=v || n!=uint64_t(s.layout.layers)*s.done.pages || n>(r.size-r.pos)/12)
        throw std::runtime_error("invalid Store snapshot");
    s.refs.resize(n); for(auto& ref:s.refs) { ref.region=r.U32(); ref.offset=r.U64(); }
    r.End(); return s;
}
void Client::Lease(Handle h,uint64_t version,int delta) {
    if(local_) { local_->Lease(h,version,delta); return; }
    Writer w; w.U64(h); w.U64(version); w.U32(uint32_t(delta)); Call(Op::Lease,w);
}
void Client::Close(const std::vector<Handle>& h) {
    if(local_) { local_->Close(h); return; }
    Writer w; w.U32(uint32_t(h.size())); for(auto handle:h) w.U64(handle); Call(Op::Close,w);
}
ControlServer::ControlServer(Store& store,const std::string& ip,uint16_t port,bool traceLifecycle)
    :store_(store),traceLifecycle_(traceLifecycle) {
    Socket listener{::socket(AF_INET,SOCK_STREAM,0)}; int yes=1;
    setsockopt(listener.fd,SOL_SOCKET,SO_REUSEADDR,&yes,sizeof(yes));
    sockaddr_in addr{}; addr.sin_family=AF_INET; addr.sin_port=htons(port);
    if(inet_pton(AF_INET,ip.c_str(),&addr.sin_addr)!=1 || bind(listener.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)) || listen(listener.fd,64))
        throw std::runtime_error("cannot listen Store control");
    socklen_t len=sizeof(addr); getsockname(listener.fd,reinterpret_cast<sockaddr*>(&addr),&len); port_=ntohs(addr.sin_port);
    listener_=listener.fd; listener.fd=-1; workers_.reserve(64); thread_=std::thread([this]{Serve();});
}
ControlServer::~ControlServer() { Stop(); }
void ControlServer::Stop() {
    stop_.store(true); if(thread_.joinable()) thread_.join();
    for(auto& worker:workers_) worker.get();
    workers_.clear();
    if(listener_>=0) { ::close(listener_); listener_=-1; }
}
void ControlServer::Serve() {
    while(!stop_.load()) {
        workers_.erase(std::remove_if(workers_.begin(),workers_.end(),[](auto& f) {
            if(f.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return false;
            f.get(); return true;
        }),workers_.end());
        pollfd p{listener_,POLLIN,0}; if(poll(&p,1,100)<=0) continue;
        int fd=accept(listener_,nullptr,nullptr); if(fd<0) continue;
        if(workers_.size()==64) { ::close(fd); continue; }
        workers_.emplace_back(std::async(std::launch::async,[this,fd]{Handle(fd);}));
    }
}
void ControlServer::Handle(int fd) {
    Socket socket{fd}; Timeout(fd,31000); Op op=static_cast<Op>(0);
    const auto rpc=traceLifecycle_?nextRpc_.fetch_add(1):0;
    if(traceLifecycle_) Trace(rpc,"ACCEPT",static_cast<Op>(0));
    try {
        auto m=Receive(fd); op=m.op;
        if(traceLifecycle_) Trace(rpc,"BEGIN",op,"body_bytes="+std::to_string(m.body.size()));
        if(m.status || (op!=Op::Open && m.store!=store_.id())) throw std::invalid_argument("Store identity mismatch");
        Reader r(m.body); Writer w;
        switch(op) {
        case Op::Open: {
            r.End(); auto l=store_.layout(); w.U64(store_.id()); w.U32(l.layers); w.U32(l.requests); w.U32(l.capacity);
            if(traceLifecycle_) Trace(rpc,"LAYOUT",op,"layers="+std::to_string(l.layers)+
                " requests="+std::to_string(l.requests)+" capacity="+std::to_string(l.capacity));
            w.U64(kStoreFeatures); break;
        }
        case Op::Create: {
            auto ns=r.U64(),key=r.U64(); auto capacity=r.U32(); r.End();
            auto h=store_.Create(ns,key,capacity); w.U64(h);
            if(traceLifecycle_) Trace(rpc,"CREATED",op,"namespace="+std::to_string(ns)+" key="+std::to_string(key)+
                " handle="+std::to_string(h)+" capacity="+std::to_string(capacity));
            break;
        }
        case Op::Put: {
            auto l=r.U32(); std::vector<remote_store::Handle> h; std::vector<uint32_t> p; DecodeBatch(r,h,p);
            auto size=h.size()*kPageBytes; auto* data=r.Raw(size); r.End();
            const auto detail=traceLifecycle_?"layer="+std::to_string(l)+" bytes="+std::to_string(size)+BatchSummary(h,p):"";
            if(traceLifecycle_) Trace(rpc,"COPY_BEGIN",op,detail);
            store_.Put(l,h,p,data,size);
            if(traceLifecycle_) Trace(rpc,"LAYER_READY",op,detail);
            break;
        }
        case Op::ReservePut: {
            const auto writer=r.U64(); const auto n=r.U32();
            if(!writer || !n || n>kMaxDirectPutPages) throw std::invalid_argument("invalid direct PUT reservation");
            std::vector<PutTarget> targets(n);
            for(auto& t:targets) { t.handle=r.U64(); t.layer=r.U32(); t.page=r.U32(); }
            r.End(); const auto reserved=store_.ReservePut(writer,targets);
            w.U64(reserved.id); w.U32(n);
            for(const auto& ref:reserved.refs) { w.U32(ref.region); w.U64(ref.offset); }
            break;
        }
        case Op::CompletePut: {
            const auto id=r.U64(); const auto success=r.U32(); r.End();
            if(success>1) throw std::invalid_argument("invalid PUT completion status");
            store_.CompletePut(id,success!=0); break;
        }
        case Op::Backing: {
            r.End(); w.Text(store_.backing()); w.U64(store_.backingBytes()); break;
        }
        case Op::CurrentDone: {
            const auto n=r.U32(); if(n>32) throw std::invalid_argument("too many CURRENT_DONE rows");
            std::vector<remote_store::Handle> handles(n); for(auto& h:handles) h=r.U64(); r.End();
            const auto done=store_.CurrentDone(handles); w.U32(n);
            for(const auto& d:done) EncodeDone(w,d);
            break;
        }
        case Op::Wait: {
            auto ms=r.U32(); if(!ms || ms>30000) throw std::invalid_argument("invalid wait timeout");
            std::vector<remote_store::Handle> h; std::vector<uint32_t> p; DecodeBatch(r,h,p); r.End();
            if(traceLifecycle_) Trace(rpc,"WAIT_BEGIN",op,"target_full_pages:"+BatchSummary(h,p));
            auto done=store_.Wait(h,p,ms); w.U32(uint32_t(done.size()));
            for(auto d:done) {
                EncodeDone(w,d);
                if(traceLifecycle_) Trace(rpc,"READY",op,"handle="+std::to_string(d.handle)+
                    " version="+std::to_string(d.version)+" full_pages="+std::to_string(d.pages));
            }
            break;
        }
        case Op::Snapshot: {
            auto h=r.U64(),v=r.U64(); r.End(); auto s=store_.Get(h,v); EncodeDone(w,s.done);
            if(traceLifecycle_) Trace(rpc,"SNAPSHOT",op,"handle="+std::to_string(h)+" version="+std::to_string(v));
            w.U32(s.layout.layers); w.U32(s.layout.requests); w.U32(s.layout.capacity); w.Text(s.backing); w.U64(s.backingBytes);
            w.U32(uint32_t(s.refs.size())); for(auto ref:s.refs) {w.U32(ref.region);w.U64(ref.offset);} break;
        }
        case Op::DebugRead: {
            const auto h=r.U64(),v=r.U64(); const auto l=r.U32(),first=r.U32(),count=r.U32(); r.End();
            const auto result=store_.DebugRead(h,l,first,count,v);
            EncodeDone(w,result.done); w.U32(l); w.U32(first); w.U32(count); w.U32(result.closed);
            // 原始页单独发送，不拼接进Writer；Store锁已释放。
            Send(fd,op,0,store_.id(),w,result.bytes.data(),result.bytes.size());
            if(traceLifecycle_) Trace(rpc,"ACK_SENT",op,"handle="+std::to_string(h)+
                " layer="+std::to_string(l)+" first="+std::to_string(first)+" pages="+std::to_string(count));
            return;
        }
        case Op::Lease: {
            auto h=r.U64(),v=r.U64(); auto delta=int32_t(r.U32()); r.End(); store_.Lease(h,v,delta);
            if(traceLifecycle_) Trace(rpc,"LEASE_UPDATED",op,"handle="+std::to_string(h)+" version="+std::to_string(v)+
                " delta="+std::to_string(delta));
            break;
        }
        case Op::Close: {
            auto n=r.U32(); if(n>kMaxPutPages) throw std::invalid_argument("CLOSE too large");
            std::vector<remote_store::Handle> h(n); for(auto& item:h)item=r.U64(); r.End(); store_.Close(h);
            if(traceLifecycle_) for(auto handle:h) Trace(rpc,"CLOSED",op,"handle="+std::to_string(handle)+" backing_retained=1");
            break;
        }
        default: throw std::invalid_argument("unknown Store operation");
        }
        Send(fd,op,0,store_.id(),w);
        if(traceLifecycle_) Trace(rpc,"ACK_SENT",op);
    } catch(const std::exception& e) {
        if(traceLifecycle_) Trace(rpc,"ERROR",op,e.what());
        try { Writer error; error.Raw(e.what(),std::strlen(e.what())); Send(fd,op,1,store_.id(),error); } catch(...) {}
    }
}
void ControlServer::Trace(uint64_t rpc,const char* phase,Op op,const std::string& detail) {
    const auto us=std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    std::fprintf(stdout,"MEMPOOL_LIFECYCLE time_us=%lld port=%u store=%llu rpc=%llu op=%s phase=%s %s\n",
        static_cast<long long>(us),unsigned(port_),static_cast<unsigned long long>(store_.id()),
        static_cast<unsigned long long>(rpc),OpName(op),phase,detail.c_str());
    std::fflush(stdout);
}
} // namespace remote_store
