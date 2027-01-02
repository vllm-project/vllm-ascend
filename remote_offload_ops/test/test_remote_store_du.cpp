// SPDX-License-Identifier: Apache-2.0
// 使用实际 Store socket、mmap 与生产 Session/Pump；只以回调替代无法在 Host 执行的 URMA DMA。
#include "../host_offload/remote_store_binding.h"
#include "../host_offload/remote_du_pump.h"
#include "../host_offload/remote_du_control.h"
#include "../host_offload/remote_selection_session.h"
#include "../host_offload/resident_blocks.h"
#include <cassert>
#include <functional>
#include <numeric>
#include <sys/wait.h>
#include <unistd.h>
using namespace remote_du;
static void Fails(const std::function<void()>& fn) {
    bool failed=false; try { fn(); } catch(const std::exception&) { failed=true; } assert(failed);
}
static uint8_t Value(uint32_t layer,uint32_t token,uint32_t byte) {
    return uint8_t((layer*71+token*11+byte*3+23)%251); // 不使用 FillToken，防止误回退 fixture
}
static void ReservedDirectSource(const std::string& path,bool embedded=false,bool deferred=false) {
    auto sharedStore=std::make_shared<remote_store::Store>(path,remote_store::Layout{2,2,8192},96*remote_store::kPageBytes);
    auto& store=*sharedStore;
    auto local=embedded ? sharedStore:nullptr;
    if(local) local->mapping()->PopulateForWrite();
    remote_store::ControlServer server(store,"127.0.0.1",0);
    const auto endpoint="127.0.0.1:"+std::to_string(server.port());
    remote_store::Client client(endpoint,store.id(),local);
    auto reserved=remote_store::ReservePages(endpoint,store.id(),2,8192,2,true,local);
    if(local) assert(reserved->mapping==store.mapping());
    Init init{}; init.version=deferred ? kDeferredSelectionVersion:kSelectionVersion; init.requests=init.batch=2; init.layers=2;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256;
    init.reserved=kInitReserved|kInitDirectPut|kInitGroupGather;
    ExecutionOptions options; options.workers=1; options.validateTopk=true;
    SelectionSession session(init,std::vector<int32_t>(2*4096,-1),{{0,{1}}},1,{},options,{},reserved);
    assert(session.source()->handles==std::vector<uint64_t>({0,0}));
    for(auto base:session.source()->bases) assert(!base); // 无fixture或虚假请求页。
    const auto h=client.Create(7,1,8192);
    std::vector<uint8_t> data(16*remote_store::kPageBytes,19);
    std::vector<uint32_t> ids(16); std::iota(ids.begin(),ids.end(),0);
    for(uint32_t l=0;l<2;++l) client.Put(l,std::vector<uint64_t>(16,h),ids,data.data(),data.size());
    const auto ready=client.Wait({h},{16},1000)[0];
    auto bound=remote_store::BindPages(endpoint,store.id(),2,8192,{h,0},{ready.version,0},reserved,local);
    std::vector<uint64_t> applied(4,0);
    session.RefreshSource(bound,applied);
    const auto* pointers=session.source()->bases.data();
    const std::vector<remote_store::PutTarget> targets{{h,0,16},{h,1,16}};
    if(deferred) {
        Fails([&] { session.StageSource({{h,0,16}}); }); // 不完整层集合不得扩大本地候选区间。
    }
    // 真正跑过一轮生产DU/gather/commit，再验证PUT携带的APPLIED可释放旧plan。
    std::vector<uint8_t> reply(kReplyStride);
    std::vector<int32_t> topk(4*2048);
    for(uint32_t q=0;q<4;++q) std::iota(topk.begin()+q*2048,topk.begin()+(q+1)*2048,deferred ? 16+int32_t(q)*16:0);
    Request request{}; request.version=init.version; request.mode=kMode;
    request.generation=2; request.batch=1; request.layer=1; request.payloadBytes=4*2048*4;
    const SelectionFields fields{2,0,0,uint32_t(SelectionOperation::DuAndGather),0};
    std::memcpy(request.reserved,&fields,sizeof(fields));
    DescriptorV4 descriptor{h,0,ready.version,0,deferred ? 2176U:0U};
    uint32_t earlyBytes=0;
    BasicPump<SelectionSession> pump(session,reply.data(),[&](uint32_t id,uint32_t bytes,uint32_t) {
        assert(bytes+earlyBytes==session.response(id).missCount*kTokenBytes);
        earlyBytes=0;
    },[](uint32_t){return true;},[&](uint32_t id,uint32_t offset,uint32_t bytes) {
        assert(offset==earlyBytes && session.PayloadReady(id,offset/kTokenBytes,bytes/kTokenBytes));
        earlyBytes+=bytes;
    });
    if(deferred) {
        assert(!pump.Start(0,request,&descriptor,topk.data())); // GET先被扫描，不误报，也不提前启动DU。
        assert(!session.active(0));
        session.StageSource(targets);
        Fails([&] { session.StageSource(targets); });
    }
    assert(pump.Start(0,request,&descriptor,topk.data()));
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
    while(session.active(0)) {
        pump.Tick(0);
        assert(std::chrono::steady_clock::now()<deadline);
    }
    if(deferred) {
        assert(session.response(0).missCount==2032 && session.response(0).status==0);
        assert(session.source()->boundTokens[0]==2048 && session.source()->bases[16]==nullptr);
        const auto* records=reinterpret_cast<const Install*>(reply.data()+kRecordsOffset);
        for(uint32_t i=0;i<2032;++i) assert(records[i].token>=16 && records[i].token<2048);
        const auto* counts=reinterpret_cast<const uint32_t*>(reply.data()+kPlanOffsetsOffset);
        for(uint32_t q=0;q<4;++q) assert(counts[q+1]-counts[q]==2032-q*16);
        // DU能够在新增页尚未COPYING/READY时完成；新页不生成records，也不安装residency。
        for(auto token:session.owners(0,0)) assert(token<2048);
    }
    assert(!session.Quiescent(applied)); // CQE/commit不等于NPU安装消费完成。
    const auto put=client.ReservePut(77,targets);
    for(const auto& ref:put.refs) std::fill_n(reserved->mapping->data()+ref.offset,remote_store::kPageBytes,uint8_t(31));
    client.CompletePut(put.id,true);
    const auto done=client.CurrentDone({h,0});
    Fails([&] { session.AppendSource(targets,put.refs,done,applied); });
    applied[0]=2; // 对应命令里source layer 0的上轮组APPLIED。
    session.AppendSource(targets,put.refs,done,applied);
    assert(session.source()->bases.data()==pointers && session.source()->mapping==reserved->mapping);
    assert(session.source()->boundTokens==std::vector<uint32_t>({2176,0}));
    for(uint32_t l=0;l<2;++l) {
        const auto* base=session.source()->bases[(l*2)*64+16];
        for(uint64_t b=0;b<remote_store::kPageBytes;++b) assert(base[b]==31);
    }
    Fails([&] { session.AppendSource(targets,put.refs,done,applied); });
    if(deferred) {
        descriptor.appliedGeneration=2; descriptor.kvVersion=done[0].version;
        descriptor.reserved=2176; request.generation=10;
        auto* fields2=reinterpret_cast<SelectionFields*>(request.reserved); fields2->planGeneration=10;
        assert(pump.Start(0,request,&descriptor,topk.data()));
        while(session.active(0)) { pump.Tick(0); assert(std::chrono::steady_clock::now()<deadline); }
        assert(session.response(0).status==0 && session.response(0).missCount==64);
        for(uint32_t i=0;i<64*656;++i) assert(reply[kPayloadOffset+i]==31);
        applied[0]=10;
        assert(session.Quiescent(applied));
    }
    session.ReleaseSource(applied); bound.reset();
    client.Close({h});
    std::printf("REMOTE_STORE_RESERVE_APPEND_OK embedded=%u deferred=%u unbound_rows=1 fixed_mapping=1 incremental=1 old_plan_applied=1 no_fixture=1\n",unsigned(embedded),unsigned(deferred));
}
// 生产Store/SelectionSession验证：连接容量32不变，活跃请求缩批、跨G0/G1重排，
// 退役row保留lease和APPLIED，最终统一DRAIN。DMA仍由Host回调观察，非设备验证。
static void OfflineBatch32(const std::string& path,const std::string& indexMemory="default",bool slowIo=false,bool deferred=false,
    bool sharedMode=false) {
    constexpr uint32_t rows=32,layers=5;
    const uint32_t pages=slowIo ? 18:17;
    remote_store::Store store(path,{layers,rows,8192},uint64_t(rows)*layers*pages*remote_store::kPageBytes);
    remote_store::ControlServer server(store,"127.0.0.1",0);
    const auto endpoint="127.0.0.1:"+std::to_string(server.port());
    remote_store::Client client(endpoint);
    std::vector<uint64_t> handles,versions;
    std::vector<uint8_t> data(pages*remote_store::kPageBytes);
    std::vector<uint32_t> pageIds(pages); std::iota(pageIds.begin(),pageIds.end(),0);
    for(uint32_t row=0;row<rows;++row) {
        const auto h=client.Create(19,row,8192); handles.push_back(h);
        for(uint32_t l=0;l<layers;++l) {
            for(uint32_t t=0;t<pages*128;++t) for(uint32_t b=0;b<656;++b)
                data[uint64_t(t)*656+b]=Value(l,t,b)^uint8_t(row);
            store.Put(l,std::vector<uint64_t>(pages,h),pageIds,data.data(),data.size());
        }
        versions.push_back(client.Wait({h},{pages})[0].version);
    }
    auto bind=[&] { return remote_store::BindPages(endpoint,store.id(),layers,8192,handles,versions); };
    Init init{}; init.version=deferred ? kDeferredSelectionVersion:kSelectionVersion; init.requests=init.batch=rows; init.layers=layers;
    if(deferred) init.reserved=kInitReserved|kInitDirectPut;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256;
    SelectionTopology topology{}; topology.groups=3;
    topology.sourceLayers[0]=0; topology.sourceLayers[1]=1; topology.sourceLayers[2]=2;
    std::vector<int32_t> owners(3*rows*init.slots,-1);
    for(uint32_t r=0;r<3*rows;++r) std::iota(owners.begin()+r*init.slots,owners.begin()+r*init.slots+2048,0);
    std::unique_ptr<ReplyMemory> sharedReplyOwner;
    ExecutionOptions options{2,8}; options.indexMemory=indexMemory;
    options.slowIo=slowIo;
    if(sharedMode) {
        sharedReplyOwner=SharedGather::Create(path+".gather",{{path,store.backingBytes(),19100}});
        options.sharedGather=std::make_shared<SharedGather>(path+".gather",1,0);
    }
    SelectionSession session(init,owners,DecodeTopology(init,topology),2,{},options,{},bind());
    std::vector<uint8_t> localReplies(sharedMode ? 0:2*kReplyStride);
    auto* replies=sharedMode ? options.sharedGather->reply():localReplies.data();
    std::vector<uint64_t> applied(layers*rows,0);
    std::vector<uint32_t> active(rows); std::iota(active.begin(),active.end(),0);
    std::array<std::vector<DescriptorV4>,2> desc;
    std::array<std::vector<int32_t>,2> topk;
    uint32_t payloadLayer=3;
    uint32_t measured=0;
    std::array<uint32_t,2> earlyBytes{};
    SelectionPump pump(session,replies,[&](uint32_t id,uint32_t bytes,uint32_t) {
        const auto* reply=replies+id*kReplyStride;
        const auto* h=reinterpret_cast<const Response*>(reply);
        assert(session.request(id).batch==desc[id].size() && h->status==0 && bytes+earlyBytes[id]==h->missCount*656);
        earlyBytes[id]=0;
        const auto timing=session.gatherTiming(id);
        if(slowIo && session.copyOnly(id) && SlowIoCount(h->missCount)) {
            ++measured;
            assert(timing.dispatch && timing.metadataNs && timing.begin>=timing.dispatch);
            assert(timing.ready>=timing.end && timing.end>=timing.begin);
            assert(timing.workerMaxNs<=timing.end-timing.begin);
            assert(sharedMode ? timing.lastWorker/100==19100 : timing.lastWorker<8);
            assert(timing.lastRow==desc[id][timing.lastRequest].row);
        } else assert(!timing.dispatch);
        const auto* offsets=reinterpret_cast<const uint32_t*>(reply+kOffsetsOffset);
        const auto* records=reinterpret_cast<const Install*>(reply+kRecordsOffset);
        for(uint32_t b=0;b<desc[id].size();++b) for(uint32_t i=offsets[b];i<offsets[b+1];++i)
            for(uint32_t k=0;k<656;++k)
                assert(reply[kPayloadOffset+uint64_t(i)*656+k]==(Value(payloadLayer,records[i].token,k)^uint8_t(desc[id][b].row)));
    },[](uint32_t){return true;},[&](uint32_t id,uint32_t offset,uint32_t bytes) {
        assert(offset==earlyBytes[id] && bytes);
        assert(session.PayloadReady(id,offset/kTokenBytes,bytes/kTokenBytes));
        earlyBytes[id]+=bytes;
    });
    // 保留非连续高row；32→31→16→1，跨16边界且active batch远小于连接容量。
    for(uint32_t step=0;step<4;++step) {
        if(step) {
            session.RefreshSource(bind(),applied); // 完整APPLIED确认旧plan，而非伪造已退出row的命令。
            if(step==1) { active.erase(active.begin()+7); std::reverse(active.begin(),active.end()); }
            if(step==2) active.resize(16);
            if(step==3) active.resize(1);
        }
        const uint32_t groups=(active.size()+15)/16;
        for(uint32_t g=0;g<groups;++g) {
            const uint32_t n=std::min(size_t(16),active.size()-g*16);
            desc[g].resize(n); topk[g].resize(n*4*2048);
            for(uint32_t b=0;b<n;++b) {
                const uint32_t row=active[g*16+b];
                desc[g][b]={handles[row],applied[2*rows+row],versions[row],row,deferred ? pages*128:0};
                for(uint32_t q=0;q<4;++q)
                    std::iota(topk[g].begin()+(b*4+q)*2048,topk[g].begin()+(b*4+q+1)*2048,
                        (slowIo ? 200:16)+16*step);
            }
        }
        for(payloadLayer=3;payloadLayer<=4;++payloadLayer) {
            for(uint32_t g=0;g<groups;++g) {
                Request req{}; req.version=init.version; req.mode=kMode; req.batch=desc[g].size();
                req.group=g; req.layer=payloadLayer; req.generation=step*16+payloadLayer*2+g+1;
                req.payloadBytes=payloadLayer==3 ? req.batch*4*2048*4:0;
                SelectionFields f{step*16+7+g,payloadLayer==3 ? 0:req.generation-2,2,
                    uint32_t(payloadLayer==3 ? SelectionOperation::DuAndGather:SelectionOperation::GatherOnly),0};
                std::memcpy(req.reserved,&f,sizeof(f));
                assert(pump.Start(g,req,desc[g].data(),payloadLayer==3 ? topk[g].data():nullptr));
            }
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
            while(session.active(0) || session.active(1)) {
                for(uint32_t g=0;g<groups;++g) pump.Tick(g);
                assert(std::chrono::steady_clock::now()<deadline);
            }
        }
        for(uint32_t i=0;i<active.size();++i) applied[2*rows+active[i]]=step*16+7+i/16;
        Fails([&]{client.Close({handles[7]});}); // 退役后仍保留lease，不能提前CLOSE。
    }
    session.ReleaseSource(applied);
    assert(measured==(slowIo ? 2U:0U));
    client.Close(handles);
    if(sharedMode) unlink((path+".gather").c_str());
    std::printf("REMOTE_STORE_OFFLINE_BS32_OK wire=%u shared_gather=%u shrink=32,31,16,1 reorder=1 "
        "workers=8 concurrency=2 retained_rows=1 dma=host_callback\n",init.version,unsigned(sharedMode));
}
// 真实Store+生产Session/Pump：一次Full请求跨三层取真实字节，无逐层发送/确认。
static void FullGroupFromStore(const std::string& directory,bool sharedMode=false,bool residentMode=false,
    bool firstScatter=false,uint32_t sharedLayers=3) {
    assert(!firstScatter || residentMode);
    const uint32_t batch=firstScatter ? 2:1, layers=sharedLayers+1, blocks=batch*34;
    const auto path=directory+"/full-group-kv";
    auto store=std::make_shared<remote_store::Store>(path,remote_store::Layout{layers,batch,8192},
        uint64_t(layers)*batch*64*remote_store::kPageBytes);
    std::vector<uint64_t> handles(batch),versions(batch);
    const auto value=[](uint32_t row,uint32_t layer,uint32_t token,uint32_t byte) {
        return Value(layer,token,byte)^uint8_t(47*row);
    };
    std::vector<uint8_t> data(64*remote_store::kPageBytes);
    std::vector<uint32_t> ids(64); std::iota(ids.begin(),ids.end(),0);
    for(uint32_t row=0;row<batch;++row) {
        handles[row]=store->Create(98,row,8192);
        for(uint32_t layer=0;layer<layers;++layer) {
            for(uint32_t t=0;t<64*128;++t) for(uint32_t byte=0;byte<656;++byte)
                data[uint64_t(t)*656+byte]=value(row,layer,t,byte);
            store->Put(layer,std::vector<uint64_t>(64,handles[row]),ids,data.data(),data.size());
        }
        versions[row]=store->Wait({handles[row]},{64},1000)[0].version;
    }
    auto pages=remote_store::BindPages("",store->id(),layers,8192,handles,versions,{},store);
    const auto bus=path+".gather";
    std::unique_ptr<ReplyMemory> sharedReplyOwner;
    std::shared_ptr<SharedGather> shared;
    if(sharedMode) {
        sharedReplyOwner=SharedGather::Create(bus,{{path,store->backingBytes(),19100}});
        shared=std::make_shared<SharedGather>(bus,1,0);
    }
    {
        Init init{}; init.version=kSelectionVersion; init.reserved=kInitGroupGather;
        init.batch=init.requests=batch; init.layers=layers; init.sourceCapacity=8192;
        init.slots=4096; init.tailTokens=256;
        if(residentMode) init.reserved|=kInitReserved|kInitDirectPut|kInitResidentBlocks;
        if(firstScatter) init.reserved|=kInitFirstSharedScatter;
        ExecutionOptions options{1,2}; options.sharedGather=shared;
        std::vector<uint32_t> payloadLayers(sharedLayers); std::iota(payloadLayers.begin(),payloadLayers.end(),1);
        SelectionSession session(init,std::vector<int32_t>(batch*4096,-1),{{0,payloadLayers}},1,{},options,{},pages);
        std::vector<uint8_t> localReply(sharedMode ? 0:kReplyStride);
        auto* reply=sharedMode ? shared->reply():localReply.data();
        std::vector<int32_t> topk(batch*4*kTopk);
        std::vector<int32_t> blockIds(blocks); std::iota(blockIds.begin(),blockIds.end(),0);
        std::reverse(blockIds.begin(),blockIds.end());
        ResidentBlocks resident(init);
        resident.Bind(reinterpret_cast<uint8_t*>(blockIds.data()),blockIds.size()*4);
        std::vector<uint8_t> installed(layers*blocks*128*656);
        std::vector<int32_t> mirror(batch*8192,-1);
        uint32_t received=0,posted=0,pendingCqe=0;
        uint32_t totalReloads=0;
        std::vector<DescriptorV4> rows(batch);
        const auto install=[&](uint32_t id,uint32_t begin,uint32_t end) {
            const auto* records=reinterpret_cast<const Install*>(reply+kRecordsOffset);
            const auto* offsets=reinterpret_cast<const uint32_t*>(reply+kOffsetsOffset);
            const auto layer=session.payloadLayer(id);
            uint32_t b=0;
            for(uint32_t m=begin;m<end;++m) {
                while(offsets[b+1]<=m) ++b;
                assert(session.requestRow(id,b)==rows[b].row);
                const auto target=resident.Resolve(rows[b].row,records[m].slot,1);
                const auto dst=((uint64_t(layer)*blocks+target.block)*128+target.offset)*656;
                std::memcpy(installed.data()+dst,reply+kPayloadOffset+uint64_t(m)*656,656);
            }
        };
        SelectionPump pump(session,reply,[&](uint32_t id,uint32_t bytes,uint32_t) {
            const uint32_t layer=session.copyOnly(id) ? session.request(id).layer:1;
            const auto count=session.response(id).missCount;
            assert(!bytes && posted==count*656 && layer==received%sharedLayers+1);
            const auto* records=reinterpret_cast<const Install*>(reply+kRecordsOffset);
            const auto* offsets=reinterpret_cast<const uint32_t*>(reply+kOffsetsOffset);
            for(uint32_t b=0;b<batch;++b) for(uint32_t m=offsets[b];m<offsets[b+1];++m)
                for(uint32_t byte=0;byte<656;++byte)
                    assert(reply[kPayloadOffset+uint64_t(m)*656+byte]==value(rows[b].row,layer,records[m].token,byte));
            if(residentMode) {
                const bool direct=!(firstScatter && layer==1);
                assert(session.residentPayload(id)==direct);
                assert(session.response(id).reserved[1]==(direct ? kResidentBlocksCapability:0));
                if(!direct) install(id,0,count); // Host模拟原有Scatter；不是设备流水验证。
                uint32_t misses=0;
                auto next=mirror;
                for(uint32_t b=0;b<batch;++b) for(uint32_t m=offsets[b];m<offsets[b+1];++m) {
                    const auto r=records[m];
                    const uint32_t base=rows[b].row*8192;
                    if(r.token==r.victim_token) { assert(direct && mirror[base+r.token]==r.slot); ++totalReloads; }
                    else {
                        assert(mirror[base+r.token]<0); ++misses;
                        if(r.victim_token>=0) next[base+r.victim_token]=-1;
                        next[base+r.token]=r.slot;
                    }
                }
                assert(misses==session.response(id).reserved[0]);
                if(!direct) assert(misses==count); // S1只发真miss，无hit重传。
                const auto* planOffsets=reinterpret_cast<const uint32_t*>(reply+kPlanOffsetsOffset);
                const auto* routes=reinterpret_cast<const uint32_t*>(reply+session.response(id).routesOffset);
                std::vector<uint32_t> installs(count,0);
                for(uint32_t b=0;b<batch;++b) for(uint32_t q=0;q<4;++q) {
                    const uint32_t base=rows[b].row*8192;
                    uint32_t n=planOffsets[b*5+q];
                    for(uint32_t k=0;k<kTopk;++k) {
                        const auto token=topk[(b*4+q)*kTopk+k];
                        if(mirror[base+token]<0) {
                            const auto route=routes[n++];
                            if(direct) assert(route==uint32_t(next[base+token]));
                            else {
                                const auto ordinal=route&~kInstallBit;
                                assert(ordinal<offsets[b+1]-offsets[b]);
                                const auto record=records[offsets[b]+ordinal];
                                assert(record.token==token && record.slot==next[base+token]);
                                if(route&kInstallBit) ++installs[offsets[b]+ordinal];
                            }
                        }
                        const auto target=resident.Resolve(rows[b].row,next[base+token],1);
                        const auto offset=((uint64_t(layer)*blocks+target.block)*128+target.offset)*656;
                        for(uint32_t byte=0;byte<656;++byte)
                            assert(installed[offset+byte]==value(rows[b].row,layer,token,byte));
                    }
                    assert(n==planOffsets[b*5+q+1]);
                }
                if(!direct) for(auto n:installs) assert(n==1);
                if(layer==sharedLayers) mirror=std::move(next); // 所有层共用旧映射，组末才更新mirror。
            }
            posted=0; ++received; pendingCqe=3;
        },[&](uint32_t) { assert(pendingCqe); return --pendingCqe==0; },[&](uint32_t id,uint32_t offset,uint32_t bytes) {
            assert(offset==posted && session.PayloadReady(id,offset/656,bytes/656)); posted+=bytes;
            if(residentMode && session.residentPayload(id)) install(id,offset/656,(offset+bytes)/656);
        });
        const uint32_t steps=residentMode ? 40:2;
        for(uint32_t step=0;step<steps;++step) {
            for(uint32_t b=0;b<batch;++b) {
                const uint32_t row=(b+step)%batch;
                rows[b]={handles[row],step ? (step-1)*8+2U:0U,versions[row],row,0};
                for(uint32_t q=0;q<4;++q)
                    std::iota(topk.begin()+(b*4+q)*kTopk,topk.begin()+(b*4+q+1)*kTopk,
                        row*71+q*384+(residentMode ? std::array<uint32_t,3>{0,100,2000}[(step/2)%3]:step*100));
            }
            Request req{}; req.version=init.version; req.mode=kMode; req.layer=1;
            req.generation=step*8+2; req.batch=batch; req.payloadBytes=batch*4*kTopk*4;
            const SelectionFields fields{req.generation,0,0,uint32_t(SelectionOperation::DuAndGather),0};
            std::memcpy(req.reserved,&fields,sizeof(fields));
            assert(pump.Start(0,req,rows.data(),topk.data()));
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
            while(received<(step+1)*sharedLayers || session.active(0)) {
                pump.Tick(0); pump.StartNext(0);
                assert(std::chrono::steady_clock::now()<deadline);
            }
            std::vector<uint64_t> applied(layers*batch); std::fill_n(applied.begin(),batch,req.generation);
            assert(session.Quiescent(applied));
        }
        std::vector<uint64_t> applied(layers*batch); std::fill_n(applied.begin(),batch,(steps-1)*8+2U);
        session.ReleaseSource(applied);
        if(residentMode && (!firstScatter || sharedLayers>1)) assert(totalReloads);
    }
    pages.reset(); shared.reset(); store->Close(handles); store.reset(); unlink(path.c_str());
    if(sharedMode) unlink(bus.c_str());
    std::printf("REMOTE_STORE_FULL_GROUP_OK shared_gather=%u resident_blocks=%u first_shared_scatter=%u "
        "shared_layers=%u batch=%u per_layer_commands=0 per_layer_acks=0 byte_exact=1 dma=host_callback\n",
        unsigned(sharedMode),unsigned(residentMode),unsigned(firstScatter),sharedLayers,batch);
}
// 使用真实Store、共享mmap、fork和生产SelectionSession；DMA沿用已有Host回调边界。
static void CrossPortGather(const std::string& directory) {
    std::array<std::shared_ptr<remote_store::Store>,2> stores;
    std::array<std::shared_ptr<const PageSource>,2> pages;
    std::array<uint64_t,2> handles{},versions{};
    std::vector<SharedGather::Source> sources;
    constexpr uint32_t countPages=32;
    for(uint32_t p=0;p<2;++p) {
        const auto path=directory+"/shared-kv-"+std::to_string(p);
        stores[p]=std::make_shared<remote_store::Store>(path,remote_store::Layout{3,1,8192},
            3*countPages*remote_store::kPageBytes);
        handles[p]=stores[p]->Create(81,p,8192);
        std::vector<uint8_t> data(countPages*remote_store::kPageBytes);
        std::vector<uint32_t> ids(countPages); std::iota(ids.begin(),ids.end(),0);
        for(uint32_t layer=0;layer<3;++layer) {
            for(uint32_t t=0;t<countPages*128;++t) for(uint32_t b=0;b<656;++b)
                data[uint64_t(t)*656+b]=Value(layer,t,b)^uint8_t(47*p);
            stores[p]->Put(layer,std::vector<uint64_t>(countPages,handles[p]),ids,data.data(),data.size());
        }
        versions[p]=stores[p]->Wait({handles[p]},{countPages},1000)[0].version;
        pages[p]=remote_store::BindPages("",stores[p]->id(),3,8192,{handles[p]},{versions[p]},{},stores[p]);
        sources.push_back({path,stores[p]->backingBytes(),19090+p});
    }
    const auto bus=directory+"/shared-gather";
    auto sharedReplyOwner=SharedGather::Create(bus,sources);
    std::array<std::shared_ptr<SharedGather>,2> shared;
    for(uint32_t p=0;p<2;++p) {
        shared[p]=std::make_shared<SharedGather>(bus,2,p);
        shared[p]->Attach(sources[p].path,sources[p].bytes);
    }
    // 确认真正跨进程、不同VA可直接写原reply，无bounce copy；非128/网络段对齐的尾任务。
    Request raw{}; raw.generation=7; raw.batch=1; raw.layer=1;
    const uint32_t offsets[2]={0,1001},rows[1]={0};
    shared[0]->Begin(0,raw,true,1001,SharedGather::kMinChunkTokens,offsets,rows,false);
    for(uint32_t t=0;t<1001;++t) shared[0]->sources(0)[t]=pages[0]->offsets[64+t/128]+(t%128)*656ULL;
    shared[0]->Publish(0);
    const auto child=fork(); assert(child>=0);
    if(child==0) {
        uint32_t cursor=0,tasks=0;
        while(shared[1]->Work(0,cursor,nullptr)) ++tasks;
        _exit(tasks==9 ? 0:1);
    }
    int result=0; assert(waitpid(child,&result,0)==child && WIFEXITED(result) && !WEXITSTATUS(result));
    assert(shared[0]->Ready(0,0,1001));
    for(uint32_t t=0;t<1001;++t) for(uint32_t b=0;b<656;++b)
        assert(shared[0]->reply()[kPayloadOffset+uint64_t(t)*656+b]==Value(1,t,b));
    {
        Init init{}; init.version=kSelectionVersion; init.batch=init.requests=1; init.layers=3;
        init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256;
        std::array<std::unique_ptr<SelectionSession>,2> sessions;
        for(uint32_t p=0;p<2;++p) {
            ExecutionOptions options; options.concurrency=2; options.workers=1;
            options.sharedGather=shared[p]; options.validateTopk=true; options.slowIo=true;
            sessions[p].reset(new SelectionSession(init,std::vector<int32_t>(4096,-1),{{0,{1,2}}},1,{},options,{},pages[p]));
        }
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(15);
        std::array<DescriptorV4,2> desc;
        for(uint32_t p=0;p<2;++p) desc[p]={handles[p],0,versions[p],0,0};
        std::vector<int32_t> topk(4*2048);
        for(uint32_t step=0;step<3;++step) {
            for(uint32_t q=0;q<4;++q)
                std::iota(topk.begin()+q*2048,topk.begin()+(q+1)*2048,q*384+(step==2 ? 400:0));
            for(uint32_t layer=1;layer<=2;++layer) {
                std::array<bool,2> replied{};
                std::array<uint32_t,2> sent{};
                std::array<std::unique_ptr<BasicPump<SelectionSession>>,2> pumps;
                for(uint32_t p=0;p<2;++p) {
                    auto& s=*sessions[p];
                    pumps[p].reset(new BasicPump<SelectionSession>(s,shared[p]->reply(),
                        [&,p](uint32_t id,uint32_t bytes,uint32_t) {
                            const auto& r=sessions[p]->response(id);
                            assert(!bytes && sent[p]==r.missCount*656);
                            const auto* rec=reinterpret_cast<const Install*>(shared[p]->reply()+id*kReplyStride+kRecordsOffset);
                            for(uint32_t m=0;m<r.missCount;++m) for(uint32_t b=0;b<656;++b)
                                assert(shared[p]->reply()[id*kReplyStride+kPayloadOffset+uint64_t(m)*656+b]==
                                    (Value(layer,uint32_t(rec[m].token),b)^uint8_t(47*p)));
                            assert(r.missCount==(step==0 ? 3200U:step==1 ? 0U:400U));
                            if(step==0 && layer==2) {
                                const auto timing=sessions[p]->gatherTiming(id);
                                assert(timing.begin>=timing.dispatch && timing.end>=timing.begin);
                                assert(timing.lastWorker/100==19090 || timing.lastWorker/100==19091);
                            }
                            replied[p]=true;
                        },[&,p](uint32_t) { return replied[p]; },
                        [&,p](uint32_t id,uint32_t offset,uint32_t bytes) {
                            assert(offset==sent[p] && sessions[p]->PayloadReady(id,offset/656,bytes/656));
                            sent[p]+=bytes;
                        }));
                    const uint64_t generation=step*8+layer;
                    SelectionCommand cmd{layer==1 ? SelectionOp::DU_AND_GATHER:SelectionOp::GATHER_ONLY,
                        {0,0,step*8+1},generation,layer,1};
                    assert(pumps[p]->Start(layer-1,cmd,&desc[p],layer==1 ? topk.data():nullptr));
                }
                while(sessions[0]->active(layer-1) || sessions[1]->active(layer-1)) {
                    for(auto& pump:pumps) pump->Tick(layer-1);
                    assert(std::chrono::steady_clock::now()<deadline);
                }
                for(uint32_t p=0;p<2;++p) {
                    assert(replied[p]);
                    sessions[p]->Consumed({0,0,step*8+1},layer,step*8+layer,0);
                }
            }
            for(uint32_t p=0;p<2;++p) {
                const std::vector<uint64_t> applied{step*8+1,0,0};
                assert(sessions[p]->Quiescent(applied)); desc[p].appliedGeneration=step*8+1;
                StepBegin notification{step+1,1,0,{step*8+2,0}};
                sessions[p]->BeginStep(notification);
                assert(!sessions[p]->workersParked());
            }
        }
        for(uint32_t p=0;p<2;++p) sessions[p]->ReleaseSource({17,0,0});
    }
    shared={}; pages={};
    for(uint32_t p=0;p<2;++p) stores[p]->Close({handles[p]});
    stores={};
    for(const auto& s:sources) unlink(s.path.c_str());
    unlink(bus.c_str());
    std::puts("REMOTE_STORE_SHARED_GATHER_OK ports=2 fork=1 dual_context=1 DU_AND_GATHER=1 GATHER_ONLY=1 "
        "zero_miss=1 epoch_reuse=1 byte_exact=1 dma=host_callback");
}
int main(int argc,char** argv) {
    if(argc==2 && std::string(argv[1])=="--help") {
        std::puts("test_remote_store_du [--shared-gather]\n"
            "默认运行普通 Store/Session 回归；--shared-gather 另外运行真实 hugetlb 共享回包测试，"
            "需要 Linux 与至少170个空闲2MiB大页（340MiB）；分配失败不会回退或跳过。");
        return 0;
    }
    const bool sharedGather=argc==2 && std::string(argv[1])=="--shared-gather";
    if(argc!=1 && !sharedGather) {
        std::fputs("usage: test_remote_store_du [--shared-gather]\n",stderr);
        return 2;
    }
    char temp[]="/tmp/store-du-XXXXXX"; const auto dir=mkdtemp(temp); assert(dir);
    FullGroupFromStore(dir);
    FullGroupFromStore(dir,false,true);
    FullGroupFromStore(dir,false,true,true);
    FullGroupFromStore(dir,false,true,true,1);
    if(sharedGather) {
        FullGroupFromStore(dir,true);
        FullGroupFromStore(dir,true,true,true);
        CrossPortGather(dir);
    } else {
        std::puts("REMOTE_STORE_DU_SHARED_SKIPPED reason=requires_explicit_--shared-gather_and_reserved_2MiB_hugetlb");
    }
    const auto path=std::string(dir)+"/kv";
    {
        remote_store::Store store(path,{2,2,8192},128*remote_store::kPageBytes);
        remote_store::ControlServer first(store,"127.0.0.1",0),second(store,"127.0.0.1",0);
        const auto endpoint=[](uint16_t p) {return "127.0.0.1:"+std::to_string(p);};
        remote_store::Client producer(endpoint(first.port()));
        const auto h=producer.Create(3,9,8192);
        auto put=[&](uint32_t begin,uint32_t count) {
            std::vector<uint64_t> handles(count,h); std::vector<uint32_t> pages(count);
            std::iota(pages.begin(),pages.end(),begin);
            std::vector<uint8_t> data(count*remote_store::kPageBytes);
            for(uint32_t l=0;l<2;++l) {
                for(uint32_t t=0;t<count*128;++t) for(uint32_t b=0;b<656;++b) data[uint64_t(t)*656+b]=Value(l,begin*128+t,b);
                producer.Put(l,handles,pages,data.data(),data.size());
            }
        };
        put(0,16);
        const auto done=producer.Wait({h},{16})[0];
        auto bind=[&](uint64_t version) { return remote_store::BindPages(endpoint(second.port()),store.id(),2,8192,{h},{version}); };
        auto pages=bind(done.version);
        Init init{}; init.version=kSharedVersion; init.requests=init.batch=1; init.layers=2;
        init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256;
        std::vector<int32_t> cold(2*4096,-1),topk(4*2048);
        Session a(init,cold,{},ExecutionOptions{1,1,false,false,true},{},pages);
        Session b(init,cold,{},ExecutionOptions{1,1,false,false,false,true,2},{},pages);
        std::vector<uint8_t> reply(kReplyStride);
        uint32_t seenMiss=0;
        auto run=[&](Session& session,uint32_t layer,uint64_t generation,uint64_t applied,uint64_t version,uint32_t begin) {
            for(uint32_t q=0;q<4;++q) std::iota(topk.begin()+q*2048,topk.begin()+(q+1)*2048,begin);
            Request r{}; r.version=kSharedVersion; r.generation=generation; r.batch=1; r.layer=layer;
            DescriptorV4 d{h,applied,version,0,0};
            uint32_t segmentedBytes=0;
            Pump pump(session,reply.data(),[&](uint32_t,uint32_t bytes,uint32_t) {
                const auto* head=reinterpret_cast<const Response*>(reply.data());
                seenMiss=head->missCount; assert(bytes+segmentedBytes==seenMiss*656);
                const auto* records=reinterpret_cast<const Install*>(reply.data()+kRecordsOffset);
                for(uint32_t i=0;i<seenMiss;++i) for(uint32_t j=0;j<656;++j)
                    assert(reply[kPayloadOffset+uint64_t(i)*656+j]==Value(layer,records[i].token,j));
                const auto* routes=reinterpret_cast<const uint32_t*>(reply.data()+head->routesOffset);
                for(uint32_t q=0;q<4;++q) for(uint32_t i=0;i<seenMiss;++i)
                    assert(routes[q*seenMiss+i]==(i|(q==0 ? kInstallBit:0)));
            },[](uint32_t){return true;},[&](uint32_t id,uint32_t offset,uint32_t bytes) {
                assert(offset==segmentedBytes && session.PayloadReady(id,offset/656,bytes/656));
                const auto* records=reinterpret_cast<const Install*>(reply.data()+kRecordsOffset);
                for(uint32_t i=offset/656;i<(offset+bytes)/656;++i) for(uint32_t j=0;j<656;++j)
                    assert(reply[kPayloadOffset+uint64_t(i)*656+j]==Value(layer,records[i].token,j));
                segmentedBytes+=bytes;
            });
            assert(pump.Start(0,r,&d,topk.data()));
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
            while(session.active(0)) { pump.Tick(0); assert(std::chrono::steady_clock::now()<deadline); }
        };
        run(a,0,1,0,done.version,0); assert(seenMiss==2048);
        run(a,0,2,1,done.version,0); assert(seenMiss==0);
        run(b,0,1,0,done.version,0); assert(seenMiss==2048); // D 的 residency 相互独立
        run(a,1,3,0,done.version,0); assert(seenMiss==2048);
        put(16,1); const auto newer=producer.Wait({h},{17})[0];
        auto next=remote_store::BindPages(endpoint(second.port()),store.id(),2,8192,{h},{newer.version},pages);
        assert(next->mapping==pages->mapping && next->bases[0]==pages->bases[0]);
        {
            auto repeated=remote_store::BindPages(endpoint(second.port()),store.id(),2,8192,{h},{newer.version},next);
            assert(repeated->mapping==next->mapping && repeated->bases==next->bases);
            Fails([&] { remote_store::BindPages(endpoint(second.port()),store.id(),2,8192,{h},{done.version},next); });
        }
        Fails([&]{a.RefreshSource(next,{0,0});});
        a.RefreshSource(next,{2,3});
        run(a,0,4,2,newer.version,100); assert(seenMiss==100); // REFRESH 不丢旧 hit
        Request invalid{}; invalid.version=kSharedVersion; invalid.batch=1;
        DescriptorV4 desc{h,4,done.version,0,0};
        Fails([&]{a.Start(0,invalid,&desc,topk.data(),reply.data());});
        desc.kvVersion=newer.version; topk[0]=2176;
        Fails([&]{a.Start(0,invalid,&desc,topk.data(),reply.data());});
        desc.row=1; Fails([&]{a.Start(0,invalid,&desc,topk.data(),reply.data());});
        Fails([&]{producer.Close({h});});
        // 同一真实Store绑定经v5走selection状态，并在全组消费后刷新，不回退FillToken。
        Init selected=init; selected.version=kSelectionVersion;
        SelectionTopology topology{}; topology.groups=1; topology.sourceLayers[0]=0;
        SelectionSession shared(selected,std::vector<int32_t>(4096,-1),DecodeTopology(selected,topology),1,
            {},ExecutionOptions{1,1},{},pages);
        for(uint32_t step=0;step<2;++step) {
            for(uint32_t q=0;q<4;++q) std::iota(topk.begin()+q*2048,topk.begin()+(q+1)*2048,step*100);
            Request req{}; req.version=kSelectionVersion; req.mode=kMode; req.batch=1; req.layer=1;
            req.generation=step*8+2; req.payloadBytes=4*2048*4;
            SelectionFields fields{req.generation,0,0,uint32_t(SelectionOperation::DuAndGather),0};
            std::memcpy(req.reserved,&fields,sizeof(fields));
            DescriptorV4 row{h,step ? 2U : 0U,step ? newer.version : done.version,0,0};
            uint32_t earlyBytes=0;
            SelectionPump pump(shared,reply.data(),[&](uint32_t,uint32_t bytes,uint32_t) {
                const auto* head=reinterpret_cast<const Response*>(reply.data());
                assert(head->missCount==(step ? 100U : 2048U) && bytes+earlyBytes==head->missCount*656);
                const auto* records=reinterpret_cast<const Install*>(reply.data()+kRecordsOffset);
                for(uint32_t i=0;i<head->missCount;++i) for(uint32_t j=0;j<656;++j)
                    assert(reply[kPayloadOffset+uint64_t(i)*656+j]==Value(1,records[i].token,j));
            },[](uint32_t){return true;},[&](uint32_t id,uint32_t offset,uint32_t bytes) {
                assert(offset==earlyBytes && shared.PayloadReady(id,offset/kTokenBytes,bytes/kTokenBytes));
                earlyBytes+=bytes;
            });
            assert(pump.Start(0,req,&row,topk.data()));
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
            while(shared.active(0)) { pump.Tick(0); assert(std::chrono::steady_clock::now()<deadline); }
            const std::vector<uint64_t> applied{req.generation,0};
            assert(shared.Quiescent(applied));
            if(!step) shared.RefreshSource(next,applied);
            else shared.ReleaseSource(applied);
        }
        pages.reset(); next.reset();
        // 图外控制使用真实 socket；DRAIN 的 ACK 只在完整 APPLIED 对齐后返回。
        auto drain=[&](Session& s,std::vector<uint64_t> applied,uint64_t version,uint32_t bound) {
            int sockets[2]; assert(socketpair(AF_UNIX,SOCK_STREAM,0,sockets)==0);
            SessionControl control(sockets[1],endpoint(second.port()),s);
            // 真实生产控制解析器：STEP_BEGIN拆包、重复帧均无ACK，不能污染后续DRAIN应答。
            SessionControlHeader wake{kSessionControlMagic,uint32_t(ControlOp::StepBegin),1,2,
                sizeof(StepBegin),0,store.id()};
            StepBegin step{1,1,0,{*std::max_element(applied.begin(),applied.end()),0}};
            for(int repeat=0;repeat<2;++repeat) {
                assert(send(sockets[0],&wake,8,0)==8); assert(!control.Tick());
                assert(send(sockets[0],reinterpret_cast<uint8_t*>(&wake)+8,sizeof(wake)-8,0)==sizeof(wake)-8);
                assert(!control.Tick());
                assert(send(sockets[0],&step,sizeof(step),0)==sizeof(step)); assert(!control.Tick());
            }
            assert(s.workersParked());
            char unexpected;
            assert(recv(sockets[0],&unexpected,1,MSG_DONTWAIT)==-1 && (errno==EAGAIN || errno==EWOULDBLOCK));
            SessionControlHeader header{kSessionControlMagic,uint32_t(ControlOp::Drain),1,2,
                uint32_t(sizeof(BindSpec)+applied.size()*8),0,store.id()};
            BindSpec spec{h,version,bound,0,0};
            // 故意拆开 header，验证控制收帧不阻塞数据面。
            assert(send(sockets[0],&header,8,0)==8); assert(!control.Tick());
            assert(send(sockets[0],reinterpret_cast<uint8_t*>(&header)+8,sizeof(header)-8,0)==sizeof(header)-8);
            assert(send(sockets[0],&spec,sizeof(spec),0)==sizeof(spec));
            assert(send(sockets[0],applied.data(),applied.size()*8,0)==ssize_t(applied.size()*8));
            bool finished=false; for(int i=0;i<10 && !finished;++i) finished=control.Tick();
            assert(finished); SessionControlHeader ack{};
            assert(recv(sockets[0],&ack,sizeof(ack),0)==sizeof(ack)); assert(ack.status==0);
            close(sockets[0]); close(sockets[1]);
        };
        drain(a,{4,3},newer.version,2176); drain(b,{1,0},done.version,2048);
        producer.Close({h});
    }
    const auto reservedPath=std::string(dir)+"/reserved";
    ReservedDirectSource(reservedPath); unlink(reservedPath.c_str());
    ReservedDirectSource(reservedPath,true); unlink(reservedPath.c_str());
    ReservedDirectSource(reservedPath,true,true); unlink(reservedPath.c_str());
    const auto batchPath=std::string(dir)+"/batch32";
    OfflineBatch32(batchPath);
    unlink(batchPath.c_str());
    OfflineBatch32(batchPath,"normal");
    unlink(batchPath.c_str());
    OfflineBatch32(batchPath,"default",true); // 3200 IO计时，随后缩批/小IO不计时，数据路径不变。
    unlink(batchPath.c_str());
    OfflineBatch32(batchPath,"default",false,true);
    unlink(batchPath.c_str());
    if(sharedGather) {
        OfflineBatch32(batchPath,"default",true,true,true); // 同时G0/G1、BS32缩批和v6共享调度。
        unlink(batchPath.c_str());
    }
    unlink(path.c_str()); rmdir(dir);
    std::puts("REMOTE_STORE_DU_OK two_sessions=1 real_page_bytes=1 refresh=1 drain=1 residency_isolated=1 selection_v5=1 dma=host_callback");
}
