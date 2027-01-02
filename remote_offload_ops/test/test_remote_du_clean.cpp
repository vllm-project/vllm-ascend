// SPDX-License-Identifier: Apache-2.0
// 生产头文件与清理前参考算法逐项对照；计时/断言只存在于测试程序。
#define sorted_du reference_du
#include "remote_du_reference/sorted_du.h"
#undef sorted_du
#include "../host_offload/remote_du_pump.h"
#include "../host_offload/remote_transfer_plan.h"
#include "../host_offload/remote_selection_session.h"
#include "../host_offload/du_write_credits.h"
#include "../host_offload/resident_blocks.h"
#include <cassert>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
using namespace remote_du;
static void ResidentBlockPolicy() {
    std::mt19937 rng(52);
    MergeSibling sibling;
    for(uint32_t slots:{8192U,12288U}) for(bool cold:{false,true}) for(bool firstScatter:{false,true}) {
        constexpr uint32_t capacity=32768;
        std::vector<int32_t> initial(slots,-1),topk(8192),all(capacity);
        if(!cold) std::iota(initial.begin(),initial.end(),0);
        sorted_du::State state(initial,capacity);
        sorted_du::MissPlan plan;
        if(firstScatter) plan.scatterEntries.resize(sorted_du::kCapacity);
        std::iota(all.begin(),all.end(),0);
        uint32_t reloads=0;
        for(uint32_t step=1;step<=40;++step) {
            if(step%3!=2) for(uint32_t q=0;q<4;++q) {
                std::shuffle(all.begin(),all.end(),rng);
                std::copy_n(all.begin(),2048,topk.begin()+q*2048);
                std::sort(topk.begin()+q*2048,topk.begin()+(q+1)*2048);
            } // 每第三轮原样重放，强制零miss。
            const auto before=state.owners();
            std::vector<int32_t> index(capacity,-1);
            for(uint32_t s=0;s<slots;++s) if(before[s]>=0) index[before[s]]=s;
            std::set<int32_t> unionTokens(topk.begin(),topk.end()),missing;
            for(auto token:unionTokens) if(index[token]<0) missing.insert(token);
            sibling.Submit(state,topk.data(),plan);
            const auto first=state.MergeQueries(topk.data(),0,plan);
            state.ClassifyMerged(first,sibling.Wait(),plan);
            assert(state.missCount()==missing.size());
            state.AllocateMissBlocks(plan,firstScatter);
            assert(state.logicalMissCount()==missing.size());
            assert(state.missCount()>=missing.size() && state.missCount()<=unionTokens.size());
            std::set<int32_t> written,io;
            std::vector<int32_t> expected=before;
            for(uint32_t m=0;m<state.missCount();++m) {
                const auto e=state.misses()[m];
                assert(written.insert(e.slot).second && io.insert(e.token).second);
                assert(unionTokens.count(e.token));
                if(!m) assert(e.slot%128==0);
                else assert(e.slot==int32_t((state.misses()[m-1].slot+1)%slots));
                if(index[e.token]>=0) { assert(index[e.token]==e.slot); ++reloads; }
                else { assert(!unionTokens.count(before[e.slot])); index[e.token]=e.slot; }
                expected[e.slot]=e.token;
            }
            for(uint32_t q=0;q<4;++q) {
                uint32_t n=0;
                for(uint32_t k=0;k<2048;++k) {
                    const auto token=topk[q*2048+k];
                    if(missing.count(token)) {
                        const auto route=plan.routes[q][n++];
                        if(firstScatter) {
                            const auto ordinal=route&~kInstallBit;
                            assert(ordinal<missing.size());
                            assert(plan.scatterEntries[ordinal].token==token);
                            assert(plan.scatterEntries[ordinal].slot==index[token]);
                        } else assert(route==uint32_t(index[token]));
                    }
                    else assert(expected[index[token]]==token);
                }
                assert(n==plan.counts[q]);
            }
            state.CommitIndexUpdate(step);
            assert(expected==state.owners());
            for(uint32_t t=0;t<capacity;++t) {
                const auto s=state.index()[t];
                assert(s<0 || state.owners()[s]==int32_t(t));
            }
            for(uint32_t s=0;s<slots;++s) if(expected[s]>=0) assert(state.index()[expected[s]]==int32_t(s));
        }
        assert(reloads);
    }
    // 冷满union包含token0，全部共享query、全hit和最大不重叠union。
    for(bool overlap:{false,true}) {
        sorted_du::State state(std::vector<int32_t>(8192,-1),8192);
        sorted_du::MissPlan plan;
        std::vector<int32_t> topk(8192);
        for(uint32_t q=0;q<4;++q) std::iota(topk.begin()+q*2048,topk.begin()+(q+1)*2048,overlap ? 0:q*2048);
        for(uint32_t step=1;step<=2;++step) {
            sibling.Submit(state,topk.data(),plan);
            const auto a=state.MergeQueries(topk.data(),0,plan);
            state.ClassifyMerged(a,sibling.Wait(),plan); state.AllocateMissBlocks(plan);
            assert(state.missCount()==(step==2 ? 0U:overlap ? 2048U:8192U));
            state.CommitIndexUpdate(step);
        }
    }
    std::cout<<"RESIDENT_BLOCK_POLICY_OK real_state=1 wrap=1 reload_hit=1 zero_miss=1 max_union=1 routes=slots_and_ordinals\n";
}
static void ResidentControlAndCredits() {
    Init init{}; init.requests=2; init.slots=8192; init.tailTokens=256;
    ResidentBlocks layout(init);
    std::vector<int32_t> blocks(2*66); std::iota(blocks.begin(),blocks.end(),10);
    std::reverse(blocks.begin(),blocks.end()); // 不假定物理页连续或递增。
    const auto bind=[&](const auto& v) { layout.Bind(reinterpret_cast<const uint8_t*>(v.data()),v.size()*4); };
    bind(blocks);
    assert(ResidentLayoutBytes(init)==blocks.size()*4);
    assert(layout.Resolve(1,129,127).block==uint32_t(blocks[67]));
    assert(layout.Resolve(1,129,127).offset==1);
    const auto fails=[](const auto& fn) { bool bad=false; try { fn(); } catch(const std::exception&) { bad=true; } assert(bad); };
    auto alias=blocks; alias[66]=blocks[65]; fails([&] { bind(alias); }); // tail也不可别名。
    auto remap=blocks; std::swap(remap[0],remap[1]); fails([&] { bind(remap); });
    fails([&] { layout.Resolve(0,8192,1); }); fails([&] { layout.Resolve(0,127,2); });
    WriteCredits credits(512,128);
    for(uint32_t round=0;round<1000;++round) {
        const auto a=credits.Post(240),b=credits.Post(240);
        assert(!credits.Fits(1) && credits.pending());
        fails([&] { credits.Post(1); });
        credits.Complete(b); credits.Complete(a);
        assert(!credits.pending() && credits.Fits(480));
        fails([&] { credits.Complete(a); });
    }
    WriteCredits smallCq(512,34);
    const auto a=smallCq.Post(1),b=smallCq.Post(1);
    assert(!smallCq.Fits(1)); smallCq.Complete(a); assert(smallCq.Fits(1)); smallCq.Complete(b);
    std::cout<<"RESIDENT_CONTROL_CREDITS_OK aliases_rejected=1 tail_protected=1 bounded_sq=1 stale_cqe_rejected=1\n";
}
static void Compare(sorted_du::State& actual,reference_du::State& expected,
                    const int32_t* topk,uint64_t generation,MergeSibling& sibling) {
    assert(expected.PrepareUpdate(topk,generation)==reference_du::Status::Ok);
    sorted_du::MissPlan plan;
    sibling.Submit(actual,topk,plan);
    const auto na=actual.MergeQueries(topk,0,plan);
    actual.ClassifyMerged(na,sibling.Wait(),plan);
    assert(actual.hitCount()==expected.hitCount() && actual.missCount()==expected.missCount());
    for (uint32_t m=0;m<actual.missCount();++m) {
        assert(actual.misses()[m].token==expected.misses()[m].token);
        assert(actual.misses()[m].slot==-1);
    }
    // 与独立逐 query oracle 对照：顺序、request-local ordinal、最早 query 唯一安装。
    std::vector<uint32_t> seen(actual.missCount());
    for (uint32_t q=0;q<4;++q) {
        uint32_t count=0;
        for (uint32_t k=0;k<2048;++k) {
            const int32_t token=topk[q*2048+k];
            const auto* first=actual.misses();
            const auto* found=std::lower_bound(first,first+actual.missCount(),token,
                [](const sorted_du::Entry& e,int32_t t) { return e.token<t; });
            if (found==first+actual.missCount() || found->token!=token) continue;
            const uint32_t m=uint32_t(found-first);
            assert(plan.routes[q][count++]==(m | (seen[m] ? 0 : kInstallBit)));
            ++seen[m];
        }
        assert(plan.counts[q]==count);
    }
    for (auto count:seen) assert(count);
    actual.AllocateMissSlots();
    for (uint32_t m=0;m<actual.missCount();++m) {
        assert(actual.misses()[m].token==expected.misses()[m].token);
        assert(actual.misses()[m].slot==expected.misses()[m].slot);
    }
    actual.CommitIndexUpdate(generation);
    assert(expected.CommitIndexUpdate(generation)==reference_du::Status::Ok);
    assert(actual.owners()==expected.owners());
}
static void Algorithm() {
    MergeSibling sibling;
    std::mt19937 rng(41);
    for (bool empty:{false,true}) {
        std::vector<int32_t> owners(8192,-1),topk(8192),tokens(16384);
        if (!empty) { std::iota(owners.begin(),owners.end(),0); std::shuffle(owners.begin(),owners.end(),rng); }
        sorted_du::State actual(owners,16384); reference_du::State expected(16384,owners);
        std::iota(tokens.begin(),tokens.end(),0);
        for (uint64_t g=1;g<=40;++g) {
            for (uint32_t q=0;q<4;++q) {
                std::shuffle(tokens.begin(),tokens.end(),rng);
                std::copy_n(tokens.begin(),2048,topk.begin()+q*2048);
                std::sort(topk.begin()+q*2048,topk.begin()+(q+1)*2048);
            }
            Compare(actual,expected,topk.data(),g,sibling);
        }
    }
}
static void EdgeCases(int32_t capacity) {
    MergeSibling sibling;
    // 最大 union、完全重叠、无 resident、pair 长度收缩、容量末尾、淘汰后重载。
    std::vector<int32_t> owners(8192,-1),topk(8192);
    sorted_du::State actual(owners,capacity); reference_du::State expected(capacity,owners);
    for (uint64_t g=1;g<=18;++g) {
        for (uint32_t q=0;q<4;++q) for (uint32_t k=0;k<2048;++k) {
            switch ((g-1)%6) {
            case 0: topk[q*2048+k]=q*2048+k; break;
            case 1: topk[q*2048+k]=(3-q)*2048+k; break;
            case 2: topk[q*2048+k]=capacity-2048+int32_t(k); break;
            case 3: topk[q*2048+k]=4*k+q; break;
            case 4: topk[q*2048+k]=k; break;
            default: topk[q*2048+k]=20000+k; break;
            }
        }
        Compare(actual,expected,topk.data(),g,sibling);
    }
}
static void Parallel(uint32_t workers,uint32_t concurrency,uint32_t batch,uint32_t layers,bool timing,bool detail=false,
    uint32_t replySegments=1,uint32_t missBase=400,const std::string& indexMemory="default",uint32_t pipelineBytes=512*1024) {
    Init init{}; init.version=kVersion; init.requests=init.batch=batch; init.layers=layers;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256; init.seed=41;
    auto legacyInit=init; legacyInit.version=1; assert(!Session::ValidInit(legacyInit));
    std::vector<int32_t> initial(layers*batch*init.slots);
    std::vector<std::unique_ptr<reference_du::State>> reference;
    for (uint32_t i=0;i<layers*batch;++i) {
        std::iota(initial.begin()+i*4096,initial.begin()+(i+1)*4096,0);
        reference.emplace_back(new reference_du::State(init.sourceCapacity,
            {initial.begin()+i*4096,initial.begin()+(i+1)*4096}));
    }
    ExecutionOptions options{concurrency,workers,timing,detail}; options.replySegments=replySegments;
    options.indexMemory=indexMemory;
    options.gatherPipelineBytes=pipelineBytes;
    Session session(init,initial,{},options);
    const uint32_t perGroup=batch/2;
    std::unique_ptr<uint8_t[]> replies(new uint8_t[2*kReplyStride]);
    std::array<std::vector<uint8_t>,2> remote{std::vector<uint8_t>(kReplyStride),std::vector<uint8_t>(kReplyStride)};
    struct Transfer { uint64_t offset=0; uint32_t bytes=0; bool completion=false; std::vector<uint8_t> snapshot; };
    std::array<std::vector<Transfer>,2> transfers;
    std::array<size_t,2> cursor{};
    std::array<int,2> pending{};
    std::array<bool,2> completed{};
    uint32_t completions=0;
    std::array<const int32_t*,2> wireTopk{};
    const auto checkCompletion=[&](uint32_t id) {
        const auto& req=session.request(id); const auto& response=session.response(id);
        const auto* offsets=reinterpret_cast<const uint32_t*>(remote[id].data()+kOffsetsOffset);
        const auto* records=reinterpret_cast<const Install*>(remote[id].data()+kRecordsOffset);
        const auto* planOffsets=reinterpret_cast<const uint32_t*>(remote[id].data()+kPlanOffsetsOffset);
        const auto* routes=reinterpret_cast<const uint32_t*>(remote[id].data()+response.routesOffset);
        assert(response.version==kVersion);
        assert(response.routesOffset==Align64(kRecordsOffset+uint64_t(response.missCount)*sizeof(Install)));
        assert(response.metadataBytes==Align64(response.routesOffset+uint64_t(response.routeCount)*4));
        uint32_t routeCount=0;
        assert(response.duNs==0 && response.gatherNs==0);
        assert(std::memcmp(remote[id].data(),&response,sizeof(response))==0);
        for (uint32_t b=0;b<perGroup;++b) {
            assert(timing || detail ? session.classifyNs(id,b)>0 : session.classifyNs(id,b)==0);
            const auto& phases=session.classifyDetailNs(id,b);
            if(detail) {
                assert(std::accumulate(phases.begin(),phases.begin()+4,uint64_t{0})==session.classifyNs(id,b));
                assert(phases[4]+phases[5]<=phases[0]+phases[1]+phases[2]);
            } else assert(std::accumulate(phases.begin(),phases.end(),uint64_t{0})==0);
            const uint32_t row=req.group*perGroup+b;
            const auto& state=*reference[req.layer*batch+row];
            assert(offsets[b+1]-offsets[b]==state.missCount());
            assert(session.owners(req.layer,row)==state.owners()); // completion 前尚未 Commit。
            assert(planOffsets[b*5]==routeCount);
            std::vector<bool> installed(state.missCount());
            for (uint32_t q=0;q<4;++q) {
                for (uint32_t k=0;k<2048;++k) {
                    const int32_t token=wireTopk[id][b*8192+q*2048+k];
                    const auto* first=state.misses();
                    const auto* found=std::lower_bound(first,first+state.missCount(),token,
                        [](const auto& e,int32_t t) { return e.token<t; });
                    if (found==first+state.missCount() || found->token!=token) continue;
                    const uint32_t m=uint32_t(found-first);
                    assert(routes[routeCount++]==(m | (installed[m] ? 0 : kInstallBit)));
                    installed[m]=true;
                }
                assert(planOffsets[b*5+q+1]==routeCount);
            }
            for (bool done:installed) assert(done);
            for (uint32_t m=offsets[b];m<offsets[b+1];++m) {
                const auto record=state.misses()[m-offsets[b]];
                assert(records[m].token==record.token && records[m].slot==record.slot);
                assert(records[m].victim_token==state.owners()[record.slot]);
                for (uint32_t n=offsets[b];n<offsets[b+1];++n)
                    assert(records[m].victim_token<0 || records[m].victim_token!=records[n].token);
                for (uint32_t q=0;q<4;++q) {
                    const int32_t* topk=wireTopk[id]+b*8192+q*2048;
                    assert(records[m].victim_token<0 ||
                        !std::binary_search(topk,topk+2048,records[m].victim_token));
                }
                uint8_t expected[656]; FillToken(expected,row,req.layer,record.token,init.seed);
                assert(std::memcmp(remote[id].data()+kPayloadOffset+uint64_t(m)*656,expected,656)==0);
            }
        }
        assert(response.routeCount==routeCount);
        ++completions;
    };
    const auto addTransfer=[&](uint32_t id,uint64_t offset,uint32_t bytes,bool completion) {
        Transfer t{offset,bytes,completion,{}};
        t.snapshot.assign(replies.get()+id*kReplyStride+offset,replies.get()+id*kReplyStride+offset+bytes);
        transfers[id].push_back(std::move(t));
        if(!pending[id]) pending[id]=id ? 1 : 7;
    };
    const auto submit=[&](uint32_t id,uint32_t payloadBytes,uint32_t metadataBytes) {
        assert(metadataBytes==session.response(id).metadataBytes && metadataBytes<kPayloadOffset);
        assert(!completed[id]);
        if (payloadBytes) addTransfer(id,kPayloadOffset,payloadBytes,false);
        addTransfer(id,0,metadataBytes,false); addTransfer(id,0,8,true);
        const auto count=session.response(id).missCount,chunk=session.payloadChunkTokens(id);
        assert(transfers[id].size()==2+(count ? (chunk ? (count+chunk-1)/chunk:1):0));
    };
    Pump pump(session,replies.get(),submit,[&](uint32_t id) { return completed[id]; },
        [&](uint32_t id,uint32_t offset,uint32_t bytes) {
            assert(session.payloadChunkTokens(id) && bytes && !completed[id]);
            assert(session.PayloadReady(id,offset/kTokenBytes,bytes/kTokenBytes));
            const uint32_t preceding=transfers[id].empty() ? 0 :
                uint32_t(transfers[id].back().offset-kPayloadOffset)+transfers[id].back().bytes;
            assert(offset==preceding); // 多段连续且无空洞；此时不发布completion。
            const auto remaining=(session.response(id).missCount-offset/kTokenBytes)*kTokenBytes;
            assert(bytes==std::min(session.payloadChunkTokens(id)*kTokenBytes,remaining));
            addTransfer(id,kPayloadOffset+offset,bytes,false);
        });
    using Clock=std::chrono::steady_clock;
    const auto drain=[&] {
        const auto deadline=Clock::now()+std::chrono::seconds(20);
        while (session.active(0) || session.active(1)) {
            assert(Clock::now()<deadline);
            for (uint32_t id=0;id<concurrency;++id) {
                if (pending[id] && --pending[id]==0) {
                    const auto& t=transfers[id][cursor[id]++];
                    assert(std::memcmp(t.snapshot.data(),replies.get()+id*kReplyStride+t.offset,t.bytes)==0);
                    if (!t.completion) std::memcpy(remote[id].data()+t.offset,t.snapshot.data(),t.bytes);
                    else { checkCompletion(id); completed[id]=true; }
                    // 非 SIGNALED 数据面操作不产生成功 CQE；延迟末条，检查源区/索引不能提前复用。
                    if (cursor[id]<transfers[id].size()) pending[id]=id ? 1 : 7;
                }
                pump.Tick(id);
            }
        }
    };
    for (uint32_t step=0;step<6;++step) for (uint32_t layer=0;layer<layers;++layer) {
        std::array<std::vector<int32_t>,2> topk;
        std::array<std::vector<Descriptor>,2> descriptors;
        std::array<Request,2> requests{};
        for (uint32_t group=0;group<2;++group) {
            auto& req=requests[group]; req.version=kVersion; req.mode=kMode; req.batch=perGroup; req.group=group; req.layer=layer;
            req.generation=step*layers*2+layer*2+group+1; req.payloadBytes=perGroup*8192*4;
            topk[group].resize(perGroup*8192); descriptors[group].resize(perGroup);
            for (uint32_t b=0;b<perGroup;++b) {
                const uint32_t row=group*perGroup+b;
                auto& state=*reference[layer*batch+row]; auto& d=descriptors[group][b];
                d.requestHandle=row+1; d.appliedGeneration=state.committed(); d.kvVersion=1;
                d.tailBegin=8192; d.committedTokens=8448;
                const uint32_t misses=missBase+(replySegments==2 ? b%3 : 0);
                for (uint32_t q=0;q<4;++q) {
                    d.validTopk[q]=2048; d.queryLengths[q]=8449+q;
                    for (uint32_t k=0;k<2048;++k)
                        topk[group][b*8192+q*2048+k]=k<2048-misses ? k+q*200 :
                            4096+(step/2)*512+k-(2048-misses);
                }
                assert(state.PrepareUpdate(topk[group].data()+b*8192,req.generation)==reference_du::Status::Ok);
                // 大miss窗口随后每两轮只右移512，因此cold=2048后新增量为512。
                assert(state.missCount()==(step%2 ? 0U : (step ? std::min(misses,512U):misses)));
            }
            const uint32_t id=concurrency==1 ? 0 : group;
            wireTopk[id]=topk[group].data();
            auto stale=descriptors[group]; ++stale[0].appliedGeneration;
            auto legacy=req; legacy.version=1;
            bool rejected=false;
            try { pump.Start(id,legacy,descriptors[group].data(),topk[group].data()); }
            catch (const std::invalid_argument&) { rejected=true; }
            assert(rejected);
            assert(!pump.Start(id,req,stale.data(),topk[group].data()));
            assert(!pending[id]); completed[id]=false; cursor[id]=0; transfers[id].clear();
            // 避免上轮同样的routes/records掩盖漏写；此context已在最终CQE及commit后回收。
            std::memset(replies.get()+id*kReplyStride,0xa5,kPayloadOffset);
            assert(pump.Start(id,req,descriptors[group].data(),topk[group].data()));
            assert(!pump.Start(id,req,descriptors[group].data(),topk[group].data()));
            if (concurrency==1) drain();
        }
        drain();
        for (uint32_t group=0;group<2;++group) for (uint32_t b=0;b<perGroup;++b) {
            const uint32_t row=group*perGroup+b; auto& state=*reference[layer*batch+row];
            assert(state.CommitIndexUpdate(requests[group].generation)==reference_du::Status::Ok);
            assert(session.owners(layer,row)==state.owners());
        }
    }
    assert(completions==6*layers*2);
}
static void ExternalTransferPlans() {
    // 直接执行生产搬运实现；不模拟 URMA、NPU 或通信可见性。
    auto source=std::make_shared<PageSource>();
    source->layers=5; source->rows=2; source->capacity=16384;
    source->boundTokens={16384,16384};
    auto bytes=std::make_shared<std::vector<uint8_t>>(uint64_t(5)*2*16384*kTokenBytes);
    source->lifetime=bytes;
    for (uint32_t l=0;l<5;++l) for (uint32_t r=0;r<2;++r)
        for (uint32_t t=0;t<16384;++t) {
            auto* data=bytes->data()+((uint64_t(l)*2+r)*16384+t)*kTokenBytes;
            if (t%128==0) source->bases.push_back(data);
            FillToken(data,r,l,t,41);
        }
    TransferPlanCache plans(3,2,2,16384,{{},{},{3,4}});
    const uint32_t rows[]={1,0},counts[]={2,1};
    const CopyRecord records[]={{17,7},{0,6},{16383,3}};
    TransferPlanKey key{2,0,1};
    assert(plans.Install(key,rows,counts,2,records,3,source,16384));
    assert(!plans.Install({2,0,2},rows,counts,2,records,3,source,16384));
    assert(plans.Count(key)==3 && plans.Offsets(key)[1]==2);
    assert(plans.Records(key)[0].token==17); // 无排序、无重新 union。
    const uint32_t empty[]={0,0};
    const TransferPlanKey emptyKey{2,1,2};
    assert(plans.Install(emptyKey,rows,empty,2,nullptr,0,source,16384));
    assert(plans.Count(key)==3 && plans.Count(emptyKey)==0); // 同时活跃且互不覆盖。
    std::vector<uint8_t> reply(3*kTokenBytes);
    for (uint32_t layer:{3U,4U}) {
        plans.BeginTransfer(key,layer,layer);
        plans.Gather(key,layer,reply.data(),reply.size());
        uint8_t expected[kTokenBytes];
        for (uint32_t m=0;m<3;++m) {
            FillToken(expected,m<2 ? 1:0,layer,uint32_t(records[m].token),41);
            assert(std::memcmp(expected,reply.data()+uint64_t(m)*kTokenBytes,kTokenBytes)==0);
        }
        plans.Gathered(key,layer,layer);
        plans.Applied(key,layer,layer); // 远端消费确认可先于本端观察 CQE。
        assert(!plans.Release(key));
        plans.DmaDone(key,layer,layer);
        if (layer==3) assert(!plans.Release(key));
    }
    assert(plans.Release(key));
    bool rejected=false;
    try { plans.Install(key,rows,counts,2,records,3,source,16384); }
    catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    // 零 miss 仍有两层的完成/消费边界；独立 network group 不互相覆盖。
    for (uint32_t layer:{3U,4U}) {
        plans.BeginTransfer(emptyKey,layer,layer+10);
        plans.Gather(emptyKey,layer,nullptr,0);
        plans.Gathered(emptyKey,layer,layer+10);
        plans.DmaDone(emptyKey,layer,layer+10);
        plans.Applied(emptyKey,layer,layer+10);
    }
    assert(plans.Release(emptyKey));
    // ENTER 可以填满 budget，不能按 MTP TopK union(8192)截断；含未被 query 引用的记录。
    std::vector<CopyRecord> firstFill(12288);
    for (uint32_t i=0;i<firstFill.size();++i) firstFill[i]={int32_t(i),int32_t(12287-i)};
    const uint32_t initialCount[]={12288};
    key.generation=2;
    assert(plans.Install(key,rows,initialCount,1,firstFill.data(),firstFill.size(),source,16384));
    std::weak_ptr<PageSource> sourceLife=source;
    std::weak_ptr<std::vector<uint8_t>> backingLife=bytes;
    source.reset(); bytes.reset(); // 活跃计划必须固定真实页与背后的数据所有者。
    assert(!sourceLife.expired() && !backingLife.expired());
    reply.resize(uint64_t(firstFill.size())*kTokenBytes);
    for (uint32_t layer:{3U,4U}) {
        plans.BeginTransfer(key,layer,layer+20);
        plans.Gather(key,layer,reply.data(),reply.size());
        uint8_t expected[kTokenBytes]; FillToken(expected,1,layer,12287,41);
        assert(std::memcmp(expected,reply.data()+uint64_t(12287)*kTokenBytes,kTokenBytes)==0);
        plans.Gathered(key,layer,layer+20);
        plans.DmaDone(key,layer,layer+20);
        assert(!plans.Release(key)); // 只有发送完成仍不可释放。
        plans.Applied(key,layer,layer+20);
    }
    assert(plans.Release(key));
    assert(sourceLife.expired() && backingLife.expired());
    std::cout<<"EXTERNAL_TRANSFER_PLAN_TEST passed=1 du_calls=0 payload_layers=3,4 first_fill=12288\n";
}
static void SharedSelectionPlans(uint32_t workers) {
    // 使用同一生产 DU/常驻 worker/gather/commit。这里只验证 Host 状态机和字节内容，
    // submit/completed 回调控制 CQE 观察先后，不代表设备 URMA ordering 验证。
    Init init{}; init.version=kVersion; init.requests=init.batch=2; init.layers=5;
    init.sourceCapacity=8192; init.slots=8192; init.tailTokens=256; init.seed=47;
    std::vector<int32_t> initial(3*init.requests*init.slots,-1);
    ExecutionOptions options{2,workers,true}; options.gatherPipelineBytes=0;
    SelectionSession session(init,initial,{{0,{}},{1,{}},{2,{3,4}}},2,{},options);
    std::unique_ptr<uint8_t[]> reply(new uint8_t[2*kReplyStride]);
    std::array<bool,2> sent{},dmaDone{};
    uint32_t sends=0;
    SelectionPump pump(session,reply.get(),[&](uint32_t id,uint32_t bytes,uint32_t metadata) {
        sent[id]=true; ++sends;
        assert(bytes==session.response(id).missCount*kTokenBytes);
        assert(metadata==session.response(id).metadataBytes);
    },[&](uint32_t id) { return dmaDone[id]; });
    const auto until=[&](auto predicate) {
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
        while (!predicate()) {
            assert(std::chrono::steady_clock::now()<deadline);
            pump.Tick(0); pump.Tick(1);
        }
    };
    std::vector<int32_t> topk(kQueries*kTopk);
    for (uint32_t q=0;q<kQueries;++q) for (uint32_t k=0;k<kTopk;++k) topk[q*kTopk+k]=k+q*128;
    const auto originalTopk=topk;
    std::array<DescriptorV4,2> descriptors{};
    std::array<SelectionCommand,2> commands{};
    std::array<std::vector<uint8_t>,2> metadata;
    std::array<std::vector<int32_t>,2> committed;
    for (uint32_t step=0;step<3;++step) {
        const uint32_t expectedMisses=step ? 0 : kTopk+3*128;
        for (uint32_t n=0;n<2;++n) {
            // batch row 与 stable pool row 故意反序；G0/G1 同时活动但同组共享 residency。
            auto& d=descriptors[n]; d.row=step==2 ? n : 1-n; d.requestHandle=d.row+1;
            // 最后一轮重排到另一 network group，APPLIED 跟随 stable row 而非 batch 下标。
            d.appliedGeneration=step ? (step-1)*4+(step==2 ? 1-n : n)+1 : 0;
            commands[n]={SelectionOp::DU_AND_GATHER,{2,n,step*4+n+1},step*4+n+1,3,1};
            sent[n]=dmaDone[n]=false;
            assert(pump.Start(n,commands[n],&d,topk.data()));
        }
        until([&] { return sent[0] && sent[1]; });
        // TopK 已消费；reply 必须保持到 CQE 后的 Freeze 完成，再允许下一层复用。
        std::fill(topk.begin(),topk.end(),-123);
        for (uint32_t n=0;n<2;++n) {
            assert(session.response(n).missCount==expectedMisses);
            metadata[n].assign(reply.get()+n*kReplyStride,
                reply.get()+n*kReplyStride+session.response(n).metadataBytes);
            const auto* records=reinterpret_cast<const Install*>(metadata[n].data()+kRecordsOffset);
            uint8_t expected[kTokenBytes];
            for (uint32_t m=0;m<expectedMisses;++m) {
                assert(records[m].victim_token==-1);
                FillToken(expected,descriptors[n].row,3,uint32_t(records[m].token),init.seed);
                assert(std::memcmp(expected,reply.get()+n*kReplyStride+kPayloadOffset+uint64_t(m)*kTokenBytes,kTokenBytes)==0);
            }
            if (!step) for (auto owner:session.owners(2,descriptors[n].row)) assert(owner==-1);
            session.Consumed(commands[n].plan,3,commands[n].transferGeneration,0);
            bool rejected=false;
            try { session.Applied(commands[n].plan); } catch (const std::invalid_argument&) { rejected=true; }
            assert(rejected && session.PlanActive(commands[n].plan));
        }
        // 两个网络组允许乱序 CQE。
        dmaDone[1]=true; until([&] { return !session.active(1); });
        assert(session.active(0));
        dmaDone[0]=true; until([&] { return !session.active(0); });
        for (uint32_t n=0;n<2;++n) {
            committed[n]=session.owners(2,descriptors[n].row);
            for (uint32_t singleton:{0U,1U})
                for (auto owner:session.owners(singleton,descriptors[n].row)) assert(owner==-1);
            auto next=commands[n]; next.plan.generation+=4; next.transferGeneration+=4;
            assert(!pump.Start(n,next,&descriptors[n],originalTopk.data())); // commit 不代表 APPLIED。
            auto fetch=commands[n]; fetch.op=SelectionOp::GATHER_ONLY; fetch.payloadLayer=4;
            fetch.transferGeneration+=2;
            auto wrong=descriptors[n]; wrong.row=1-wrong.row; wrong.requestHandle=wrong.row+1;
            bool rejected=false;
            try { pump.Start(n,fetch,&wrong,static_cast<const int32_t*>(nullptr)); }
            catch (const std::invalid_argument&) { rejected=true; }
            assert(rejected);
            std::memset(reply.get()+n*kReplyStride,0xa5,metadata[n].size());
            sent[n]=dmaDone[n]=false;
            assert(pump.Start(n,fetch,&descriptors[n],static_cast<const int32_t*>(nullptr)));
            commands[n]=fetch;
        }
        until([&] { return sent[0] && sent[1]; });
        for (uint32_t n=0;n<2;++n) {
            const auto& r=session.response(n);
            assert(r.missCount==expectedMisses && session.classifyNs(n,0)==0);
            assert(std::memcmp(reply.get()+n*kReplyStride+kOffsetsOffset,
                metadata[n].data()+kOffsetsOffset,r.metadataBytes-kOffsetsOffset)==0);
            const auto* records=reinterpret_cast<const Install*>(metadata[n].data()+kRecordsOffset);
            uint8_t expected[kTokenBytes];
            for (uint32_t m=0;m<expectedMisses;++m) {
                FillToken(expected,descriptors[n].row,4,uint32_t(records[m].token),init.seed);
                assert(std::memcmp(expected,reply.get()+n*kReplyStride+kPayloadOffset+uint64_t(m)*kTokenBytes,kTokenBytes)==0);
            }
            session.Consumed(commands[n].plan,4,commands[n].transferGeneration,0);
            session.Applied(commands[n].plan);
            assert(session.PlanActive(commands[n].plan)); // CQE 尚未观察，不能释放。
            dmaDone[n]=true;
        }
        until([&] { return !session.active(0) && !session.active(1); });
        for (uint32_t n=0;n<2;++n) {
            assert(!session.PlanActive(commands[n].plan));
            assert(session.owners(2,descriptors[n].row)==committed[n]); // GATHER_ONLY 从未 commit。
        }
        topk=originalTopk;
    }
    assert(sends==12);
    // 任一层报错阻止末层 fetch 和组确认，不能因其它层成功复用计划。
    auto cmd=commands[0]; cmd.op=SelectionOp::DU_AND_GATHER;
    cmd.plan.generation=13; cmd.transferGeneration=13; cmd.payloadLayer=3;
    descriptors[0].appliedGeneration=9; sent[0]=dmaDone[0]=false;
    assert(pump.Start(0,cmd,&descriptors[0],topk.data()));
    until([&] { return sent[0]; });
    session.Consumed(cmd.plan,3,13,BAD_STATE);
    dmaDone[0]=true; until([&] { return !session.active(0); });
    bool rejected=false;
    try { session.Applied(cmd.plan); } catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected && session.PlanActive(cmd.plan));
    cmd.op=SelectionOp::GATHER_ONLY; cmd.transferGeneration=15; cmd.payloadLayer=4;
    assert(!pump.Start(0,cmd,&descriptors[0],static_cast<const int32_t*>(nullptr)));
    std::cout<<"SHARED_SELECTION_PLAN_TEST passed=1 workers="<<workers
             <<" topology=full,full,full,shared,shared cold_misses=2432 warm_misses=0\n";
}
// 直接运行生产Session/Pump：一次Full命令必须自动回三层，不调用Consumed/GATHER_ONLY。
// 最终CQE仍由Host回调模拟；不将此测试当作URMA或设备可见性验收。
static void FullTriggeredGather(uint32_t concurrency,uint32_t capacityBatch) {
    Init init{}; init.version=kSelectionVersion; init.reserved=kInitGroupGather;
    init.requests=init.batch=capacityBatch; init.layers=4;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256; init.seed=83;
    const uint32_t networks=(capacityBatch+15)/16,period=((init.layers*networks+7)/8)*8;
    ExecutionOptions options; options.concurrency=concurrency; options.workers=2;
    options.validateTopk=true;
    std::vector<int32_t> initial(init.requests*init.slots);
    for(uint32_t r=0;r<init.requests;++r)
        std::iota(initial.begin()+r*init.slots,initial.begin()+(r+1)*init.slots,0);
    SelectionSession session(init,initial,{{0,{1,2,3}}},networks,{},options);
    std::unique_ptr<uint8_t[]> replies(new uint8_t[concurrency*kReplyStride]);
    std::array<bool,2> complete{};
    std::array<uint32_t,2> delay{},received{};
    std::array<std::vector<uint8_t>,2> metadata;
    std::vector<uint64_t> applied(init.layers*init.requests),rowApplied(init.requests);
    uint32_t step=0,activeBatch=capacityBatch,commands=0,repliesCount=0,earlyPayload=0;
    SelectionPump pump(session,replies.get(),[&](uint32_t id,uint32_t bytes,uint32_t size) {
        const auto& req=session.request(id); const auto& response=session.response(id);
        const uint32_t layer=session.copyOnly(id) ? req.layer:1; // DU内部request.layer指residency源层。
        const uint32_t n=req.group,misses=step==0 ? 400:(step==1 ? 0:100);
        const auto key=TransferPlanKey{0,n,step*period+networks+n+1};
        assert(req.generation==key.generation+(layer-1)*networks);
        assert(req.batch==std::min(16U,activeBatch-n*16));
        assert(response.missCount==req.batch*misses && size==response.metadataBytes);
        assert(bytes==0); // 固定MiB流水已提交全部payload。
        const auto* base=replies.get()+id*kReplyStride;
        if(layer==1) {
            metadata[n].assign(base,base+size);
            bool rejected=false;
            try { session.Applied(key); } catch(const std::invalid_argument&) { rejected=true; }
            assert(rejected); // 尚未生成后续层，组末确认不能提前。
            auto old=req; old.layer=2; old.generation+=networks; old.payloadBytes=0;
            SelectionFields f{key.generation,key.generation,0,uint32_t(SelectionOperation::GatherOnly),0};
            std::memcpy(old.reserved,&f,sizeof(f));
            DescriptorV4 d{1,0,0,0,0}; rejected=false;
            try { session.Start(id,old,&d,nullptr,replies.get()+id*kReplyStride); }
            catch(const std::invalid_argument&) { rejected=true; }
            assert(rejected); // 新模式不能静默回退到逐层门禁。
        } else {
            assert(session.copyOnly(id) && session.classifyNs(id,0)==0);
            assert(std::memcmp(base+kOffsetsOffset,metadata[n].data()+kOffsetsOffset,size-kOffsetsOffset)==0);
        }
        const auto* records=reinterpret_cast<const Install*>(base+kRecordsOffset);
        const auto* offsets=reinterpret_cast<const uint32_t*>(base+kOffsetsOffset);
        uint8_t token[kTokenBytes];
        for(uint32_t b=0;b<req.batch;++b) {
            const uint32_t row=activeBatch-1-(n*16+b); // 固定row与batch顺序相反。
            for(uint32_t m=offsets[b];m<offsets[b+1];++m) {
                FillToken(token,row,layer,uint32_t(records[m].token),init.seed);
                assert(std::memcmp(base+kPayloadOffset+uint64_t(m)*kTokenBytes,token,kTokenBytes)==0);
                assert(records[m].victim_token>=0); // 不是空slot的特殊路径。
            }
            if(layer==3) applied[row]=rowApplied[row]=key.generation;
        }
        ++received[n]; ++repliesCount;
        if(layer==3) {
            if(step==0) session.Applied(key); // 只发组末确认，且故意先于末条CQE。
            assert(session.PlanActive(key));
        }
        delay[id]=id ? 5:13; complete[id]=false;
    },[&](uint32_t id) { return complete[id]; },
        [&](uint32_t id,uint32_t offset,uint32_t bytes) {
            assert(bytes && session.PayloadReady(id,offset/kTokenBytes,bytes/kTokenBytes));
            ++earlyPayload;
        });
    for(step=0;step<3;++step) {
        activeBatch=step==1 ? std::min(capacityBatch,17U):capacityBatch;
        const uint32_t activeNetworks=(activeBatch+15)/16;
        received.fill(0);
        std::array<Request,2> requests{};
        std::array<std::array<DescriptorV4,16>,2> rows{};
        std::array<std::vector<int32_t>,2> topk;
        std::array<bool,2> submitted{};
        for(uint32_t n=0;n<activeNetworks;++n) {
            auto& r=requests[n]; r.generation=step*period+networks+n+1;
            r.version=init.version; r.mode=kMode; r.layer=1; r.group=n;
            r.batch=std::min(16U,activeBatch-n*16); r.payloadBytes=r.batch*kQueries*kTopk*4;
            SelectionFields f{r.generation,0,0,uint32_t(SelectionOperation::DuAndGather),0};
            std::memcpy(r.reserved,&f,sizeof(f));
            topk[n].resize(r.batch*kQueries*kTopk);
            for(uint32_t b=0;b<r.batch;++b) {
                const uint32_t row=activeBatch-1-(n*16+b);
                rows[n][b]={row+1,rowApplied[row],0,row,0};
                for(uint32_t q=0;q<4;++q) for(uint32_t k=0;k<kTopk;++k)
                    topk[n][(b*4+q)*kTopk+k]=k<(step==2 ? 1548U:1648U) ? int32_t(k):
                        int32_t(4096+k-(step==2 ? 1548:1648));
            }
        }
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(15);
        for(;;) {
            assert(std::chrono::steady_clock::now()<deadline);
            for(uint32_t id=0;id<concurrency;++id) {
                if(delay[id] && --delay[id]==0) complete[id]=true;
                pump.Tick(id);
            }
            // 与生产poll一致：先接Full/G1，再轮换自动后继。
            for(uint32_t n=0;n<activeNetworks;++n) if(!submitted[n]) {
                const uint32_t id=concurrency==1 ? 0:n;
                if(pump.Start(id,requests[n],rows[n].data(),topk[n].data())) {
                    submitted[n]=true; complete[id]=false; ++commands;
                }
            }
            for(uint32_t id=0;id<concurrency;++id)
                if(pump.StartNext(id)) complete[id]=false;
            bool done=true;
            for(uint32_t n=0;n<activeNetworks;++n) done&=submitted[n] && received[n]==3;
            for(uint32_t id=0;id<concurrency;++id) done&=!session.active(id);
            if(done) break;
        }
        assert(session.Quiescent(applied)); // 后两步走真实DRAIN/PUT的组末snapshot确认路径。
        assert(session.RepliesFinished(step*period+3*networks+1,activeNetworks));
    }
    assert(repliesCount==commands*3 && earlyPayload);
    auto tooWide=init; tooWide.layers=6; tooWide.requests=tooWide.batch=32;
    options.concurrency=1;
    bool rejected=false;
    try { SelectionSession invalid(tooWide,std::vector<int32_t>(32*4096,-1),{{0,{1,2,3,4,5}}},2,{},options); }
    catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    std::cout<<"FULL_TRIGGERED_GROUP_GATHER_TEST passed=1 capacity="<<capacityBatch<<" concurrency="<<concurrency
             <<" full_commands="<<commands<<" replies="<<repliesCount
             <<" per_layer_commands=0 per_layer_acks=0 group_applied=1 delayed_cqe=1 ring_guard=1\n";
}
static void SelectionWire(bool validateTopk,bool prefetchNext,uint32_t replySegments=1,
    const std::string& indexMemory="default",bool parking=false,uint32_t pipelineBytes=512*1024) {
    Init init{}; init.version=kSelectionVersion; init.requests=init.batch=1; init.layers=7;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256; init.seed=41;
    SelectionTopology topology{}; topology.groups=4;
    topology.sourceLayers[0]=0; topology.sourceLayers[1]=1; topology.sourceLayers[2]=2;
    topology.sourceLayers[3]=5;
    ExecutionOptions options{1,1,true,false,validateTopk,prefetchNext,replySegments};
    options.indexMemory=indexMemory;
    options.gatherPipelineBytes=pipelineBytes;
    SelectionSession session(init,std::vector<int32_t>(4*init.slots,-1),DecodeTopology(init,topology),1,{},options);
    if(parking) { session.BeginStep({}); assert(session.workersParked()); }
    std::unique_ptr<uint8_t[]> reply(new uint8_t[kReplyStride]);
    bool sent=false,complete=false;
    uint32_t segmentBytes=0,segmentCount=0;
    std::vector<uint8_t> payload(kReplyStride-kPayloadOffset);
    SelectionPump pump(session,reply.get(),[&](uint32_t,uint32_t bytes,uint32_t) {
        const uint32_t total=session.response(0).missCount*kTokenBytes;
        assert(segmentBytes+bytes==total);
        const auto chunk=session.payloadChunkTokens(0);
        if(chunk) {
            assert(segmentCount==(session.response(0).missCount+chunk-1)/chunk);
            assert(std::memcmp(payload.data(),reply.get()+kPayloadOffset,total)==0);
        }
        sent=true; segmentBytes=segmentCount=0;
    },[&](uint32_t) { return complete; },
        [&](uint32_t id,uint32_t offset,uint32_t bytes) {
            assert(!sent && offset==segmentBytes && bytes);
            assert(session.PayloadReady(id,offset/kTokenBytes,bytes/kTokenBytes));
            std::memcpy(payload.data()+offset,reply.get()+kPayloadOffset+offset,bytes);
            segmentBytes+=bytes; ++segmentCount;
        });
    const auto until=[&](auto done) {
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
        while(!done()) { pump.Tick(0); assert(std::chrono::steady_clock::now()<deadline); }
    };
    const auto finishReply=[&](bool lastLayer,bool coldPrefetch=false) {
        // 故意延迟最终CQE：回包已生成，但不得提交索引或执行下一组快照预加载。
        for(unsigned i=0;i<64;++i) {
            pump.Tick(0);
            assert(session.active(0));
            assert(session.indexWorkspaceNs(0,0)[1]==0);
            assert(session.indexWorkspaceNs(0,0)[2]==0);
            std::this_thread::yield();
        }
        const uint32_t metadata=session.response(0).metadataBytes;
        const uint64_t payloadBytes=uint64_t(session.response(0).missCount)*kTokenBytes;
        std::vector<uint8_t> savedMeta(reply.get(),reply.get()+metadata);
        std::vector<uint8_t> savedPayload(reply.get()+kPayloadOffset,reply.get()+kPayloadOffset+payloadBytes);
        complete=true; until([&] { return !session.active(0); });
        assert(std::memcmp(reply.get(),savedMeta.data(),metadata)==0);
        if(payloadBytes) assert(std::memcmp(reply.get()+kPayloadOffset,savedPayload.data(),payloadBytes)==0);
        if(indexMemory!="default") {
            if(!prefetchNext || !lastLayer) assert(session.indexWorkspaceNs(0,0)[1]==0);
            // 命中时可能短于时钟精度；只对首次整表复制要求非零计时。
            else if(coldPrefetch) assert(session.indexWorkspaceNs(0,0)[1]>0);
        }
    };
    std::vector<int32_t> topk(kQueries*kTopk);
    for(uint32_t q=0;q<kQueries;++q) std::iota(topk.begin()+q*kTopk,topk.begin()+(q+1)*kTopk,0);
    DescriptorV4 row{1,0,0,0,0};
    std::vector<uint64_t> applied(init.layers);
    // 两个有效组：2->{3,4}、5->{6}。覆盖跨组、末组回绕、跳过无消费者full层，
    // 以及DU/GATHER_ONLY有无payload时都只在最终CQE后触发worker预取。
    for(uint32_t step=0;step<3;++step) for(uint32_t group : {2U,3U}) {
        const uint32_t source=topology.sourceLayers[group];
        row.appliedGeneration=applied[source];
        const uint64_t plan=step*8+source+2;
        Request req{}; req.version=kSelectionVersion; req.mode=kMode; req.batch=1; req.layer=source+1;
        req.generation=plan; req.payloadBytes=kQueries*kTopk*4;
        SelectionFields f{plan,0,group,uint32_t(SelectionOperation::DuAndGather),0};
        std::memcpy(req.reserved,&f,sizeof(f)); sent=complete=false;
        // 第一步命令先到；第二步通知先到；第三步整步完成后通知才到。
        if(parking && step==1 && group==2) session.BeginStep({step+1,1,0,{step*8+7,0}});
        if(validateTopk && !step) {
            for(const int32_t invalid : {-1,1,int32_t(init.sourceCapacity)}) {
                topk[0]=invalid; bool rejected=false;
                try { pump.Start(0,req,&row,topk.data()); }
                catch(const std::invalid_argument&) { rejected=true; }
                assert(rejected && !session.active(0));
            }
            topk[0]=0;
        }
        assert(pump.Start(0,req,&row,topk.data()));
        assert(!session.workersParked());
        if(parking && !step && group==2) session.BeginStep({step+1,1,0,{step*8+7,0}});
        until([&] { return sent; });
        assert(session.response(0).missCount==(step ? 0 : kTopk));
        finishReply(group==3);
        if(group==2) {
            req.layer=4; ++req.generation; req.payloadBytes=0;
            f.previousTransferGeneration=plan; f.operation=uint32_t(SelectionOperation::GatherOnly);
            std::memcpy(req.reserved,&f,sizeof(f)); sent=complete=false;
            assert(pump.Start(0,req,&row,static_cast<const int32_t*>(nullptr)));
            until([&] { return sent; });
            assert(session.response(0).duNs==0);
            if(!step) {
                uint8_t expected[kTokenBytes]; FillToken(expected,0,4,0,init.seed);
                assert(std::memcmp(reply.get()+kPayloadOffset,expected,kTokenBytes)==0);
            }
            finishReply(true,step==0);
        }
        assert(session.PlanActive({group,0,plan}));
        applied[source]=plan; // 末层成功之后的设备APPLIED；下一轮DU捎带。
        if(parking && group==3) {
            if(step==2) session.BeginStep({step+1,1,0,{step*8+7,0}});
            assert(session.workersParked());
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
            while(session.sleepingThreads()!=2) {
                assert(std::chrono::steady_clock::now()<deadline); std::this_thread::yield();
            }
        } else assert(!session.workersParked());
    }
    assert(session.Quiescent(applied));
    session.ReleaseSource(applied);
    std::cout<<"SELECTION_WIRE_V5_TEST passed=1 du=6 gather_only=3 piggyback_applied=4 drain=1 validate_topk="
             <<validateTopk<<" prefetch_next="<<prefetchNext<<" reply_segments="<<replySegments
             <<" worker_parking="<<parking<<"\n";
}
// 直接运行生产Session及真实memcpy；跨请求的全局ordinal不变。Pump由SelectionWire另行覆盖。
// 延迟完成回调用于验证Host源区寿命，不替代真实URMA/CQE可见性验收。
static void FrozenPipeline(uint32_t workers,uint32_t pipelineBytes) {
    Init init{}; init.version=kVersion; init.requests=init.batch=32; init.layers=1;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256; init.seed=59;
    ExecutionOptions options{2,workers}; options.gatherPipelineBytes=pipelineBytes;
    options.slowIo=true;
    Session session(init,std::vector<int32_t>(init.requests*init.slots,-1),{},options);
    std::vector<uint8_t> replies(2*kReplyStride);
    std::array<std::vector<uint8_t>,2> snapshots,received;
    std::array<std::vector<std::vector<uint8_t>>,2> savedSegments;
    std::array<uint32_t,2> sentBytes{},finals{};
    std::array<bool,2> completed{};
    std::array<Request,2> requests{};
    std::array<std::array<uint32_t,16>,2> rows{};
    std::array<uint32_t,2> stage{};
    const auto final=[&](uint32_t id) {
        assert(!finals[id]++);
        const auto total=session.response(id).missCount*kTokenBytes;
        assert(sentBytes[id]==total);
        if(total) {
            assert(std::memcmp(received[id].data(),replies.data()+id*kReplyStride+kPayloadOffset,total)==0);
            assert(session.PollGather(id)); // 最终发布前所有worker（含尾部ROI）已经结束。
        }
        const auto* offsets=reinterpret_cast<const uint32_t*>(snapshots[id].data()+kOffsetsOffset);
        const auto* records=reinterpret_cast<const Install*>(snapshots[id].data()+kRecordsOffset);
        for(uint32_t b=0;b<16;++b) for(uint32_t m=offsets[b];m<offsets[b+1];++m) {
            uint8_t expected[kTokenBytes]; FillToken(expected,rows[id][b],0,records[m].token,init.seed);
            assert(std::memcmp(received[id].data()+uint64_t(m)*kTokenBytes,expected,kTokenBytes)==0);
        }
        const auto timing=session.gatherTiming(id);
        if(SlowIoCount(session.response(id).missCount)) {
            assert(timing.dispatch && timing.begin>=timing.dispatch && timing.end<=timing.ready);
            assert(timing.lastWorker<workers && timing.lastRow==rows[id][timing.lastRequest]);
        }
    };
    const auto segment=[&](uint32_t id,uint32_t offset,uint32_t bytes) {
        assert(!finals[id] && !completed[id] && bytes && offset==sentBytes[id]);
        const auto total=session.response(id).missCount*kTokenBytes;
        const auto chunk=pipelineBytes/kTokenBytes*kTokenBytes;
        assert(bytes==std::min(chunk,total-offset));
        assert(session.PayloadReady(id,offset/kTokenBytes,bytes/kTokenBytes));
        const auto* source=replies.data()+id*kReplyStride+kPayloadOffset+offset;
        savedSegments[id].emplace_back(source,source+bytes);
        std::memcpy(received[id].data()+offset,source,bytes);
        sentBytes[id]+=bytes;
    };
    const auto tick=[&](uint32_t id) {
        const auto total=session.response(id).missCount*kTokenBytes;
        if(stage[id]==1) {
            const auto chunk=session.payloadChunkTokens(id)*kTokenBytes;
            while(sentBytes[id]<total) {
                const auto bytes=std::min(chunk,total-sentBytes[id]);
                if(!session.PayloadReady(id,sentBytes[id]/kTokenBytes,bytes/kTokenBytes)) return;
                segment(id,sentBytes[id],bytes);
            }
            if(total && !session.PollGather(id)) return;
            final(id); stage[id]=2;
        }
        if(stage[id]==2 && completed[id]) { session.StartCommit(id); stage[id]=3; }
        if(stage[id]==3 && session.PollCommit(id)) { session.Finish(id); stage[id]=0; }
    };
    const auto until=[&](auto done) {
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
        while(!done()) { tick(0); tick(1); assert(std::chrono::steady_clock::now()<deadline); }
    };
    // 0/单条/段边界、空请求、极不均匀IO、重排、两个context及多轮复用。
    const std::array<uint32_t,16> counts{0,1,798,799,800,0,1601,400,2,0,2048,17,400,400,0,5};
    for(uint32_t step=0;step<6;++step) {
        for(uint32_t id=0;id<2;++id) {
            auto& req=requests[id]; req={}; req.version=kVersion; req.mode=kMode;
            req.generation=step*2+id+1; req.group=id; req.batch=16;
            snapshots[id].assign(kPayloadOffset,0);
            Response header{}; header.version=kVersion; header.generation=req.generation;
            auto* offsets=reinterpret_cast<uint32_t*>(snapshots[id].data()+kOffsetsOffset);
            auto* records=reinterpret_cast<Install*>(snapshots[id].data()+kRecordsOffset);
            for(uint32_t b=0;b<16;++b) {
                // 首轮正好3200条，覆盖SlowIoTiming；中间全零后再跑单条/整段，检查复用。
                const uint32_t n=step==0 ? 200 : (step==3 ? 0 : (step==4 ? uint32_t(b==15) :
                    (step==5 ? (b==7 ? pipelineBytes/kTokenBytes:0) : counts[(b+id*3)%16])));
                rows[id][b]=id*16+(step%2 ? 15-b:b);
                offsets[b+1]=offsets[b]+n;
                for(uint32_t m=0;m<n;++m) records[offsets[b]+m]={int32_t(m*3),int32_t(m),-1};
            }
            header.missCount=offsets[16]; header.metadataBytes=Align64(kRecordsOffset+uint64_t(header.missCount)*sizeof(Install));
            std::memcpy(snapshots[id].data(),&header,sizeof(header));
            received[id].assign(uint64_t(header.missCount)*kTokenBytes,0);
            savedSegments[id].clear(); sentBytes[id]=finals[id]=0; completed[id]=false;
            assert(session.StartFrozen(id,req,rows[id].data(),snapshots[id].data(),replies.data()+id*kReplyStride));
            assert(session.PollPrepare(id));
            if(header.missCount) session.StartGather(id);
            stage[id]=1;
        }
        until([&]{return finals[0] && finals[1];});
        // 让G1先完成；G0所有已提交段在最终CQE之前保持不变。
        completed[1]=true; until([&]{return !session.active(1);});
        for(uint32_t offset=0,i=0;i<savedSegments[0].size();++i) {
            const auto& saved=savedSegments[0][i];
            assert(std::memcmp(saved.data(),replies.data()+kPayloadOffset+offset,saved.size())==0);
            offset+=saved.size();
        }
        completed[0]=true; until([&]{return !session.active(0);});
    }
    std::cout<<"GATHER_ONLY_PIPELINE_TEST passed=1 workers="<<workers<<" chunk_bytes="<<pipelineBytes
             <<" cross_request=1 empty=1 delayed_cqe=1 contexts=2\n";
}
static void WorkerParkingGroups() {
    Init init{}; init.version=kVersion; init.requests=init.batch=17; init.layers=1;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256;
    ExecutionOptions options{2,2}; options.gatherPipelineBytes=0; // 保留原按请求停车边界回归。
    Session session(init,std::vector<int32_t>(init.requests*init.slots,-1),{},options);
    std::unique_ptr<uint8_t[]> replies(new uint8_t[2*kReplyStride]);
    std::vector<int32_t> topk(kQueries*kTopk);
    for(uint32_t q=0;q<4;++q) std::iota(topk.begin()+q*kTopk,topk.begin()+(q+1)*kTopk,0);
    bool cq[2]={false,false},sent[2]={false,false};
    Pump pump(session,replies.get(),[&](uint32_t id,uint32_t,uint32_t) { sent[id]=true; },
        [&](uint32_t id) { return cq[id]; });
    auto wait=[&](auto done) {
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        while(!done()) { pump.Tick(0); pump.Tick(1); assert(std::chrono::steady_clock::now()<deadline); }
    };
    session.BeginStep({}); assert(session.workersParked());
    session.BeginStep({1,2,0,{1,2}}); assert(!session.workersParked());
    for(uint32_t g=0;g<2;++g) {
        Request r{}; r.version=kVersion; r.mode=kMode; r.batch=1; r.group=g; r.generation=g+1;
        Descriptor d{}; d.requestHandle=g+1;
        assert(pump.Start(g,r,&d,topk.data()));
    }
    wait([&]{return sent[0] && sent[1];});
    cq[1]=true; wait([&]{return !session.active(1);}); assert(!session.workersParked());
    cq[0]=true; wait([&]{return !session.active(0);}); assert(session.workersParked());
    // 缩批后G1不再下发；旧G1的seen generation不能阻止本步休眠。
    session.BeginStep({2,1,0,{9,0}}); assert(!session.workersParked());
    Request r{}; r.version=kVersion; r.mode=kMode; r.batch=1; r.generation=9;
    Descriptor d{}; d.requestHandle=1; d.appliedGeneration=1;
    sent[0]=cq[0]=false;
    assert(pump.Start(0,r,&d,topk.data()));
    session.BeginStep({1,2,0,{1,2}}); assert(!session.workersParked()); // 过期通知
    wait([&]{return sent[0];}); assert(!session.workersParked()); // 最终CQE前不休眠
    cq[0]=true; wait([&]{return !session.active(0);}); assert(session.workersParked());
    wait([&]{return session.sleepingThreads()==4;});
    std::cout<<"WORKER_PARKING_TEST passed=1 delayed_cqe=1 stale_notice=1 shrink_groups=1 threads=4\n";
}
static void RejectOversubscribedColdUnion() {
    Init init{}; init.version=kVersion; init.requests=init.batch=init.layers=1;
    init.sourceCapacity=8192; init.slots=2048; init.tailTokens=256;
    Session session(init,std::vector<int32_t>(init.slots,-1),{},ExecutionOptions{1,1});
    std::vector<int32_t> topk(kQueries*kTopk);
    std::iota(topk.begin(),topk.end(),0); // 四路不重叠，8192条不能塞进2048 slots。
    std::unique_ptr<uint8_t[]> reply(new uint8_t[kReplyStride]);
    Request req{}; req.version=kVersion; req.mode=kMode; req.batch=1; req.generation=1;
    Descriptor row{}; row.requestHandle=1;
    assert(session.Start(0,req,&row,topk.data(),reply.get()));
    bool rejected=false;
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
    try {
        while (!session.PollPrepare(0)) assert(std::chrono::steady_clock::now()<deadline);
    } catch (const std::runtime_error&) { rejected=true; }
    assert(rejected); // 分配前报告NO_VICTIM，而不是在victim扫描里无限循环。
}
int main(int argc,char** argv) {
    ResidentBlockPolicy();
    ResidentControlAndCredits();
    WorkerParkingGroups();
    ExternalTransferPlans();
    if (argc==2 && std::string(argv[1])=="--transfer-plan-only") return 0;
    SharedSelectionPlans(1);
    SharedSelectionPlans(2);
    FullTriggeredGather(1,1);
    FullTriggeredGather(1,32);
    FullTriggeredGather(2,32);
    assert(!ExecutionOptions{}.validateTopk);
    for(bool prefetch : {false,true}) {
        SelectionWire(false,prefetch);
        SelectionWire(true,prefetch);
    }
    SelectionWire(false,true,2);
    SelectionWire(false,true,2,"normal");
    SelectionWire(false,true,1,"normal");
    SelectionWire(false,false,2,"normal");
    SelectionWire(false,true,2,"normal",true);
    SelectionWire(false,true,1,"normal",true,0); // 原按请求整包回退。
    SelectionWire(false,true,2,"normal",false,0); // 原按请求两段回退。
    FrozenPipeline(1,512*1024);
    FrozenPipeline(7,512*1024);
    FrozenPipeline(32,1024*1024);
    Parallel(4,2,8,4,true,false,2,400,"normal");
    Parallel(1,2,4,4,false,false,1,400,"normal");
    // 原分段回退：零/单条/奇数miss、切点落在请求内部、双context及延迟CQE。
    Parallel(1,1,2,1,false,false,2,1,"default",0);
    Parallel(2,2,4,1,false,false,2,400,"default",0);
    Parallel(4,2,32,1,false,false,2,400,"default",0);
    std::cout<<"SEGMENTED_REPLY_TEST passed=1 segments=2 empty_single_odd_misses=1 split_inside_request=1 delayed_cqe=1\n";
    // DU流水：多个完整段及尾段、worker多于请求、不同粒度、routes/安装位/旧owner逐项oracle。
    Parallel(1,1,2,1,false,false,1,1);
    Parallel(7,2,32,1,true);
    Parallel(32,2,32,1,true,false,1,400,"default",1024*1024);
    Parallel(4,2,8,1,false,false,1,0); // 真正的零miss命令，无routes打包或Gather dispatch。
    Parallel(4,2,8,1,false,false,1,2048);
    std::cout<<"DU_AND_GATHER_PIPELINE_TEST passed=1 chunks=0.5,1MiB records=1 routes=1 victim_tokens=1 delayed_cqe=1\n";
    RejectOversubscribedColdUnion();
    if (argc==2 && std::string(argv[1])=="--selection-plan-only") return 0;
    assert(ResolveSiblingCpus({}, {}, 1).empty()); // 本地功能测试不绑定。
    bool rejected=false;
    try { ResolveSiblingCpus({}, {1}, 1); } catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    rejected=false;
    try { CheckSiblingCpus({0}, {0}, 1); } catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    Algorithm();
    EdgeCases(1<<17);
    EdgeCases(1<<18);
    Parallel(1,1,4,4,false);
    Parallel(1,2,4,4,false);
    Parallel(16,2,32,1,false);
    Parallel(32,2,32,1,false);
    Parallel(1,2,4,4,true);
    Parallel(32,2,32,1,true);
    Parallel(32,2,32,4,true);
    Parallel(1,2,4,4,true,true);
    Parallel(32,2,32,4,true,true);
    std::cout<<"REMOTE_DU_CLEAN_TEST passed=1 workers=1,16,32 concurrency=1,2 misses=0,400 "
             <<"residency_lookup=flat prefetch_locality=2 merge_sibling=1 reply_chain=tail_signaled commit=miss_only\n";
}
