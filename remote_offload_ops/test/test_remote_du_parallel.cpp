// SPDX-License-Identifier: Apache-2.0
#include "remote_du_reference/remote_du_pump.h"
#include "../host_offload/du_capture.h"
#include <cassert>
#include <numeric>
#include <iostream>
#include <random>
using namespace remote_du;
static void Algorithms() {
    std::mt19937 rng(41);
    std::vector<int32_t> owners(8192), tokens(16384),topk(8192);
    std::iota(owners.begin(),owners.end(),0);
    for (uint32_t i=0;i<100;++i) owners[i]=-1;
    std::shuffle(owners.begin(),owners.end(),rng); // token 次序与物理 slot 次序分离。
    sorted_du::State baseline(16384,owners),optimized(16384,owners,true);
    std::vector<std::unique_ptr<sorted_du::State>> candidates;
    for (auto algorithm:{sorted_du::Classifier::Baseline,sorted_du::Classifier::Unrolled,sorted_du::Classifier::Pairwise,
                         sorted_du::Classifier::PairwiseLocal,sorted_du::Classifier::PairwiseHeads,
                         sorted_du::Classifier::PairwiseRank,sorted_du::Classifier::PairwiseSoa,
                         sorted_du::Classifier::PairwiseUnchecked,sorted_du::Classifier::PairwiseMergeSentinel,
                         sorted_du::Classifier::PairwiseSentinel})
        for (auto prefetch:{sorted_du::Prefetch::None,sorted_du::Prefetch::Residency,sorted_du::Prefetch::Marks})
            candidates.emplace_back(new sorted_du::State(16384,owners,false,{algorithm,prefetch,32}));
    std::iota(tokens.begin(),tokens.end(),0);
    for (uint64_t gen=1;gen<=40;++gen) {
        for (uint32_t q=0;q<4;++q) {
            std::shuffle(tokens.begin(),tokens.end(),rng);
            std::copy_n(tokens.begin(),2048,topk.begin()+q*2048);
            std::sort(topk.begin()+q*2048,topk.begin()+(q+1)*2048);
        }
        assert(baseline.PrepareUpdate(topk.data(),gen)==sorted_du::Status::Ok);
        assert(optimized.PrepareUpdate(topk.data(),gen)==sorted_du::Status::Ok);
        assert(baseline.hitCount()==optimized.hitCount() && baseline.missCount()==optimized.missCount());
        for (uint32_t m=0;m<baseline.missCount();++m) {
            assert(baseline.misses()[m].token==optimized.misses()[m].token);
            assert(baseline.misses()[m].slot==optimized.misses()[m].slot);
        }
        assert(baseline.CommitIndexUpdate(gen)==sorted_du::Status::Ok);
        assert(optimized.CommitIndexUpdate(gen)==sorted_du::Status::Ok);
        assert(baseline.owners()==optimized.owners());
        for (auto& candidate:candidates) {
            uint64_t phases[4]{},classifyNs=0;
            assert(candidate->PrepareUpdate(topk.data(),gen,&classifyNs,nullptr,gen%2 ? phases : nullptr)==sorted_du::Status::Ok);
            if (gen%2) assert(std::accumulate(std::begin(phases),std::end(phases),uint64_t{0})==classifyNs);
            assert(candidate->hitCount()==baseline.hitCount() && candidate->missCount()==baseline.missCount());
            for (uint32_t m=0;m<baseline.missCount();++m) {
                assert(candidate->misses()[m].token==baseline.misses()[m].token);
                assert(candidate->misses()[m].slot==baseline.misses()[m].slot);
            }
            assert(candidate->CommitIndexUpdate(gen)==sorted_du::Status::Ok);
            assert(candidate->owners()==baseline.owners());
        }
    }
}
static void ClassifyEdges() {
    using namespace sorted_du;
    for (auto algorithm:{Classifier::Baseline,Classifier::Unrolled,Classifier::Pairwise,
                         Classifier::PairwiseLocal,Classifier::PairwiseHeads,Classifier::PairwiseRank,Classifier::PairwiseSoa,
                         Classifier::PairwiseUnchecked,Classifier::PairwiseMergeSentinel,Classifier::PairwiseSentinel})
        for (auto prefetch:{Prefetch::None,Prefetch::Residency,Prefetch::Marks})
            for (int pattern=0;pattern<9;++pattern) {
                if ((algorithm==Classifier::PairwiseUnchecked || algorithm==Classifier::PairwiseMergeSentinel ||
                     algorithm==Classifier::PairwiseSentinel) && pattern>=2 && pattern<=6) continue;
                std::vector<int32_t> owners(8192),topk(8192);
                std::iota(owners.begin(),owners.end(),0);
                for (uint32_t q=0;q<4;++q) for (uint32_t k=0;k<2048;++k)
                    topk[q*2048+k]=pattern==1 ? 8192+q*2048+k : int32_t(k);
                if (pattern==2) topk[2050]=topk[2049];
                if (pattern==3) topk[8191]=-1;
                if (pattern==4) topk[0]=16384;
                if (pattern==5) topk[4096]=INT32_MAX;
                if (pattern==6) topk[100]=0;
                if (pattern==7) std::fill(owners.begin(),owners.end(),-1);
                if (pattern==8) owners.resize(1024); // union 大于 slot 数，必须拒绝。
                State reference(16384,owners),candidate(16384,owners,false,{algorithm,prefetch,65536});
                const auto expected=reference.PrepareUpdate(topk.data(),1);
                assert(candidate.PrepareUpdate(topk.data(),1)==expected);
                if (expected==sorted_du::Status::Ok) {
                    assert(candidate.missCount()==reference.missCount());
                    for (uint32_t m=0;m<reference.missCount();++m) {
                        assert(candidate.misses()[m].token==reference.misses()[m].token);
                        assert(candidate.misses()[m].slot==reference.misses()[m].slot);
                    }
                    assert(candidate.PrepareUpdate(topk.data(),2)==sorted_du::Status::Pending);
                    assert(candidate.CommitIndexUpdate(1)==sorted_du::Status::Ok);
                    assert(reference.CommitIndexUpdate(1)==sorted_du::Status::Ok);
                    assert(candidate.owners()==reference.owners());
                    assert(candidate.PrepareUpdate(topk.data(),1)==sorted_du::Status::BadGeneration);
                }
            }
}
static void FreeSlotEpochs() {
    using namespace sorted_du;
    for (auto algorithm:{Classifier::PairwiseRank,Classifier::PairwiseSoa,Classifier::PairwiseUnchecked,
                         Classifier::PairwiseMergeSentinel,Classifier::PairwiseSentinel}) for (bool empty:{false,true}) {
        std::vector<int32_t> owners(4096,-1),topk(8192);
        if (!empty) for (uint32_t i=0;i<2048;++i) owners[i*2]=int32_t(12000+i);
        State reference(16384,owners),candidate(16384,owners,false,{algorithm,Prefetch::None,32});
        // 空表/半空表逐轮填满，然后反复淘汰；检查剩余 free 的排名重建和 hand 绕回。
        for (uint64_t gen=1;gen<=40;++gen) {
            for (uint32_t q=0;q<4;++q) for (uint32_t k=0;k<2048;++k)
                topk[q*2048+k]=int32_t(((gen-1)*397)%12000+k);
            assert(reference.PrepareUpdate(topk.data(),gen)==sorted_du::Status::Ok);
            assert(candidate.PrepareUpdate(topk.data(),gen)==sorted_du::Status::Ok);
            assert(candidate.hitCount()==reference.hitCount() && candidate.missCount()==reference.missCount());
            for (uint32_t m=0;m<reference.missCount();++m) {
                assert(candidate.misses()[m].token==reference.misses()[m].token);
                assert(candidate.misses()[m].slot==reference.misses()[m].slot);
            }
            assert(candidate.CommitIndexUpdate(gen)==sorted_du::Status::Ok);
            assert(candidate.CommitIndexUpdate(gen)==sorted_du::Status::Ok);
            assert(reference.CommitIndexUpdate(gen)==sorted_du::Status::Ok);
            assert(candidate.owners()==reference.owners());
        }
    }
}
static void SentinelEdges() {
    using namespace sorted_du;
    using sorted_du::kTopk;
    using sorted_du::Status;
    for (auto algorithm:{Classifier::PairwiseMergeSentinel,Classifier::PairwiseSentinel})
        for (auto prefetch:{Prefetch::None,Prefetch::Residency,Prefetch::Marks})
            for (bool optimized:{false,true}) {
                std::vector<int32_t> owners(kCapacity,-1),topk(kCapacity);
                State reference(INT32_MAX,owners),candidate(INT32_MAX,owners,optimized,{algorithm,prefetch,32});
                for (uint64_t gen=1;gen<=18;++gen) {
                    for (uint32_t q=0;q<4;++q) for (uint32_t k=0;k<kTopk;++k) {
                        int32_t token;
                        switch ((gen-1)%6) {
                        case 0: token=q*kTopk+k; break; // 每对输出满 4096，先耗尽 a。
                        case 1: token=(3-q)*kTopk+k; break; // 先耗尽 b，命中最后一个 resident。
                        case 2: token=INT32_MAX-kTopk+int32_t(k); break; // 合法最大 token，扫描到 resident 哨兵。
                        case 3: token=4*k+q; break; // 交错两对，完整 8192 union。
                        case 4: token=k; break; // pair 长度从 4096 缩到 2048，不能读取旧尾部。
                        default: token=20000+k; break;
                        }
                        topk[q*kTopk+k]=token;
                    }
                    assert(reference.PrepareUpdate(topk.data(),gen)==Status::Ok);
                    uint64_t phases[4]{},classifyNs=0,commitPhases[3]{};
                    assert(candidate.PrepareUpdate(topk.data(),gen,&classifyNs,nullptr,phases)==Status::Ok);
                    assert(std::accumulate(std::begin(phases),std::end(phases),uint64_t{0})==classifyNs);
                    assert(candidate.missCount()==reference.missCount() && candidate.hitCount()==reference.hitCount());
                    for (uint32_t m=0;m<reference.missCount();++m) {
                        assert(candidate.misses()[m].token==reference.misses()[m].token);
                        assert(candidate.misses()[m].slot==reference.misses()[m].slot);
                    }
                    assert(candidate.CommitIndexUpdate(gen,commitPhases)==Status::Ok);
                    assert(reference.CommitIndexUpdate(gen)==Status::Ok);
                    assert(candidate.owners()==reference.owners());
                }
            }
}
static Descriptor DescriptorFor(uint32_t row,const Init& init,uint64_t applied) {
    Descriptor d{}; d.requestHandle=row+1; d.appliedGeneration=applied; d.kvVersion=1;
    d.tailBegin=init.sourceCapacity; d.committedTokens=init.sourceCapacity+256;
    for (uint32_t q=0;q<4;++q) { d.validTopk[q]=2048; d.queryLengths[q]=d.committedTokens+q+1; }
    return d;
}
static void Fixture(const char* path,bool invalidTopk=false) {
    Init init{}; init.version=kVersion; init.requests=init.batch=32; init.layers=4;
    init.sourceCapacity=16384; init.slots=8192; init.tailTokens=256;
    std::vector<int32_t> owners(4*32*8192);
    std::vector<std::unique_ptr<sorted_du::State>> states;
    for (size_t i=0;i<128;++i) {
        std::iota(owners.begin()+i*8192,owners.begin()+(i+1)*8192,0);
        states.emplace_back(new sorted_du::State(16384,{owners.begin()+i*8192,owners.begin()+(i+1)*8192}));
    }
    std::ofstream out(path,std::ios::binary); CaptureWrite(out,&kCaptureMagic); CaptureWrite(out,&init);
    CaptureWrite(out,owners.data(),owners.size());
    for (uint32_t step=0;step<4;++step) for (uint32_t l=0;l<4;++l) for (uint32_t g=0;g<2;++g) {
        CaptureFrame f; auto& r=f.request;
        r.version=kVersion; r.mode=kMode; r.layer=l; r.group=g; r.batch=16; r.payloadBytes=16*8192*4;
        r.generation=step*8+l*2+g+1; f.topk.resize(16*8192);
        for (uint32_t i=0;i<16;++i) {
            const uint32_t row=g*16+i; auto& s=*states[l*32+row];
            f.descriptors.push_back(DescriptorFor(row,init,s.committed()));
            for (uint32_t q=0;q<4;++q) for (uint32_t k=0;k<2048;++k)
                f.topk[i*8192+q*2048+k]=k<1948 ? k+q*200 : 8192+step*100+k-1948;
            assert(s.PrepareUpdate(f.topk.data()+i*8192,r.generation)==sorted_du::Status::Ok);
            for (uint32_t m=0;m<s.missCount();++m) f.records.push_back({s.misses()[m].token,s.misses()[m].slot,s.owners()[s.misses()[m].slot]});
            assert(s.CommitIndexUpdate(r.generation)==sorted_du::Status::Ok);
        }
        if (invalidTopk && r.generation==1) f.topk[8191]=INT32_MAX;
        f.response.version=kVersion; f.response.generation=r.generation; f.response.missCount=f.records.size(); WriteFrame(out,f);
    }
}
static void PoolClassifierConfig() {
    using sorted_du::Classifier;
    for (bool optimized:{false,true}) for (const char* name:{"", "baseline", "pairwise", "pairwise_unchecked", "pairwise_sentinel", "invalid"}) {
        ExecutionOptions options; options.optimized=optimized; options.workers=32; options.concurrency=2;
        options.copyTopk=true; options.workerFirstTouch=true;
        std::string algorithm=name;
        const bool invalid=algorithm=="pairwise_sentinel" || algorithm=="invalid" ||
            (optimized && !algorithm.empty() && algorithm!="baseline");
        bool rejected=false;
        try { ConfigurePoolClassifier(options,algorithm); }
        catch (const std::invalid_argument&) { rejected=true; }
        assert(rejected==invalid);
        if (invalid) continue;
        assert(algorithm==(std::string(name).empty() ? (optimized ? "baseline" : "pairwise_unchecked") : name));
        const auto expected=algorithm=="baseline" ? Classifier::Baseline :
            algorithm=="pairwise" ? Classifier::Pairwise : Classifier::PairwiseUnchecked;
        assert(options.classify.algorithm==expected && options.classify.prefetch==sorted_du::Prefetch::None);
        assert(options.optimized==optimized && options.workers==32 && options.concurrency==2);
        assert(options.copyTopk && options.workerFirstTouch);
    }
    assert(ExecutionOptions{}.classify.algorithm==Classifier::Baseline); // replay 不随线上默认变化。
}
static void Run(uint32_t workers,uint64_t chunk,bool optimized,std::string algorithm="") {
    Init init{}; init.version=kVersion; init.requests=init.batch=4; init.layers=2;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256; init.seed=41;
    std::vector<int32_t> initial(2*4*4096);
    for (size_t i=0;i<8;++i) std::iota(initial.begin()+i*4096,initial.begin()+(i+1)*4096,0);
    std::vector<std::unique_ptr<sorted_du::State>> reference;
    for (size_t i=0;i<8;++i)
        reference.emplace_back(new sorted_du::State(init.sourceCapacity,
            {initial.begin()+i*4096,initial.begin()+(i+1)*4096}));
    ExecutionOptions options; options.concurrency=2; options.workers=workers;
    options.optimized=optimized; options.commitDetail=true;
    options.copyTopk=optimized; options.workerFirstTouch=optimized;
    ConfigurePoolClassifier(options,algorithm); // 与线上 ParseOptions 使用同一个配置入口。
    Session session(init,initial,{},options);
    std::unique_ptr<uint8_t[]> replies(new uint8_t[2*kReplyStride]);
    std::array<std::vector<uint8_t>,2> remote{std::vector<uint8_t>(kReplyStride),std::vector<uint8_t>(kReplyStride)};
    std::array<int,2> pending{}; std::array<bool,2> published{};
    struct Transfer { uint64_t offset=0; uint32_t bytes=0; bool completion=false; std::vector<uint8_t> snapshot; };
    std::array<Transfer,2> transfers;
    uint64_t applied[2][4]{}; uint32_t reports=0,chunkCount=0;
    const auto write=[&](uint32_t id,uint64_t offset,uint32_t bytes,bool completion) {
        assert(!pending[id]); pending[id]=id ? 1 : 7; // 故意让 G1 的 CQ 更早完成。
        transfers[id].offset=offset; transfers[id].bytes=bytes; transfers[id].completion=completion;
        transfers[id].snapshot.assign(replies.get()+id*kReplyStride+offset,replies.get()+id*kReplyStride+offset+bytes);
        if (completion) {
            const auto& req=session.request(id); const auto& response=session.response(id);
            const auto* offsets=reinterpret_cast<uint32_t*>(remote[id].data()+kOffsetsOffset);
            const auto* records=reinterpret_cast<Install*>(remote[id].data()+kRecordsOffset);
            assert(std::memcmp(remote[id].data(),&response,sizeof(response))==0);
            for (uint32_t b=0;b<2;++b) {
                const auto& state=*reference[req.layer*4+id*2+b];
                assert(offsets[b+1]-offsets[b]==state.missCount());
                for (uint32_t m=offsets[b];m<offsets[b+1];++m) {
                    const auto expectedRecord=state.misses()[m-offsets[b]];
                    assert(records[m].token==expectedRecord.token && records[m].slot==expectedRecord.slot);
                    uint8_t expected[656]; FillToken(expected,id*2+b,req.layer,expectedRecord.token,init.seed);
                    assert(std::memcmp(remote[id].data()+kPayloadOffset+uint64_t(m)*656,expected,656)==0);
                }
            }
            published[id]=true;
        }
    };
    Pump pump(session,replies.get(),chunk,write,[&](uint32_t id) { return pending[id]==0; },
        [&](uint32_t id,double,double,uint32_t chunks) {
            assert(published[id]); ++reports; chunkCount+=chunks;
            const auto& req=session.request(id);
            for (uint32_t b=0;b<2;++b) applied[req.layer][id*2+b]=req.generation;
        });
    for (uint32_t step=0;step<3;++step) for (uint32_t l=0;l<2;++l) {
        std::array<std::vector<int32_t>,2> topk;
        std::array<std::array<Descriptor,2>,2> d;
        std::array<Request,2> requests{};
        for (uint32_t id=0;id<2;++id) {
            auto& r=requests[id]; r.version=kVersion; r.mode=kMode; r.batch=2; r.group=id; r.layer=l;
            r.generation=step*4+l*2+id+1; r.payloadBytes=2*8192*4;
            topk[id].resize(2*8192);
            for (uint32_t b=0;b<2;++b) {
                d[id][b]=DescriptorFor(id*2+b,init,applied[l][id*2+b]);
                for (uint32_t q=0;q<4;++q) for (uint32_t k=0;k<2048;++k)
                    topk[id][b*8192+q*2048+k]=k<948 ? k+q*50 : 4096+step*1100+k-948;
                assert(reference[l*4+id*2+b]->PrepareUpdate(topk[id].data()+b*8192,r.generation)==sorted_du::Status::Ok);
            }
            published[id]=false;
        }
        assert(pump.Start(0,requests[0],d[0].data(),topk[0].data()));
        // group 不同但 request/layer 重复，必须拒绝进入。
        assert(!pump.Start(1,requests[1],d[0].data(),topk[0].data()));
        assert(pump.Start(1,requests[1],d[1].data(),topk[1].data()));
        const auto deadline=Session::Clock::now()+std::chrono::seconds(10);
        while (session.active(0) || session.active(1)) {
            assert(Session::Clock::now()<deadline);
            for (uint32_t id=0;id<2;++id) {
                if (pending[id] && --pending[id]==0) {
                    const auto& t=transfers[id];
                    assert(std::memcmp(t.snapshot.data(),replies.get()+id*kReplyStride+t.offset,t.bytes)==0);
                    if (!t.completion) std::memcpy(remote[id].data()+t.offset,t.snapshot.data(),t.bytes);
                }
                pump.Tick(id);
            }
        }
        for (uint32_t id=0;id<2;++id) for (uint32_t b=0;b<2;++b) {
            auto& state=*reference[l*4+id*2+b];
            assert(state.CommitIndexUpdate(requests[id].generation)==sorted_du::Status::Ok);
            assert(session.owners(l,id*2+b)==state.owners());
        }
    }
    assert(reports==12); if (chunk) assert(chunkCount>reports);
}
int main(int argc,char** argv) {
    if (argc==2) { Fixture(argv[1]); return 0; }
    if (argc==3 && std::string(argv[2])=="--invalid-topk") { Fixture(argv[1],true); return 0; }
    Algorithms();
    ClassifyEdges();
    FreeSlotEpochs();
    SentinelEdges();
    PoolClassifierConfig();
    for (uint32_t w:{1U,16U,32U}) for (uint64_t chunk:{0ULL,524288ULL}) for (bool optimized:{false,true})
        Run(w,chunk,optimized);
    for (const char* algorithm:{"baseline","pairwise"}) Run(32,0,false,algorithm);
    std::cout<<"REMOTE_DU_PARALLEL_TEST passed=1 reference=pre_clean workers=1,16,32 chunk=0,524288 "
        "pool_default=pairwise_unchecked prefetch=none fallbacks=baseline,pairwise legacy_optimized=1\n";
}
