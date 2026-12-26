// SPDX-License-Identifier: Apache-2.0
#include "remote_du_reference/sorted_du.h"
#include "../aiv_urma/remote_du_protocol.h"
#include "remote_du_reference/remote_du_session.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <thread>

static void Run()
{
    std::vector<int32_t> owners(4096);
    std::iota(owners.begin(), owners.end(), 0);
    sorted_du::State state(16384, owners);
    std::array<int32_t, 8192> topk{};
    for (uint32_t q = 0; q < 4; ++q)
        for (uint32_t k = 0; k < 2048; ++k) topk[q*2048+k] = k < 1948 ? k : 4096+k-1948;
    using S = sorted_du::Status;
    for (uint64_t g = 1; g <= 100; ++g) {
        assert(state.PrepareUpdate(topk.data(), g) == S::Ok);
        assert(state.hitCount() == (g == 1 ? 1948 : 2048));
        assert(state.missCount() == (g == 1 ? 100 : 0));
        assert(state.PrepareUpdate(topk.data(), g+1) == S::Pending);
        if (g == 1) {
            assert(state.owners() == owners); // payload ready 之前不能变成 hit
            for (uint32_t i = 0; i < 100; ++i) {
                assert(state.misses()[i].token == int32_t(4096+i));
            }
        }
        assert(state.CommitIndexUpdate(g+1) == S::BadGeneration);
        assert(state.CommitIndexUpdate(g) == S::Ok);
        assert(state.CommitIndexUpdate(g) == S::Ok);
    }
    // 下一轮读取被淘汰 token，必须重新 miss；再次更新 sorted resident 索引。
    for (uint32_t q = 0; q < 4; ++q)
        for (uint32_t k = 0; k < 2048; ++k) topk[q*2048+k] = int32_t(1948+k);
    assert(state.PrepareUpdate(topk.data(), 101) == S::Ok);
    assert(state.missCount() == 100);
    assert(state.CommitIndexUpdate(101) == S::Ok);
    assert(state.PrepareUpdate(topk.data(), 102) == S::Ok && state.missCount() == 0);
    assert(state.CommitIndexUpdate(102) == S::Ok);
    topk[1] = topk[0];
    assert(state.PrepareUpdate(topk.data(), 103) == S::BadInput);
    topk.fill(INT32_MAX);
    assert(state.PrepareUpdate(topk.data(), 103) == S::BadInput);
}

static void SessionBatch()
{
    remote_du::Init init{};
    init.version=1; init.requests=4; init.batch=4; init.layers=2;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256; init.seed=41;
    std::vector<int32_t> owners(2*4*4096), topk(4*8192);
    for (int i=0;i<8;++i) std::iota(owners.begin()+i*4096,owners.begin()+(i+1)*4096,0);
    remote_du::Session session(init,owners);
    std::vector<uint8_t> reply(remote_du::kReplyStride);
    remote_du::Descriptor descriptors[4]{};
    uint64_t applied[2][4]{};
    for (uint32_t step=0;step<3;++step) for (uint32_t layer=0;layer<2;++layer) {
        for (uint32_t b=0;b<4;++b) {
            const uint32_t row=(b+step)%4; // 请求行变化，不与 worker 绑定。
            auto& d=descriptors[b];
            d.requestHandle=row+1; d.appliedGeneration=applied[layer][row];
            d.kvVersion=1; d.tailBegin=8192; d.committedTokens=8448;
            for (uint32_t q=0;q<4;++q) {
                d.validTopk[q]=2048; d.queryLengths[q]=8449+q;
                for (uint32_t k=0;k<2048;++k)
                    topk[b*8192+q*2048+k]=k<1948 ? k : 4096+row*100+k-1948;
            }
        }
        remote_du::Request r{};
        r.version=1; r.mode=remote_du::kMode; r.batch=4; r.payloadBytes=4*8192*4;
        r.layer=layer; r.generation=step*8+layer+1;
        const auto result=session.Process(r,descriptors,topk.data(),reply.data());
        assert(result.status==0 && result.missCount==(step==0 ? 400U : 0U));
        const auto profile=session.profile();
        assert(profile.classifyMaxNs<=profile.prepareMaxNs && profile.prepareMaxNs<=result.duNs);
        assert(profile.allocateMaxNs<=profile.prepareMaxNs && profile.classifySumNs<=4*profile.classifyMaxNs);
        assert(profile.indexUpdateNs==0);
        const auto* offsets=reinterpret_cast<const uint32_t*>(reply.data()+remote_du::kOffsetsOffset);
        const auto* records=reinterpret_cast<const remote_du::Install*>(reply.data()+remote_du::kRecordsOffset);
        std::array<uint8_t,656> expected{};
        for (uint32_t b=0;b<4;++b) {
            const uint32_t row=descriptors[b].requestHandle-1;
            for (uint32_t i=offsets[b];i<offsets[b+1];++i) {
                remote_du::FillToken(expected.data(),row,layer,records[i].token,41);
                assert(std::memcmp(expected.data(),reply.data()+remote_du::kPayloadOffset+i*656,656)==0);
            }
            applied[layer][row]=r.generation;
        }
        assert(session.CommitIndexUpdate(r.generation));
        assert(session.profile().indexUpdateMaxNs<=session.profile().indexUpdateNs);
    }
}

static void SessionCommitBoundary()
{
    remote_du::Init init{};
    init.version=1; init.requests=1; init.batch=1; init.layers=1;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256;
    std::vector<int32_t> owners(4096), topk(8192);
    std::iota(owners.begin(),owners.end(),0);
    for (int q=0;q<4;++q) std::iota(topk.begin()+q*2048,topk.begin()+(q+1)*2048,3000);
    remote_du::Session session(init,owners);
    std::vector<uint8_t> reply(remote_du::kReplyStride);
    remote_du::Request r{};
    r.version=1; r.mode=remote_du::kMode; r.batch=1; r.payloadBytes=8192*4; r.generation=1;
    remote_du::Descriptor d{};
    d.requestHandle=1; d.kvVersion=1; d.tailBegin=8192; d.committedTokens=8448;
    for (int q=0;q<4;++q) { d.validTopk[q]=2048; d.queryLengths[q]=8449+q; }
    assert(session.Process(r,&d,topk.data(),reply.data()).missCount==952);
    r.generation=2; d.appliedGeneration=1;
    // 尚未报告回包成功，不允许在下一轮入口偷偷执行旧索引更新。
    assert(session.Process(r,&d,topk.data(),reply.data()).status==remote_du::BAD_STATE);
    assert(session.CommitIndexUpdate(1));
    d.appliedGeneration=0;
    // CPU 索引已提前提交，但对端未确认消费时不能用它继续执行下一轮。
    assert(session.Process(r,&d,topk.data(),reply.data()).status==remote_du::BAD_STATE);
    d.appliedGeneration=1;
    const auto next=session.Process(r,&d,topk.data(),reply.data());
    assert(next.status==0 && next.missCount==0);
    assert(session.profile().indexUpdateNs==0);
    assert(session.CommitIndexUpdate(2));
}

int main(int argc, char** argv)
{
    if (argc==2 && std::strcmp(argv[1],"--oracle")==0) {
        std::vector<int32_t> owners(4096), topk(8192);
        std::iota(owners.begin(),owners.end(),0);
        std::fill(owners.begin(),owners.begin()+100,-1);
        sorted_du::State state(16384,owners);
        for (int step=0;step<8;++step) {
            for (int q=0;q<4;++q)
                std::iota(topk.begin()+q*2048,topk.begin()+(q+1)*2048,(step%4)*1500+q*100);
            uint64_t classifyNs=0;
            assert(state.PrepareUpdate(topk.data(),step+1,&classifyNs)==sorted_du::Status::Ok);
            const uint32_t miss=state.missCount();
            assert(state.CommitIndexUpdate(step+1)==sorted_du::Status::Ok);
            std::printf("{\"misses\":%u,\"owners\":[",miss);
            for (size_t i=0;i<state.owners().size();++i) std::printf("%s%d",i ? "," : "",state.owners()[i]);
            std::puts("]}");
        }
        return 0;
    }
    Run();
    SessionBatch();
    SessionCommitBoundary();
    std::array<std::thread, 32> workers;
    for (auto& worker : workers) worker = std::thread(Run);
    for (auto& worker : workers) worker.join();
    std::vector<int32_t> free(2048, -1), topk(8192);
    for (int q = 0; q < 4; ++q) std::iota(topk.begin()+q*2048, topk.begin()+(q+1)*2048, 0);
    sorted_du::State state(8192, free);
    assert(state.PrepareUpdate(topk.data(), 1) == sorted_du::Status::Ok && state.missCount() == 2048);
    assert(state.CommitIndexUpdate(1) == sorted_du::Status::Ok);
    assert(state.PrepareUpdate(topk.data(), 2) == sorted_du::Status::Ok && state.missCount() == 0);
    assert(state.CommitIndexUpdate(2) == sorted_du::Status::Ok);
    topk[8191]=2048; // 2048 个 slot 都被 hit 保护，额外 miss 无法分配。
    assert(state.PrepareUpdate(topk.data(), 3) == sorted_du::Status::NoVictim);
    remote_du::Init init{};
    init.version=1; init.requests=1; init.batch=1; init.layers=2;
    init.sourceCapacity=8192; init.slots=4096; init.tailTokens=256; init.seed=41;
    std::vector<int32_t> sessionOwners(2*4096);
    for (int l=0;l<2;++l) std::iota(sessionOwners.begin()+l*4096,sessionOwners.begin()+(l+1)*4096,0);
    remote_du::Session session(init,sessionOwners);
    std::vector<uint8_t> reply(remote_du::kReplyStride);
    remote_du::Request request{};
    request.version=1; request.mode=remote_du::kMode; request.batch=1; request.payloadBytes=8192*4;
    remote_du::Descriptor desc{};
    desc.requestHandle=1; desc.kvVersion=1; desc.tailBegin=8192; desc.committedTokens=8448;
    for (uint32_t q=0;q<4;++q) {
        desc.validTopk[q]=2048; desc.queryLengths[q]=8449+q;
        for (uint32_t k=0;k<2048;++k) topk[q*2048+k]= k<1948 ? k : 4096+k-1948;
    }
    for (uint32_t layer=0;layer<2;++layer) {
        request.layer=layer; request.generation=layer+1; desc.appliedGeneration=0;
        const auto first=session.Process(request,&desc,topk.data(),reply.data());
        assert(first.status==0 && first.missCount==100);
        const auto* records=reinterpret_cast<const remote_du::Install*>(reply.data()+remote_du::kRecordsOffset);
        std::array<uint8_t,656> expected{};
        for (uint32_t i=0;i<100;++i) {
            remote_du::FillToken(expected.data(),0,layer,records[i].token,41);
            assert(std::memcmp(expected.data(),reply.data()+remote_du::kPayloadOffset+i*656,656)==0);
        }
        assert(!session.CommitIndexUpdate(layer+2)); // 错误回包轮次不能提交。
        assert(session.CommitIndexUpdate(request.generation));
        assert(!session.CommitIndexUpdate(request.generation)); // 不重复提交。
        desc.appliedGeneration=layer+1; request.generation=layer+9;
        const auto second=session.Process(request,&desc,topk.data(),reply.data());
        assert(second.status==0 && second.missCount==0);
        assert(session.CommitIndexUpdate(request.generation));
    }
    std::puts("SORTED_DU_TEST passed=1 workers=32 generations=102");
    std::puts("REMOTE_DU_SESSION_TEST passed=1 layers=2 payload_verified=1");
    std::puts("REMOTE_DU_BATCH_TEST passed=1 requests=4 reordered=1 layers=2 steps=3");
    std::puts("REMOTE_DU_COMMIT_BOUNDARY_TEST passed=1 post_reply=1 stale_ack_rejected=1");
}
