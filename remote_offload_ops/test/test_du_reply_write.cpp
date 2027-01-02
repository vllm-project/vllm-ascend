// SPDX-License-Identifier: Apache-2.0
// 最小 URMA 类型替身：执行生产 WQE 构造，不模拟硬件 placement/完成可见性保证。
#include <cstdint>
#include <initializer_list>
struct urma_target_seg_t {};
struct urma_target_jetty_t {};
constexpr int URMA_OPC_WRITE=0;
struct urma_sge_t { uint64_t addr=0; uint32_t len=0; urma_target_seg_t* tseg=nullptr; };
struct urma_jfs_wr_t {
    int opcode=0; urma_target_jetty_t* tjetty=nullptr; uint64_t user_ctx=0;
    struct { struct { uint32_t place_order=0,comp_order=0,complete_enable=0,fence=0; } bs; } flag;
    struct { struct { urma_sge_t* sge=nullptr; uint32_t num_sge=0; } src,dst; } rw;
    urma_jfs_wr_t* next=nullptr;
};
#include "urma_mock_pool/du_reply_write.h"
#include <cassert>
#include <cstdio>

int main() {
    using namespace remote_du;
    urma_target_seg_t local,remote; urma_target_jetty_t jetty;
    for (uint32_t misses:{0U,1600U,6400U,kMaxMisses}) for (uint32_t id:{0U,1U}) {
        const uint64_t source=0x100000000ULL+id*kReplyStride;
        const uint64_t reply=0x120000000000ULL+(id+6)*kReplyStride;
        const uint64_t completion=0x130000000000ULL+(id+6)*64, cookie=100+id;
        const uint32_t payloadBytes=misses*kTokenBytes;
        const uint32_t routeCount=misses<kMaxRoutes/4 ? misses*4 : kMaxRoutes;
        const uint32_t metadataBytes=Align64(Align64(kRecordsOffset+misses*sizeof(remote_du::Install))+routeCount*4ULL);
        assert(metadataBytes<=kPayloadOffset);
        ReplyWriteChain chain(source,reply,completion,&local,&remote,&jetty,payloadBytes,metadataBytes,cookie);
        const uint32_t count=misses ? 3 : 2;
        assert(chain.count==count);
        uint32_t signals=0;
        for (uint32_t i=0;i<count;++i) {
            const auto& wr=chain.wrs[i]; const bool last=i==count-1;
            assert(wr.opcode==URMA_OPC_WRITE && wr.tjetty==&jetty && wr.user_ctx==cookie);
            assert(wr.flag.bs.place_order==(last ? 2U : 1U));
            assert(wr.flag.bs.comp_order==1 && wr.flag.bs.complete_enable==last && !wr.flag.bs.fence);
            signals+=wr.flag.bs.complete_enable;
            assert(wr.next==(last ? nullptr : &chain.wrs[i+1]));
            assert(wr.rw.src.num_sge==1 && wr.rw.dst.num_sge==1);
            const auto& src=*wr.rw.src.sge; const auto& dst=*wr.rw.dst.sge;
            assert(src.tseg==&local && dst.tseg==&remote && src.len==dst.len);
            if (last) assert(src.addr==source && dst.addr==completion && src.len==8);
            else if (misses && i==0)
                assert(src.addr==source+kPayloadOffset && dst.addr==reply+kPayloadOffset && src.len==payloadBytes);
            else assert(src.addr==source && dst.addr==reply && src.len==metadataBytes);
        }
        assert(signals==1);
    }
    std::puts("DU_REPLY_WRITE_TEST passed=1");
}
