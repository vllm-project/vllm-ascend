// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../aiv_urma/remote_du_protocol.h"

// 包含方先引入 public URMA header；对象只在同步 post 调用期间存活，源区由 Session 持有。
namespace remote_du {
struct ReplyWriteChain {
    urma_sge_t sources[3]{},targets[3]{};
    urma_jfs_wr_t wrs[3]{};
    uint32_t count=0;

    ReplyWriteChain(uint64_t source,uint64_t reply,uint64_t completion,
        urma_target_seg_t* localSegment,urma_target_seg_t* remoteSegment,
        urma_target_jetty_t* jetty,uint32_t payloadBytes,uint32_t metadataBytes,uint64_t cookie,
        uint32_t payloadOffset=0,bool final=true) {
        const auto add=[&](uint64_t offset,uint64_t destination,uint32_t bytes,bool last) {
            const uint32_t i=count++;
            sources[i].addr=source+offset; sources[i].len=bytes; sources[i].tseg=localSegment;
            targets[i].addr=destination; targets[i].len=bytes; targets[i].tseg=remoteSegment;
            auto& wr=wrs[i]; wr.opcode=URMA_OPC_WRITE; wr.tjetty=jetty; wr.user_ctx=cookie;
            // 与 hcomm-a5 HostCpuUrmaChannel 一致：末条 strong placement，始终有序完成。
            // fence 针对之前的 READ/atomic，此处只有 WRITE，不拿 fence 代替 placement。
            wr.flag.bs.place_order=last ? 2 : 1;
            wr.flag.bs.comp_order=1;
            wr.flag.bs.complete_enable=last;
            wr.rw.src.sge=&sources[i]; wr.rw.src.num_sge=1;
            wr.rw.dst.sge=&targets[i]; wr.rw.dst.num_sge=1;
            if (i) wrs[i-1].next=&wr;
        };
        if (payloadBytes) add(kPayloadOffset+payloadOffset,reply+kPayloadOffset+payloadOffset,payloadBytes,false);
        if (final) {
            add(0,reply,metadataBytes,false);
            add(0,completion,8,true);
        }
    }
    ReplyWriteChain(const ReplyWriteChain&)=delete;
    ReplyWriteChain& operator=(const ReplyWriteChain&)=delete;
};
// 多物理块共享一次post；每条WRITE仍只有一个远端VA，不假装远端SGE scatter。
struct ResidentWriteBatch {
    static constexpr uint32_t kCapacity=64;
    urma_sge_t sources[kCapacity]{},targets[kCapacity]{};
    urma_jfs_wr_t wrs[kCapacity]{};
    uint32_t count=0;
    void Add(uint64_t source,uint64_t target,uint32_t bytes,urma_target_seg_t* local,
        urma_target_seg_t* remote,urma_target_jetty_t* jetty) {
        const auto i=count++;
        sources[i].addr=source; sources[i].len=bytes; sources[i].tseg=local;
        targets[i].addr=target; targets[i].len=bytes; targets[i].tseg=remote;
        auto& wr=wrs[i]; wr.opcode=URMA_OPC_WRITE; wr.tjetty=jetty;
        wr.flag.bs.place_order=1; wr.flag.bs.comp_order=1;
        wr.rw.src.sge=&sources[i]; wr.rw.src.num_sge=1;
        wr.rw.dst.sge=&targets[i]; wr.rw.dst.num_sge=1;
        if(i) wrs[i-1].next=&wr;
    }
    void Signal(uint64_t cookie) {
        wrs[count-1].flag.bs.complete_enable=1; wrs[count-1].user_ctx=cookie;
    }
};
} // namespace remote_du
