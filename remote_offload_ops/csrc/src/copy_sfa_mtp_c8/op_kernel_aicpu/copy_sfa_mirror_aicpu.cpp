// SPDX-License-Identifier: Apache-2.0
#include "copy_sfa_mirror_aicpu_args.h"
#include "../op_kernel/copy_sfa_reply.h"
#include "../../../../aiv_urma/remote_du_protocol.h"
#include <cstring>
#include <time.h>

namespace {
using namespace copy_sfa_aicpu;
constexpr uint64_t kLine=64;

// AICPU普通load/acquire不提供外部DMA可见性。不能改成未验证的dc ivac。
inline void CacheLine(const void* address) {
#if defined(__aarch64__)
    const uintptr_t line=reinterpret_cast<uintptr_t>(address)&~uintptr_t(kLine-1);
    asm volatile("dc civac, %0" : : "r"(line) : "memory");
#else
    (void)address; // 仅供Host算法检查，不证明设备cache维护正确。
#endif
}
inline void Barrier() {
#if defined(__aarch64__)
    asm volatile("dsb sy" : : : "memory");
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}
inline void Fresh(const void* address,size_t bytes) {
    if (!bytes) return;
    const uintptr_t first=reinterpret_cast<uintptr_t>(address)&~uintptr_t(kLine-1);
    const uintptr_t end=reinterpret_cast<uintptr_t>(address)+bytes;
    for (uintptr_t line=first;line<end;line+=kLine) CacheLine(reinterpret_cast<const void*>(line));
    Barrier();
}
inline uint64_t Now() {
    timespec value{};
    clock_gettime(CLOCK_MONOTONIC,&value);
    return uint64_t(value.tv_sec)*1000000000ULL+uint64_t(value.tv_nsec);
}
inline uint64_t Tick(const Args& args) { return args.profile ? Now():0; }

// 清/刷实际涉及的cache line；允许重复line，省掉排序、哈希或全表扫描。
// 同一批先完成全部invalidate再写，避免invalidate丢弃本批尚未发布的其它patch。
inline void MirrorCache(int32_t* mirror,const remote_du::Install* records,uint32_t count) {
    for (uint32_t i=0;i<count;++i) {
        CacheLine(mirror+records[i].token);
        if (records[i].victim_token>=0) CacheLine(mirror+records[i].victim_token);
    }
    Barrier();
}
inline uint64_t Update(const Args& args,const copy_sfa::ReplyView& ctx,int32_t row,
    const remote_du::Install* source,uint32_t first,uint32_t end,Status& result) {
    auto* mirror=reinterpret_cast<int32_t*>(args.mirror)+uint64_t(row)*args.mirrorStride;
    remote_du::Install records[kRecordBatch]; // 固定1.5KiB，不按union上限分配大栈。
    for (uint32_t cursor=first;cursor<end;) {
        const uint32_t count=end-cursor<kRecordBatch ? end-cursor:kRecordBatch;
        uint64_t start=Tick(args);
        Fresh(source+cursor,count*sizeof(remote_du::Install));
        std::memcpy(records,source+cursor,count*sizeof(remote_du::Install));
        result.cacheNs+=Tick(args)-start;
        for (uint32_t i=0;i<count;++i) {
            const auto& r=records[i];
            if (r.token<0 || uint32_t(r.token)>=ctx.sourceCapacity || r.slot<0 ||
                uint32_t(r.slot)>=ctx.slots || r.victim_token < -1 ||
                (r.victim_token>=0 && uint32_t(r.victim_token)>=ctx.sourceCapacity)) return 0x3405;
        }
        start=Tick(args); MirrorCache(mirror,records,count); result.cacheNs+=Tick(args)-start;
        start=Tick(args);
        auto* target=static_cast<volatile int32_t*>(mirror);
        for (uint32_t i=0;i<count;++i) {
            if (records[i].victim_token>=0) target[records[i].victim_token]=-1;
            target[records[i].token]=records[i].slot;
        }
        result.updateNs+=Tick(args)-start;
        start=Tick(args); MirrorCache(mirror,records,count); result.cacheNs+=Tick(args)-start;
        cursor+=count;
    }
    return 0;
}
inline bool Ready(const uint64_t* completion,uint64_t generation,uint32_t timeoutMs) {
    const uint64_t start=Now(),timeout=uint64_t(timeoutMs)*1000000;
    uint32_t probes=0;
    for (;;) {
        Fresh(completion,sizeof(uint64_t));
        if (__atomic_load_n(completion,__ATOMIC_ACQUIRE)==generation) return true;
        // 不在每次poll调用clock_gettime，但timeout始终有界。
        if ((++probes&255)==0 && Now()-start>=timeout) return false;
    }
}
inline void Publish(const Args& args,uint32_t b,const Status& result) {
    auto* output=reinterpret_cast<Status*>(args.status)+b;
    // 整64B独写，跨调用旧状态由当前kernel完整覆盖；generation最后发布。
    Status value=result; value.generation=0;
    std::memcpy(output,&value,sizeof(value));
    __atomic_store_n(&output->generation,result.generation,__ATOMIC_RELEASE);
    Fresh(output,sizeof(*output));
    if (args.copyStatus && result.error) {
        auto* copy=reinterpret_cast<uint64_t*>(args.copyStatus)+b*4;
        // 仅同流/明确等待CopySFA完成的join模式，不能与其MTE3并发写status。
        Fresh(copy,32);
        if (!copy[1]) copy[1]=result.error;
        Fresh(copy,32);
    }
}
inline void Fail(const Args& args,uint64_t error) {
    for (uint32_t b=0;b<args.batch;++b) { Status status{}; status.error=error; Publish(args,b,status); }
}
} // namespace

extern "C" __attribute__((visibility("default"),used))
const char* CopySfaMirrorAicpuBuildMarker() { return "copy_sfa_mirror_aicpu_v1_sparse_civac"; }

extern "C" __attribute__((visibility("default"))) uint32_t CopySfaMirrorAicpu(void* raw) {
    if (!raw) return 1;
    const auto args=*static_cast<const Args*>(raw);
    if (args.abi!=kAbi || !args.context || !args.rows || !args.generations || !args.ticket ||
        !args.mirror || !args.status || !args.batch || args.batch>32 || !args.mirrorRows ||
        !args.mirrorStride || args.mirrorStride%16 || !args.timeoutMs || args.profile>1 ||
        args.status%kLine || args.mirror%kLine || (args.copyStatus && args.copyStatus%32)) return 1;
    const auto* rows=reinterpret_cast<const int32_t*>(args.rows);
    Fresh(rows,args.batch*sizeof(int32_t));
    uint32_t active=0; bool pad=false,valid=true;
    for (uint32_t b=0;b<args.batch;++b) {
        if (rows[b]==-1) { pad=true; continue; }
        valid=valid && !pad && rows[b]>=0 && uint32_t(rows[b])<args.mirrorRows;
        for (uint32_t p=0;p<b;++p) valid=valid && rows[p]!=rows[b];
        ++active;
    }
    if (!valid) { Fail(args,0x3409); return 0; }
    // 启动全PAD图不读generation/context/reply，不发送或确认任何IO。
    if (!active) { for (uint32_t b=0;b<args.batch;++b) Publish(args,b,Status{}); return 0; }
    const auto* context=reinterpret_cast<const copy_sfa::ReplyView*>(args.context);
    Fresh(context,sizeof(*context));
    const auto& ctx=*context;
    const uint32_t groups=(active+15)/16,globalGroups=(ctx.batch+15)/16;
    if (!ctx.period || !ctx.replies || !ctx.completions || !globalGroups || ctx.batch>32 ||
        active>ctx.batch || ctx.batch>args.mirrorRows || !ctx.sourceCapacity ||
        ctx.sourceCapacity>args.mirrorStride) { Fail(args,0x3409); return 0; }
    for (uint32_t b=0;b<active;++b) valid=valid && uint32_t(rows[b])<ctx.batch;
    const auto* generations=reinterpret_cast<const uint64_t*>(args.generations);
    const auto* ticket=reinterpret_cast<const uint64_t*>(args.ticket);
    Fresh(generations,groups*8); Fresh(ticket,groups*16);
    const uint32_t firstGroup=generations[0] ? ((generations[0]-1)%ctx.period)%globalGroups:globalGroups;
    valid=valid && firstGroup+groups<=globalGroups;
    for (uint32_t g=0;g<groups;++g) {
        const uint64_t gen=generations[g];
        valid=valid && gen>0 && (gen-1)%ctx.period<uint64_t(ctx.layers)*globalGroups &&
            ((gen-1)%ctx.period)%globalGroups==firstGroup+g && gen==generations[0]+g;
    }
    if (!valid) { Fail(args,0x3409); return 0; }
    if (args.copyStatus) Fresh(reinterpret_cast<const void*>(args.copyStatus),active*32);
    for (uint32_t g=0;g<groups;++g) {
        const uint64_t start=Tick(args),gen=generations[g];
        const uint32_t layer=((gen-1)%ctx.period)/globalGroups;
        uint64_t error=ticket[g*2+1];
        if (ticket[g*2]!=gen) error=0x3401;
        if (args.copyStatus) for (uint32_t b=g*16;b<active && b<(g+1)*16;++b) {
            const auto* copy=reinterpret_cast<const uint64_t*>(args.copyStatus)+b*4;
            if (!error) error=copy[1] ? copy[1]:(copy[0]!=gen ? 0x3401:0);
        }
        const uint32_t slot=(gen-1)%kRawUbCommandSlots;
        const auto* completion=reinterpret_cast<const uint64_t*>(ctx.completions+slot*kRawUbCompletionStride);
        if (!error && !Ready(completion,gen,args.timeoutMs)) error=0x3402;
        const uint64_t waitNs=Tick(args)-start;
        const auto* reply=reinterpret_cast<const uint8_t*>(ctx.replies+slot*remote_du::kReplyStride);
        if (!error) {
            Fresh(reply,remote_du::kRecordsOffset);
            const auto& header=*reinterpret_cast<const remote_du::Response*>(reply);
            if (header.generation!=gen || header.status) error=header.status ? header.status:0x3403;
            else if (header.version!=remote_du::kVersion) error=0x3408;
            else if (header.missCount>remote_du::kMaxMisses) error=0x3404;
        }
        for (uint32_t b=g*16;b<active && b<(g+1)*16;++b) {
            Status result{}; result.generation=gen; result.layer=layer; result.error=error; result.waitNs=waitNs;
            const uint64_t rowStart=Tick(args);
            if (!result.error && args.copyStatus) {
                const auto* copy=reinterpret_cast<const uint64_t*>(args.copyStatus)+b*4;
                result.error=copy[1] ? copy[1]:(copy[0]!=gen ? 0x3401:0);
            }
            if (!result.error) {
                const auto* offsets=reinterpret_cast<const uint32_t*>(reply+remote_du::kOffsetsOffset);
                const uint32_t first=offsets[b%16],end=offsets[b%16+1];
                const auto* header=reinterpret_cast<const remote_du::Response*>(reply);
                if (end<first || end>header->missCount || end-first>remote_du::kTopk*remote_du::kQueries)
                    result.error=0x3404;
                else {
                    result.records=end-first;
                    const auto* records=reinterpret_cast<const remote_du::Install*>(reply+remote_du::kRecordsOffset);
                    result.error=Update(args,ctx,rows[b],records,first,end,result);
                }
            }
            result.totalNs=Tick(args)-rowStart+waitNs;
            Publish(args,b,result);
        }
    }
    for (uint32_t b=active;b<args.batch;++b) Publish(args,b,Status{});
    // 不写APPLIED，不搬KV。业务错误写status，仍正常退出让上层能够drain/诊断。
    return 0;
}
