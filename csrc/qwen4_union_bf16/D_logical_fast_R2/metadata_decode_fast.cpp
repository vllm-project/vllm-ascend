// SPDX-License-Identifier: Apache-2.0
// Single-row exact specialization; original ABI120 and mixed launch retained.
#include "frozen_r1_fallback.hpp"
namespace DecodeFastR2 {
constexpr uint32_t N=1024, Groups=512, Out=4096;
constexpr float Invalid=-8388608.0F;
__aicore__ inline uint32_t power32(uint32_t value) {
    uint32_t n=32;while(n<value)n*=2;return n;
}
__aicore__ inline void run(GM_ADDR groupsInput,GM_ADDR tableInput,GM_ADDR physicalOutput,
    GM_ADDR masksOutput,GM_ADDR countsOutput,uint32_t visible,uint32_t flags,uint64_t groupStride) {
    if(GetBlockIdx()!=0)return; // same single-active-AIV ownership as frozen metadata.
    const bool wide=flags&8;const uint32_t complete=visible/4,remainder=visible%4;
    const uint32_t take=complete<Groups?complete:Groups,live=(visible+127)/128;
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawBuf,tableBuf,keysBuf,sortBuf,outBuf,auxBuf,countBuf,predBuf;
    pipe.InitBuffer(rawBuf,4096);pipe.InitBuffer(tableBuf,8192);
    pipe.InitBuffer(keysBuf,(N+8)*4);pipe.InitBuffer(sortBuf,4*N*4);
    pipe.InitBuffer(outBuf,2*Out*4);pipe.InitBuffer(auxBuf,2*N*4);
    pipe.InitBuffer(countBuf,32);pipe.InitBuffer(predBuf,2*N/8);
    auto raw=rawBuf.Get<int32_t>();auto table=tableBuf.Get<uint8_t>();
    auto keys=keysBuf.Get<float>();auto sorted=sortBuf.Get<float>();auto temporary=sorted[2*N];
    auto outPhysical=outBuf.Get<int32_t>();auto outMask=outPhysical[Out];
    auto offsets=auxBuf.Get<int32_t>();auto neighbor=auxBuf.Get<float>()[N];
    auto pred0=predBuf.Get<uint8_t>();auto pred1=pred0[N/8];
    auto count=countBuf.Get<int32_t>();
    GlobalTensor<int32_t> gg,t32,op,om,oc;GlobalTensor<int64_t>t64;
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(groupsInput));t32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tableInput));t64.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tableInput));
    op.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(physicalOutput));om.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(masksOutput));oc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(countsOutput));
    DataCopyPadExtParams<int32_t>pad32{false,0,0,0};DataCopyPadExtParams<int64_t>pad64{false,0,0,0};
    if(live){DataCopyExtParams cp{1,live*uint32_t(wide?8:4),0,0,0};if(wide)DataCopyPad(table.ReinterpretCast<int64_t>(),t64,cp,pad64);else DataCopyPad(table.ReinterpretCast<int32_t>(),t32,cp,pad32);}
    if(take){DataCopyExtParams cp{1,uint32_t(((take-1)*groupStride+1)*4),0,0,0};DataCopyPad(raw,gg,cp,pad32);}
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    bool logical=true;
    // Exact injectivity test only on LIVE prefix. Never inspect capacity padding.
    if(live>1){
        const uint32_t check=(live+31)/32*32;
        Duplicate(keys,Invalid,check);CreateVecIndex(offsets,int32_t(0),check);PipeBarrier<PIPE_ALL>();
        ShiftLeft(offsets.ReinterpretCast<uint32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(wide?3:2),live);PipeBarrier<PIPE_V>();
        Gather(outPhysical,table.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),0,live);PipeBarrier<PIPE_V>();
        Cast(keys,outPhysical,RoundMode::CAST_NONE,live);PipeBarrier<PIPE_V>();Muls(keys,keys,-1.0F,live);Duplicate(outMask,int32_t(0),check);PipeBarrier<PIPE_V>();
        Sort<float,true>(sorted,keys,outMask.ReinterpretCast<uint32_t>(),temporary,check/32);PipeBarrier<PIPE_V>();
        Extract(keys,offsets.ReinterpretCast<uint32_t>(),sorted,check/32);PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float previous=keys.GetValue(0);for(uint32_t i=1;i<live;++i){const float page=keys.GetValue(i);if(page==previous)logical=false;previous=page;}
        PipeBarrier<PIPE_ALL>();
    }
    Duplicate(outMask,int32_t(0),Out);PipeBarrier<PIPE_V>();
    // Logical tail cannot collide with any full group: append it after dedup.
    // Alias fallback sorts physical keys incl. tail; all full masks are15.
    const uint32_t sortLength=power32(take+(!logical&&remainder?1:0));
    Duplicate(keys,Invalid,sortLength);PipeBarrier<PIPE_V>();
    if(take){
        if(groupStride==1)Cast(keys,raw,RoundMode::CAST_NONE,take);
        else{CreateVecIndex(offsets,int32_t(0),take);PipeBarrier<PIPE_ALL>();ShiftLeft(offsets.ReinterpretCast<uint32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(3),take);PipeBarrier<PIPE_V>();Gather(outPhysical,raw,offsets.ReinterpretCast<uint32_t>(),0,take);PipeBarrier<PIPE_V>();Cast(keys,outPhysical,RoundMode::CAST_NONE,take);}
        PipeBarrier<PIPE_V>();
        // A3 predicate repeats operate on64 lanes; sortLength always multiple32.
        const uint32_t predicateLength=sortLength<64?64:sortLength;
        if(predicateLength>sortLength)Duplicate(keys[sortLength],Invalid,predicateLength-sortLength);
        PipeBarrier<PIPE_V>();CompareScalar(pred0,keys,0.0F,CMPMODE::GE,predicateLength);CompareScalar(pred1,keys,float(complete),CMPMODE::LT,predicateLength);PipeBarrier<PIPE_V>();
        And(pred0.ReinterpretCast<uint16_t>(),pred0.ReinterpretCast<uint16_t>(),pred1.ReinterpretCast<uint16_t>(),predicateLength/16);PipeBarrier<PIPE_V>();
        if(!logical){
            Maxs(keys,keys,0.0F,take);PipeBarrier<PIPE_V>();Mins(keys,keys,float(complete-1),take);PipeBarrier<PIPE_V>();
            Cast(outPhysical,keys,RoundMode::CAST_RINT,take);PipeBarrier<PIPE_V>();
            ShiftRight(offsets.ReinterpretCast<uint32_t>(),outPhysical.ReinterpretCast<uint32_t>(),uint32_t(5),take);PipeBarrier<PIPE_V>();
            ShiftLeft(neighbor.ReinterpretCast<uint32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(5),take);PipeBarrier<PIPE_V>();
            Sub(raw,outPhysical,neighbor.ReinterpretCast<int32_t>(),take);PipeBarrier<PIPE_V>();
            ShiftLeft(offsets.ReinterpretCast<uint32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(wide?3:2),take);PipeBarrier<PIPE_V>();
            Gather(outPhysical,table.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),0,take);PipeBarrier<PIPE_V>();
            ShiftLeft(outPhysical.ReinterpretCast<uint32_t>(),outPhysical.ReinterpretCast<uint32_t>(),uint32_t(5),take);PipeBarrier<PIPE_V>();Add(outPhysical,outPhysical,raw,take);PipeBarrier<PIPE_V>();Cast(keys,outPhysical,RoundMode::CAST_NONE,take);PipeBarrier<PIPE_V>();
        }
        Muls(keys,keys,-1.0F,take);PipeBarrier<PIPE_V>();Select(keys,pred0,keys,Invalid,SELMODE::VSEL_TENSOR_SCALAR_MODE,take);PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_S>(EVENT_ID1);WaitFlag<HardEvent::V_S>(EVENT_ID1);
    int32_t tailPhysical=0;
    if(remainder){const uint32_t col=complete/32;const int64_t page=wide?table.ReinterpretCast<int64_t>().GetValue(col):table.ReinterpretCast<int32_t>().GetValue(col);tailPhysical=int32_t(page*32+complete%32);if(!logical)keys.SetValue(take,-float(tailPhysical));}
    SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
    // Restore the output padding after temporary mapping used its prefix.
    Duplicate(outPhysical,int32_t(-1),Out);PipeBarrier<PIPE_V>();
    Sort<float,true>(sorted,keys,outMask.ReinterpretCast<uint32_t>(),temporary,sortLength/32);PipeBarrier<PIPE_V>();Extract(keys,offsets.ReinterpretCast<uint32_t>(),sorted,sortLength/32);PipeBarrier<PIPE_V>();
    uint64_t tailCount=0;
    if(!logical&&remainder){CompareScalar(pred1,keys,-float(tailPhysical),CMPMODE::EQ,sortLength<64?64:sortLength);PipeBarrier<PIPE_V>();GatherMask(sorted,keys,pred1.ReinterpretCast<uint32_t>(),true,sortLength,GatherMaskParams(1,1,8,1),tailCount);PipeBarrier<PIPE_V>();}
    SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);keys.SetValue(sortLength,Invalid);SetFlag<HardEvent::S_V>(EVENT_ID1);WaitFlag<HardEvent::S_V>(EVENT_ID1);
    CreateVecIndex(offsets,int32_t(1),sortLength);PipeBarrier<PIPE_ALL>();ShiftLeft(offsets.ReinterpretCast<uint32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(2),sortLength);PipeBarrier<PIPE_V>();
    Gather(neighbor,keys,offsets.ReinterpretCast<uint32_t>(),0,sortLength);PipeBarrier<PIPE_V>();
    if(sortLength==32){Duplicate(keys[32],Invalid,32);Duplicate(neighbor[32],Invalid,32);PipeBarrier<PIPE_V>();}
    Compare(pred0,keys,neighbor,CMPMODE::NE,sortLength<64?64:sortLength);PipeBarrier<PIPE_V>();
    Muls(keys,keys,-1.0F,sortLength);PipeBarrier<PIPE_V>();Cast(raw,keys,RoundMode::CAST_RINT,sortLength);PipeBarrier<PIPE_V>();
    auto packed=sortBuf.Get<int32_t>();uint64_t compactCount=0;
    GatherMask(packed,raw,pred0.ReinterpretCast<uint32_t>(),true,sortLength,GatherMaskParams(1,1,8,1),compactCount);PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID1);WaitFlag<HardEvent::V_S>(EVENT_ID1);uint32_t total=uint32_t(compactCount);
    if(total){
        if(logical){
            ShiftRight(offsets.ReinterpretCast<uint32_t>(),packed.ReinterpretCast<uint32_t>(),uint32_t(5),total);PipeBarrier<PIPE_V>();
            ShiftLeft(neighbor.ReinterpretCast<uint32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(5),total);PipeBarrier<PIPE_V>();
            Sub(raw,packed,neighbor.ReinterpretCast<int32_t>(),total);PipeBarrier<PIPE_V>();
            ShiftLeft(offsets.ReinterpretCast<uint32_t>(),offsets.ReinterpretCast<uint32_t>(),uint32_t(wide?3:2),total);PipeBarrier<PIPE_V>();
            Gather(outPhysical,table.ReinterpretCast<int32_t>(),offsets.ReinterpretCast<uint32_t>(),0,total);PipeBarrier<PIPE_V>();
            ShiftLeft(outPhysical.ReinterpretCast<uint32_t>(),outPhysical.ReinterpretCast<uint32_t>(),uint32_t(5),total);PipeBarrier<PIPE_V>();Add(outPhysical,outPhysical,raw,total);
        }else Adds(outPhysical,packed,int32_t(0),total);
        Duplicate(outMask,int32_t(15),total);PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
    if(remainder){
        if(logical){outPhysical.SetValue(total,tailPhysical);outMask.SetValue(total,(1U<<remainder)-1);++total;}
        else if(tailCount==1){for(uint32_t i=0;i<total;++i)if(outPhysical.GetValue(i)==tailPhysical){outMask.SetValue(i,(1U<<remainder)-1);break;}}
    }
    count.SetValue(0,total);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);SetFlag<HardEvent::S_MTE3>(EVENT_ID1);WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    DataCopy(op,outPhysical,Out);DataCopy(om,outMask,Out);DataCopyExtParams cp{1,4,0,0,0};DataCopyPad(oc,count,cp);PipeBarrier<PIPE_ALL>();
}
}
extern "C" __global__ __mix__(1,2) void qwen4_union_bf16_metadata_native(
    GM_ADDR groups,GM_ADDR positions,GM_ADDR owners,GM_ADDR lengths,GM_ADDR table,GM_ADDR physical,GM_ADDR masks,GM_ADDR counts,
    uint32_t flags,uint32_t rows,uint32_t requests,uint32_t numPages,uint32_t tableColumns,uint32_t cores,
    uint64_t groupRowStride,uint64_t groupColumnStride,uint64_t tableRowStride,uint64_t tableColumnStride){
    if constexpr(g_coreType==AscendC::AIV){
        bool fast=rows==1&&requests==1&&cores==1&&tableColumnStride==1&&tableColumns>=1&&tableColumns<=1024&&(groupColumnStride==1||groupColumnStride==2)&&numPages<=262144;
        int64_t position=0,length=0,owner=0,span=0;
        if(fast){position=UnionMetaA3::integer(positions,0,flags&1);owner=UnionMetaA3::integer(owners,0,flags&2);length=UnionMetaA3::integer(lengths,0,flags&4);if(owner<0)owner+=requests;span=position+1<length?position+1:length;if(span<0)span=0;fast=owner==0&&uint64_t(span)<=uint64_t(tableColumns)*128;}
        if(fast)DecodeFastR2::run(groups,table,physical,masks,counts,uint32_t(span),flags,groupColumnStride);
        else UnionMetaA3::run(groups,positions,owners,lengths,table,physical,masks,counts,flags,rows,requests,numPages,tableColumns,cores,groupRowStride,groupColumnStride,tableRowStride,tableColumnStride);
    }
}
