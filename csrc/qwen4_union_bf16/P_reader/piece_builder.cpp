// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
namespace UnionPieces {
using namespace AscendC;
constexpr uint32_t Width=4096;
__aicore__ inline uint32_t bits(uint32_t x){return (x|(x>>4)|(x>>8)|(x>>12))&15;}
__aicore__ inline uint64_t pack(uint32_t physical,uint32_t run,uint32_t dst,uint32_t mask){
    return uint64_t(physical)|(uint64_t(run)<<32)|(uint64_t(dst)<<38)|(uint64_t(mask)<<43);
}
__aicore__ inline void build(GM_ADDR groupInput,GM_ADDR maskInput,GM_ADDR countInput,
    GM_ADDR output,uint32_t batches,uint32_t cores){
    TPipe pipe;TBuf<TPosition::VECCALC> inputBuffer,outputBuffer;
    pipe.InitBuffer(inputBuffer,2*Width*sizeof(int32_t));
    pipe.InitBuffer(outputBuffer,32*sizeof(uint64_t));
    auto groups=inputBuffer.Get<int32_t>();
    auto masks=groups[Width].ReinterpretCast<uint32_t>();
    auto words=outputBuffer.Get<uint64_t>();
    GlobalTensor<int32_t> gGroups,gCounts;GlobalTensor<uint32_t> gMasks;
    GlobalTensor<uint64_t> gWords;
    gGroups.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(groupInput));
    gMasks.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(maskInput));
    gCounts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(countInput));
    gWords.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(output));
    for(uint32_t batch=GetBlockIdx();batch<batches;batch+=2*cores){
        const uint32_t count=uint32_t(gCounts.GetValue(batch));
        if(count==0)continue;
        const uint32_t rounded=(count+7)/8*8;
        DataCopy(groups,gGroups[uint64_t(batch)*Width],rounded);
        DataCopy(masks,gMasks[uint64_t(batch)*Width],rounded);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for(uint32_t tile=0;tile<(count+31)/32;++tile){
            const uint32_t begin=tile*32,end=(count<begin+32?count:begin+32);
            bool clear=end-begin<32;
            for(uint32_t i=begin;i<end;++i)clear|=bits(masks.GetValue(i))!=15;
            uint32_t n=0;
            for(uint32_t cursor=begin;cursor<end;){
                const uint32_t first=uint32_t(groups.GetValue(cursor));
                const uint32_t mask=bits(masks.GetValue(cursor));
                uint32_t run=1;
                if(mask==15){
                    while(cursor+run<end){
                        const uint32_t next=uint32_t(groups.GetValue(cursor+run));
                        if(next!=first+run || next/32!=first/32 || bits(masks.GetValue(cursor+run))!=15)break;
                        ++run;
                    }
                }
                words.SetValue(n++,pack(first,run,cursor-begin,mask));
                cursor+=run;
            }
            words.SetValue(n-1,words.GetValue(n-1)|(uint64_t(1)<<47));
            if(clear)words.SetValue(0,words.GetValue(0)|(uint64_t(1)<<48));
            const uint32_t padded=(n+3)/4*4;
            for(uint32_t i=n;i<padded;++i)words.SetValue(i,uint64_t(0));
            SetFlag<HardEvent::S_MTE3>(EVENT_ID1);WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
            DataCopy(gWords[uint64_t(batch)*Width+tile*32],words,padded);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID1);WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
        }
    }
    PipeBarrier<PIPE_ALL>();
}
}
extern "C" __global__ __mix__(1,2) void qwen4_union_n128_piece_builder(
    GM_ADDR groups,GM_ADDR masks,GM_ADDR counts,GM_ADDR pieces,uint32_t batches,uint32_t cores){
    if constexpr(g_coreType==AscendC::AIV)UnionPieces::build(groups,masks,counts,pieces,batches,cores);
}
