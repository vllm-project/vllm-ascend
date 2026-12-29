// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;using BF16=bfloat16_t;
extern "C" __global__ __mix__(1,2) void qwen4_g1_merge_attention_r1(
 GM_ADDR partials,GM_ADDR output,uint32_t heads,uint32_t splits,uint64_t outputHeadStride){
 if constexpr(g_coreType==AIV){
 const uint32_t head=GetBlockIdx();if(head>=heads)return;
 TPipe pipe;TBuf<TPosition::VECCALC> arena;pipe.InitBuffer(arena,32768);
 auto values=arena.Get<float>();auto weight=values[24*264];auto acc=weight[32];auto tmp=acc[256];auto out=tmp[256].ReinterpretCast<BF16>();
 GlobalTensor<float> gp;gp.SetGlobalBuffer((__gm__ float*)partials);
 GlobalTensor<BF16> go;go.SetGlobalBuffer((__gm__ BF16*)output);
 DataCopy(values,gp[head*264],DataCopyParams(uint16_t(splits),33,99,0));
 SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
 SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
 float maximum=-3.4028234663852886e38F;bool active=false;
 for(uint32_t s=0;s<splits;++s){const float denominator=values.GetValue(s*264+257);if(denominator>0.f){const float m=values.GetValue(s*264+256);maximum=active?(maximum>m?maximum:m):m;active=true;}}
 Duplicate(weight,-__builtin_inff(),32);Duplicate(acc,0.f,256);PipeBarrier<PIPE_V>();
 SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
 for(uint32_t s=0;s<splits;++s)if(values.GetValue(s*264+257)>0.f)weight.SetValue(s,values.GetValue(s*264+256)-maximum);
 SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
 Exp(weight,weight,32);PipeBarrier<PIPE_V>();SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
 float denominator=0.f;
 for(uint32_t s=0;s<splits;++s){const float w=weight.GetValue(s);denominator+=w*values.GetValue(s*264+257);Muls(tmp,values[s*264],w,256);PipeBarrier<PIPE_V>();Add(acc,acc,tmp,256);PipeBarrier<PIPE_V>();}
 if(active && denominator>0.f){Duplicate(tmp,denominator,256);PipeBarrier<PIPE_V>();Div(acc,acc,tmp,256);PipeBarrier<PIPE_V>();}
 Cast(out,acc,RoundMode::CAST_RINT,256);PipeBarrier<PIPE_V>();SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
 DataCopy(go[uint64_t(head)*outputHeadStride],out,256);PipeBarrier<PIPE_ALL>();
 }
}
