#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>
using P=uint8_t*;
extern "C" void run29(void*,P,P,P,P,P,P,P,P,P,P,P,P,P,P,uint32_t,uint32_t,uint32_t);
extern "C" int call29(void* stream,P q,P k,P v,P qs,P ks,P vs,P tab,P cu,P lens,P mask,P md,P y,P ws,uint32_t pitch,uint32_t width,uint32_t bs){
 try {
 at_npu::native::OpCommand::RunOpApiV2("DenseMx29",[=](){
 run29(stream,q,k,v,qs,ks,vs,tab,cu,lens,mask,md,y,ws,nullptr,pitch,width,bs);return 0;
 });
 return 0;
 }catch(...){return -1;}
}
