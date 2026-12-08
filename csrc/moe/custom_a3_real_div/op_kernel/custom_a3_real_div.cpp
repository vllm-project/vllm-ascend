#include "kernel_operator.h"
#include "lib/math/round.h"
using namespace AscendC;
constexpr uint32_t KIND=0;
template<typename T> class QuantKernel {
public:
 __aicore__ inline void Init(GM_ADDR x,GM_ADDR y,GM_ADDR z,int64_t total,int64_t d0,int64_t d1,int64_t d2,uint32_t tile,float lo,float hi,int64_t li,int64_t ui) {
  total_=total;d0_=d0;d1_=d1;d2_=d2;tile_=tile;lo_=lo;hi_=hi;li_=li;ui_=ui;
  x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x),total);z_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z),total);
  const uint32_t elements=KIND==3 ? 16*64 : tile;
  pipe_.InitBuffer(iq_,2,elements*sizeof(T));pipe_.InitBuffer(oq_,2,elements*sizeof(T));
  pipe_.InitBuffer(scratch_,tile*16);pipe_.InitBuffer(small_,256);
  if constexpr(KIND==0) { y_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y),d1);pipe_.InitBuffer(yq_,1,32); }
 }
 __aicore__ inline void Process() {
  if constexpr(KIND==3) {TransposeRows();return;}
  const int64_t tasks=KIND==0 ? d0_*d1_ : (total_+tile_-1)/tile_;
  for(int64_t task=GetBlockIdx();task<tasks;task+=GetBlockNum()) {
   const int64_t offset=KIND==0 ? task*d2_ : task*tile_;
   const uint32_t n=KIND==0 ? d2_ : (total_-offset>tile_ ? tile_ : total_-offset);
   auto x=iq_.template AllocTensor<T>();DataCopyExtParams cp{1,n*static_cast<uint32_t>(sizeof(T)),0,0,0};DataCopyPadExtParams<T> pad{false,0,0,0};
   DataCopyPad(x,x_[offset],cp,pad);iq_.EnQue(x);x=iq_.template DeQue<T>();auto out=oq_.template AllocTensor<T>();
   if constexpr(KIND==0) {
    auto sy=yq_.template AllocTensor<float>();DataCopyExtParams scp{1,4,0,0,0};DataCopyPadExtParams<float> spad{false,0,0,0};DataCopyPad(sy,y_[task%d1_],scp,spad);
    yq_.EnQue(sy);sy=yq_.template DeQue<float>();SetFlag<HardEvent::MTE2_S>(0);WaitFlag<HardEvent::MTE2_S>(0);
    auto denom=scratch_.template Get<float>();Duplicate(denom,sy.GetValue(0),n);PipeBarrier<PIPE_V>();Div(out,x,denom,n);yq_.FreeTensor(sy);
   } else if constexpr(KIND==1) {Round<float>(out,x,scratch_.template Get<uint8_t>(),n);
   } else if constexpr(KIND==2) {
    if constexpr(IsSameType<T,int64_t>::value) {
     SetFlag<HardEvent::MTE2_S>(0);WaitFlag<HardEvent::MTE2_S>(0);
     for(uint32_t i=0;i<n;++i){int64_t value=x.GetValue(i);value=value<li_ ? li_ : value;value=value>ui_ ? ui_ : value;out.SetValue(i,value);}
     SetFlag<HardEvent::S_MTE3>(0);WaitFlag<HardEvent::S_MTE3>(0);
    } else {const T low=IsSameType<T,float>::value ? static_cast<T>(lo_) : static_cast<T>(li_);const T high=IsSameType<T,float>::value ? static_cast<T>(hi_) : static_cast<T>(ui_);Maxs(out,x,low,n);PipeBarrier<PIPE_V>();Mins(out,out,high,n);}
   }
   oq_.EnQue(out);iq_.FreeTensor(x);out=oq_.template DeQue<T>();DataCopyPad(z_[offset],out,cp);oq_.FreeTensor(out);
  }
 }
 __aicore__ inline void TransposeRows() {
  if constexpr(KIND==3) {
   auto indices=small_.template Get<uint32_t>();
   for(uint32_t i=0;i<64;++i)indices.SetValue(i,i*16*sizeof(float));
   SetFlag<HardEvent::S_V>(0);WaitFlag<HardEvent::S_V>(0);
   for(int64_t task=GetBlockIdx();task<(d0_+63)/64;task+=GetBlockNum()) {
    const int64_t offset=task*64;const uint32_t n=d0_-offset>64 ? 64 : d0_-offset;const uint32_t padded=(n+7)/8*8;
    auto x=iq_.template AllocTensor<T>();DataCopyExtParams cp{1,n*16*static_cast<uint32_t>(sizeof(T)),0,0,0};DataCopyPadExtParams<T> pad{false,0,0,0};DataCopyPad(x,x_[offset*16],cp,pad);
    iq_.EnQue(x);x=iq_.template DeQue<T>();auto out=oq_.template AllocTensor<T>();
    for(uint32_t h=0;h<16;++h)Gather(out[h*padded],x,indices,h*sizeof(float),n);
    oq_.EnQue(out);iq_.FreeTensor(x);out=oq_.template DeQue<T>();
    DataCopyExtParams ocp{16,n*static_cast<uint32_t>(sizeof(T)),0,static_cast<uint32_t>((d0_-n)*sizeof(T)),0};
    DataCopyPad(z_[offset],out,ocp);oq_.FreeTensor(out);
   }
  }
 }
private:
 TPipe pipe_;TQue<TPosition::VECIN,2> iq_;TQue<TPosition::VECOUT,2> oq_;TQue<TPosition::VECIN,1> yq_;
 TBuf<TPosition::VECCALC> scratch_,small_;GlobalTensor<T> x_,z_;GlobalTensor<float> y_;
 int64_t total_,d0_,d1_,d2_,li_,ui_;uint32_t tile_;float lo_,hi_;
};
extern "C" __global__ __aicore__ void custom_a3_real_div(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
 GET_TILING_DATA(data,tiling);QuantKernel<DTYPE_X> op;
 op.Init(x,y,z,data.total,data.dim0,data.dim1,data.dim2,data.tile,data.lower,data.upper,data.lowerI,data.upperI);op.Process();
}
